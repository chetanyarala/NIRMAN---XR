"""
NIRMAN VISUAL DEEP FEATURE EXTRACTION ENGINE

Purpose
-------
Extract pretrained deep visual embeddings from construction/UAV images.

Pipeline:

UAV IMAGE
    |
    v
Pretrained Vision Encoder
    |
    v
Deep Visual Embedding
    |
    +----> image metadata
    +----> SfM image association
    |
    v
Temporal / Multimodal ML pipeline

IMPORTANT
---------
This module DOES NOT train a construction-progress classifier.

It uses a pretrained vision backbone as a feature extractor.
Construction-specific training happens later after temporal
ground-truth observations are available.

Hardware:
    Apple Silicon MPS when available
    CPU fallback otherwise
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

import torch
import torch.nn as nn
from torchvision import models


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(
    "/Users/reddyamar/NIRMAN-XR"
)

PROGRESS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
)

IMAGE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "construction"
    / "ConRebSeg-main"
    / "image_with_captions"
    / "UAVdata"
)

SFM_PATH = (
    PROGRESS
    / "sfm_reconstruction.json"
)

TEMPORAL_DATASET_PATH = (
    PROGRESS
    / "temporal_progress_dataset.json"
)

OUTPUT_PATH = (
    PROGRESS
    / "visual_deep_features.json"
)

EMBEDDING_PATH = (
    PROGRESS
    / "visual_embeddings.npy"
)

INDEX_PATH = (
    PROGRESS
    / "visual_embedding_index.json"
)


# ======================================================================
# VERSION / CONFIG
# ======================================================================

VERSION = (
    "NIRMAN-VISUAL-DL-1.0"
)

BATCH_SIZE = 32

IMAGE_SIZE = 224

MAX_IMAGES = None

NORMALIZE = True

# ResNet-50 gives a 2048-dimensional
# feature vector before classification.
MODEL_NAME = "resnet50"

EMBEDDING_DIMENSION = 2048


# ======================================================================
# DEVICE
# ======================================================================

def select_device() -> torch.device:

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


DEVICE = select_device()


# ======================================================================
# HELPERS
# ======================================================================

def now_iso() -> str:

    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(
    path: Path,
) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def safe_float(
    value: Any,
) -> Optional[float]:

    try:

        if value is None:
            return None

        return float(value)

    except (
        TypeError,
        ValueError,
    ):

        return None


# ======================================================================
# IMAGE DISCOVERY
# ======================================================================

def discover_images() -> List[Path]:

    if not IMAGE_ROOT.exists():

        raise FileNotFoundError(
            f"Image directory not found: "
            f"{IMAGE_ROOT}"
        )

    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".JPG",
        ".JPEG",
        ".PNG",
    }

    images = sorted(
        [
            p
            for p in IMAGE_ROOT.iterdir()
            if p.is_file()
            and p.suffix in extensions
        ],
        key=lambda p: p.name,
    )

    if MAX_IMAGES is not None:

        images = images[
            :MAX_IMAGES
        ]

    return images


# ======================================================================
# IMAGE VALIDATION
# ======================================================================

def validate_image(
    path: Path,
) -> Tuple[bool, Optional[str]]:

    try:

        with Image.open(path) as image:

            image.verify()

        return True, None

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as exc:

        return False, str(exc)


# ======================================================================
# SFM IMAGE ASSOCIATION
# ======================================================================

def load_sfm_image_names() -> Dict[str, Dict[str, Any]]:

    if not SFM_PATH.exists():

        print(
            "⚠ SfM reconstruction file not found."
        )

        return {}

    try:

        with SFM_PATH.open(
            "r",
            encoding="utf-8",
        ) as f:

            data = json.load(f)

    except Exception as exc:

        print(
            "⚠ Unable to load SfM reconstruction:",
            exc,
        )

        return {}

    mapping: Dict[
        str,
        Dict[str, Any]
    ] = {}

    components = data.get(
        "components",
        [],
    )

    if not isinstance(
        components,
        list,
    ):

        return mapping

    for component in components:

        if not isinstance(
            component,
            dict,
        ):

            continue

        cameras = component.get(
            "cameras",
            {},
        )

        if isinstance(
            cameras,
            dict,
        ):

            iterable = cameras.values()

        elif isinstance(
            cameras,
            list,
        ):

            iterable = cameras

        else:

            continue

        for camera in iterable:

            if not isinstance(
                camera,
                dict,
            ):

                continue

            name = (
                camera.get("image")
                or camera.get("image_name")
                or camera.get("filename")
                or camera.get("name")
            )

            if name:

                mapping[
                    str(name)
                ] = {
                    "component_id":
                        component.get(
                            "component_id"
                        ),
                    "camera": camera,
                }

    return mapping


# ======================================================================
# MODEL
# ======================================================================

class ResNetFeatureExtractor(
    nn.Module
):

    def __init__(self) -> None:

        super().__init__()

        try:

            weights = (
                models.ResNet50_Weights.DEFAULT
            )

            backbone = models.resnet50(
                weights=weights
            )

            self.preprocess = (
                weights.transforms()
            )

        except Exception as exc:

            raise RuntimeError(
                "Unable to load pretrained "
                "ResNet-50 weights. "
                "Internet access may be required "
                "the first time the model is used."
            ) from exc

        self.backbone = nn.Sequential(
            *list(
                backbone.children()
            )[:-1]
        )

        self.output_dimension = (
            EMBEDDING_DIMENSION
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        x = self.backbone(x)

        return torch.flatten(
            x,
            start_dim=1,
        )


# ======================================================================
# IMAGE BATCH
# ======================================================================

def load_image_tensor(
    path: Path,
    extractor: ResNetFeatureExtractor,
) -> torch.Tensor:

    with Image.open(path) as image:

        image = image.convert(
            "RGB"
        )

        tensor = (
            extractor.preprocess(
                image
            )
        )

    return tensor


# ======================================================================
# FEATURE NORMALIZATION
# ======================================================================

def normalize_embeddings(
    embeddings: np.ndarray,
) -> np.ndarray:

    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True,
    )

    norms = np.maximum(
        norms,
        1e-12,
    )

    return embeddings / norms


# ======================================================================
# EXTRACTION
# ======================================================================

def extract_embeddings(
    image_paths: List[Path],
    extractor: ResNetFeatureExtractor,
) -> Tuple[
    np.ndarray,
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:

    tensors = []

    metadata = []

    failures = []

    embedding_batches = []

    total = len(
        image_paths
    )

    for index, path in enumerate(
        image_paths,
        start=1,
    ):

        valid, error = (
            validate_image(path)
        )

        if not valid:

            failures.append(
                {
                    "image": path.name,
                    "path": str(path),
                    "error": error,
                }
            )

            continue

        try:

            tensor = load_image_tensor(
                path,
                extractor,
            )

            tensors.append(
                tensor
            )

            metadata.append(
                {
                    "image": path.name,
                    "path": str(path),
                    "sha256": sha256_file(
                        path
                    ),
                    "source_index":
                        index - 1,
                }
            )

        except Exception as exc:

            failures.append(
                {
                    "image": path.name,
                    "path": str(path),
                    "error": str(exc),
                }
            )

        if (
            len(tensors)
            >= BATCH_SIZE
        ):

            batch = torch.stack(
                tensors
            ).to(
                DEVICE
            )

            with torch.no_grad():

                features = (
                    extractor(
                        batch
                    )
                )

            features = (
                features
                .detach()
                .cpu()
                .numpy()
            )

            embedding_batches.append(
                features
            )

            tensors = []

        if index % 100 == 0:

            print(
                f"  Processed "
                f"{index}/{total} images..."
            )

    # --------------------------------------------------------------
    # Final partial batch
    # --------------------------------------------------------------

    if tensors:

        batch = torch.stack(
            tensors
        ).to(
            DEVICE
        )

        with torch.no_grad():

            features = extractor(
                batch
            )

        features = (
            features
            .detach()
            .cpu()
            .numpy()
        )

        embedding_batches.append(
            features
        )

    if embedding_batches:

        embeddings = np.concatenate(
            embedding_batches,
            axis=0,
        )

    else:

        embeddings = np.empty(
            (
                0,
                EMBEDDING_DIMENSION,
            ),
            dtype=np.float32,
        )

    embeddings = embeddings.astype(
        np.float32
    )

    if NORMALIZE and len(
        embeddings
    ):

        embeddings = (
            normalize_embeddings(
                embeddings
            )
        ).astype(
            np.float32
        )

    return (
        embeddings,
        metadata,
        failures,
    )


# ======================================================================
# IMAGE ↔ SFM LINKING
# ======================================================================

def attach_sfm_metadata(
    metadata: List[Dict[str, Any]],
    sfm_mapping: Dict[str, Dict[str, Any]],
) -> None:

    for item in metadata:

        name = item[
            "image"
        ]

        sfm = sfm_mapping.get(
            name
        )

        if sfm is None:

            item[
                "sfm_available"
            ] = False

            item[
                "sfm_component_id"
            ] = None

        else:

            item[
                "sfm_available"
            ] = True

            item[
                "sfm_component_id"
            ] = sfm.get(
                "component_id"
            )

            camera = sfm.get(
                "camera",
                {},
            )

            item[
                "camera_center"
            ] = camera.get(
                "camera_center"
            )

            item[
                "coordinate_system"
            ] = camera.get(
                "coordinate_system"
            )


# ======================================================================
# OUTPUT
# ======================================================================

def build_output(
    metadata: List[Dict[str, Any]],
    failures: List[Dict[str, Any]],
    embeddings: np.ndarray,
    sfm_mapping: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:

    attach_sfm_metadata(
        metadata,
        sfm_mapping,
    )

    sfm_linked = sum(
        1
        for item in metadata
        if item.get(
            "sfm_available"
        )
    )

    output = {

        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "purpose": (
            "Pretrained deep visual "
            "feature extraction for "
            "construction-progress "
            "ML/DL."
        ),

        "model": {
            "name":
                MODEL_NAME,
            "architecture":
                "ResNet-50",
            "pretrained":
                True,
            "feature_dimension":
                EMBEDDING_DIMENSION,
            "classification_head_removed":
                True,
        },

        "hardware": {
            "device":
                str(DEVICE),
            "mps_available":
                bool(
                    hasattr(
                        torch.backends,
                        "mps",
                    )
                    and torch.backends.mps.is_available()
                ),
            "cuda_available":
                bool(
                    torch.cuda.is_available()
                ),
            "torch_version":
                torch.__version__,
        },

        "input": {
            "image_root":
                str(IMAGE_ROOT),
            "image_count":
                len(metadata),
            "failed_images":
                len(failures),
        },

        "sfm_association": {
            "sfm_file":
                str(SFM_PATH),
            "known_sfm_images":
                len(sfm_mapping),
            "images_linked_to_sfm":
                sfm_linked,
        },

        "embedding_storage": {
            "format":
                "NumPy float32",
            "path":
                str(EMBEDDING_PATH),
            "shape":
                list(
                    embeddings.shape
                ),
            "normalized":
                NORMALIZE,
        },

        "images":
            metadata,

        "failures":
            failures,

        "training_status": {
            "pretrained_feature_extractor":
                True,
            "construction_specific_training":
                False,
            "temporal_training":
                False,
            "ground_truth_required":
                True,
        },

        "limitations": [
            (
                "ResNet-50 features are "
                "generic visual representations."
            ),
            (
                "The model is not yet trained "
                "for construction-progress "
                "prediction."
            ),
            (
                "Temporal ground-truth "
                "observations are still required."
            ),
            (
                "Image embeddings alone do not "
                "establish BIM object completion."
            ),
        ],

        "next_stage": {
            "module":
                "multimodal_feature_fusion.py",
            "description": (
                "Fuse deep visual embeddings "
                "with BIM geometry, SfM/reality "
                "evidence and temporal observations."
            ),
        },
    }

    return output


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running visual-DL feature tests..."
    )

    assert (
        EMBEDDING_DIMENSION
        == 2048
    )

    print(
        "✓ Embedding dimension test passed"
    )

    sample = np.array(
        [
            [3.0, 4.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )

    normalized = normalize_embeddings(
        sample
    )

    norms = np.linalg.norm(
        normalized,
        axis=1,
    )

    assert np.allclose(
        norms,
        1.0,
    )

    print(
        "✓ Embedding normalization test passed"
    )

    assert (
        IMAGE_SIZE
        == 224
    )

    print(
        "✓ Image configuration test passed"
    )

    assert (
        MODEL_NAME
        == "resnet50"
    )

    print(
        "✓ Model configuration test passed"
    )

    print(
        "✓ All visual-DL feature tests passed"
    )


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN VISUAL DEEP FEATURE EXTRACTION ENGINE"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    print(
        f"DEVICE : {DEVICE}"
    )

    run_tests()

    print(
        "\nLoading construction images..."
    )

    images = discover_images()

    print(
        f"✓ Images discovered: "
        f"{len(images)}"
    )

    if not images:

        raise RuntimeError(
            "No construction images found."
        )

    print(
        "\nLoading SfM image associations..."
    )

    sfm_mapping = (
        load_sfm_image_names()
    )

    print(
        f"✓ SfM image records: "
        f"{len(sfm_mapping)}"
    )

    print(
        "\nLoading pretrained "
        "ResNet-50 feature extractor..."
    )

    extractor = (
        ResNetFeatureExtractor()
    )

    extractor.eval()

    extractor.to(
        DEVICE
    )

    print(
        "✓ ResNet-50 loaded"
    )

    print(
        f"✓ Embedding dimension: "
        f"{EMBEDDING_DIMENSION}"
    )

    print(
        "\nExtracting deep visual features..."
    )

    start = time.time()

    (
        embeddings,
        metadata,
        failures,
    ) = extract_embeddings(
        images,
        extractor,
    )

    elapsed = (
        time.time()
        - start
    )

    print(
        "\n✓ Feature extraction completed"
    )

    print(
        f"✓ Successful images: "
        f"{len(metadata)}"
    )

    print(
        f"✓ Failed images: "
        f"{len(failures)}"
    )

    print(
        f"✓ Embedding matrix: "
        f"{embeddings.shape}"
    )

    print(
        f"✓ Processing time: "
        f"{elapsed:.2f} seconds"
    )

    PROGRESS.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\nSaving embeddings..."
    )

    np.save(
        EMBEDDING_PATH,
        embeddings,
    )

    print(
        f"✓ Embeddings saved:"
        f"\n  {EMBEDDING_PATH}"
    )

    output = build_output(
        metadata,
        failures,
        embeddings,
        sfm_mapping,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
        )

    # --------------------------------------------------------------
    # Embedding index
    # --------------------------------------------------------------

    index = {
        "nirman_version":
            VERSION,

        "embedding_file":
            str(EMBEDDING_PATH),

        "dimension":
            EMBEDDING_DIMENSION,

        "normalized":
            NORMALIZE,

        "records": [
            {
                "row":
                    i,
                "image":
                    item.get(
                        "image"
                    ),
                "path":
                    item.get(
                        "path"
                    ),
                "sfm_available":
                    item.get(
                        "sfm_available",
                        False,
                    ),
            }
            for i, item
            in enumerate(
                metadata
            )
        ],
    }

    with INDEX_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            index,
            f,
            indent=2,
        )

    print(
        "\n" + "=" * 78
    )

    print(
        "NIRMAN VISUAL DEEP FEATURE SUMMARY"
    )

    print(
        "=" * 78
    )

    print(
        f"Images discovered      : "
        f"{len(images)}"
    )

    print(
        f"Images processed       : "
        f"{len(metadata)}"
    )

    print(
        f"Failed images          : "
        f"{len(failures)}"
    )

    print(
        f"Embedding dimension    : "
        f"{EMBEDDING_DIMENSION}"
    )

    print(
        f"Embedding matrix       : "
        f"{embeddings.shape}"
    )

    print(
        f"Device                 : "
        f"{DEVICE}"
    )

    print(
        "\nMODEL STATUS"
    )

    print(
        "  ✓ Pretrained DL feature extractor"
    )

    print(
        "  ✗ Construction-specific training"
    )

    print(
        "  ✗ Temporal progress training"
    )

    print(
        "  ✓ Visual embeddings generated"
    )

    print(
        "\nOUTPUTS"
    )

    print(
        f"  JSON : {OUTPUT_PATH}"
    )

    print(
        f"  NPY  : {EMBEDDING_PATH}"
    )

    print(
        f"  INDEX: {INDEX_PATH}"
    )

    print(
        "\nNEXT STAGE"
    )

    print(
        "  MULTIMODAL_FEATURE_FUSION"
    )

    print(
        "  BIM + SfM + Reality + Deep Visual Features"
    )

    print(
        "=" * 78
    )

    return output


if __name__ == "__main__":
    run()
