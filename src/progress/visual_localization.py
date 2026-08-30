# ================================================================
# NIRMAN VISUAL LOCALIZATION ENGINE
# ================================================================
#
# Purpose:
#   Build visual relationships between UAV construction images
#   using pretrained ResNet-50 embeddings.
#
# Important:
#   This module DOES NOT claim GPS, camera-pose, or exact
#   BIM-to-image geometric registration.
#
# Pipeline:
#
#   UAV images
#       |
#       v
#   ResNet-50 embeddings
#       |
#       v
#   normalized visual vectors
#       |
#       v
#   cosine similarity
#       |
#       v
#   visual neighbors / clusters
#       |
#       v
#   IFC evidence propagation
#
# ================================================================

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50


# ================================================================
# PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_ROOT = (
    PROJECT_ROOT
    / "data/raw/construction/ConRebSeg-main/image_with_captions/UAVdata"
)

SITE_EVIDENCE_PATH = (
    PROJECT_ROOT
    / "data/processed/progress/site_evidence.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/processed/progress/visual_localization.json"
)


# ================================================================
# CONFIGURATION
# ================================================================

BATCH_SIZE = 16

TOP_K = 8

MIN_SIMILARITY = 0.65

MAX_IMAGES = None


# ================================================================
# DEVICE
# ================================================================

def get_device() -> torch.device:
    """
    Prefer Apple MPS when available.
    """

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ================================================================
# SAFE HELPERS
# ================================================================

def safe_float(value: Any, default: float = 0.0) -> float:

    try:
        result = float(value)

        if math.isfinite(result):
            return result

    except Exception:
        pass

    return default


def normalize_vector(vector: np.ndarray) -> np.ndarray:

    norm = np.linalg.norm(vector)

    if norm <= 1e-12:
        return vector

    return vector / norm


# ================================================================
# IMAGE DISCOVERY
# ================================================================

def discover_images() -> List[Path]:

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Image directory does not exist:\n{IMAGE_ROOT}"
        )

    images = []

    for path in IMAGE_ROOT.iterdir():

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }:
            continue

        images.append(path)

    def numeric_key(path: Path):

        try:
            return int(path.stem)
        except Exception:
            return float("inf")

    images.sort(
        key=lambda p: (
            numeric_key(p),
            p.name.lower(),
        )
    )

    if MAX_IMAGES is not None:
        images = images[:MAX_IMAGES]

    return images


# ================================================================
# MODEL
# ================================================================

def build_model(
    device: torch.device,
):

    print("Loading ResNet-50...")

    weights = ResNet50_Weights.DEFAULT

    model = resnet50(
        weights=weights
    )

    # Remove classification layer.
    model.fc = torch.nn.Identity()

    model = model.to(device)

    model.eval()

    transform = weights.transforms()

    return model, transform


# ================================================================
# IMAGE EMBEDDINGS
# ================================================================

def extract_embeddings(
    image_paths: List[Path],
    model,
    transform,
    device: torch.device,
) -> Tuple[List[Path], np.ndarray, List[str]]:

    valid_paths = []

    vectors = []

    failed = []

    total = len(image_paths)

    print()
    print("Extracting visual embeddings...")
    print(
        f"  Images: {total}"
    )
    print(
        f"  Batch size: {BATCH_SIZE}"
    )
    print(
        f"  Device: {device}"
    )

    for start in range(
        0,
        total,
        BATCH_SIZE,
    ):

        batch_paths = image_paths[
            start:start + BATCH_SIZE
        ]

        tensors = []
        tensor_paths = []

        for path in batch_paths:

            try:

                image = Image.open(
                    path
                ).convert(
                    "RGB"
                )

                tensor = transform(
                    image
                )

                tensors.append(
                    tensor
                )

                tensor_paths.append(
                    path
                )

            except Exception as exc:

                failed.append(
                    f"{path.name}: {type(exc).__name__}: {exc}"
                )

        if not tensors:
            continue

        batch = torch.stack(
            tensors
        ).to(device)

        with torch.no_grad():

            output = model(
                batch
            )

        output = output.detach().float().cpu().numpy()

        for path, vector in zip(
            tensor_paths,
            output,
        ):

            vector = normalize_vector(
                vector.astype(
                    np.float32
                )
            )

            valid_paths.append(
                path
            )

            vectors.append(
                vector
            )

        completed = min(
            start + len(batch_paths),
            total,
        )

        if (
            completed == total
            or completed % 100 == 0
            or start == 0
        ):

            print(
                f"  Processed: {completed}/{total}"
            )

    if not vectors:

        raise RuntimeError(
            "No image embeddings could be extracted."
        )

    matrix = np.vstack(
        vectors
    ).astype(
        np.float32
    )

    return (
        valid_paths,
        matrix,
        failed,
    )


# ================================================================
# VISUAL NEIGHBORS
# ================================================================

def calculate_neighbors(
    paths: List[Path],
    embeddings: np.ndarray,
) -> Dict[str, List[Dict[str, Any]]]:

    print()
    print("Building visual-neighbor graph...")

    # Because embeddings are L2 normalized:
    #
    # cosine similarity = dot product
    #
    similarity_matrix = (
        embeddings
        @ embeddings.T
    )

    neighbors = {}

    for i, path in enumerate(paths):

        scores = similarity_matrix[i]

        # Exclude self.
        scores[i] = -1.0

        candidate_indices = np.where(
            scores >= MIN_SIMILARITY
        )[0]

        if len(candidate_indices) == 0:

            neighbors[path.name] = []

            continue

        ordered = candidate_indices[
            np.argsort(
                scores[candidate_indices]
            )[::-1]
        ]

        ordered = ordered[:TOP_K]

        result = []

        for j in ordered:

            result.append(
                {
                    "image": paths[j].name,
                    "similarity": round(
                        float(scores[j]),
                        6,
                    ),
                }
            )

        neighbors[path.name] = result

    return neighbors


# ================================================================
# VISUAL GROUPS
# ================================================================

class UnionFind:

    def __init__(
        self,
        size: int,
    ):

        self.parent = list(
            range(size)
        )

        self.rank = [
            0
            for _ in range(size)
        ]

    def find(
        self,
        x: int,
    ) -> int:

        while self.parent[x] != x:

            self.parent[x] = self.parent[
                self.parent[x]
            ]

            x = self.parent[x]

        return x

    def union(
        self,
        a: int,
        b: int,
    ):

        ra = self.find(a)
        rb = self.find(b)

        if ra == rb:
            return

        if self.rank[ra] < self.rank[rb]:

            self.parent[ra] = rb

        elif self.rank[ra] > self.rank[rb]:

            self.parent[rb] = ra

        else:

            self.parent[rb] = ra
            self.rank[ra] += 1


def build_visual_groups(
    paths: List[Path],
    embeddings: np.ndarray,
) -> List[Dict[str, Any]]:

    print()
    print("Building visual groups...")

    count = len(paths)

    uf = UnionFind(
        count
    )

    similarity_matrix = (
        embeddings
        @ embeddings.T
    )

    for i in range(count):

        for j in range(
            i + 1,
            count,
        ):

            similarity = float(
                similarity_matrix[i, j]
            )

            if similarity >= MIN_SIMILARITY:

                uf.union(
                    i,
                    j,
                )

    groups = defaultdict(
        list
    )

    for i, path in enumerate(paths):

        root = uf.find(i)

        groups[root].append(
            path.name
        )

    result = []

    group_id = 0

    for members in groups.values():

        group_id += 1

        result.append(
            {
                "group_id": (
                    f"VISUAL_GROUP_{group_id:04d}"
                ),
                "image_count": len(
                    members
                ),
                "images": members,
            }
        )

    result.sort(
        key=lambda x: x["image_count"],
        reverse=True,
    )

    return result


# ================================================================
# SITE EVIDENCE INDEX
# ================================================================

def load_site_evidence() -> Dict[str, Any]:

    if not SITE_EVIDENCE_PATH.exists():

        print(
            "WARNING: site_evidence.json not found."
        )

        return {}

    with open(
        SITE_EVIDENCE_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def build_image_evidence_index(
    site_data: Dict[str, Any],
) -> Dict[str, List[Dict[str, Any]]]:

    index = defaultdict(
        list
    )

    images = site_data.get(
        "images",
        [],
    )

    for image_record in images:

        if not isinstance(
            image_record,
            dict,
        ):
            continue

        image_name = image_record.get(
            "image"
        )

        if not image_name:
            continue

        predictions = image_record.get(
            "predictions",
            [],
        )

        for prediction in predictions:

            if not isinstance(
                prediction,
                dict,
            ):
                continue

            ifc_class = prediction.get(
                "ifc_class"
            )

            confidence = safe_float(
                prediction.get(
                    "confidence"
                )
            )

            if not ifc_class:
                continue

            index[image_name].append(
                {
                    "ifc_class": ifc_class,
                    "confidence": confidence,
                }
            )

    return index


# ================================================================
# VISUAL GROUP EVIDENCE
# ================================================================

def calculate_group_evidence(
    groups: List[Dict[str, Any]],
    image_evidence: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:

    results = []

    for group in groups:

        class_scores = defaultdict(
            list
        )

        for image in group["images"]:

            for evidence in image_evidence.get(
                image,
                [],
            ):

                class_scores[
                    evidence["ifc_class"]
                ].append(
                    evidence["confidence"]
                )

        class_evidence = {}

        for ifc_class, scores in class_scores.items():

            if not scores:
                continue

            class_evidence[
                ifc_class
            ] = {
                "observations": len(
                    scores
                ),
                "max_confidence": round(
                    max(scores),
                    6,
                ),
                "mean_confidence": round(
                    float(
                        np.mean(scores)
                    ),
                    6,
                ),
            }

        results.append(
            {
                "group_id": group["group_id"],
                "image_count": group["image_count"],
                "class_evidence": class_evidence,
            }
        )

    return results


# ================================================================
# GLOBAL STATISTICS
# ================================================================

def calculate_statistics(
    embeddings: np.ndarray,
    neighbors: Dict[str, List[Dict[str, Any]]],
    groups: List[Dict[str, Any]],
) -> Dict[str, Any]:

    all_scores = []

    neighbor_counts = []

    for items in neighbors.values():

        neighbor_counts.append(
            len(items)
        )

        for item in items:

            all_scores.append(
                item["similarity"]
            )

    if all_scores:

        mean_similarity = float(
            np.mean(
                all_scores
            )
        )

        max_similarity = float(
            np.max(
                all_scores
            )
        )

        min_similarity = float(
            np.min(
                all_scores
            )
        )

    else:

        mean_similarity = 0.0
        max_similarity = 0.0
        min_similarity = 0.0

    grouped_images = sum(
        group["image_count"]
        for group in groups
    )

    return {
        "embedding_dimension": int(
            embeddings.shape[1]
        ),
        "images_embedded": int(
            embeddings.shape[0]
        ),
        "similarity_threshold": MIN_SIMILARITY,
        "top_k": TOP_K,
        "mean_neighbor_similarity": round(
            mean_similarity,
            6,
        ),
        "max_neighbor_similarity": round(
            max_similarity,
            6,
        ),
        "min_neighbor_similarity": round(
            min_similarity,
            6,
        ),
        "mean_neighbors_per_image": round(
            float(
                np.mean(
                    neighbor_counts
                )
            )
            if neighbor_counts
            else 0.0,
            6,
        ),
        "visual_group_count": len(
            groups
        ),
        "images_in_visual_groups": int(
            grouped_images
        ),
    }


# ================================================================
# VALIDATION
# ================================================================

def validate_result(
    result: Dict[str, Any],
):

    assert isinstance(
        result,
        dict,
    )

    assert (
        result["summary"]["images_embedded"]
        > 0
    )

    assert (
        result["summary"]["embedding_dimension"]
        == 2048
    )

    assert (
        result["spatial_status"][
            "exact_geometry_available"
        ]
        is False
    )

    assert (
        result["spatial_status"][
            "true_spatial_matches"
        ]
        == 0
    )

    assert isinstance(
        result["neighbors"],
        dict,
    )

    assert isinstance(
        result["visual_groups"],
        list,
    )


def run_tests():

    print(
        "Running visual localization tests..."
    )

    # ------------------------------------------------------------
    # vector normalization
    # ------------------------------------------------------------

    vector = np.array(
        [3.0, 4.0],
        dtype=np.float32,
    )

    normalized = normalize_vector(
        vector
    )

    assert np.isclose(
        np.linalg.norm(normalized),
        1.0,
    )

    # ------------------------------------------------------------
    # cosine behavior
    # ------------------------------------------------------------

    a = normalize_vector(
        np.array(
            [1.0, 0.0],
            dtype=np.float32,
        )
    )

    b = normalize_vector(
        np.array(
            [1.0, 0.0],
            dtype=np.float32,
        )
    )

    c = normalize_vector(
        np.array(
            [0.0, 1.0],
            dtype=np.float32,
        )
    )

    assert np.isclose(
        float(
            np.dot(a, b)
        ),
        1.0,
    )

    assert np.isclose(
        float(
            np.dot(a, c)
        ),
        0.0,
    )

    # ------------------------------------------------------------
    # union-find
    # ------------------------------------------------------------

    uf = UnionFind(3)

    uf.union(
        0,
        1,
    )

    assert (
        uf.find(0)
        ==
        uf.find(1)
    )

    assert (
        uf.find(0)
        !=
        uf.find(2)
    )

    print(
        "✓ Visual localization tests passed"
    )


# ================================================================
# REPORT
# ================================================================

def print_report(
    result: Dict[str, Any],
):

    summary = result["summary"]

    print()
    print("=" * 70)
    print(
        "NIRMAN VISUAL LOCALIZATION"
    )
    print("=" * 70)

    print()
    print("VISUAL EMBEDDINGS")

    print(
        f"  Images embedded:             "
        f"{summary['images_embedded']:,}"
    )

    print(
        f"  Embedding dimension:         "
        f"{summary['embedding_dimension']}"
    )

    print(
        f"  Device:                      "
        f"{result['model']['device']}"
    )

    print()
    print("VISUAL SIMILARITY")

    print(
        f"  Similarity threshold:        "
        f"{summary['similarity_threshold']:.2f}"
    )

    print(
        f"  Mean neighbor similarity:    "
        f"{summary['mean_neighbor_similarity']:.4f}"
    )

    print(
        f"  Max neighbor similarity:     "
        f"{summary['max_neighbor_similarity']:.4f}"
    )

    print(
        f"  Mean neighbors/image:        "
        f"{summary['mean_neighbors_per_image']:.2f}"
    )

    print()
    print("VISUAL GROUPS")

    print(
        f"  Groups:                      "
        f"{summary['visual_group_count']:,}"
    )

    print(
        f"  Images grouped:              "
        f"{summary['images_in_visual_groups']:,}"
    )

    print()
    print("LARGEST VISUAL GROUPS")

    for group in result["visual_groups"][:10]:

        print(
            f"  {group['group_id']:<24}"
            f"{group['image_count']:>6} images"
        )

    print()
    print("SPATIAL STATUS")

    print(
        "  Exact BIM ↔ image geometry:  "
        "UNAVAILABLE"
    )

    print(
        "  True spatial matches:        "
        "0"
    )

    print(
        "  Current mode:                "
        "visual embedding + similarity "
        "+ IFC evidence grouping"
    )

    print()
    print("IMPORTANT INTERPRETATION")

    print(
        "  • ResNet embeddings identify visually similar"
    )

    print(
        "    images; they do not provide camera coordinates."
    )

    print(
        "  • Visual similarity does not prove two images"
    )

    print(
        "    observe the same BIM object."
    )

    print(
        "  • Visual groups are candidate site/view regions,"
    )

    print(
        "    not surveyed spatial coordinates."
    )

    print(
        "  • Exact BIM ↔ image geometry remains unavailable."
    )

    print(
        "  • No true spatial matches are claimed."
    )

    print()
    print("OUTPUT")

    print(
        f"  {OUTPUT_PATH}"
    )

    print("=" * 70)


# ================================================================
# MAIN
# ================================================================

def run():

    print("=" * 70)
    print(
        "NIRMAN VISUAL LOCALIZATION ENGINE"
    )
    print("=" * 70)

    run_tests()

    print()
    print("Configuration:")

    device = get_device()

    print(
        f"  Device:          {device}"
    )

    print(
        f"  Image root:      {IMAGE_ROOT}"
    )

    print(
        f"  Similarity:      {MIN_SIMILARITY}"
    )

    print(
        f"  Top K:            {TOP_K}"
    )

    print()
    print("Discovering UAV images...")

    image_paths = discover_images()

    print(
        f"✓ Images discovered: "
        f"{len(image_paths):,}"
    )

    model, transform = build_model(
        device
    )

    valid_paths, embeddings, failed = (
        extract_embeddings(
            image_paths,
            model,
            transform,
            device,
        )
    )

    print(
        f"✓ Embeddings created: "
        f"{len(valid_paths):,}"
    )

    print(
        f"✓ Failed images: "
        f"{len(failed):,}"
    )

    neighbors = calculate_neighbors(
        valid_paths,
        embeddings,
    )

    groups = build_visual_groups(
        valid_paths,
        embeddings,
    )

    site_data = load_site_evidence()

    image_evidence = build_image_evidence_index(
        site_data
    )

    group_evidence = calculate_group_evidence(
        groups,
        image_evidence,
    )

    statistics = calculate_statistics(
        embeddings,
        neighbors,
        groups,
    )

    result = {
        "nirman_version": "1.0",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "purpose": (
            "Visual similarity and candidate "
            "site-view localization for BIM "
            "progress estimation."
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "model": {
            "type": "ResNet50",
            "weights": "ResNet50_Weights.DEFAULT",
            "device": str(device),
            "embedding_dimension": 2048,
        },
        "inputs": {
            "image_root": str(
                IMAGE_ROOT
            ),
            "site_evidence": str(
                SITE_EVIDENCE_PATH
            ),
        },
        "summary": statistics,
        "failed_images": failed,
        "neighbors": neighbors,
        "visual_groups": groups,
        "group_ifc_evidence": group_evidence,
        "spatial_status": {
            "exact_geometry_available": False,
            "true_spatial_matches": 0,
            "camera_pose_available": False,
            "gps_available": False,
            "bim_coordinate_registration": False,
        },
        "limitations": [
            "No EXIF GPS metadata is available.",
            "No camera pose is available from the JPEG images.",
            "Visual similarity is not equivalent to geometric registration.",
            "Image filenames are not assumed to represent flight sequence.",
            "Visual groups represent candidate site/view relationships.",
            "IFC class evidence remains probabilistic.",
        ],
        "future_upgrade": {
            "next_stage": (
                "Use visual groups and local feature "
                "matching as input to camera-pose estimation "
                "or structure-from-motion when sufficient "
                "image overlap exists."
            ),
            "possible_methods": [
                "SIFT",
                "ORB",
                "feature matching",
                "homography estimation",
                "essential matrix estimation",
                "structure-from-motion",
                "BIM coordinate registration",
            ],
        },
    }

    validate_result(
        result
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        "✓ Output written"
    )

    print_report(
        result
    )


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":
    run()

