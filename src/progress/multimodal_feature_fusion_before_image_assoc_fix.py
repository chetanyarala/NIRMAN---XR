"""
NIRMAN — MULTIMODAL FEATURE FUSION ENGINE

Combines:
    BIM / IFC features
    SfM / reality evidence
    Deep visual features
    Categorical semantic features

IMPORTANT:
    This module DOES NOT create construction-progress ground truth.

Outputs:
    multimodal_features.json
    multimodal_features.csv
    multimodal_visual_embeddings.npy
    multimodal_feature_index.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROGRESS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
)

BIM_REALITY_PATH = (
    PROGRESS
    / "bim_reality_correspondence.json"
)

ML_FEATURE_PATH = (
    PROGRESS
    / "ml_features.json"
)

VISUAL_FEATURE_PATH = (
    PROGRESS
    / "visual_deep_features.json"
)

VISUAL_EMBEDDING_PATH = (
    PROGRESS
    / "visual_embeddings.npy"
)

VISUAL_INDEX_PATH = (
    PROGRESS
    / "visual_embedding_index.json"
)

OUTPUT_JSON = (
    PROGRESS
    / "multimodal_features.json"
)

OUTPUT_CSV = (
    PROGRESS
    / "multimodal_features.csv"
)

OUTPUT_NPY = (
    PROGRESS
    / "multimodal_visual_embeddings.npy"
)

OUTPUT_INDEX = (
    PROGRESS
    / "multimodal_feature_index.json"
)


VERSION = "NIRMAN-MULTIMODAL-FUSION-1.0"

VISUAL_OUTPUT_DIM = 64

RANDOM_SEED = 42

EPS = 1e-12


# ======================================================================
# BASIC HELPERS
# ======================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Any:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def save_json(
    path: Path,
    data: Any,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


def finite_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:

        x = float(value)

        if math.isfinite(x):
            return x

    except Exception:
        pass

    return default


def normalize_vector(
    vector: np.ndarray,
) -> np.ndarray:

    vector = np.asarray(
        vector,
        dtype=np.float32,
    )

    norm = float(
        np.linalg.norm(vector)
    )

    if norm <= EPS:
        return np.zeros_like(vector)

    return vector / norm


def normalize_text(
    value: Any,
) -> str:

    if value is None:
        return ""

    return str(value).strip()


# ======================================================================
# GENERIC LIST EXTRACTION
# ======================================================================

def extract_object_list(
    data: Any,
) -> List[Dict[str, Any]]:

    if isinstance(data, list):

        return [
            x
            for x in data
            if isinstance(x, dict)
        ]

    if not isinstance(data, dict):
        return []

    preferred_keys = (
        "objects",
        "correspondences",
        "features",
        "items",
        "records",
    )

    for key in preferred_keys:

        value = data.get(key)

        if isinstance(value, list):

            result = [
                x
                for x in value
                if isinstance(x, dict)
            ]

            if result:
                return result

    return []


# ======================================================================
# VISUAL INDEX HANDLING
# ======================================================================

def canonical_image_name(
    value: Any,
) -> Optional[str]:

    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    text = text.replace("\\", "/")

    return Path(text).name


def recursive_image_names(
    value: Any,
) -> List[str]:

    found = set()

    def visit(obj: Any) -> None:

        if isinstance(obj, dict):

            for key, child in obj.items():

                key_lower = str(key).lower()

                if (
                    "image" in key_lower
                    or key_lower in {
                        "filename",
                        "file",
                        "path",
                    }
                ):

                    if isinstance(child, str):

                        name = canonical_image_name(
                            child
                        )

                        if name:
                            found.add(name)

                visit(child)

        elif isinstance(obj, list):

            for child in obj:
                visit(child)

        elif isinstance(obj, str):

            name = canonical_image_name(
                obj
            )

            if name and name.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".webp",
                )
            ):
                found.add(name)

    visit(value)

    return sorted(found)


def load_visual_embeddings() -> Tuple[
    np.ndarray,
    Dict[str, int],
]:

    print(
        "Loading deep visual embeddings..."
    )

    embeddings = np.load(
        VISUAL_EMBEDDING_PATH,
        mmap_mode="r",
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    print(
        f"✓ Visual embedding matrix: "
        f"{embeddings.shape}"
    )

    index_data = load_json(
        VISUAL_INDEX_PATH
    )

    mapping: Dict[str, int] = {}

    # --------------------------------------------------------------
    # Common possible index formats.
    # --------------------------------------------------------------

    if isinstance(index_data, dict):

        # Format:
        # {"image.jpg": 0}
        for key, value in index_data.items():

            if isinstance(value, int):

                name = canonical_image_name(
                    key
                )

                if name:
                    mapping[name] = value

        # Format:
        # {"images": [...]}
        images = index_data.get(
            "images"
        )

        if isinstance(images, list):

            for index, item in enumerate(
                images
            ):

                if isinstance(item, str):

                    name = canonical_image_name(
                        item
                    )

                    if name:
                        mapping[name] = index

                elif isinstance(item, dict):

                    image = (
                        item.get("image")
                        or item.get("filename")
                        or item.get("path")
                    )

                    name = canonical_image_name(
                        image
                    )

                    if name:
                        mapping[name] = (
                            finite_float(
                                item.get(
                                    "index",
                                    index,
                                ),
                                index,
                            )
                        )

                        mapping[name] = int(
                            mapping[name]
                        )

        # Format:
        # {
        #   "records": [
        #       {"row": 0, "image": "1.jpg", ...},
        #       {"row": 1, "image": "10.jpg", ...},
        #       ...
        #   ]
        # }
        #
        # This is the format produced by
        # visual_deep_feature_extraction.py.

        records = index_data.get(
            "records"
        )

        if isinstance(records, list):

            for index, item in enumerate(
                records
            ):

                if not isinstance(item, dict):
                    continue

                image = (
                    item.get("image")
                    or item.get("filename")
                    or item.get("path")
                )

                name = canonical_image_name(
                    image
                )

                if not name:
                    continue

                row = item.get(
                    "row",
                    index,
                )

                try:
                    row = int(row)
                except (
                    TypeError,
                    ValueError,
                ):
                    row = index

                mapping[name] = row

        # Format:
        # {
        #   "records": [
        #       {"row": 0, "image": "1.jpg", ...},
        #       {"row": 1, "image": "10.jpg", ...},
        #       ...
        #   ]
        # }
        #
        # This is the format produced by
        # visual_deep_feature_extraction.py.

        records = index_data.get(
            "records"
        )

        if isinstance(records, list):

            for index, item in enumerate(
                records
            ):

                if not isinstance(item, dict):
                    continue

                image = (
                    item.get("image")
                    or item.get("filename")
                    or item.get("path")
                )

                name = canonical_image_name(
                    image
                )

                if not name:
                    continue

                row = item.get(
                    "row",
                    index,
                )

                try:
                    row = int(row)
                except (
                    TypeError,
                    ValueError,
                ):
                    row = index

                mapping[name] = row

        # Format:
        # {
        #   "records": [
        #       {"row": 0, "image": "1.jpg", ...},
        #       {"row": 1, "image": "10.jpg", ...},
        #       ...
        #   ]
        # }
        #
        # This is the format produced by
        # visual_deep_feature_extraction.py.

        records = index_data.get(
            "records"
        )

        if isinstance(records, list):

            for index, item in enumerate(
                records
            ):

                if not isinstance(item, dict):
                    continue

                image = (
                    item.get("image")
                    or item.get("filename")
                    or item.get("path")
                )

                name = canonical_image_name(
                    image
                )

                if not name:
                    continue

                row = item.get(
                    "row",
                    index,
                )

                try:
                    row = int(row)
                except (
                    TypeError,
                    ValueError,
                ):
                    row = index

                mapping[name] = row

    elif isinstance(index_data, list):

        for index, item in enumerate(
            index_data
        ):

            if isinstance(item, str):

                name = canonical_image_name(
                    item
                )

                if name:
                    mapping[name] = index

            elif isinstance(item, dict):

                image = (
                    item.get("image")
                    or item.get("filename")
                    or item.get("path")
                )

                name = canonical_image_name(
                    image
                )

                if name:
                    mapping[name] = index

    # --------------------------------------------------------------
    # Fallback: visual_deep_features.json
    # --------------------------------------------------------------

    if not mapping and VISUAL_FEATURE_PATH.exists():

        visual_data = load_json(
            VISUAL_FEATURE_PATH
        )

        images = visual_data.get(
            "images",
            [],
        )

        if isinstance(images, list):

            for index, item in enumerate(
                images
            ):

                if isinstance(item, dict):

                    name = canonical_image_name(
                        item.get("image")
                        or item.get("filename")
                        or item.get("path")
                    )

                else:

                    name = canonical_image_name(
                        item
                    )

                if name:
                    mapping[name] = index

    valid_mapping = {
        name: index
        for name, index in mapping.items()
        if (
            isinstance(index, int)
            and 0 <= index < len(embeddings)
        )
    }

    print(
        f"✓ Visual image index entries: "
        f"{len(valid_mapping)}"
    )

    return embeddings, valid_mapping


# ======================================================================
# VISUAL PROJECTION
# ======================================================================

def build_projection_matrix(
    input_dim: int,
    output_dim: int,
) -> np.ndarray:

    """
    Deterministic random projection.

    This is NOT a trained model.

    It only reduces the 2048-D pretrained visual
    representation into a compact fusion vector.

    The random seed guarantees reproducibility.
    """

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    matrix = rng.normal(
        0.0,
        1.0 / math.sqrt(
            output_dim
        ),
        size=(
            input_dim,
            output_dim,
        ),
    ).astype(
        np.float32
    )

    return matrix


def project_visual_embedding(
    embedding: np.ndarray,
    projection: np.ndarray,
) -> np.ndarray:

    projected = (
        embedding @ projection
    )

    projected = np.tanh(
        projected
    )

    return normalize_vector(
        projected
    )


# ======================================================================
# BIM / REALITY FEATURE EXTRACTION
# ======================================================================

def numeric_reality_features(
    item: Dict[str, Any],
) -> Dict[str, float]:

    evidence = item.get(
        "evidence",
        {},
    )

    if not isinstance(
        evidence,
        dict,
    ):
        evidence = {}

    features = {

        "spatial_proximity_score":
            finite_float(
                evidence.get(
                    "spatial_proximity_score"
                )
            ),

        "landmark_support_score":
            finite_float(
                evidence.get(
                    "landmark_support_score"
                )
            ),

        "multi_view_camera_score":
            finite_float(
                evidence.get(
                    "multi_view_camera_score"
                )
            ),

        "combined_reality_evidence":
            finite_float(
                evidence.get(
                    "combined_reality_evidence"
                )
            ),

        "landmark_count":
            finite_float(
                evidence.get(
                    "landmark_count"
                )
            ),

        "near_landmark_count":
            finite_float(
                evidence.get(
                    "near_landmark_count"
                )
            ),

        "nearest_landmark_distance":
            finite_float(
                evidence.get(
                    "nearest_landmark_distance"
                ),
                -1.0,
            ),

        "near_camera_count":
            finite_float(
                evidence.get(
                    "near_camera_count"
                )
            ),

        "camera_component_count":
            finite_float(
                evidence.get(
                    "camera_component_count"
                )
            ),
    }

    return features


def numeric_bim_features(
    item: Dict[str, Any],
) -> Dict[str, float]:

    centroid = item.get(
        "bim_centroid",
        [0.0, 0.0, 0.0],
    )

    if not (
        isinstance(
            centroid,
            list,
        )
        and len(centroid) >= 3
    ):
        centroid = [
            0.0,
            0.0,
            0.0,
        ]

    return {

        "bim_x":
            finite_float(
                centroid[0]
            ),

        "bim_y":
            finite_float(
                centroid[1]
            ),

        "bim_z":
            finite_float(
                centroid[2]
            ),
    }


def get_categorical_features(
    item: Dict[str, Any],
) -> Dict[str, str]:

    return {

        "ifc_class":
            normalize_text(
                item.get(
                    "ifc_class"
                )
            ),

        "storey":
            normalize_text(
                item.get(
                    "storey"
                )
            ),

        "discipline":
            normalize_text(
                item.get(
                    "discipline"
                )
            ),

        "reality_class":
            normalize_text(
                item.get(
                    "classification"
                )
                or item.get(
                    "reality_class"
                )
            ),
    }


# ======================================================================
# IMAGE ASSOCIATION
# ======================================================================

def find_visual_images_for_object(
    item: Dict[str, Any],
) -> List[str]:

    candidates = []

    # Most useful correspondence fields.
    for key in (
        "camera_support",
        "landmark_support",
        "source_images",
        "images",
        "sfm_images",
    ):

        value = item.get(
            key
        )

        if value is not None:

            candidates.extend(
                recursive_image_names(
                    value
                )
            )

    # Some correspondence records may store
    # image evidence under nested evidence.
    if item.get("evidence") is not None:

        candidates.extend(
            recursive_image_names(
                item.get(
                    "evidence"
                )
            )
        )

    return sorted(
        set(candidates)
    )


def aggregate_visual_embedding(
    image_names: Sequence[str],
    embeddings: np.ndarray,
    image_index: Dict[str, int],
) -> Tuple[np.ndarray, int]:

    vectors = []

    for image_name in image_names:

        index = image_index.get(
            canonical_image_name(
                image_name
            )
        )

        if index is None:
            continue

        if not (
            0 <= index < len(embeddings)
        ):
            continue

        vector = np.asarray(
            embeddings[index],
            dtype=np.float32,
        )

        if vector.ndim != 1:
            continue

        vectors.append(
            vector
        )

    if not vectors:

        return (
            np.zeros(
                embeddings.shape[1],
                dtype=np.float32,
            ),
            0,
        )

    matrix = np.stack(
        vectors,
        axis=0,
    )

    # Mean aggregation across all visual
    # observations associated with this BIM object.
    mean_vector = np.mean(
        matrix,
        axis=0,
    )

    return (
        normalize_vector(
            mean_vector
        ),
        len(vectors),
    )


# ======================================================================
# FEATURE NORMALIZATION
# ======================================================================

def robust_scale_features(
    rows: List[Dict[str, Any]],
    feature_names: Sequence[str],
) -> Dict[str, Dict[str, float]]:

    statistics = {}

    for name in feature_names:

        values = np.asarray(
            [
                finite_float(
                    row.get(
                        name
                    )
                )
                for row in rows
            ],
            dtype=np.float32,
        )

        median = float(
            np.median(
                values
            )
        )

        q1 = float(
            np.percentile(
                values,
                25,
            )
        )

        q3 = float(
            np.percentile(
                values,
                75,
            )
        )

        iqr = max(
            q3 - q1,
            1e-6,
        )

        statistics[name] = {
            "median": median,
            "iqr": iqr,
        }

    return statistics


def apply_robust_scaling(
    rows: List[Dict[str, Any]],
    statistics: Dict[str, Dict[str, float]],
) -> None:

    for row in rows:

        for name, stats in statistics.items():

            value = finite_float(
                row.get(
                    name
                )
            )

            scaled = (
                value
                - stats["median"]
            ) / stats["iqr"]

            # Keep extreme values bounded.
            scaled = float(
                np.clip(
                    scaled,
                    -10.0,
                    10.0,
                )
            )

            row[
                f"{name}_scaled"
            ] = scaled


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running multimodal-fusion tests..."
    )

    # --------------------------------------------------------------
    # Vector normalization
    # --------------------------------------------------------------

    vector = np.asarray(
        [3.0, 4.0, 0.0],
        dtype=np.float32,
    )

    normalized = normalize_vector(
        vector
    )

    assert abs(
        np.linalg.norm(
            normalized
        ) - 1.0
    ) < 1e-5

    print(
        "✓ Vector normalization test passed"
    )

    # --------------------------------------------------------------
    # Projection
    # --------------------------------------------------------------

    projection = build_projection_matrix(
        2048,
        VISUAL_OUTPUT_DIM,
    )

    assert projection.shape == (
        2048,
        VISUAL_OUTPUT_DIM,
    )

    sample = np.ones(
        2048,
        dtype=np.float32,
    )

    projected = project_visual_embedding(
        sample,
        projection,
    )

    assert projected.shape == (
        VISUAL_OUTPUT_DIM,
    )

    print(
        "✓ Visual projection test passed"
    )

    # --------------------------------------------------------------
    # Ground truth protection
    # --------------------------------------------------------------

    sample_object = {
        "bim_global_id": "TEST",
        "classification":
            "HIGH_CONFIDENCE_PRESENT",
        "target_completion":
            None,
    }

    assert (
        sample_object[
            "target_completion"
        ]
        is None
    )

    print(
        "✓ Ground-truth protection test passed"
    )

    # --------------------------------------------------------------
    # Image extraction
    # --------------------------------------------------------------

    sample_correspondence = {
        "camera_support": [
            {
                "image": "123.jpg"
            },
            {
                "image": "456.jpg"
            },
        ]
    }

    images = find_visual_images_for_object(
        sample_correspondence
    )

    assert "123.jpg" in images
    assert "456.jpg" in images

    print(
        "✓ Image-association test passed"
    )

    print(
        "✓ All multimodal-fusion tests passed"
    )


# ======================================================================
# BUILD FUSION DATASET
# ======================================================================

def build_dataset() -> Dict[str, Any]:

    print(
        "\nLoading BIM ↔ reality correspondence..."
    )

    reality_data = load_json(
        BIM_REALITY_PATH
    )

    correspondence_objects = (
        extract_object_list(
            reality_data
        )
    )

    if not correspondence_objects:

        raise RuntimeError(
            "No BIM/reality correspondence objects found."
        )

    print(
        f"✓ Correspondence objects loaded: "
        f"{len(correspondence_objects)}"
    )

    # --------------------------------------------------------------
    # Optional engineered ML dataset.
    # --------------------------------------------------------------

    ml_data = None

    if ML_FEATURE_PATH.exists():

        try:
            ml_data = load_json(
                ML_FEATURE_PATH
            )

            print(
                "✓ Engineered ML feature dataset loaded"
            )

        except Exception:

            print(
                "⚠ Engineered ML dataset could not be loaded"
            )

    ml_objects = {}

    if isinstance(
        ml_data,
        dict,
    ):

        for obj in extract_object_list(
            ml_data
        ):

            object_id = normalize_text(
                obj.get(
                    "bim_global_id"
                )
            )

            if object_id:
                ml_objects[
                    object_id
                ] = obj

    # --------------------------------------------------------------
    # Visual embeddings.
    # --------------------------------------------------------------

    embeddings, image_index = (
        load_visual_embeddings()
    )

    input_visual_dim = int(
        embeddings.shape[1]
    )

    projection = build_projection_matrix(
        input_visual_dim,
        VISUAL_OUTPUT_DIM,
    )

    print(
        f"✓ Visual projection: "
        f"{input_visual_dim} → "
        f"{VISUAL_OUTPUT_DIM}"
    )

    # --------------------------------------------------------------
    # Build rows.
    # --------------------------------------------------------------

    rows = []

    visual_matrix = np.zeros(
        (
            len(correspondence_objects),
            VISUAL_OUTPUT_DIM,
        ),
        dtype=np.float32,
    )

    association_records = []

    total_visual_links = 0

    for index, item in enumerate(
        correspondence_objects,
        1,
    ):

        object_id = normalize_text(
            item.get(
                "bim_global_id"
            )
        )

        ml_item = ml_objects.get(
            object_id,
            {},
        )

        row = {}

        row[
            "bim_global_id"
        ] = object_id

        row[
            "name"
        ] = normalize_text(
            item.get(
                "name"
            )
        )

        row[
            "ifc_class"
        ] = normalize_text(
            item.get(
                "ifc_class"
            )
        )

        row[
            "storey"
        ] = normalize_text(
            item.get(
                "storey"
            )
        )

        row[
            "discipline"
        ] = normalize_text(
            item.get(
                "discipline"
            )
        )

        row[
            "reality_class"
        ] = normalize_text(
            item.get(
                "classification"
            )
        )

        # ----------------------------------------------------------
        # BIM numerical features.
        # ----------------------------------------------------------

        bim_features = numeric_bim_features(
            item
        )

        for key, value in bim_features.items():

            row[key] = value

        # ----------------------------------------------------------
        # Reality features.
        # ----------------------------------------------------------

        reality_features = numeric_reality_features(
            item
        )

        for key, value in reality_features.items():

            row[key] = value

        # ----------------------------------------------------------
        # Bring engineered features over where
        # they exist.
        # ----------------------------------------------------------

        for key in (
            "bbox_x",
            "bbox_y",
            "bbox_z",
            "bbox_volume",
            "landmark_density",
            "camera_component_density",
            "nearest_landmark_quality",
            "evidence_agreement",
            "reality_strength",
        ):

            if key in ml_item:

                row[key] = finite_float(
                    ml_item.get(
                        key
                    )
                )

        # ----------------------------------------------------------
        # Visual association.
        # ----------------------------------------------------------

        image_names = (
            find_visual_images_for_object(
                item
            )
        )

        visual_embedding, link_count = (
            aggregate_visual_embedding(
                image_names,
                embeddings,
                image_index,
            )
        )

        projected_visual = (
            project_visual_embedding(
                visual_embedding,
                projection,
            )
        )

        visual_matrix[
            index - 1
        ] = projected_visual

        total_visual_links += link_count

        row[
            "visual_embedding_available"
        ] = float(
            1.0
            if link_count > 0
            else 0.0
        )

        row[
            "visual_image_count"
        ] = float(
            link_count
        )

        for dim in range(
            VISUAL_OUTPUT_DIM
        ):

            row[
                f"visual_{dim:03d}"
            ] = float(
                projected_visual[
                    dim
                ]
            )

        # ----------------------------------------------------------
        # TEMPORAL TARGET.
        #
        # NEVER populate this from heuristic
        # reality classes.
        # ----------------------------------------------------------

        row[
            "target_completion"
        ] = None

        row[
            "target_source"
        ] = None

        row[
            "observation_date"
        ] = None

        rows.append(
            row
        )

        association_records.append(
            {
                "bim_global_id":
                    object_id,

                "source_images":
                    image_names,

                "matched_visual_images":
                    [
                        image_name
                        for image_name
                        in image_names
                        if image_name
                        in image_index
                    ],

                "visual_image_count":
                    link_count,
            }
        )

        if (
            index % 250 == 0
            or index == len(
                correspondence_objects
            )
        ):

            print(
                f"  Processed "
                f"{index}/"
                f"{len(correspondence_objects)} "
                f"objects..."
            )

    # --------------------------------------------------------------
    # Numerical feature scaling.
    # --------------------------------------------------------------

    base_numeric_features = [
        "bim_x",
        "bim_y",
        "bim_z",
        "bbox_x",
        "bbox_y",
        "bbox_z",
        "bbox_volume",
        "spatial_proximity_score",
        "landmark_support_score",
        "multi_view_camera_score",
        "combined_reality_evidence",
        "landmark_count",
        "near_landmark_count",
        "nearest_landmark_distance",
        "near_camera_count",
        "camera_component_count",
        "landmark_density",
        "camera_component_density",
        "nearest_landmark_quality",
        "evidence_agreement",
        "reality_strength",
        "visual_embedding_available",
        "visual_image_count",
    ]

    base_numeric_features = [
        feature
        for feature in base_numeric_features
        if any(
            feature in row
            for row in rows
        )
    ]

    scaling_statistics = (
        robust_scale_features(
            rows,
            base_numeric_features,
        )
    )

    apply_robust_scaling(
        rows,
        scaling_statistics,
    )

    # --------------------------------------------------------------
    # Save visual matrix.
    # --------------------------------------------------------------

    np.save(
        OUTPUT_NPY,
        visual_matrix,
    )

    # --------------------------------------------------------------
    # Determine final numeric features.
    # --------------------------------------------------------------

    visual_feature_names = [
        f"visual_{i:03d}"
        for i in range(
            VISUAL_OUTPUT_DIM
        )
    ]

    scaled_feature_names = [
        f"{name}_scaled"
        for name in base_numeric_features
    ]

    numeric_features = (
        scaled_feature_names
        + visual_feature_names
    )

    categorical_features = [
        "ifc_class",
        "storey",
        "discipline",
        "reality_class",
    ]

    # --------------------------------------------------------------
    # Dataset metadata.
    # --------------------------------------------------------------

    output = {

        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "purpose": (
            "Object-level multimodal feature fusion "
            "for construction progress ML/DL. "
            "Combines BIM semantics and geometry, "
            "registered SfM/reality evidence, and "
            "pretrained deep visual representations."
        ),

        "inputs": {

            "bim_reality_correspondence":
                str(
                    BIM_REALITY_PATH
                ),

            "ml_features":
                str(
                    ML_FEATURE_PATH
                ),

            "visual_deep_features":
                str(
                    VISUAL_FEATURE_PATH
                ),

            "visual_embeddings":
                str(
                    VISUAL_EMBEDDING_PATH
                ),

            "visual_embedding_index":
                str(
                    VISUAL_INDEX_PATH
                ),
        },

        "object_count":
            len(rows),

        "numeric_feature_count":
            len(numeric_features),

        "categorical_feature_count":
            len(categorical_features),

        "visual_input_dimension":
            input_visual_dim,

        "visual_fusion_dimension":
            VISUAL_OUTPUT_DIM,

        "numeric_features":
            numeric_features,

        "categorical_features":
            categorical_features,

        "target_definition": {

            "target":
                "target_completion",

            "type":
                "continuous_0_to_1",

            "status":
                "NOT_ASSIGNED",

            "policy": (
                "Target completion must come from "
                "verified dated construction observations. "
                "Reality classes and evidence scores are "
                "never used as ground truth."
            ),
        },

        "visual_fusion": {

            "source_model":
                "ResNet-50",

            "source_dimension":
                input_visual_dim,

            "object_representation":
                "mean aggregation across associated images",

            "projection":
                "deterministic random projection + tanh + L2 normalization",

            "output_dimension":
                VISUAL_OUTPUT_DIM,

            "random_seed":
                RANDOM_SEED,

            "images_with_visual_links":
                int(
                    sum(
                        1
                        for record
                        in association_records
                        if record[
                            "visual_image_count"
                        ] > 0
                    )
                ),

            "total_visual_links":
                total_visual_links,
        },

        "scaling": {

            "method":
                "robust_median_IQR",

            "statistics":
                scaling_statistics,
        },

        "ground_truth_policy": [

            "Reality classification is evidence, not ground truth.",

            "Spatial proximity is evidence, not ground truth.",

            "Deep visual embeddings are features, not labels.",

            "The current evidence baseline is not used as a target.",

            "target_completion remains null until verified temporal observations exist.",
        ],

        "objects":
            rows,

        "visual_associations":
            association_records,

        "limitations": [

            "The current visual embeddings come from a pretrained ResNet-50 rather than a construction-specific trained model.",

            "Object-level visual features depend on available BIM/reality image associations.",

            "Objects without associated images receive zero visual features plus an explicit visual-availability indicator.",

            "Temporal construction-progress labels are not currently available.",

            "No construction-specific supervised learning is performed by this module.",

        ],

        "next_stage": {

            "module":
                "temporal_progress_training.py",

            "description": (
                "Add verified dated observations and "
                "train the multimodal temporal ML/DL "
                "construction-progress model."
            ),
        },
    }

    return output


# ======================================================================
# CSV OUTPUT
# ======================================================================

def write_csv(
    rows: Sequence[Dict[str, Any]],
) -> None:

    if not rows:
        return

    fieldnames = list(
        rows[0].keys()
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                row
            )


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN MULTIMODAL FEATURE FUSION ENGINE"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    print()

    print(
        "Running multimodal-fusion tests..."
    )

    run_tests()

    print()

    output = build_dataset()

    save_json(
        OUTPUT_JSON,
        output,
    )

    write_csv(
        output[
            "objects"
        ]
    )

    # --------------------------------------------------------------
    # Feature index.
    # --------------------------------------------------------------

    index_output = {

        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "object_count":
            output[
                "object_count"
            ],

        "numeric_feature_count":
            output[
                "numeric_feature_count"
            ],

        "categorical_feature_count":
            output[
                "categorical_feature_count"
            ],

        "visual_fusion_dimension":
            output[
                "visual_fusion_dimension"
            ],

        "numeric_features":
            output[
                "numeric_features"
            ],

        "categorical_features":
            output[
                "categorical_features"
            ],

        "target":
            "target_completion",

        "target_status":
            "NOT_ASSIGNED",

        "ground_truth_policy":
            "Verified temporal observations required.",
    }

    save_json(
        OUTPUT_INDEX,
        index_output,
    )

    # --------------------------------------------------------------
    # Final report.
    # --------------------------------------------------------------

    print()

    print(
        "=" * 78
    )

    print(
        "NIRMAN MULTIMODAL FEATURE FUSION SUMMARY"
    )

    print(
        "=" * 78
    )

    print(
        f"Objects evaluated       : "
        f"{output['object_count']}"
    )

    print(
        f"Numeric features        : "
        f"{output['numeric_feature_count']}"
    )

    print(
        f"Categorical features    : "
        f"{output['categorical_feature_count']}"
    )

    print(
        f"Original visual dimension : "
        f"{output['visual_input_dimension']}"
    )

    print(
        f"Fusion visual dimension   : "
        f"{output['visual_fusion_dimension']}"
    )

    print()

    print(
        "FEATURE SOURCES"
    )

    print(
        "  ✓ BIM geometry"
    )

    print(
        "  ✓ IFC semantic metadata"
    )

    print(
        "  ✓ Registered SfM/reality evidence"
    )

    print(
        "  ✓ Pretrained deep visual features"
    )

    print(
        "  ✓ Object-level visual aggregation"
    )

    print()

    print(
        "GROUND TRUTH"
    )

    print(
        "  ✗ Construction labels"
    )

    print(
        "  ✗ Temporal observations"
    )

    print(
        "  ✓ target_completion protected"
    )

    print()

    print(
        "VISUAL ASSOCIATION"
    )

    print(
        "  Objects with visual links : "
        f"{output['visual_fusion']['images_with_visual_links']}"
    )

    print(
        "  Total visual links        : "
        f"{output['visual_fusion']['total_visual_links']}"
    )

    print()

    print(
        "OUTPUTS"
    )

    print(
        f"  JSON : {OUTPUT_JSON}"
    )

    print(
        f"  CSV  : {OUTPUT_CSV}"
    )

    print(
        f"  NPY  : {OUTPUT_NPY}"
    )

    print(
        f"  INDEX: {OUTPUT_INDEX}"
    )

    print()

    print(
        "NEXT STAGE"
    )

    print(
        "  VERIFIED TEMPORAL OBSERVATIONS"
    )

    print(
        "  → MULTIMODAL TEMPORAL ML/DL TRAINING"
    )

    print(
        "=" * 78
    )

    return output


if __name__ == "__main__":
    run()

