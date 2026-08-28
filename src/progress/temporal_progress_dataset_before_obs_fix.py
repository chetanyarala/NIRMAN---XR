"""
NIRMAN TEMPORAL PROGRESS DATASET ENGINE

Purpose
-------
Builds a temporal-ready dataset for the future construction
progress ML/DL model.

IMPORTANT
---------
- reality_class is NOT treated as ground truth.
- target_completion remains None until a verified temporal
  observation is supplied.
- Static BIM/reality features are preserved.
- The dataset is structured so future dated observations can
  be appended without changing the ML architecture.

Future pipeline:

BIM + Reality + Visual Features + Temporal Observations
                         |
                         v
                 Temporal ML/DL
                         |
                         v
              Construction Progress
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path("/Users/reddyamar/NIRMAN-XR")

PROGRESS = PROJECT_ROOT / "data" / "processed" / "progress"

FEATURE_PATH = PROGRESS / "ml_features.json"
OUTPUT_PATH = PROGRESS / "temporal_progress_dataset.json"

VERSION = "NIRMAN-TEMPORAL-DATASET-1.0"


# ======================================================================
# CONFIGURATION
# ======================================================================

STATIC_NUMERIC_FEATURES = [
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
    "landmark_density",
    "nearest_landmark_distance",
    "near_camera_count",
    "camera_component_count",
    "camera_component_density",
    "nearest_landmark_quality",
    "evidence_agreement",
    "reality_strength",
]

CATEGORICAL_FEATURES = [
    "ifc_class",
    "storey",
    "discipline",
    "reality_class",
]


# ======================================================================
# HELPERS
# ======================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None

        return float(value)

    except (TypeError, ValueError):
        return None


def validate_completion(value: Any) -> Optional[float]:
    """
    Completion must be a real verified target between 0 and 1.

    We intentionally reject:
        - reality_class
        - heuristic scores
        - negative values
        - values above 1
    """

    if value is None:
        return None

    value = safe_float(value)

    if value is None:
        return None

    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"target_completion must be between 0 and 1, got {value}"
        )

    return value


def validate_date(value: Any) -> Optional[str]:
    if value is None:
        return None

    value = str(value).strip()

    if not value:
        return None

    try:
        datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

        return value

    except ValueError:
        raise ValueError(
            f"Invalid observation timestamp: {value}"
        )


# ======================================================================
# OBSERVATION SCHEMA
# ======================================================================

def empty_temporal_observation() -> Dict[str, Any]:
    """
    Template for a future verified site observation.

    Example:

    {
        "observation_id": "OBS_001",
        "timestamp": "...",
        "target_completion": 0.65,
        "label_source": "HUMAN_VERIFIED_SITE_OBSERVATION",
        "label_confidence": 0.95,
        "source_images": [...]
    }
    """

    return {
        "observation_id": None,
        "timestamp": None,
        "target_completion": None,
        "label_source": None,
        "label_confidence": None,
        "source_images": [],
    }


# ======================================================================
# OBJECT CONVERSION
# ======================================================================

def build_temporal_object(
    obj: Dict[str, Any],
) -> Dict[str, Any]:

    bim_id = obj.get("bim_global_id")

    if not bim_id:
        raise ValueError(
            "BIM object is missing bim_global_id"
        )

    static_numeric = {}

    for feature in STATIC_NUMERIC_FEATURES:
        static_numeric[feature] = safe_float(
            obj.get(feature)
        )

    categorical = {}

    for feature in CATEGORICAL_FEATURES:
        categorical[feature] = obj.get(feature)

    return {
        "bim_global_id": bim_id,

        "name": obj.get("name"),

        "static_features": {
            "numeric": static_numeric,
            "categorical": categorical,
        },

        # --------------------------------------------------------------
        # Current evidence is metadata/features, NOT target truth.
        # --------------------------------------------------------------

        "current_reality_evidence": {
            "reality_class": obj.get(
                "reality_class"
            ),

            "combined_reality_evidence": safe_float(
                obj.get(
                    "combined_reality_evidence"
                )
            ),

            "reality_strength": safe_float(
                obj.get(
                    "reality_strength"
                )
            ),
        },

        # --------------------------------------------------------------
        # Temporal observations
        # --------------------------------------------------------------

        "temporal_observations": [
            empty_temporal_observation()
        ],

        # --------------------------------------------------------------
        # Ground truth
        # --------------------------------------------------------------

        "target_completion": validate_completion(
            obj.get("target_completion")
        ),
    }


# ======================================================================
# DATASET VALIDATION
# ======================================================================

def validate_object(obj: Dict[str, Any]) -> None:

    required = [
        "bim_global_id",
        "static_features",
        "current_reality_evidence",
        "temporal_observations",
        "target_completion",
    ]

    for key in required:
        assert key in obj, (
            f"Missing required key: {key}"
        )

    assert isinstance(
        obj["temporal_observations"],
        list,
    )

    target = obj["target_completion"]

    assert (
        target is None
        or 0.0 <= target <= 1.0
    )


def run_tests() -> None:

    print(
        "Running temporal-dataset tests..."
    )

    sample = {
        "bim_global_id": "BIM_TEST",
        "name": "Test Object",
        "ifc_class": "IfcWall",
        "storey": "FLOOR_01",
        "discipline": "ARCHITECTURAL",
        "reality_class": "HIGH_CONFIDENCE_PRESENT",

        "bim_x": 1.0,
        "bim_y": 2.0,
        "bim_z": 3.0,

        "bbox_x": 1.0,
        "bbox_y": 2.0,
        "bbox_z": 3.0,
        "bbox_volume": 6.0,

        "spatial_proximity_score": 0.8,
        "landmark_support_score": 0.9,
        "multi_view_camera_score": 1.0,
        "combined_reality_evidence": 0.85,

        "landmark_count": 100.0,
        "near_landmark_count": 50.0,
        "landmark_density": 2.0,

        "nearest_landmark_distance": 0.1,

        "near_camera_count": 20.0,
        "camera_component_count": 3.0,
        "camera_component_density": 0.15,

        "nearest_landmark_quality": 0.9,
        "evidence_agreement": 0.8,
        "reality_strength": 0.85,

        "target_completion": None,
    }

    converted = build_temporal_object(
        sample
    )

    validate_object(
        converted
    )

    print(
        "✓ Object schema test passed"
    )

    assert (
        converted[
            "target_completion"
        ]
        is None
    )

    print(
        "✓ Ground-truth protection test passed"
    )

    assert (
        len(
            converted[
                "temporal_observations"
            ]
        )
        == 1
    )

    print(
        "✓ Temporal observation schema test passed"
    )

    assert (
        len(
            converted[
                "static_features"
            ][
                "numeric"
            ]
        )
        == len(
            STATIC_NUMERIC_FEATURES
        )
    )

    print(
        "✓ Static feature preservation test passed"
    )

    print(
        "✓ All temporal-dataset tests passed"
    )


# ======================================================================
# DATASET BUILD
# ======================================================================

def build_dataset() -> Dict[str, Any]:

    print(
        "\nLoading ML feature dataset..."
    )

    source = load_json(
        FEATURE_PATH
    )

    objects = source.get(
        "objects",
        []
    )

    if not isinstance(
        objects,
        list
    ):
        raise ValueError(
            "ml_features.json does not contain an objects list"
        )

    print(
        f"✓ Feature objects loaded: "
        f"{len(objects)}"
    )

    temporal_objects = []

    labelled = 0

    for index, obj in enumerate(
        objects,
        start=1,
    ):

        converted = build_temporal_object(
            obj
        )

        validate_object(
            converted
        )

        if (
            converted[
                "target_completion"
            ]
            is not None
        ):
            labelled += 1

        temporal_objects.append(
            converted
        )

        if index % 250 == 0:
            print(
                f"  Processed "
                f"{index}/{len(objects)} objects..."
            )

    output = {
        "nirman_version": VERSION,

        "generated_at": now_iso(),

        "purpose": (
            "Temporal-ready dataset for "
            "construction progress ML/DL."
        ),

        "input": str(
            FEATURE_PATH
        ),

        "object_count": len(
            temporal_objects
        ),

        "static_numeric_feature_count": len(
            STATIC_NUMERIC_FEATURES
        ),

        "static_numeric_features": (
            STATIC_NUMERIC_FEATURES
        ),

        "categorical_feature_count": len(
            CATEGORICAL_FEATURES
        ),

        "categorical_features": (
            CATEGORICAL_FEATURES
        ),

        "target_definition": {
            "name": "target_completion",
            "type": "continuous",
            "range": [0.0, 1.0],
            "source": (
                "VERIFIED_TEMPORAL_SITE_OBSERVATION"
            ),
        },

        "label_statistics": {
            "objects": len(
                temporal_objects
            ),
            "objects_with_verified_targets": (
                labelled
            ),
            "objects_without_verified_targets": (
                len(temporal_objects)
                - labelled
            ),
            "training_ready": (
                labelled > 0
            ),
        },

        "temporal_schema": {
            "observation_id": "unique observation ID",
            "timestamp": (
                "ISO-8601 observation timestamp"
            ),
            "target_completion": (
                "verified completion in [0,1]"
            ),
            "label_source": (
                "human/site verified source"
            ),
            "label_confidence": (
                "confidence in the ground-truth label"
            ),
            "source_images": (
                "images used for the observation"
            ),
        },

        "objects": temporal_objects,

        "limitations": [
            (
                "No temporal ground-truth labels "
                "are currently available."
            ),
            (
                "Reality classes are not used as "
                "ML ground truth."
            ),
            (
                "A single observation cannot "
                "establish construction velocity."
            ),
            (
                "Deep visual embeddings are not "
                "yet included."
            ),
        ],

        "next_stage": {
            "module": (
                "visual_deep_feature_extraction.py"
            ),
            "description": (
                "Extract image-level deep visual "
                "features and fuse them with BIM "
                "and spatial evidence features."
            ),
        },
    }

    return output


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN TEMPORAL PROGRESS DATASET ENGINE"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    run_tests()

    output = build_dataset()

    PROGRESS.mkdir(
        parents=True,
        exist_ok=True,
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

    print(
        "\n" + "=" * 78
    )

    print(
        "NIRMAN TEMPORAL PROGRESS DATASET"
    )

    print(
        "=" * 78
    )

    print(
        f"Objects                 : "
        f"{output['object_count']}"
    )

    print(
        f"Static numeric features : "
        f"{output['static_numeric_feature_count']}"
    )

    print(
        f"Categorical features    : "
        f"{output['categorical_feature_count']}"
    )

    print(
        f"Verified targets        : "
        f"{output['label_statistics']['objects_with_verified_targets']}"
    )

    print(
        f"Training ready          : "
        f"{output['label_statistics']['training_ready']}"
    )

    print(
        "\nGROUND-TRUTH POLICY"
    )

    print(
        "  • Reality classes are NOT ML labels."
    )

    print(
        "  • Evidence scores are NOT ML labels."
    )

    print(
        "  • target_completion requires "
        "verified temporal observations."
    )

    print(
        "\nOUTPUT"
    )

    print(
        f"  {OUTPUT_PATH}"
    )

    print(
        "\nNEXT STAGE"
    )

    print(
        "  IMAGE-LEVEL DEEP VISUAL FEATURES"
    )

    print(
        "  Then temporal ML/DL feature fusion."
    )

    print(
        "=" * 78
    )

    return output


if __name__ == "__main__":
    run()
