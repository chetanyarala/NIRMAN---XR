"""
NIRMAN ML FEATURE ENGINEERING ENGINE

Purpose
-------
Convert the validated BIM <-> reality correspondence layer into
a machine-learning-ready feature dataset.

Input
-----
data/processed/progress/bim_reality_correspondence.json

Output
------
data/processed/progress/ml_features.json
data/processed/progress/ml_features.csv

Important
---------
This module DOES NOT create construction-progress labels.

The current BIM/reality classifications are evidence classifications,
not ML ground truth.

The resulting features are intended for the later
construction_progress_inference.py module.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROGRESS = PROJECT_ROOT / "data" / "processed" / "progress"

INPUT_PATH = PROGRESS / "bim_reality_correspondence.json"

JSON_OUTPUT = PROGRESS / "ml_features.json"
CSV_OUTPUT = PROGRESS / "ml_features.csv"

VERSION = "NIRMAN-ML-FEATURES-1.0"


# ======================================================================
# CONFIGURATION
# ======================================================================

EXPECTED_OBJECT_COUNT = 1872

EPS = 1e-12


# ======================================================================
# HELPERS
# ======================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:
        result = float(value)

        if math.isfinite(result):
            return result

    except (
        TypeError,
        ValueError,
    ):
        pass

    return default


def safe_int(
    value: Any,
    default: int = 0,
) -> int:

    try:
        return int(value)

    except (
        TypeError,
        ValueError,
    ):
        return default


def safe_string(
    value: Any,
    default: str = "",
) -> str:

    if value is None:
        return default

    return str(value)


def vector3(
    value: Any,
) -> List[float]:

    if not isinstance(value, (list, tuple)):
        return [0.0, 0.0, 0.0]

    result = []

    for i in range(3):

        if i < len(value):
            result.append(
                safe_float(value[i])
            )

        else:
            result.append(0.0)

    return result


def safe_ratio(
    numerator: float,
    denominator: float,
) -> float:

    if abs(denominator) <= EPS:
        return 0.0

    return numerator / denominator


# ======================================================================
# FEATURE EXTRACTION
# ======================================================================

def extract_geometry_features(
    item: Dict[str, Any],
) -> Dict[str, float]:

    centroid = vector3(
        item.get("bim_centroid")
    )

    bbox = item.get(
        "bim_bbox"
    )

    if not isinstance(bbox, dict):
        bbox = {}

    min_xyz = vector3(
        bbox.get("min")
    )

    max_xyz = vector3(
        bbox.get("max")
    )

    dimensions = [
        abs(
            max_xyz[i] - min_xyz[i]
        )
        for i in range(3)
    ]

    volume = (
        dimensions[0]
        * dimensions[1]
        * dimensions[2]
    )

    return {
        "bim_x": centroid[0],
        "bim_y": centroid[1],
        "bim_z": centroid[2],

        "bbox_x": dimensions[0],
        "bbox_y": dimensions[1],
        "bbox_z": dimensions[2],

        "bbox_volume": volume,
    }


def extract_reality_features(
    item: Dict[str, Any],
) -> Dict[str, float]:

    evidence = item.get(
        "evidence",
        {}
    )

    if not isinstance(evidence, dict):
        evidence = {}

    landmark_count = safe_int(
        evidence.get(
            "landmark_count"
        )
    )

    near_landmark_count = safe_int(
        evidence.get(
            "near_landmark_count"
        )
    )

    near_camera_count = safe_int(
        evidence.get(
            "near_camera_count"
        )
    )

    camera_component_count = safe_int(
        evidence.get(
            "camera_component_count"
        )
    )

    nearest_distance_raw = evidence.get(
        "nearest_landmark_distance"
    )

    if nearest_distance_raw is None:
        nearest_distance = -1.0

    else:
        nearest_distance = safe_float(
            nearest_distance_raw,
            -1.0,
        )

    landmark_density = safe_ratio(
        near_landmark_count,
        landmark_count,
    )

    camera_component_density = (
        safe_ratio(
            camera_component_count,
            156.0,
        )
    )

    return {
        "spatial_proximity_score":
            safe_float(
                evidence.get(
                    "spatial_proximity_score"
                )
            ),

        "landmark_support_score":
            safe_float(
                evidence.get(
                    "landmark_support_score"
                )
            ),

        "multi_view_camera_score":
            safe_float(
                evidence.get(
                    "multi_view_camera_score"
                )
            ),

        "combined_reality_evidence":
            safe_float(
                evidence.get(
                    "combined_reality_evidence"
                )
            ),

        "landmark_count":
            float(landmark_count),

        "near_landmark_count":
            float(near_landmark_count),

        "landmark_density":
            landmark_density,

        "nearest_landmark_distance":
            nearest_distance,

        "near_camera_count":
            float(near_camera_count),

        "camera_component_count":
            float(camera_component_count),

        "camera_component_density":
            camera_component_density,
    }


def extract_identity_features(
    item: Dict[str, Any],
) -> Dict[str, Any]:

    return {
        "bim_global_id":
            safe_string(
                item.get(
                    "bim_global_id"
                )
            ),

        "name":
            safe_string(
                item.get(
                    "name"
                )
            ),

        "ifc_class":
            safe_string(
                item.get(
                    "ifc_class"
                )
            ),

        "storey":
            safe_string(
                item.get(
                    "storey"
                )
            ),

        "discipline":
            safe_string(
                item.get(
                    "discipline"
                )
            ),

        "reality_class":
            safe_string(
                item.get(
                    "classification"
                )
            ),
    }


# ======================================================================
# ENGINEERED FEATURES
# ======================================================================

def extract_engineered_features(
    item: Dict[str, Any],
    reality: Dict[str, float],
) -> Dict[str, float]:

    evidence = item.get(
        "evidence",
        {}
    )

    if not isinstance(evidence, dict):
        evidence = {}

    combined = reality[
        "combined_reality_evidence"
    ]

    landmark = reality[
        "landmark_support_score"
    ]

    spatial = reality[
        "spatial_proximity_score"
    ]

    camera_density = reality[
        "camera_component_density"
    ]

    nearest_distance = reality[
        "nearest_landmark_distance"
    ]

    if nearest_distance < 0:
        distance_quality = 0.0

    else:
        distance_quality = 1.0 / (
            1.0 + nearest_distance
        )

    # Independent feature fusion.
    #
    # This is NOT a construction-progress prediction.
    # It simply creates normalized explanatory features
    # for the later ML model.

    evidence_agreement = (
        spatial
        * landmark
    )

    reality_strength = (
        0.45 * combined
        + 0.20 * landmark
        + 0.15 * spatial
        + 0.10 * distance_quality
        + 0.10 * camera_density
    )

    return {
        "landmark_density":
            reality[
                "landmark_density"
            ],

        "camera_component_density":
            camera_density,

        "nearest_landmark_quality":
            distance_quality,

        "evidence_agreement":
            evidence_agreement,

        "reality_strength":
            reality_strength,
    }


# ======================================================================
# ONE OBJECT → ONE ML ROW
# ======================================================================

def build_feature_row(
    item: Dict[str, Any],
) -> Dict[str, Any]:

    identity = extract_identity_features(
        item
    )

    geometry = extract_geometry_features(
        item
    )

    reality = extract_reality_features(
        item
    )

    engineered = extract_engineered_features(
        item,
        reality,
    )

    row: Dict[str, Any] = {}

    row.update(identity)
    row.update(geometry)
    row.update(reality)
    row.update(engineered)

    # --------------------------------------------------------------
    # ML TARGET
    # --------------------------------------------------------------
    #
    # Deliberately left empty.
    #
    # We must not treat the current heuristic classification
    # as ground truth.
    #

    row["target_completion"] = None

    return row


# ======================================================================
# VALIDATION
# ======================================================================

def validate_rows(
    rows: List[Dict[str, Any]],
) -> None:

    assert rows, (
        "Feature dataset is empty."
    )

    ids = [
        row[
            "bim_global_id"
        ]
        for row in rows
    ]

    assert all(ids), (
        "One or more BIM objects "
        "are missing global IDs."
    )

    assert len(ids) == len(set(ids)), (
        "Duplicate BIM global IDs detected."
    )

    numeric_features = [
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

    for row in rows:

        for feature in numeric_features:

            value = row.get(
                feature
            )

            assert isinstance(
                value,
                (int, float),
            ), (
                f"Invalid numeric feature: "
                f"{feature}"
            )

            assert math.isfinite(
                float(value)
            ), (
                f"Non-finite feature: "
                f"{feature}"
            )


# ======================================================================
# JSON OUTPUT
# ======================================================================

def write_json(
    rows: List[Dict[str, Any]],
) -> None:

    reality_classes: Dict[
        str,
        int,
    ] = {}

    for row in rows:

        cls = row[
            "reality_class"
        ]

        reality_classes[
            cls
        ] = (
            reality_classes.get(
                cls,
                0,
            )
            + 1
        )

    numeric_feature_names = [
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

    output = {
        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "purpose": (
            "Machine-learning feature dataset "
            "derived from validated BIM/reality "
            "correspondence evidence."
        ),

        "input":
            str(
                INPUT_PATH
            ),

        "object_count":
            len(rows),

        "feature_count":
            len(
                numeric_feature_names
            ),

        "feature_names":
            numeric_feature_names,

        "categorical_features": [
            "ifc_class",
            "storey",
            "discipline",
            "reality_class",
        ],

        "target_definition": {
            "name":
                "target_completion",

            "status":
                "NOT_ASSIGNED",

            "reason": (
                "Current correspondence "
                "classification is heuristic "
                "evidence, not ground truth."
            ),
        },

        "reality_class_distribution":
            reality_classes,

        "objects":
            rows,

        "limitations": [
            (
                "The current dataset contains "
                "no independently verified "
                "construction-progress labels."
            ),
            (
                "Reality classifications are "
                "derived evidence, not ground truth."
            ),
            (
                "Temporal progress cannot be "
                "learned from a single snapshot."
            ),
            (
                "Image-level deep visual features "
                "are not yet included."
            ),
        ],

        "next_stage": {
            "module":
                "construction_progress_inference.py",

            "action": (
                "Build and train the ML/DL "
                "construction-progress inference layer."
            ),
        },
    }

    JSON_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    JSON_OUTPUT.write_text(
        json.dumps(
            output,
            indent=2,
        ),
        encoding="utf-8",
    )


# ======================================================================
# CSV OUTPUT
# ======================================================================

def write_csv(
    rows: List[Dict[str, Any]],
) -> None:

    if not rows:
        return

    fields = list(
        rows[0].keys()
    )

    CSV_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with CSV_OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running ML feature-engineering tests..."
    )

    sample = {
        "bim_global_id":
            "BIM_TEST",

        "name":
            "Test Object",

        "ifc_class":
            "IfcWall",

        "storey":
            "GROUND_FLOOR",

        "discipline":
            "ARCHITECTURAL",

        "bim_centroid":
            [1.0, 2.0, 3.0],

        "bim_bbox": {
            "min":
                [0.0, 0.0, 0.0],

            "max":
                [2.0, 3.0, 4.0],
        },

        "evidence": {
            "spatial_proximity_score":
                0.8,

            "landmark_support_score":
                0.9,

            "multi_view_camera_score":
                1.0,

            "combined_reality_evidence":
                0.87,

            "landmark_count":
                100,

            "near_landmark_count":
                50,

            "nearest_landmark_distance":
                0.2,

            "near_camera_count":
                10,

            "camera_component_count":
                5,
        },

        "classification":
            "HIGH_CONFIDENCE_PRESENT",
    }

    row = build_feature_row(
        sample
    )

    assert (
        row[
            "bim_global_id"
        ]
        == "BIM_TEST"
    )

    assert (
        row[
            "bbox_volume"
        ]
        == 24.0
    )

    assert (
        row[
            "landmark_density"
        ]
        == 0.5
    )

    assert (
        row[
            "target_completion"
        ]
        is None
    )

    validate_rows(
        [row]
    )

    print(
        "✓ Geometry feature test passed"
    )

    print(
        "✓ Reality feature test passed"
    )

    print(
        "✓ Engineered feature test passed"
    )

    print(
        "✓ Target protection test passed"
    )

    print(
        "✓ Feature validation test passed"
    )

    print(
        "✓ All ML feature-engineering tests passed"
    )


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN ML FEATURE ENGINEERING ENGINE"
    )

    print(
        "=" * 78
    )

    run_tests()

    print()
    print(
        "Loading BIM ↔ reality correspondence..."
    )

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Input not found:\n"
            f"{INPUT_PATH}"
        )

    data = json.loads(
        INPUT_PATH.read_text(
            encoding="utf-8"
        )
    )

    objects = data.get(
        "correspondences",
        []
    )

    if not isinstance(
        objects,
        list,
    ):

        raise ValueError(
            "Input 'correspondences' "
            "must be a list."
        )

    print(
        f"✓ Correspondence objects loaded: "
        f"{len(objects)}"
    )

    rows = []

    for index, item in enumerate(
        objects,
        1,
    ):

        if not isinstance(
            item,
            dict,
        ):
            continue

        rows.append(
            build_feature_row(
                item
            )
        )

        if (
            index % 250
            == 0
        ):

            print(
                f"  Processed "
                f"{index}/{len(objects)} objects..."
            )

    validate_rows(
        rows
    )

    if (
        EXPECTED_OBJECT_COUNT
        and len(rows)
        != EXPECTED_OBJECT_COUNT
    ):

        print(
            "⚠ WARNING:"
        )

        print(
            f"Expected approximately "
            f"{EXPECTED_OBJECT_COUNT} objects, "
            f"received {len(rows)}."
        )

    write_json(
        rows
    )

    write_csv(
        rows
    )

    classes: Dict[
        str,
        int,
    ] = {}

    for row in rows:

        cls = row[
            "reality_class"
        ]

        classes[
            cls
        ] = (
            classes.get(
                cls,
                0,
            )
            + 1
        )

    print()
    print(
        "=" * 78
    )

    print(
        "NIRMAN ML FEATURE DATASET"
    )

    print(
        "=" * 78
    )

    print(
        f"Objects              : {len(rows)}"
    )

    print(
        "Numeric features     : 21"
    )

    print(
        "Categorical features : 4"
    )

    print(
        "ML target             : NOT ASSIGNED"
    )

    print()
    print(
        "REALITY CLASS DISTRIBUTION"
    )

    for cls, count in sorted(
        classes.items()
    ):

        print(
            f"  {cls:<28} : {count}"
        )

    print()
    print(
        "OUTPUTS"
    )

    print(
        f"  JSON : {JSON_OUTPUT}"
    )

    print(
        f"  CSV  : {CSV_OUTPUT}"
    )

    print()
    print(
        "IMPORTANT"
    )

    print(
        "  • No heuristic class is used as ML ground truth."
    )

    print(
        "  • Raw XYZ distance is not introduced as a label."
    )

    print(
        "  • The dataset is ready for ML/DL feature fusion."
    )

    print(
        "  • Temporal progress labels are still required."
    )

    print(
        "  • Image-level deep features are the next major upgrade."
    )

    print(
        "=" * 78
    )

    return {
        "status":
            "FEATURE_DATASET_READY",

        "objects":
            len(rows),

        "json":
            str(JSON_OUTPUT),

        "csv":
            str(CSV_OUTPUT),
    }


if __name__ == "__main__":
    run()