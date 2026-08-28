"""
NIRMAN CONSTRUCTION PROGRESS INFERENCE ENGINE

Version
-------
NIRMAN-PROGRESS-1.0

Purpose
-------
Convert BIM/reality ML features into an interpretable
construction-progress baseline.

IMPORTANT
---------
This module does NOT pretend that heuristic evidence is
ground-truth construction progress.

Until multiple dated site observations and verified
progress labels are available, this module operates as
an evidence-based baseline.

Architecture
------------
BIM/SfM evidence
       |
       v
Feature normalization
       |
       v
Evidence fusion
       |
       v
Object completion probability
       |
       +----> Floor progress
       |
       +----> Discipline progress
       |
       +----> Project progress

Future
------
The output schema is intentionally compatible with a
future supervised ML/DL model.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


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

INPUT_PATH = (
    PROGRESS
    / "ml_features.json"
)

OUTPUT_PATH = (
    PROGRESS
    / "construction_progress_inference.json"
)

VERSION = "NIRMAN-PROGRESS-1.0"


# ======================================================================
# CONFIGURATION
# ======================================================================

MIN_OBJECTS = 1

EPS = 1e-12

# Evidence thresholds.
#
# These are BASELINE thresholds only.
# They are NOT learned parameters.

HIGH_THRESHOLD = 0.80
LIKELY_THRESHOLD = 0.60
POSSIBLE_THRESHOLD = 0.35
LOW_THRESHOLD = 0.15


# ======================================================================
# HELPERS
# ======================================================================

def now_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:
        x = float(value)

        if math.isfinite(x):
            return x

    except (
        TypeError,
        ValueError,
    ):
        pass

    return default


def clamp(
    value: float,
    low: float = 0.0,
    high: float = 1.0,
) -> float:

    return max(
        low,
        min(
            high,
            value,
        ),
    )


def safe_string(
    value: Any,
    default: str = "",
) -> str:

    if value is None:
        return default

    return str(value)


# ======================================================================
# FEATURE EXTRACTION
# ======================================================================

def extract_features(
    row: Dict[str, Any],
) -> Dict[str, float]:

    return {
        "spatial":
            safe_float(
                row.get(
                    "spatial_proximity_score"
                )
            ),

        "landmark":
            safe_float(
                row.get(
                    "landmark_support_score"
                )
            ),

        "camera":
            safe_float(
                row.get(
                    "multi_view_camera_score"
                )
            ),

        "combined":
            safe_float(
                row.get(
                    "combined_reality_evidence"
                )
            ),

        "landmark_density":
            safe_float(
                row.get(
                    "landmark_density"
                )
            ),

        "camera_component_density":
            safe_float(
                row.get(
                    "camera_component_density"
                )
            ),

        "nearest_landmark_quality":
            safe_float(
                row.get(
                    "nearest_landmark_quality"
                )
            ),

        "evidence_agreement":
            safe_float(
                row.get(
                    "evidence_agreement"
                )
            ),

        "reality_strength":
            safe_float(
                row.get(
                    "reality_strength"
                )
            ),
    }


# ======================================================================
# BASELINE COMPLETION MODEL
# ======================================================================

def baseline_completion_score(
    features: Dict[str, float],
) -> float:
    """
    Evidence-based baseline.

    This is deliberately transparent.

    It is NOT a trained ML model.

    The future learned model will replace
    this function while preserving the
    output contract.
    """

    combined = clamp(
        features["combined"]
    )

    landmark = clamp(
        features["landmark"]
    )

    spatial = clamp(
        features["spatial"]
    )

    agreement = clamp(
        features["evidence_agreement"]
    )

    reality_strength = clamp(
        features["reality_strength"]
    )

    landmark_quality = clamp(
        features[
            "nearest_landmark_quality"
        ]
    )

    camera_density = clamp(
        features[
            "camera_component_density"
        ]
    )

    # --------------------------------------------------------------
    # Evidence fusion
    # --------------------------------------------------------------

    score = (
        0.30 * combined
        + 0.18 * landmark
        + 0.12 * spatial
        + 0.15 * agreement
        + 0.15 * reality_strength
        + 0.07 * landmark_quality
        + 0.03 * camera_density
    )

    return clamp(
        score
    )


# ======================================================================
# CONFIDENCE
# ======================================================================

def confidence_from_features(
    features: Dict[str, float],
) -> float:

    values = [
        clamp(
            features["combined"]
        ),
        clamp(
            features["landmark"]
        ),
        clamp(
            features["spatial"]
        ),
        clamp(
            features["reality_strength"]
        ),
    ]

    if not values:
        return 0.0

    mean = sum(values) / len(
        values
    )

    variance = sum(
        (
            x - mean
        ) ** 2
        for x in values
    ) / len(values)

    agreement = 1.0 - min(
        1.0,
        math.sqrt(
            variance
        ),
    )

    return clamp(
        0.75 * mean
        + 0.25 * agreement
    )


# ======================================================================
# COMPLETION CLASS
# ======================================================================

def classify_completion(
    score: float,
) -> str:

    if score >= HIGH_THRESHOLD:

        return "HIGH_CONFIDENCE_PRESENT"

    if score >= LIKELY_THRESHOLD:

        return "LIKELY_PRESENT"

    if score >= POSSIBLE_THRESHOLD:

        return "POSSIBLE_PRESENCE"

    if score >= LOW_THRESHOLD:

        return "LOW_EVIDENCE"

    return "NO_EVIDENCE"


# ======================================================================
# OBJECT INFERENCE
# ======================================================================

def infer_object(
    row: Dict[str, Any],
) -> Dict[str, Any]:

    features = extract_features(
        row
    )

    score = baseline_completion_score(
        features
    )

    confidence = confidence_from_features(
        features
    )

    classification = classify_completion(
        score
    )

    return {
        "bim_global_id":
            safe_string(
                row.get(
                    "bim_global_id"
                )
            ),

        "name":
            safe_string(
                row.get(
                    "name"
                )
            ),

        "ifc_class":
            safe_string(
                row.get(
                    "ifc_class"
                )
            ),

        "storey":
            safe_string(
                row.get(
                    "storey"
                )
            ),

        "discipline":
            safe_string(
                row.get(
                    "discipline"
                )
            ),

        "completion_probability":
            round(
                score,
                6,
            ),

        "inference_confidence":
            round(
                confidence,
                6,
            ),

        "completion_class":
            classification,

        "evidence_features":
            features,

        "model_type":
            "EVIDENCE_BASELINE",

        "ground_truth_available":
            False,

        "temporal_training_label":
            None,
    }


# ======================================================================
# AGGREGATION
# ======================================================================

def aggregate_group(
    objects: List[Dict[str, Any]],
) -> Dict[str, Any]:

    if not objects:

        return {
            "object_count": 0,
            "mean_completion":
                0.0,
            "mean_confidence":
                0.0,
        }

    completion = [
        safe_float(
            x.get(
                "completion_probability"
            )
        )
        for x in objects
    ]

    confidence = [
        safe_float(
            x.get(
                "inference_confidence"
            )
        )
        for x in objects
    ]

    return {
        "object_count":
            len(objects),

        "mean_completion":
            round(
                sum(completion)
                / len(completion),
                6,
            ),

        "mean_confidence":
            round(
                sum(confidence)
                / len(confidence),
                6,
            ),

        "high_confidence_objects":
            sum(
                x.get(
                    "completion_class"
                )
                == "HIGH_CONFIDENCE_PRESENT"
                for x in objects
            ),

        "likely_objects":
            sum(
                x.get(
                    "completion_class"
                )
                == "LIKELY_PRESENT"
                for x in objects
            ),

        "possible_objects":
            sum(
                x.get(
                    "completion_class"
                )
                == "POSSIBLE_PRESENCE"
                for x in objects
            ),

        "low_evidence_objects":
            sum(
                x.get(
                    "completion_class"
                )
                == "LOW_EVIDENCE"
                for x in objects
            ),

        "no_evidence_objects":
            sum(
                x.get(
                    "completion_class"
                )
                == "NO_EVIDENCE"
                for x in objects
            ),
    }


def aggregate_by_field(
    objects: List[Dict[str, Any]],
    field: str,
) -> Dict[str, Dict[str, Any]]:

    groups: Dict[
        str,
        List[Dict[str, Any]],
    ] = defaultdict(list)

    for obj in objects:

        key = safe_string(
            obj.get(
                field
            ),
            "UNRESOLVED",
        )

        groups[
            key
        ].append(
            obj
        )

    output = {}

    for key, group in sorted(
        groups.items()
    ):

        output[
            key
        ] = aggregate_group(
            group
        )

    return output


# ======================================================================
# PROJECT SUMMARY
# ======================================================================

def build_project_summary(
    objects: List[Dict[str, Any]],
) -> Dict[str, Any]:

    aggregate = aggregate_group(
        objects
    )

    completion = aggregate[
        "mean_completion"
    ]

    if completion >= 0.80:

        project_state = (
            "HIGH_EVIDENCE_PROGRESS"
        )

    elif completion >= 0.60:

        project_state = (
            "MODERATE_EVIDENCE_PROGRESS"
        )

    elif completion >= 0.35:

        project_state = (
            "EARLY_OR_PARTIAL_PROGRESS"
        )

    else:

        project_state = (
            "LOW_EVIDENCE_PROGRESS"
        )

    return {
        **aggregate,

        "project_completion_probability":
            completion,

        "project_state":
            project_state,

        "interpretation":
            (
                "Evidence-derived baseline; "
                "not a temporally trained "
                "construction-progress model."
            ),
    }


# ======================================================================
# DISTRIBUTION
# ======================================================================

def classification_distribution(
    objects: List[Dict[str, Any]],
) -> Dict[str, int]:

    distribution: Dict[
        str,
        int,
    ] = defaultdict(int)

    for obj in objects:

        distribution[
            safe_string(
                obj.get(
                    "completion_class"
                ),
                "UNKNOWN",
            )
        ] += 1

    return dict(
        sorted(
            distribution.items()
        )
    )


# ======================================================================
# VALIDATION
# ======================================================================

def validate_input(
    data: Dict[str, Any],
) -> None:

    assert isinstance(
        data,
        dict,
    )

    objects = data.get(
        "objects"
    )

    assert isinstance(
        objects,
        list,
    )

    assert len(objects) >= MIN_OBJECTS

    for obj in objects:

        assert isinstance(
            obj,
            dict,
        )

        assert obj.get(
            "bim_global_id"
        )


def validate_predictions(
    predictions: List[Dict[str, Any]],
) -> None:

    assert predictions

    ids = [
        x[
            "bim_global_id"
        ]
        for x in predictions
    ]

    assert len(ids) == len(
        set(ids)
    )

    for prediction in predictions:

        score = safe_float(
            prediction.get(
                "completion_probability"
            ),
            -1.0,
        )

        confidence = safe_float(
            prediction.get(
                "inference_confidence"
            ),
            -1.0,
        )

        assert 0.0 <= score <= 1.0

        assert 0.0 <= confidence <= 1.0

        assert (
            prediction.get(
                "ground_truth_available"
            )
            is False
        )


# ======================================================================
# OUTPUT
# ======================================================================

def write_output(
    input_data: Dict[str, Any],
    objects: List[Dict[str, Any]],
) -> None:

    project = build_project_summary(
        objects
    )

    output = {
        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "purpose": (
            "Evidence-based construction "
            "progress inference from BIM/SfM "
            "reality features."
        ),

        "input": {
            "feature_file":
                str(INPUT_PATH),

            "feature_object_count":
                len(
                    input_data.get(
                        "objects",
                        [],
                    )
                ),
        },

        "model": {
            "type":
                "EVIDENCE_BASELINE",

            "trained":
                False,

            "ground_truth_available":
                False,

            "temporal_training_available":
                False,

            "deep_visual_features_available":
                False,

            "description": (
                "Transparent evidence-fusion "
                "baseline used until temporally "
                "labelled construction data is "
                "available."
            ),
        },

        "project_summary":
            project,

        "classification_distribution":
            classification_distribution(
                objects
            ),

        "floor_progress":
            aggregate_by_field(
                objects,
                "storey",
            ),

        "discipline_progress":
            aggregate_by_field(
                objects,
                "discipline",
            ),

        "ifc_class_progress":
            aggregate_by_field(
                objects,
                "ifc_class",
            ),

        "objects":
            objects,

        "limitations": [
            (
                "This is not a supervised "
                "construction-progress model."
            ),
            (
                "No temporal ground-truth "
                "labels are currently available."
            ),
            (
                "The completion score is an "
                "evidence-fusion baseline."
            ),
            (
                "Image-level deep embeddings "
                "are not yet fused."
            ),
            (
                "Schedule and planned-progress "
                "data are not yet integrated."
            ),
        ],

        "next_stage": {
            "module":
                "construction_progress_ml.py",

            "action": (
                "Train a temporal ML/DL model "
                "using multiple dated site "
                "observations and verified "
                "progress labels."
            ),
        },
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            output,
            indent=2,
        ),
        encoding="utf-8",
    )


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running construction-progress "
        "inference tests..."
    )

    sample = {
        "bim_global_id":
            "TEST_BIM",

        "name":
            "Test wall",

        "ifc_class":
            "IfcWall",

        "storey":
            "GROUND_FLOOR",

        "discipline":
            "ARCHITECTURAL",

        "spatial_proximity_score":
            0.90,

        "landmark_support_score":
            0.90,

        "multi_view_camera_score":
            1.00,

        "combined_reality_evidence":
            0.92,

        "landmark_density":
            0.80,

        "camera_component_density":
            0.20,

        "nearest_landmark_quality":
            0.90,

        "evidence_agreement":
            0.81,

        "reality_strength":
            0.88,
    }

    features = extract_features(
        sample
    )

    assert (
        0.0
        <= baseline_completion_score(
            features
        )
        <= 1.0
    )

    prediction = infer_object(
        sample
    )

    assert (
        prediction[
            "bim_global_id"
        ]
        == "TEST_BIM"
    )

    assert (
        prediction[
            "model_type"
        ]
        == "EVIDENCE_BASELINE"
    )

    assert (
        prediction[
            "ground_truth_available"
        ]
        is False
    )

    validate_predictions(
        [prediction]
    )

    print(
        "✓ Feature extraction test passed"
    )

    print(
        "✓ Baseline inference test passed"
    )

    print(
        "✓ Confidence test passed"
    )

    print(
        "✓ Classification test passed"
    )

    print(
        "✓ Ground-truth protection test passed"
    )

    print(
        "✓ Prediction validation test passed"
    )

    print(
        "✓ All construction-progress "
        "inference tests passed"
    )


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN CONSTRUCTION PROGRESS "
        "INFERENCE ENGINE"
    )

    print(
        "=" * 78
    )

    run_tests()

    print()
    print(
        "Loading ML feature dataset..."
    )

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"ML feature dataset not found:\n"
            f"{INPUT_PATH}"
        )

    data = json.loads(
        INPUT_PATH.read_text(
            encoding="utf-8"
        )
    )

    validate_input(
        data
    )

    source_objects = data[
        "objects"
    ]

    print(
        f"✓ Feature objects loaded: "
        f"{len(source_objects)}"
    )

    predictions = []

    for index, row in enumerate(
        source_objects,
        1,
    ):

        predictions.append(
            infer_object(
                row
            )
        )

        if (
            index % 250
            == 0
        ):

            print(
                f"  Inferred "
                f"{index}/"
                f"{len(source_objects)} objects..."
            )

    validate_predictions(
        predictions
    )

    write_output(
        data,
        predictions,
    )

    project = build_project_summary(
        predictions
    )

    distribution = classification_distribution(
        predictions
    )

    print()
    print(
        "=" * 78
    )

    print(
        "NIRMAN CONSTRUCTION PROGRESS "
        "INFERENCE SUMMARY"
    )

    print(
        "=" * 78
    )

    print(
        f"Objects evaluated       : "
        f"{len(predictions)}"
    )

    print(
        f"Baseline completion     : "
        f"{project['project_completion_probability']:.4f}"
    )

    print(
        f"Mean confidence         : "
        f"{project['mean_confidence']:.4f}"
    )

    print(
        f"Project evidence state  : "
        f"{project['project_state']}"
    )

    print()
    print(
        "OBJECT CLASS DISTRIBUTION"
    )

    for cls, count in distribution.items():

        print(
            f"  {cls:<28} : {count}"
        )

    print()
    print(
        "MODEL STATUS"
    )

    print(
        "  Trained ML model       : NO"
    )

    print(
        "  Temporal labels        : NO"
    )

    print(
        "  Deep visual model     : NO"
    )

    print(
        "  Evidence baseline      : YES"
    )

    print()
    print(
        "OUTPUT"
    )

    print(
        f"  {OUTPUT_PATH}"
    )

    print()
    print(
        "NEXT STAGE"
    )

    print(
        "  Collect multiple dated "
        "site observations."
    )

    print(
        "  Then train the temporal "
        "ML/DL progress model."
    )

    print(
        "=" * 78
    )

    return {
        "status":
            "PROGRESS_BASELINE_READY",

        "objects":
            len(predictions),

        "output":
            str(OUTPUT_PATH),
    }


if __name__ == "__main__":
    run()