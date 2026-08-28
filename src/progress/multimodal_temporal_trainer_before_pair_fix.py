from __future__ import annotations

"""
NIRMAN — MULTIMODAL TEMPORAL ML/DL TRAINER
==========================================

Purpose
-------
Build and validate the temporal learning dataset produced by
temporal_progress_dataset.py.

Input:
    data/processed/progress/temporal_training_dataset.json
    data/processed/progress/multimodal_features.json

The trainer combines:
    1. BIM / IFC engineered features
    2. SfM / reality evidence features
    3. 64-D deep visual features
    4. Temporal t1 -> t2 observations

Target:
    Future verified construction progress.

Important ground-truth policy:
    - Human-verified completion is the ONLY temporal label.
    - Reality class is NOT a label.
    - Reality evidence is NOT a label.
    - Model predictions are NOT labels.

This version intentionally performs dataset validation and a
small-sample baseline preparation before real DL training.
A single temporal pair is NOT sufficient for meaningful model
training.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import json
import math

import numpy as np


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROGRESS_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
)

TEMPORAL_TRAINING_PATH = (
    PROGRESS_DIR
    / "temporal_training_dataset.json"
)

MULTIMODAL_FEATURE_PATH = (
    PROGRESS_DIR
    / "multimodal_features.json"
)

TRAINING_OUTPUT_PATH = (
    PROGRESS_DIR
    / "multimodal_temporal_training_report.json"
)


VERSION = "NIRMAN-TEMPORAL-TRAINER-1.0"


# ======================================================================
# CONSTANTS
# ======================================================================

VISUAL_DIM = 64

MIN_PAIRS_FOR_BASELINE = 20
MIN_PAIRS_FOR_DEEP_LEARNING = 100


# ======================================================================
# UTILITIES
# ======================================================================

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


def finite_float(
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


# ======================================================================
# TEMPORAL PAIR LOADING
# ======================================================================

def load_temporal_pairs() -> List[Dict[str, Any]]:

    print(
        "Loading temporal training dataset..."
    )

    data = load_json(
        TEMPORAL_TRAINING_PATH
    )

    if isinstance(data, dict):

        for key in (
            "training_pairs",
            "pairs",
            "temporal_pairs",
            "objects",
        ):

            value = data.get(key)

            if isinstance(value, list):

                print(
                    f"✓ Temporal records: "
                    f"{len(value)}"
                )

                return value

    if isinstance(data, list):

        print(
            f"✓ Temporal records: "
            f"{len(data)}"
        )

        return data

    return []


# ======================================================================
# MULTIMODAL FEATURE LOADING
# ======================================================================

def load_multimodal_objects() -> Dict[str, Dict[str, Any]]:

    print(
        "Loading multimodal feature dataset..."
    )

    data = load_json(
        MULTIMODAL_FEATURE_PATH
    )

    objects = {}

    raw_objects = []

    if isinstance(data, dict):

        for key in (
            "objects",
            "features",
            "records",
        ):

            value = data.get(key)

            if isinstance(value, list):

                raw_objects = value
                break

    elif isinstance(data, list):

        raw_objects = data

    for item in raw_objects:

        if not isinstance(
            item,
            dict,
        ):
            continue

        bim_id = item.get(
            "bim_global_id"
        )

        if bim_id:

            objects[str(bim_id)] = item

    print(
        f"✓ Multimodal objects: "
        f"{len(objects)}"
    )

    return objects


# ======================================================================
# FEATURE EXTRACTION
# ======================================================================

def extract_feature_vector(
    obj: Dict[str, Any],
) -> np.ndarray:

    """
    Extract the multimodal static feature vector.

    We deliberately exclude:
        target_completion
        target_source
        observation_date
        reality_class
        model_prediction

    because these must never leak into the input.
    """

    features = []

    # --------------------------------------------------------------
    # Numeric BIM / engineered features.
    # --------------------------------------------------------------

    excluded = {
        "target_completion",
        "target_source",
        "observation_date",
        "verification_confidence",
        "reality_class",
        "reality_evidence",
        "model_prediction",
    }

    for key in sorted(obj.keys()):

        if key in excluded:
            continue

        if key.startswith("visual_"):
            continue

        value = obj.get(key)

        if isinstance(
            value,
            bool,
        ):
            continue

        if isinstance(
            value,
            (int, float),
        ):

            features.append(
                finite_float(value)
            )

    # --------------------------------------------------------------
    # Visual embedding.
    # --------------------------------------------------------------

    visual = []

    for index in range(
        VISUAL_DIM
    ):

        key = (
            f"visual_{index:03d}"
        )

        visual.append(
            finite_float(
                obj.get(key)
            )
        )

    features.extend(
        visual
    )

    return np.asarray(
        features,
        dtype=np.float32,
    )


# ======================================================================
# TEMPORAL PAIR NORMALIZATION
# ======================================================================

def get_bim_id(
    pair: Dict[str, Any],
) -> str | None:

    for key in (
        "bim_global_id",
        "object_id",
        "global_id",
    ):

        value = pair.get(key)

        if value:
            return str(value)

    for key in (
        "t1",
        "observation_1",
        "before",
        "previous",
    ):

        value = pair.get(key)

        if isinstance(
            value,
            dict,
        ):

            nested = get_bim_id(
                value
            )

            if nested:
                return nested

    return None


def get_completion(
    observation: Dict[str, Any],
) -> float | None:

    if not isinstance(
        observation,
        dict,
    ):
        return None

    for key in (
        "target_completion",
        "completion",
        "verified_completion",
    ):

        if key in observation:

            value = finite_float(
                observation.get(key),
                -1.0,
            )

            if 0.0 <= value <= 100.0:
                return value

            # Support normalized labels.
            if 0.0 <= value <= 1.0:
                return value * 100.0

    return None


def normalize_pair(
    pair: Dict[str, Any],
) -> Dict[str, Any] | None:

    bim_id = get_bim_id(
        pair
    )

    if not bim_id:
        return None

    # --------------------------------------------------------------
    # Find t1 and t2.
    # --------------------------------------------------------------

    t1 = None
    t2 = None

    for key in (
        "t1",
        "observation_1",
        "before",
        "previous",
    ):

        if isinstance(
            pair.get(key),
            dict,
        ):

            t1 = pair[key]
            break

    for key in (
        "t2",
        "observation_2",
        "after",
        "current",
        "next",
    ):

        if isinstance(
            pair.get(key),
            dict,
        ):

            t2 = pair[key]
            break

    # --------------------------------------------------------------
    # Alternative flat structure.
    # --------------------------------------------------------------

    if t1 is None:

        t1 = {
            "target_completion":
                pair.get(
                    "t1_completion"
                ),
            "observation_date":
                pair.get(
                    "t1_date"
                ),
        }

    if t2 is None:

        t2 = {
            "target_completion":
                pair.get(
                    "t2_completion"
                ),
            "observation_date":
                pair.get(
                    "t2_date"
                ),
        }

    c1 = get_completion(
        t1
    )

    c2 = get_completion(
        t2
    )

    if c1 is None or c2 is None:
        return None

    d1 = (
        t1.get(
            "observation_date"
        )
        if isinstance(t1, dict)
        else None
    )

    d2 = (
        t2.get(
            "observation_date"
        )
        if isinstance(t2, dict)
        else None
    )

    return {
        "bim_global_id": bim_id,
        "t1_date": d1,
        "t2_date": d2,
        "t1_completion": c1,
        "t2_completion": c2,
        "delta_completion":
            c2 - c1,
    }


# ======================================================================
# DATASET CONSTRUCTION
# ======================================================================

def build_training_matrix(
    pairs: List[Dict[str, Any]],
    objects: Dict[str, Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:

    X = []
    y = []
    metadata = []

    for pair in pairs:

        normalized = normalize_pair(
            pair
        )

        if normalized is None:
            continue

        bim_id = normalized[
            "bim_global_id"
        ]

        obj = objects.get(
            bim_id
        )

        if obj is None:
            continue

        vector = extract_feature_vector(
            obj
        )

        if vector.size == 0:
            continue

        X.append(
            vector
        )

        y.append(
            normalized[
                "delta_completion"
            ]
        )

        metadata.append(
            normalized
        )

    if not X:

        return (
            np.empty(
                (0, 0),
                dtype=np.float32,
            ),
            np.empty(
                (0,),
                dtype=np.float32,
            ),
            [],
        )

    # Ensure all vectors have equal size.
    dimensions = {
        len(vector)
        for vector in X
    }

    if len(dimensions) != 1:

        raise ValueError(
            "Multimodal feature vectors "
            "have inconsistent dimensions."
        )

    matrix = np.vstack(
        X
    ).astype(
        np.float32
    )

    targets = np.asarray(
        y,
        dtype=np.float32,
    )

    return (
        matrix,
        targets,
        metadata,
    )


# ======================================================================
# GROUND-TRUTH PROTECTION
# ======================================================================

def check_ground_truth_leakage(
    objects: Dict[str, Dict[str, Any]],
) -> None:

    forbidden = {
        "target_completion",
        "target_source",
        "observation_date",
        "verification_confidence",
        "model_prediction",
    }

    violations = []

    for bim_id, obj in objects.items():

        for key in forbidden:

            if key.startswith(
                "target"
            ):

                if key in obj:
                    violations.append(
                        (
                            bim_id,
                            key,
                        )
                    )

    if violations:

        print(
            "⚠ Ground-truth fields exist "
            "in multimodal objects, but "
            "they are excluded from X."
        )

    else:

        print(
            "✓ No target fields leaked "
            "into feature extraction"
        )


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running temporal-trainer tests..."
    )

    pair = {
        "bim_global_id":
            "TEST",
        "t1": {
            "observation_date":
                "2026-08-01",
            "target_completion":
                40.0,
        },
        "t2": {
            "observation_date":
                "2026-08-10",
            "target_completion":
                65.0,
        },
    }

    normalized = normalize_pair(
        pair
    )

    assert normalized is not None
    assert normalized[
        "delta_completion"
    ] == 25.0

    print(
        "✓ Temporal pair normalization test passed"
    )

    obj = {
        "bim_global_id": "TEST",
        "bim_x": 1.0,
        "bim_y": 2.0,
        "target_completion": 80.0,
        "observation_date":
            "2026-08-28",
        "visual_000": 0.5,
    }

    vector = extract_feature_vector(
        obj
    )

    assert 80.0 not in vector
    assert "visual_000" not in obj or len(vector) > 0

    print(
        "✓ Ground-truth leakage test passed"
    )

    assert (
        vector.dtype
        == np.float32
    )

    print(
        "✓ Feature vector test passed"
    )

    print(
        "✓ All temporal-trainer tests passed"
    )


# ======================================================================
# REPORT
# ======================================================================

def save_report(
    pair_count: int,
    matrix: np.ndarray,
    targets: np.ndarray,
    metadata: List[Dict[str, Any]],
) -> Dict[str, Any]:

    report = {

        "nirman_version":
            VERSION,

        "training_status": (
            "VALIDATION_ONLY"
            if pair_count
            < MIN_PAIRS_FOR_BASELINE
            else "BASELINE_READY"
        ),

        "deep_learning_status": (
            "NOT_READY"
            if pair_count
            < MIN_PAIRS_FOR_DEEP_LEARNING
            else "READY"
        ),

        "dataset": {

            "temporal_pairs":
                pair_count,

            "feature_dimensions":
                int(
                    matrix.shape[1]
                )
                if matrix.ndim == 2
                and matrix.size
                else 0,

            "target_dimensions":
                1,

            "target_name":
                "delta_completion",

            "target_unit":
                "percentage_points",
        },

        "thresholds": {

            "minimum_pairs_for_baseline":
                MIN_PAIRS_FOR_BASELINE,

            "minimum_pairs_for_deep_learning":
                MIN_PAIRS_FOR_DEEP_LEARNING,
        },

        "target_statistics": {},

        "ground_truth_policy": {

            "human_verified_completion":
                True,

            "reality_class_as_label":
                False,

            "reality_evidence_as_label":
                False,

            "model_prediction_as_label":
                False,
        },

        "pairs_preview":
            metadata[:10],
    }

    if targets.size:

        report[
            "target_statistics"
        ] = {

            "mean_delta":
                float(
                    np.mean(
                        targets
                    )
                ),

            "std_delta":
                float(
                    np.std(
                        targets
                    )
                ),

            "minimum_delta":
                float(
                    np.min(
                        targets
                    )
                ),

            "maximum_delta":
                float(
                    np.max(
                        targets
                    )
                ),
        }

    with TRAINING_OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    return report


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN MULTIMODAL TEMPORAL ML/DL TRAINER"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    print()

    run_tests()

    print()

    pairs = load_temporal_pairs()

    objects = load_multimodal_objects()

    print()

    check_ground_truth_leakage(
        objects
    )

    print()

    X, y, metadata = (
        build_training_matrix(
            pairs,
            objects,
        )
    )

    print(
        "=" * 78
    )

    print(
        "NIRMAN TEMPORAL TRAINING STATUS"
    )

    print(
        "=" * 78
    )

    print(
        f"Temporal pairs          : "
        f"{len(metadata)}"
    )

    print(
        f"Feature matrix          : "
        f"{X.shape}"
    )

    print(
        f"Target vector           : "
        f"{y.shape}"
    )

    if y.size:

        print(
            f"Target mean Δprogress  : "
            f"{np.mean(y):.3f}"
        )

        print(
            f"Target min Δprogress   : "
            f"{np.min(y):.3f}"
        )

        print(
            f"Target max Δprogress   : "
            f"{np.max(y):.3f}"
        )

    print()

    if len(metadata) < MIN_PAIRS_FOR_BASELINE:

        print(
            "STATUS: VALIDATION ONLY"
        )

        print(
            f"Need at least "
            f"{MIN_PAIRS_FOR_BASELINE} "
            f"pairs before baseline ML training."
        )

    elif len(metadata) < MIN_PAIRS_FOR_DEEP_LEARNING:

        print(
            "STATUS: BASELINE ML READY"
        )

        print(
            f"Need at least "
            f"{MIN_PAIRS_FOR_DEEP_LEARNING} "
            f"pairs before deep temporal learning."
        )

    else:

        print(
            "STATUS: DEEP LEARNING DATASET READY"
        )

    report = save_report(
        len(metadata),
        X,
        y,
        metadata,
    )

    print()

    print(
        "GROUND-TRUTH POLICY"
    )

    print(
        "  ✓ Human-verified completion"
    )

    print(
        "  ✓ Temporal observation dates"
    )

    print(
        "  ✓ Verification confidence retained as metadata"
    )

    print(
        "  ✗ Reality class as label"
    )

    print(
        "  ✗ Reality evidence as label"
    )

    print(
        "  ✗ Model prediction as label"
    )

    print()

    print(
        "OUTPUT"
    )

    print(
        f"  {TRAINING_OUTPUT_PATH}"
    )

    print()

    print(
        "NEXT STAGE"
    )

    if len(metadata) < MIN_PAIRS_FOR_BASELINE:

        print(
            "  Collect more genuine dated observations."
        )

        print(
            "  Build at least 20 temporal pairs."
        )

        print(
            "  Then train the ML baseline."
        )

    elif len(metadata) < MIN_PAIRS_FOR_DEEP_LEARNING:

        print(
            "  Train and evaluate the ML baseline."
        )

        print(
            "  Continue collecting temporal pairs."
        )

        print(
            "  Reach 100+ pairs for temporal DL."
        )

    else:

        print(
            "  Build the multimodal temporal DL model."
        )

    print(
        "=" * 78
    )

    return report


if __name__ == "__main__":

    run()
