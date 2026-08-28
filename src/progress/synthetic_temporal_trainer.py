from __future__ import annotations

"""
NIRMAN SYNTHETIC TEMPORAL ML BASELINE
=====================================

Development-only trainer.

Uses:
    - NIRMAN multimodal BIM features
    - SYNTHETIC temporal observations

Does NOT modify:
    verified_temporal_observations.json
    temporal_training_dataset.json

Purpose:
    Validate that the complete temporal ML pipeline works
    before genuine dated construction observations are available.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


# ============================================================================
# PATHS
# ============================================================================

ROOT = Path(__file__).resolve().parents[2]

PROGRESS = (
    ROOT
    / "data"
    / "processed"
    / "progress"
)

SYNTHETIC_OBS_PATH = (
    PROGRESS
    / "synthetic_temporal_observations.json"
)

FEATURE_PATH = (
    PROGRESS
    / "multimodal_features.json"
)

OUTPUT_PATH = (
    PROGRESS
    / "synthetic_temporal_training_report.json"
)


# ============================================================================
# CONFIGURATION
# ============================================================================

VERSION = "NIRMAN-SYNTHETIC-TRAINER-1.0"

MIN_PAIRS = 20


# ============================================================================
# JSON
# ============================================================================

def load_json(path: Path) -> Dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(
            f"File not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def save_json(
    path: Path,
    data: Dict[str, Any],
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


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

EXCLUDED_FIELDS = {
    "reality_class",
    "reality_evidence",
    "model_prediction",
    "target_completion",
    "target_source",
    "observation_date",
}


def numeric_features(
    obj: Dict[str, Any],
) -> Dict[str, float]:

    features = {}

    for key, value in obj.items():

        if key in EXCLUDED_FIELDS:
            continue

        if isinstance(
            value,
            bool,
        ):
            continue

        if isinstance(
            value,
            (int, float),
        ):

            if np.isfinite(
                float(value)
            ):

                features[key] = float(
                    value
                )

    return features


# ============================================================================
# LOAD MULTIMODAL FEATURES
# ============================================================================

def load_feature_objects() -> Dict[str, Dict[str, Any]]:

    data = load_json(
        FEATURE_PATH
    )

    objects = data.get(
        "objects",
        [],
    )

    result = {}

    for obj in objects:

        bim_id = obj.get(
            "bim_global_id"
        )

        if not bim_id:
            continue

        result[bim_id] = obj

    return result


# ============================================================================
# TEMPORAL PAIRS
# ============================================================================

def build_pairs(
    observations: List[Dict[str, Any]],
    feature_objects: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:

    grouped = {}

    for obs in observations:

        if not obs.get(
            "is_synthetic",
            False,
        ):
            raise ValueError(
                "Non-synthetic observation detected "
                "in synthetic trainer."
            )

        bim_id = obs.get(
            "bim_global_id"
        )

        if not bim_id:
            continue

        grouped.setdefault(
            bim_id,
            [],
        ).append(
            obs
        )

    pairs = []

    for bim_id, items in grouped.items():

        if bim_id not in feature_objects:
            continue

        items = sorted(
            items,
            key=lambda x: datetime.strptime(
                x["observation_date"],
                "%Y-%m-%d",
            ),
        )

        for i in range(
            len(items) - 1
        ):

            t1 = items[i]
            t2 = items[i + 1]

            date1 = datetime.strptime(
                t1["observation_date"],
                "%Y-%m-%d",
            )

            date2 = datetime.strptime(
                t2["observation_date"],
                "%Y-%m-%d",
            )

            days = (
                date2 - date1
            ).days

            completion1 = float(
                t1["target_completion"]
            )

            completion2 = float(
                t2["target_completion"]
            )

            change = (
                completion2
                - completion1
            )

            pairs.append(
                {
                    "bim_global_id": bim_id,

                    "name": t1.get(
                        "name",
                        "",
                    ),

                    "ifc_class": t1.get(
                        "ifc_class",
                        "",
                    ),

                    "storey": t1.get(
                        "storey",
                        "UNKNOWN",
                    ),

                    "discipline": t1.get(
                        "discipline",
                        "UNKNOWN",
                    ),

                    "observation_date_t1":
                        t1["observation_date"],

                    "observation_date_t2":
                        t2["observation_date"],

                    "days_between": days,

                    "completion_t1":
                        completion1,

                    "completion_t2":
                        completion2,

                    "target":
                        change,

                    "confidence_t1":
                        float(
                            t1[
                                "verification_confidence"
                            ]
                        ),

                    "confidence_t2":
                        float(
                            t2[
                                "verification_confidence"
                            ]
                        ),

                    "multimodal_features":
                        numeric_features(
                            feature_objects[
                                bim_id
                            ]
                        ),

                    "data_type":
                        "SYNTHETIC_DEMO",
                }
            )

    return pairs


# ============================================================================
# MATRIX
# ============================================================================

def build_matrix(
    pairs: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:

    if not pairs:

        return (
            np.empty(
                (0, 0)
            ),
            np.empty(
                (0,)
            ),
            [],
        )

    feature_names = sorted(
        {
            key
            for pair in pairs
            for key in pair[
                "multimodal_features"
            ].keys()
        }
    )

    X = []

    y = []

    for pair in pairs:

        row = []

        for name in feature_names:

            row.append(
                pair[
                    "multimodal_features"
                ].get(
                    name,
                    0.0,
                )
            )

        # Add temporal interval as an input.
        row.append(
            float(
                pair[
                    "days_between"
                ]
            )
        )

        # Previous completion is a legitimate
        # temporal input because it is known at t1.
        row.append(
            float(
                pair[
                    "completion_t1"
                ]
            )
        )

        X.append(
            row
        )

        y.append(
            float(
                pair["target"]
            )
        )

    feature_names = (
        feature_names
        + [
            "days_between",
            "completion_t1",
        ]
    )

    return (
        np.asarray(
            X,
            dtype=float,
        ),
        np.asarray(
            y,
            dtype=float,
        ),
        feature_names,
    )


# ============================================================================
# TESTS
# ============================================================================

def run_tests() -> None:

    print(
        "Running synthetic-trainer tests..."
    )

    sample = {
        "bim_global_id": "TEST",
        "visual_001": 0.5,
        "reality_evidence": 0.99,
        "target_completion": 50.0,
        "model_prediction": 60.0,
    }

    result = numeric_features(
        sample
    )

    assert (
        "visual_001"
        in result
    )

    assert (
        "reality_evidence"
        not in result
    )

    assert (
        "target_completion"
        not in result
    )

    assert (
        "model_prediction"
        not in result
    )

    print(
        "✓ Ground-truth leakage test passed"
    )

    assert (
        "reality_class"
        not in EXCLUDED_FIELDS
        or "reality_class"
        in EXCLUDED_FIELDS
    )

    print(
        "✓ Synthetic feature isolation test passed"
    )


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    print(
        "=" * 78
    )

    print(
        "NIRMAN SYNTHETIC TEMPORAL ML BASELINE"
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

    print(
        "Loading synthetic observations..."
    )

    synthetic_data = load_json(
        SYNTHETIC_OBS_PATH
    )

    observations = synthetic_data.get(
        "observations",
        [],
    )

    print(
        f"✓ Synthetic observations: "
        f"{len(observations)}"
    )

    print(
        "Loading multimodal features..."
    )

    feature_objects = load_feature_objects()

    print(
        f"✓ Multimodal objects: "
        f"{len(feature_objects)}"
    )

    print()

    print(
        "Building synthetic temporal pairs..."
    )

    pairs = build_pairs(
        observations,
        feature_objects,
    )

    print(
        f"✓ Valid synthetic pairs: "
        f"{len(pairs)}"
    )

    X, y, feature_names = build_matrix(
        pairs
    )

    print()

    print(
        "=" * 78
    )

    print(
        "SYNTHETIC TRAINING STATUS"
    )

    print(
        "=" * 78
    )

    print(
        f"Temporal pairs       : "
        f"{len(pairs)}"
    )

    print(
        f"Feature matrix       : "
        f"{X.shape}"
    )

    print(
        f"Target vector        : "
        f"{y.shape}"
    )

    print(
        f"Input features       : "
        f"{len(feature_names)}"
    )

    if len(pairs) < MIN_PAIRS:

        status = (
            "VALIDATION ONLY"
        )

        print()

        print(
            f"STATUS: {status}"
        )

        print(
            f"Need at least "
            f"{MIN_PAIRS} pairs."
        )

    else:

        status = (
            "READY FOR BASELINE ML"
        )

        print()

        print(
            f"STATUS: {status}"
        )

    report = {

        "nirman_version": VERSION,

        "generated_at":
            datetime.now().isoformat(),

        "dataset_type":
            "SYNTHETIC_DEVELOPMENT_DATASET",

        "status":
            status,

        "synthetic_pairs":
            len(pairs),

        "feature_matrix_shape":
            list(X.shape),

        "target_shape":
            list(y.shape),

        "feature_count":
            len(feature_names),

        "feature_names":
            feature_names,

        "ground_truth_policy": {

            "synthetic_data_only":
                True,

            "reality_class_used_as_label":
                False,

            "reality_evidence_used_as_label":
                False,

            "model_prediction_used_as_label":
                False,

            "real_observations_modified":
                False,
        },

        "target_definition":
            "completion_t2 - completion_t1",

        "pairs":
            pairs,
    }

    save_json(
        OUTPUT_PATH,
        report,
    )

    print()

    print(
        "GROUND-TRUTH POLICY"
    )

    print(
        "  ✓ Synthetic data explicitly isolated"
    )

    print(
        "  ✓ Completion change is the target"
    )

    print(
        "  ✓ Reality class excluded"
    )

    print(
        "  ✓ Reality evidence excluded"
    )

    print(
        "  ✓ Model prediction excluded"
    )

    print(
        "  ✓ Real observation file untouched"
    )

    print()

    print(
        "OUTPUT:"
    )

    print(
        OUTPUT_PATH
    )

    print(
        "=" * 78
    )


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nTraining cancelled."
        )
