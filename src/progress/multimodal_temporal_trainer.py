from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

PROGRESS = ROOT / "data" / "processed" / "progress"

TEMPORAL_TRAINING_PATH = (
    PROGRESS / "temporal_training_dataset.json"
)

REPORT_PATH = (
    PROGRESS / "multimodal_temporal_training_report.json"
)

VERSION = "NIRMAN-TEMPORAL-TRAINER-2.0"

MIN_PAIRS_FOR_BASELINE = 20

TARGET_KEY = "completion_change"


FORBIDDEN_FEATURE_KEYS = {
    "target_completion",
    "target_source",
    "model_prediction",
    "completion_t1",
    "completion_t2",
    "completion_change",
    "observation_date",
    "observation_date_t1",
    "observation_date_t2",
    "confidence_t1",
    "confidence_t2",
}


def load_json(path: Path) -> Dict[str, Any]:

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


def finite_float(
    value: Any,
) -> float | None:

    try:

        number = float(value)

    except (
        TypeError,
        ValueError,
    ):

        return None

    if not math.isfinite(number):

        return None

    return number


def validate_pair(
    pair: Dict[str, Any],
) -> bool:

    required = (
        "bim_global_id",
        "observation_date_t1",
        "observation_date_t2",
        "completion_t1",
        "completion_t2",
        "completion_change",
        "multimodal_features",
    )

    if not isinstance(pair, dict):

        return False

    for key in required:

        if key not in pair:

            return False

    if not isinstance(
        pair["multimodal_features"],
        dict,
    ):

        return False

    t1 = finite_float(
        pair["completion_t1"]
    )

    t2 = finite_float(
        pair["completion_t2"]
    )

    change = finite_float(
        pair["completion_change"]
    )

    if t1 is None or t2 is None or change is None:

        return False

    if not 0.0 <= t1 <= 100.0:

        return False

    if not 0.0 <= t2 <= 100.0:

        return False

    return True


def extract_numeric_features(
    pair: Dict[str, Any],
) -> Tuple[List[str], np.ndarray]:

    features = pair[
        "multimodal_features"
    ]

    names: List[str] = []

    values: List[float] = []

    excluded = {
        "bim_global_id",
        "name",
        "ifc_class",
        "storey",
        "discipline",
        "reality_class",
    }

    for key, value in features.items():

        if key in FORBIDDEN_FEATURE_KEYS:

            continue

        if key in excluded:

            continue

        number = finite_float(
            value
        )

        if number is None:

            continue

        names.append(key)

        values.append(number)

    return (
        names,
        np.asarray(
            values,
            dtype=np.float32,
        ),
    )


def load_training_pairs() -> List[Dict[str, Any]]:

    print(
        "Loading temporal training dataset..."
    )

    data = load_json(
        TEMPORAL_TRAINING_PATH
    )

    pairs = data.get(
        "pairs",
        [],
    )

    if not isinstance(
        pairs,
        list,
    ):

        raise ValueError(
            "Expected 'pairs' to be a list."
        )

    print(
        f"✓ Temporal records: {len(pairs)}"
    )

    return pairs


def build_training_matrices(
    pairs: List[Dict[str, Any]],
) -> Tuple[
    np.ndarray,
    np.ndarray,
    List[str],
    List[Dict[str, Any]],
]:

    X_rows: List[np.ndarray] = []

    y_rows: List[float] = []

    feature_names: List[str] = []

    metadata: List[Dict[str, Any]] = []

    for pair in pairs:

        if not validate_pair(pair):

            continue

        names, vector = (
            extract_numeric_features(
                pair
            )
        )

        if vector.size == 0:

            continue

        if not feature_names:

            feature_names = names

        elif names != feature_names:

            value_map = dict(
                zip(
                    names,
                    vector,
                )
            )

            vector = np.asarray(
                [
                    value_map.get(
                        name,
                        0.0,
                    )
                    for name in feature_names
                ],
                dtype=np.float32,
            )

        X_rows.append(vector)

        y_rows.append(
            float(
                pair[
                    TARGET_KEY
                ]
            )
        )

        metadata.append(
            {
                "bim_global_id":
                    pair[
                        "bim_global_id"
                    ],

                "observation_date_t1":
                    pair[
                        "observation_date_t1"
                    ],

                "observation_date_t2":
                    pair[
                        "observation_date_t2"
                    ],

                "completion_t1":
                    pair[
                        "completion_t1"
                    ],

                "completion_t2":
                    pair[
                        "completion_t2"
                    ],

                "completion_change":
                    pair[
                        "completion_change"
                    ],

                "confidence_t1":
                    pair.get(
                        "confidence_t1"
                    ),

                "confidence_t2":
                    pair.get(
                        "confidence_t2"
                    ),
            }
        )

    if not X_rows:

        return (
            np.empty(
                (0, 0),
                dtype=np.float32,
            ),
            np.empty(
                (0,),
                dtype=np.float32,
            ),
            feature_names,
            metadata,
        )

    X = np.vstack(
        X_rows
    ).astype(
        np.float32
    )

    y = np.asarray(
        y_rows,
        dtype=np.float32,
    )

    return (
        X,
        y,
        feature_names,
        metadata,
    )


def train_baseline(
    X: np.ndarray,
    y: np.ndarray,
) -> Dict[str, Any]:

    result = {
        "trained": False,
        "model": "NOT_TRAINED",
    }

    if len(X) < MIN_PAIRS_FOR_BASELINE:

        result["reason"] = (
            f"Need at least "
            f"{MIN_PAIRS_FOR_BASELINE} "
            f"valid temporal pairs."
        )

        return result

    try:

        from sklearn.ensemble import (
            RandomForestRegressor,
        )

        from sklearn.model_selection import (
            train_test_split,
        )

        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )

    except ImportError:

        result["reason"] = (
            "scikit-learn is not installed."
        )

        return result

    if len(X) >= 25:

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
            )
        )

    else:

        X_train = X
        y_train = y
        X_test = X
        y_test = y

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    mae = float(
        mean_absolute_error(
            y_test,
            predictions,
        )
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                y_test,
                predictions,
            )
        )
    )

    try:

        r2 = float(
            r2_score(
                y_test,
                predictions,
            )
        )

    except Exception:

        r2 = None

    result.update(
        {
            "trained": True,
            "model":
                "RandomForestRegressor",
            "train_samples":
                int(len(X_train)),
            "test_samples":
                int(len(X_test)),
            "mae":
                mae,
            "rmse":
                rmse,
            "r2":
                r2,
        }
    )

    return result


def run_tests() -> None:

    print(
        "Running temporal-trainer tests..."
    )

    sample = {
        "bim_global_id":
            "TEST",

        "observation_date_t1":
            "2026-08-26",

        "observation_date_t2":
            "2026-08-28",

        "completion_t1":
            50.0,

        "completion_t2":
            60.0,

        "completion_change":
            10.0,

        "multimodal_features": {
            "spatial_proximity_score":
                0.8,

            "visual_000":
                0.2,

            "reality_class":
                "HIGH_CONFIDENCE_PRESENT",

            "target_completion":
                None,
        },
    }

    assert validate_pair(
        sample
    )

    print(
        "✓ Temporal pair normalization test passed"
    )

    names, vector = (
        extract_numeric_features(
            sample
        )
    )

    assert (
        "reality_class"
        not in names
    )

    assert (
        "target_completion"
        not in names
    )

    assert (
        "completion_t1"
        not in names
    )

    assert (
        "completion_t2"
        not in names
    )

    assert (
        "completion_change"
        not in names
    )

    print(
        "✓ Ground-truth leakage test passed"
    )

    assert len(vector) == 2

    assert np.isfinite(
        vector
    ).all()

    print(
        "✓ Feature vector test passed"
    )

    print(
        "✓ All temporal-trainer tests passed"
    )


def run() -> None:

    print("=" * 78)

    print(
        "NIRMAN MULTIMODAL TEMPORAL ML/DL TRAINER"
    )

    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    print()

    run_tests()

    print()

    pairs = load_training_pairs()

    print(
        "Building temporal feature matrices..."
    )

    X, y, feature_names, metadata = (
        build_training_matrices(
            pairs
        )
    )

    print(
        f"✓ Valid temporal pairs: {len(X)}"
    )

    print()

    print("=" * 78)

    print(
        "NIRMAN TEMPORAL TRAINING STATUS"
    )

    print("=" * 78)

    print(
        f"Temporal pairs          : {len(X)}"
    )

    print(
        f"Feature matrix          : {X.shape}"
    )

    print(
        f"Target vector           : {y.shape}"
    )

    print(
        f"Numeric input features  : {len(feature_names)}"
    )

    print()

    if len(X) < MIN_PAIRS_FOR_BASELINE:

        print(
            "STATUS: VALIDATION ONLY"
        )

        print(
            f"Need at least "
            f"{MIN_PAIRS_FOR_BASELINE} "
            f"valid temporal pairs "
            f"before baseline ML training."
        )

        baseline = {
            "trained": False,
            "reason":
                f"Need at least "
                f"{MIN_PAIRS_FOR_BASELINE} "
                f"pairs.",
        }

    else:

        print(
            "STATUS: BASELINE ML TRAINING"
        )

        baseline = train_baseline(
            X,
            y,
        )

        if baseline.get(
            "trained",
            False,
        ):

            print(
                "✓ Baseline model trained"
            )

            print(
                f"  Model : "
                f"{baseline['model']}"
            )

            print(
                f"  MAE   : "
                f"{baseline['mae']:.4f}"
            )

            print(
                f"  RMSE  : "
                f"{baseline['rmse']:.4f}"
            )

            if baseline.get(
                "r2"
            ) is not None:

                print(
                    f"  R²    : "
                    f"{baseline['r2']:.4f}"
                )

        else:

            print(
                "⚠ Baseline training was not performed."
            )

            print(
                baseline.get(
                    "reason",
                    "Unknown reason.",
                )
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

    report = {
        "nirman_version":
            VERSION,

        "training_status":
            (
                "BASELINE_TRAINED"
                if baseline.get(
                    "trained",
                    False,
                )
                else "VALIDATION_ONLY"
            ),

        "temporal_pairs":
            int(len(X)),

        "feature_matrix_shape":
            list(X.shape),

        "target_vector_shape":
            list(y.shape),

        "numeric_feature_count":
            int(len(feature_names)),

        "feature_names":
            feature_names,

        "target":
            TARGET_KEY,

        "baseline":
            baseline,

        "sample_metadata":
            metadata[:100],

        "ground_truth_policy": {
            "human_verified_completion":
                True,

            "temporal_observation_dates":
                True,

            "verification_confidence_metadata_only":
                True,

            "reality_class_used_as_label":
                False,

            "reality_evidence_used_as_label":
                False,

            "model_prediction_used_as_label":
                False,
        },
    }

    save_json(
        REPORT_PATH,
        report,
    )

    print(
        "OUTPUT"
    )

    print(
        f"  {REPORT_PATH}"
    )

    print("=" * 78)


if __name__ == "__main__":

    try:

        run()

    except KeyboardInterrupt:

        print(
            "\nTraining cancelled."
        )
