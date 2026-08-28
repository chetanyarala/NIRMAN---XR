from __future__ import annotations

"""
NIRMAN SYNTHETIC BASELINE ML TRAINER
====================================

Development-only baseline model.

Input:
    synthetic_temporal_training_report.json

Target:
    completion_t2 - completion_t1

Models:
    1. Linear Regression
    2. Random Forest Regression

Metrics:
    MAE
    RMSE
    R2

IMPORTANT:
    This model is trained ONLY on synthetic development data.

It must NOT be presented as real-world construction accuracy.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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

INPUT_PATH = (
    PROGRESS
    / "synthetic_temporal_training_report.json"
)

OUTPUT_PATH = (
    PROGRESS
    / "synthetic_baseline_ml_report.json"
)

MODEL_PATH = (
    PROGRESS
    / "nirman_synthetic_baseline_random_forest.json"
)


# ============================================================================
# CONFIGURATION
# ============================================================================

VERSION = "NIRMAN-SYNTHETIC-BASELINE-1.0"


# ============================================================================
# JSON HELPERS
# ============================================================================

def load_json(
    path: Path,
) -> Dict[str, Any]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n{path}"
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
# DATASET
# ============================================================================

def build_matrix(
    report: Dict[str, Any],
):

    pairs = report.get(
        "pairs",
        [],
    )

    if not pairs:

        raise ValueError(
            "No synthetic temporal pairs found."
        )

    feature_names = report.get(
        "feature_names",
        [],
    )

    X = []

    y = []

    metadata = []

    for pair in pairs:

        features = pair.get(
            "multimodal_features",
            {},
        )

        row = []

        for feature_name in feature_names:

            if feature_name in {
                "days_between",
                "completion_t1",
            }:

                value = pair.get(
                    feature_name,
                    0.0,
                )

            else:

                value = features.get(
                    feature_name,
                    0.0,
                )

            try:

                value = float(value)

            except (
                TypeError,
                ValueError,
            ):

                value = 0.0

            if not np.isfinite(value):

                value = 0.0

            row.append(
                value
            )

        X.append(
            row
        )

        y.append(
            float(
                pair["target"]
            )
        )

        metadata.append(
            {
                "bim_global_id":
                    pair.get(
                        "bim_global_id"
                    ),

                "observation_date_t1":
                    pair.get(
                        "observation_date_t1"
                    ),

                "observation_date_t2":
                    pair.get(
                        "observation_date_t2"
                    ),

                "completion_t1":
                    pair.get(
                        "completion_t1"
                    ),

                "completion_t2":
                    pair.get(
                        "completion_t2"
                    ),

                "actual_change":
                    pair.get(
                        "target"
                    ),
            }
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
        metadata,
    )


# ============================================================================
# VALIDATION
# ============================================================================

def validate_dataset(
    X: np.ndarray,
    y: np.ndarray,
) -> None:

    if X.ndim != 2:

        raise ValueError(
            "X must be a 2-dimensional matrix."
        )

    if y.ndim != 1:

        raise ValueError(
            "y must be a 1-dimensional vector."
        )

    if len(X) != len(y):

        raise ValueError(
            "X and y have different numbers of rows."
        )

    if len(X) < 20:

        raise ValueError(
            "At least 20 pairs are required "
            "for this baseline."
        )

    if not np.isfinite(
        X
    ).all():

        raise ValueError(
            "X contains NaN or infinite values."
        )

    if not np.isfinite(
        y
    ).all():

        raise ValueError(
            "y contains NaN or infinite values."
        )


# ============================================================================
# METRICS
# ============================================================================

def calculate_metrics(
    y_true,
    y_pred,
) -> Dict[str, float]:

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )

    r2 = r2_score(
        y_true,
        y_pred,
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }


# ============================================================================
# LEAVE-ONE-OUT EVALUATION
# ============================================================================

def evaluate_model(
    model,
    X,
    y,
):

    loo = LeaveOneOut()

    predictions = np.zeros(
        len(y),
        dtype=float,
    )

    for train_idx, test_idx in loo.split(X):

        X_train = X[
            train_idx
        ]

        X_test = X[
            test_idx
        ]

        y_train = y[
            train_idx
        ]

        model.fit(
            X_train,
            y_train,
        )

        predictions[
            test_idx[0]
        ] = model.predict(
            X_test
        )[0]

    metrics = calculate_metrics(
        y,
        predictions,
    )

    return (
        metrics,
        predictions,
    )


# ============================================================================
# MAIN
# ============================================================================

def main():

    print(
        "=" * 78
    )

    print(
        "NIRMAN SYNTHETIC BASELINE ML TRAINER"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    print()

    # ------------------------------------------------------------------------
    # LOAD
    # ------------------------------------------------------------------------

    print(
        "Loading synthetic training dataset..."
    )

    report = load_json(
        INPUT_PATH
    )

    if report.get(
        "dataset_type"
    ) != "SYNTHETIC_DEVELOPMENT_DATASET":

        raise ValueError(
            "Input dataset is not explicitly marked "
            "as synthetic development data."
        )

    print(
        "✓ Synthetic dataset confirmed"
    )

    X, y, feature_names, metadata = (
        build_matrix(
            report
        )
    )

    validate_dataset(
        X,
        y,
    )

    print(
        f"✓ Samples: {len(y)}"
    )

    print(
        f"✓ Features: {X.shape[1]}"
    )

    print()

    # ------------------------------------------------------------------------
    # MODELS
    # ------------------------------------------------------------------------

    linear_model = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "regressor",
                LinearRegression(),
            ),
        ]
    )

    random_forest = (
        RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=2,
            random_state=42,
        )
    )

    # ------------------------------------------------------------------------
    # EVALUATION
    # ------------------------------------------------------------------------

    print(
        "Running Leave-One-Out validation..."
    )

    linear_metrics, linear_predictions = (
        evaluate_model(
            linear_model,
            X,
            y,
        )
    )

    rf_metrics, rf_predictions = (
        evaluate_model(
            random_forest,
            X,
            y,
        )
    )

    # ------------------------------------------------------------------------
    # RESULTS
    # ------------------------------------------------------------------------

    print()

    print(
        "=" * 78
    )

    print(
        "BASELINE RESULTS"
    )

    print(
        "=" * 78
    )

    print(
        "\nLinear Regression"
    )

    print(
        f"  MAE  : {linear_metrics['mae']:.4f}"
    )

    print(
        f"  RMSE : {linear_metrics['rmse']:.4f}"
    )

    print(
        f"  R²   : {linear_metrics['r2']:.4f}"
    )

    print(
        "\nRandom Forest"
    )

    print(
        f"  MAE  : {rf_metrics['mae']:.4f}"
    )

    print(
        f"  RMSE : {rf_metrics['rmse']:.4f}"
    )

    print(
        f"  R²   : {rf_metrics['r2']:.4f}"
    )

    # ------------------------------------------------------------------------
    # TRAIN FINAL RF ON ALL SYNTHETIC DATA
    # ------------------------------------------------------------------------

    print()

    print(
        "Training final Random Forest..."
    )

    random_forest.fit(
        X,
        y,
    )

    # Store the model in a portable JSON representation.
    #
    # We intentionally do not use pickle here.
    #
    # This JSON contains the feature schema and training configuration,
    # while the actual model can later be saved using joblib when the
    # project moves to deployment.
    model_description = {

        "model_type":
            "RandomForestRegressor",

        "purpose":
            "SYNTHETIC_DEVELOPMENT_ONLY",

        "n_estimators":
            200,

        "max_depth":
            5,

        "min_samples_leaf":
            2,

        "random_state":
            42,

        "feature_count":
            len(feature_names),

        "feature_names":
            feature_names,

        "target":
            "completion_t2 - completion_t1",

        "warning":
            "This model was trained on synthetic data and "
            "must not be interpreted as validated real-world "
            "construction prediction performance.",
    }

    save_json(
        MODEL_PATH,
        model_description,
    )

    # ------------------------------------------------------------------------
    # PREDICTIONS
    # ------------------------------------------------------------------------

    prediction_records = []

    for i, meta in enumerate(
        metadata
    ):

        prediction_records.append(
            {
                **meta,

                "linear_prediction":
                    float(
                        linear_predictions[i]
                    ),

                "random_forest_prediction":
                    float(
                        rf_predictions[i]
                    ),
            }
        )

    # ------------------------------------------------------------------------
    # REPORT
    # ------------------------------------------------------------------------

    output = {

        "nirman_version":
            VERSION,

        "generated_at":
            datetime.now().isoformat(),

        "dataset_type":
            "SYNTHETIC_DEVELOPMENT_DATASET",

        "training_status":
            "BASELINE_TRAINED",

        "sample_count":
            len(y),

        "feature_count":
            X.shape[1],

        "target_definition":
            "completion_t2 - completion_t1",

        "validation_method":
            "Leave-One-Out Cross Validation",

        "models": {

            "linear_regression":
                linear_metrics,

            "random_forest":
                rf_metrics,
        },

        "ground_truth_policy": {

            "synthetic_data_only":
                True,

            "real_observations_modified":
                False,

            "reality_class_used_as_label":
                False,

            "reality_evidence_used_as_label":
                False,

            "model_prediction_used_as_label":
                False,
        },

        "feature_names":
            feature_names,

        "predictions":
            prediction_records,

        "artifacts": {

            "training_dataset":
                str(INPUT_PATH),

            "model_description":
                str(MODEL_PATH),

            "report":
                str(OUTPUT_PATH),
        },
    }

    save_json(
        OUTPUT_PATH,
        output,
    )

    print()

    print(
        "=" * 78
    )

    print(
        "TRAINING COMPLETE"
    )

    print(
        "=" * 78
    )

    print(
        "✓ Baseline models evaluated"
    )

    print(
        "✓ Leave-One-Out validation completed"
    )

    print(
        "✓ Random Forest trained on all synthetic samples"
    )

    print(
        "✓ Real ground-truth file untouched"
    )

    print(
        "✓ Reality labels excluded"
    )

    print(
        "✓ Reality evidence excluded"
    )

    print(
        "✓ Model predictions excluded from input features"
    )

    print()

    print(
        "REPORT:"
    )

    print(
        OUTPUT_PATH
    )

    print()

    print(
        "MODEL DESCRIPTION:"
    )

    print(
        MODEL_PATH
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "These metrics validate the SOFTWARE PIPELINE,"
    )

    print(
        "not real construction-site prediction accuracy."
    )

    print(
        "=" * 78
    )


if __name__ == "__main__":

    main()
