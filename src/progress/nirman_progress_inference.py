from __future__ import annotations

"""
NIRMAN PROGRESS INFERENCE ENGINE
================================

Purpose:
    Convert multimodal BIM features + temporal progress information
    into a construction-progress intelligence output.

IMPORTANT:
    This module is an inference/demo layer.

    It does NOT claim real-world prediction accuracy until genuine
    construction observations are available and used for training.

Outputs:
    - current progress
    - progress velocity
    - projected progress
    - projected completion date
    - delay risk
    - confidence
"""

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict


ROOT = Path(__file__).resolve().parents[2]

PROGRESS = (
    ROOT
    / "data"
    / "processed"
    / "progress"
)

FEATURE_PATH = (
    PROGRESS
    / "multimodal_features.json"
)

OUTPUT_PATH = (
    PROGRESS
    / "nirman_progress_inference_report.json"
)

VERSION = "NIRMAN-INFERENCE-1.0"


# ============================================================================
# JSON
# ============================================================================

def load_json(path: Path) -> Dict[str, Any]:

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
# UTILS
# ============================================================================

def clamp(
    value: float,
    low: float,
    high: float,
) -> float:

    return max(
        low,
        min(
            high,
            value,
        ),
    )


# ============================================================================
# PROGRESS INTELLIGENCE
# ============================================================================

def calculate_progress_velocity(
    completion_t1: float,
    completion_t2: float,
    days_between: int,
) -> float:

    if days_between <= 0:

        return 0.0

    return (
        completion_t2
        - completion_t1
    ) / days_between


def project_progress(
    current_completion: float,
    velocity_per_day: float,
    days_forward: int,
) -> float:

    projected = (
        current_completion
        + velocity_per_day * days_forward
    )

    return clamp(
        projected,
        0.0,
        100.0,
    )


def estimate_days_to_completion(
    current_completion: float,
    velocity_per_day: float,
) -> float | None:

    remaining = (
        100.0
        - current_completion
    )

    if remaining <= 0:

        return 0.0

    if velocity_per_day <= 0:

        return None

    return remaining / velocity_per_day


def calculate_delay_risk(
    velocity_per_day: float,
    current_completion: float,
) -> str:

    if current_completion >= 95:

        return "LOW"

    if velocity_per_day <= 0:

        return "HIGH"

    if velocity_per_day < 0.5:

        return "HIGH"

    if velocity_per_day < 1.0:

        return "MEDIUM"

    return "LOW"


def calculate_confidence(
    feature_strength: float,
    temporal_days: int,
) -> float:

    temporal_quality = clamp(
        temporal_days / 14.0,
        0.0,
        1.0,
    )

    confidence = (
        0.65 * feature_strength
        + 0.35 * temporal_quality
    )

    return round(
        clamp(
            confidence,
            0.0,
            1.0,
        ),
        3,
    )


# ============================================================================
# SINGLE OBJECT INFERENCE
# ============================================================================

def infer_progress(
    pair: Dict[str, Any],
) -> Dict[str, Any]:

    completion_t1 = float(
        pair.get(
            "completion_t1",
            0.0,
        )
    )

    completion_t2 = float(
        pair.get(
            "completion_t2",
            completion_t1,
        )
    )

    days_between = int(
        pair.get(
            "days_between",
            0,
        )
    )

    features = pair.get(
        "multimodal_features",
        {},
    )

    feature_strength = float(
        features.get(
            "reality_strength",
            0.5,
        )
    )

    velocity = calculate_progress_velocity(
        completion_t1,
        completion_t2,
        days_between,
    )

    days_to_completion = estimate_days_to_completion(
        completion_t2,
        velocity,
    )

    if days_to_completion is None:

        projected_completion_date = None

    else:

        projected_completion_date = (
            datetime.strptime(
                pair["observation_date_t2"],
                "%Y-%m-%d",
            )
            + timedelta(
                days=math.ceil(
                    days_to_completion
                )
            )
        ).strftime(
            "%Y-%m-%d"
        )

    delay_risk = calculate_delay_risk(
        velocity,
        completion_t2,
    )

    confidence = calculate_confidence(
        feature_strength,
        days_between,
    )

    projected_7d = project_progress(
        completion_t2,
        velocity,
        7,
    )

    projected_14d = project_progress(
        completion_t2,
        velocity,
        14,
    )

    return {

        "bim_global_id":
            pair.get(
                "bim_global_id"
            ),

        "name":
            pair.get(
                "name",
                "",
            ),

        "discipline":
            pair.get(
                "discipline",
                "UNKNOWN",
            ),

        "observation_window": {

            "t1":
                pair.get(
                    "observation_date_t1"
                ),

            "t2":
                pair.get(
                    "observation_date_t2"
                ),

            "days":
                days_between,
        },

        "progress": {

            "completion_t1":
                completion_t1,

            "completion_t2":
                completion_t2,

            "change":
                round(
                    completion_t2
                    - completion_t1,
                    3,
                ),

            "velocity_percent_per_day":
                round(
                    velocity,
                    3,
                ),
        },

        "forecast": {

            "7_day_progress":
                round(
                    projected_7d,
                    2,
                ),

            "14_day_progress":
                round(
                    projected_14d,
                    2,
                ),

            "estimated_days_to_100_percent":
                None
                if days_to_completion is None
                else round(
                    days_to_completion,
                    2,
                ),

            "projected_completion_date":
                projected_completion_date,
        },

        "risk": {

            "delay_risk":
                delay_risk,
        },

        "confidence":
            confidence,

        "model_status":
            "DEMO_INFERENCE",

        "important_note":
            "Prediction logic is not validated on genuine "
            "construction-site observations.",
    }


# ============================================================================
# DEMO PAIR
# ============================================================================

def build_demo_pair(
    objects: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:

    if not objects:

        raise ValueError(
            "No multimodal BIM objects found."
        )

    # Select the first object that contains useful multimodal evidence.
    selected = None

    for obj in objects.values():

        if (
            "reality_strength" in obj
            and "bim_global_id" in obj
        ):

            selected = obj
            break

    if selected is None:

        selected = next(
            iter(objects.values())
        )

    today = datetime.now()

    t1 = (
        today
        - timedelta(days=7)
    ).strftime(
        "%Y-%m-%d"
    )

    t2 = today.strftime(
        "%Y-%m-%d"
    )

    # DEMO ONLY.
    #
    # These values are not claimed as real observations.
    completion_t1 = 40.0
    completion_t2 = 55.0

    return {

        "bim_global_id":
            selected.get(
                "bim_global_id"
            ),

        "name":
            selected.get(
                "name",
                "",
            ),

        "ifc_class":
            selected.get(
                "ifc_class",
                "",
            ),

        "storey":
            selected.get(
                "storey",
                "UNKNOWN",
            ),

        "discipline":
            selected.get(
                "discipline",
                "UNKNOWN",
            ),

        "observation_date_t1":
            t1,

        "observation_date_t2":
            t2,

        "days_between":
            7,

        "completion_t1":
            completion_t1,

        "completion_t2":
            completion_t2,

        "multimodal_features":
            selected,
    }


# ============================================================================
# MAIN
# ============================================================================

def run() -> None:

    print("=" * 78)
    print(
        "NIRMAN CONSTRUCTION PROGRESS INFERENCE ENGINE"
    )
    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    print()
    print(
        "Loading multimodal feature dataset..."
    )

    data = load_json(
        FEATURE_PATH
    )

    objects = {}

    for obj in data.get(
        "objects",
        [],
    ):

        bim_id = obj.get(
            "bim_global_id"
        )

        if bim_id:

            objects[bim_id] = obj

    print(
        f"✓ BIM objects: {len(objects)}"
    )

    print()
    print(
        "Creating DEMO temporal inference..."
    )

    pair = build_demo_pair(
        objects
    )

    result = infer_progress(
        pair
    )

    report = {

        "nirman_version":
            VERSION,

        "generated_at":
            datetime.now().isoformat(),

        "dataset_status":
            "DEMO_ONLY",

        "ground_truth_policy": {

            "human_verified_completion_used":
                False,

            "reality_class_used_as_label":
                False,

            "reality_evidence_used_as_label":
                False,

            "model_prediction_used_as_label":
                False,
        },

        "inference":
            result,

        "warning":
            "This is a software-pipeline demonstration. "
            "The completion values are synthetic demo values "
            "and must not be interpreted as real construction "
            "prediction accuracy.",
    }

    save_json(
        OUTPUT_PATH,
        report,
    )

    print()
    print("=" * 78)
    print(
        "NIRMAN INFERENCE RESULT"
    )
    print("=" * 78)

    print(
        f"BIM object : "
        f"{result['bim_global_id']}"
    )

    print(
        f"Current progress : "
        f"{result['progress']['completion_t2']:.1f}%"
    )

    print(
        f"Progress velocity : "
        f"{result['progress']['velocity_percent_per_day']:.2f}%/day"
    )

    print(
        f"7-day projected progress : "
        f"{result['forecast']['7_day_progress']:.1f}%"
    )

    print(
        f"14-day projected progress : "
        f"{result['forecast']['14_day_progress']:.1f}%"
    )

    print(
        f"Delay risk : "
        f"{result['risk']['delay_risk']}"
    )

    print(
        f"Confidence : "
        f"{result['confidence']:.3f}"
    )

    print()
    print(
        "MODEL STATUS: DEMO_INFERENCE"
    )

    print()
    print(
        "OUTPUT:"
    )

    print(
        OUTPUT_PATH
    )

    print("=" * 78)


if __name__ == "__main__":

    run()
