from __future__ import annotations

"""
NIRMAN RISK & SCHEDULE INTELLIGENCE ENGINE
===========================================

Converts progress information into:

    - schedule deviation
    - remaining work
    - projected completion
    - delay days
    - risk level
    - risk score
    - explainable risk reasons

IMPORTANT:
    This is currently a DEMO / DEVELOPMENT engine.
    It does not claim real construction-site accuracy.

    Real construction observations must eventually replace
    demonstration values.
"""

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict


ROOT = Path(__file__).resolve().parents[2]

PROGRESS_REPORT = (
    ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_progress_inference_report.json"
)

OUTPUT_PATH = (
    ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_risk_schedule_report.json"
)

VERSION = "NIRMAN-RISK-1.0"


# ============================================================================
# JSON UTILITIES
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
# SCHEDULE DEVIATION
# ============================================================================

def calculate_schedule_deviation(
    actual_progress: float,
    expected_progress: float,
) -> float:

    return round(
        actual_progress
        - expected_progress,
        2,
    )


def calculate_remaining_work(
    current_progress: float,
) -> float:

    return round(
        max(
            0.0,
            100.0 - current_progress,
        ),
        2,
    )


# ============================================================================
# DELAY CALCULATION
# ============================================================================

def estimate_delay_days(
    actual_progress: float,
    expected_progress: float,
    velocity: float,
) -> float:

    deviation = (
        expected_progress
        - actual_progress
    )

    if deviation <= 0:

        return 0.0

    if velocity <= 0:

        return 999.0

    return round(
        deviation / velocity,
        2,
    )


# ============================================================================
# RISK ENGINE
# ============================================================================

def calculate_risk_score(
    schedule_deviation: float,
    velocity: float,
    current_progress: float,
) -> float:

    """
    Produces an explainable 0-100 risk score.

    Higher score = greater schedule risk.
    """

    score = 0.0

    # ----------------------------------------------------------------------
    # Schedule deviation
    # ----------------------------------------------------------------------

    if schedule_deviation < 0:

        score += min(
            50.0,
            abs(schedule_deviation) * 3.0,
        )

    # ----------------------------------------------------------------------
    # Progress velocity
    # ----------------------------------------------------------------------

    if velocity <= 0:

        score += 35.0

    elif velocity < 0.5:

        score += 25.0

    elif velocity < 1.0:

        score += 12.0

    # ----------------------------------------------------------------------
    # Low completion
    # ----------------------------------------------------------------------

    if current_progress < 25:

        score += 10.0

    elif current_progress < 50:

        score += 5.0

    return round(
        clamp(
            score,
            0.0,
            100.0,
        ),
        2,
    )


def risk_level(
    score: float,
) -> str:

    if score >= 70:

        return "CRITICAL"

    if score >= 45:

        return "HIGH"

    if score >= 20:

        return "MEDIUM"

    return "LOW"


# ============================================================================
# EXPLAINABILITY
# ============================================================================

def generate_risk_reasons(
    schedule_deviation: float,
    velocity: float,
    current_progress: float,
) -> list[str]:

    reasons = []

    if schedule_deviation <= -15:

        reasons.append(
            "Actual progress is significantly below "
            "the expected schedule."
        )

    elif schedule_deviation < 0:

        reasons.append(
            "Actual progress is below the expected schedule."
        )

    if velocity <= 0:

        reasons.append(
            "No positive progress velocity was detected."
        )

    elif velocity < 0.5:

        reasons.append(
            "Progress velocity is very low."
        )

    elif velocity < 1.0:

        reasons.append(
            "Progress velocity is below the preferred threshold."
        )

    if current_progress < 25:

        reasons.append(
            "The activity is still at an early completion stage."
        )

    if not reasons:

        reasons.append(
            "Current progress trajectory does not indicate "
            "a significant schedule risk."
        )

    return reasons


# ============================================================================
# OBJECT RISK ANALYSIS
# ============================================================================

def analyze_object(
    inference: Dict[str, Any],
) -> Dict[str, Any]:

    progress = inference.get(
        "progress",
        {},
    )

    forecast = inference.get(
        "forecast",
        {},
    )

    current_progress = float(
        progress.get(
            "completion_t2",
            0.0,
        )
    )

    velocity = float(
        progress.get(
            "velocity_percent_per_day",
            0.0,
        )
    )

    # ----------------------------------------------------------------------
    # DEMO expected-progress trajectory
    #
    # In the real system this will come from:
    #
    # BIM schedule / Primavera / MS Project / 4D schedule
    #
    # For now we use a clearly documented demo value.
    # ----------------------------------------------------------------------

    expected_progress = 68.0

    deviation = calculate_schedule_deviation(
        current_progress,
        expected_progress,
    )

    remaining = calculate_remaining_work(
        current_progress,
    )

    delay_days = estimate_delay_days(
        current_progress,
        expected_progress,
        velocity,
    )

    score = calculate_risk_score(
        deviation,
        velocity,
        current_progress,
    )

    level = risk_level(
        score,
    )

    reasons = generate_risk_reasons(
        deviation,
        velocity,
        current_progress,
    )

    return {

        "bim_global_id":
            inference.get(
                "bim_global_id"
            ),

        "name":
            inference.get(
                "name",
                "",
            ),

        "discipline":
            inference.get(
                "discipline",
                "UNKNOWN",
            ),

        "current_progress_percent":
            current_progress,

        "expected_progress_percent":
            expected_progress,

        "schedule_deviation_percent":
            deviation,

        "remaining_work_percent":
            remaining,

        "progress_velocity_percent_per_day":
            velocity,

        "estimated_delay_days":
            delay_days,

        "risk_score":
            score,

        "risk_level":
            level,

        "risk_reasons":
            reasons,

        "projected_completion_date":
            forecast.get(
                "projected_completion_date"
            ),

        "model_status":
            "DEMO_RISK_ENGINE",
    }


# ============================================================================
# MAIN
# ============================================================================

def run() -> None:

    print("=" * 78)
    print(
        "NIRMAN RISK & SCHEDULE INTELLIGENCE ENGINE"
    )
    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    print()
    print(
        "Loading NIRMAN inference report..."
    )

    report = load_json(
        PROGRESS_REPORT
    )

    inference = report.get(
        "inference"
    )

    if not inference:

        raise ValueError(
            "No inference result found."
        )

    print(
        "✓ Inference result loaded"
    )

    print()
    print(
        "Running schedule-risk analysis..."
    )

    analysis = analyze_object(
        inference
    )

    output = {

        "nirman_version":
            VERSION,

        "generated_at":
            datetime.now().isoformat(),

        "dataset_status":
            "DEMO_ONLY",

        "risk_analysis":
            analysis,

        "risk_methodology": {

            "schedule_deviation":
                "actual_progress - expected_progress",

            "delay_estimation":
                "schedule_gap / progress_velocity",

            "risk_score":
                "weighted combination of schedule deviation, "
                "progress velocity and completion stage",
        },

        "future_data_sources": [

            "Human-verified construction observations",

            "BIM / 4D schedule",

            "Construction-site imagery",

            "Temporal multimodal features",

            "Real project completion history",
        ],

        "warning":
            "Current expected-progress and risk values are "
            "demonstration values and are not validated "
            "construction-site predictions.",
    }

    save_json(
        OUTPUT_PATH,
        output,
    )

    print()
    print("=" * 78)
    print(
        "NIRMAN RISK ANALYSIS"
    )
    print("=" * 78)

    print(
        f"BIM object       : "
        f"{analysis['bim_global_id']}"
    )

    print(
        f"Current progress : "
        f"{analysis['current_progress_percent']:.1f}%"
    )

    print(
        f"Expected progress: "
        f"{analysis['expected_progress_percent']:.1f}%"
    )

    print(
        f"Schedule deviation: "
        f"{analysis['schedule_deviation_percent']:+.1f}%"
    )

    print(
        f"Remaining work   : "
        f"{analysis['remaining_work_percent']:.1f}%"
    )

    print(
        f"Velocity         : "
        f"{analysis['progress_velocity_percent_per_day']:.2f}%/day"
    )

    print(
        f"Estimated delay  : "
        f"{analysis['estimated_delay_days']:.1f} days"
    )

    print(
        f"Risk score       : "
        f"{analysis['risk_score']:.1f}/100"
    )

    print(
        f"Risk level       : "
        f"{analysis['risk_level']}"
    )

    print()
    print(
        "WHY?"
    )

    for reason in analysis[
        "risk_reasons"
    ]:

        print(
            f"  • {reason}"
        )

    print()
    print(
        "MODEL STATUS: DEMO_RISK_ENGINE"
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
