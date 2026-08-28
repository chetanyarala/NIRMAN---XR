from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    PROJECT_ROOT
    / "data"
    / "config"
    / "nirman_schedule_config.json"
)

INFERENCE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_progress_inference_report.json"
)

RISK_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_risk_schedule_report.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_schedule_intelligence_report.json"
)

VERSION = "NIRMAN-SCHEDULE-1.0"


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )


def parse_date(value: str) -> date:
    return date.fromisoformat(value)


def planned_progress(
    planned_start: str,
    planned_end: str,
    reference_date: date,
) -> float:
    start = parse_date(planned_start)
    end = parse_date(planned_end)

    total_days = (end - start).days

    if total_days <= 0:
        return 100.0

    elapsed_days = (reference_date - start).days

    if elapsed_days <= 0:
        return 0.0

    if elapsed_days >= total_days:
        return 100.0

    return round(
        (elapsed_days / total_days) * 100.0,
        2
    )


def calculate_task_status(
    task: Dict[str, Any],
    current_progress: float,
    reference_date: date,
) -> Dict[str, Any]:

    expected = planned_progress(
        task["planned_start"],
        task["planned_end"],
        reference_date
    )

    deviation = round(
        current_progress - expected,
        2
    )

    if deviation >= 5:
        status = "AHEAD"
    elif deviation >= -5:
        status = "ON_TRACK"
    elif deviation >= -15:
        status = "AT_RISK"
    else:
        status = "DELAYED"

    return {
        "task_id": task["task_id"],
        "task_name": task["name"],
        "discipline": task["discipline"],
        "planned_start": task["planned_start"],
        "planned_end": task["planned_end"],
        "expected_progress": expected,
        "actual_progress": current_progress,
        "schedule_deviation": deviation,
        "status": status,
        "predecessors": task.get(
            "predecessors",
            []
        )
    }


def dependency_analysis(
    task_results: List[Dict[str, Any]],
    tasks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    task_map = {
        t["task_id"]: t
        for t in task_results
    }

    results = []

    for task in tasks:

        current = task_map.get(
            task["task_id"]
        )

        if current is None:
            continue

        predecessors = task.get(
            "predecessors",
            []
        )

        blocked_by = []

        for predecessor in predecessors:

            pred_result = task_map.get(
                predecessor
            )

            if pred_result is None:
                continue

            if pred_result["status"] in {
                "AT_RISK",
                "DELAYED"
            }:

                blocked_by.append({
                    "task_id": predecessor,
                    "status": pred_result["status"],
                    "schedule_deviation":
                        pred_result["schedule_deviation"]
                })

        results.append({
            "task_id": task["task_id"],
            "blocked": len(blocked_by) > 0,
            "blocked_by": blocked_by
        })

    return results


def generate_recommendations(
    task_results: List[Dict[str, Any]],
    dependencies: List[Dict[str, Any]],
) -> List[str]:

    recommendations = []

    delayed = [
        t for t in task_results
        if t["status"] == "DELAYED"
    ]

    at_risk = [
        t for t in task_results
        if t["status"] == "AT_RISK"
    ]

    blocked = [
        d for d in dependencies
        if d["blocked"]
    ]

    for task in delayed:
        recommendations.append(
            f"Immediate review required for "
            f"{task['task_name']}."
        )

    for task in at_risk:
        recommendations.append(
            f"Increase monitoring frequency for "
            f"{task['task_name']}."
        )

    for dependency in blocked:
        recommendations.append(
            f"Dependency risk detected for "
            f"{dependency['task_id']}."
        )

    if not recommendations:
        recommendations.append(
            "No schedule intervention required "
            "based on current inputs."
        )

    return recommendations


def run() -> None:

    print("=" * 78)
    print(
        "NIRMAN SCHEDULE INTELLIGENCE ENGINE"
    )
    print("=" * 78)

    print(f"VERSION: {VERSION}")

    print("\nLoading schedule configuration...")

    config = load_json(CONFIG_PATH)

    tasks = config.get(
        "tasks",
        []
    )

    print(
        f"✓ Schedule tasks: {len(tasks)}"
    )

    print(
        "\nLoading NIRMAN inference..."
    )

    inference = load_json(
        INFERENCE_PATH
    )

    # NIRMAN inference stores progress inside:
    # inference -> progress -> completion_t2
    #
    # Fall back to the legacy top-level field if present.
    inference_body = inference.get(
        "inference",
        {}
    )

    progress_data = inference_body.get(
        "progress",
        {}
    )

    current_progress_raw = (
        progress_data.get("completion_t2")
        if progress_data.get("completion_t2") is not None
        else inference.get("current_progress", 0.0)
    )

    current_progress = float(
        current_progress_raw
    )

    inference_date_raw = (
        inference_body.get("observation_window", {}).get("t2")
        or inference.get("observation_date")
        or inference.get("date")
    )

    if inference_date_raw:
        reference_date = parse_date(
            inference_date_raw
        )
    else:
        reference_date = date.today()

    print(
        f"✓ Current progress: "
        f"{current_progress:.1f}%"
    )

    print(
        f"✓ Reference date: "
        f"{reference_date.isoformat()}"
    )

    print("\nCalculating task status...")

    task_results = []

    for task in tasks:

        result = calculate_task_status(
            task,
            current_progress,
            reference_date
        )

        task_results.append(result)

    dependencies = dependency_analysis(
        task_results,
        tasks
    )

    recommendations = (
        generate_recommendations(
            task_results,
            dependencies
        )
    )

    risk = None

    if RISK_PATH.exists():
        risk = load_json(RISK_PATH)

    report = {
        "nirman_version": VERSION,

        "model_status": (
            "DEMO_SCHEDULE_INTELLIGENCE"
        ),

        "data_policy": {
            "schedule_source":
                "EXTERNAL_SCHEDULE_CONFIGURATION",
            "bim_schedule_fields_available":
                False,
            "synthetic_ground_truth_used":
                False,
            "human_ground_truth_modified":
                False,
            "reality_class_used_as_schedule_label":
                False,
            "reality_evidence_used_as_schedule_label":
                False,
            "model_prediction_used_as_label":
                False
        },

        "project": config.get(
            "project",
            {}
        ),

        "reference_date":
            reference_date.isoformat(),

        "current_progress":
            current_progress,

        "task_count":
            len(task_results),

        "tasks":
            task_results,

        "dependency_analysis":
            dependencies,

        "recommendations":
            recommendations,

        "risk_engine_input":
            risk
    }

    save_json(
        OUTPUT_PATH,
        report
    )

    print("\n" + "=" * 78)
    print(
        "NIRMAN SCHEDULE INTELLIGENCE"
    )
    print("=" * 78)

    for task in task_results:

        print(
            f"\n{task['task_id']} "
            f"{task['task_name']}"
        )

        print(
            f"  Expected : "
            f"{task['expected_progress']:.1f}%"
        )

        print(
            f"  Actual   : "
            f"{task['actual_progress']:.1f}%"
        )

        print(
            f"  Deviation: "
            f"{task['schedule_deviation']:+.1f}%"
        )

        print(
            f"  Status   : "
            f"{task['status']}"
        )

    print("\nRECOMMENDATIONS")

    for recommendation in recommendations:
        print(
            f"  • {recommendation}"
        )

    print("\nMODEL STATUS:")
    print(
        "  DEMO_SCHEDULE_INTELLIGENCE"
    )

    print("\nOUTPUT:")
    print(OUTPUT_PATH)

    print("=" * 78)


if __name__ == "__main__":
    run()
