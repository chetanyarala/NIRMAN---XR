from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional


# ============================================================================
# NIRMAN SCHEDULE INTELLIGENCE ENGINE
# ============================================================================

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

QUANTITY_PROGRESS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "quantity_weighted_progress.json"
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

VERSION = "NIRMAN-SCHEDULE-2.0"


# ============================================================================
# BASIC UTILITIES
# ============================================================================

def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(
    path: Path,
    data: Dict[str, Any]
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )


def parse_date(value: str) -> date:
    return date.fromisoformat(value)


# ============================================================================
# PLANNED PROGRESS
# ============================================================================

def planned_progress(
    planned_start: str,
    planned_end: str,
    reference_date: date,
) -> float:

    start = parse_date(planned_start)
    end = parse_date(planned_end)

    total_days = (
        end - start
    ).days

    if total_days <= 0:
        return 100.0

    elapsed_days = (
        reference_date - start
    ).days

    if elapsed_days <= 0:
        return 0.0

    if elapsed_days >= total_days:
        return 100.0

    return round(
        (
            elapsed_days
            / total_days
        ) * 100.0,
        2
    )


# ============================================================================
# TASK STATUS
# ============================================================================

def calculate_task_status(
    task: Dict[str, Any],
    actual_progress: float,
    reference_date: date,
) -> Dict[str, Any]:

    expected = planned_progress(
        task["planned_start"],
        task["planned_end"],
        reference_date
    )

    deviation = round(
        actual_progress - expected,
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
        "task_id":
            task["task_id"],

        "task_name":
            task["name"],

        "discipline":
            task["discipline"],

        "planned_start":
            task["planned_start"],

        "planned_end":
            task["planned_end"],

        "expected_progress":
            expected,

        "actual_progress":
            round(actual_progress, 2),

        "schedule_deviation":
            deviation,

        "status":
            status,

        "predecessors":
            task.get(
                "predecessors",
                []
            )
    }


# ============================================================================
# DISCIPLINE PROGRESS
# ============================================================================

def normalize_discipline(
    value: Any
) -> str:

    if value is None:
        return ""

    return str(value).strip().upper()


def get_discipline_progress(
    discipline_progress: Dict[str, Any],
    discipline: str
) -> Optional[Dict[str, Any]]:

    normalized = normalize_discipline(
        discipline
    )

    for key, value in discipline_progress.items():

        if normalize_discipline(key) == normalized:

            if isinstance(value, dict):
                return value

    return None


# ============================================================================
# DEPENDENCY ANALYSIS
# ============================================================================

def dependency_analysis(
    task_results: List[Dict[str, Any]],
    tasks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    task_map = {
        task["task_id"]: task
        for task in task_results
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

            predecessor_result = (
                task_map.get(
                    predecessor
                )
            )

            if predecessor_result is None:
                continue

            predecessor_status = (
                predecessor_result.get(
                    "status"
                )
            )

            current_status = (
                current.get(
                    "status"
                )
            )

            # A delayed predecessor creates a dependency risk
            # only when the current task is not already ahead.
            if (
                predecessor_status == "DELAYED"
                and current_status
                not in {
                    "AHEAD",
                    "ON_TRACK"
                }
            ):

                blocked_by.append(
                    {
                        "task_id":
                            predecessor,

                        "status":
                            predecessor_status,

                        "schedule_deviation":
                            predecessor_result.get(
                                "schedule_deviation"
                            )
                    }
                )

        results.append(
            {
                "task_id":
                    task["task_id"],

                "blocked":
                    len(blocked_by) > 0,

                "blocked_by":
                    blocked_by
            }
        )

    return results


# ============================================================================
# RECOMMENDATIONS
# ============================================================================

def generate_recommendations(
    task_results: List[Dict[str, Any]],
    dependencies: List[Dict[str, Any]],
) -> List[str]:

    recommendations = []

    delayed = [
        task
        for task in task_results
        if task.get("status") == "DELAYED"
    ]

    at_risk = [
        task
        for task in task_results
        if task.get("status") == "AT_RISK"
    ]

    unavailable = [
        task
        for task in task_results
        if task.get("status") == "DATA_UNAVAILABLE"
    ]

    blocked = [
        dependency
        for dependency in dependencies
        if dependency.get("blocked")
    ]

    for task in delayed:

        recommendations.append(
            f"Immediate schedule review required "
            f"for {task['task_name']}."
        )

    for task in at_risk:

        recommendations.append(
            f"Increase monitoring frequency "
            f"for {task['task_name']}."
        )

    for task in unavailable:

        recommendations.append(
            f"Progress data unavailable for "
            f"{task['task_name']}."
        )

    for dependency in blocked:

        for predecessor in dependency.get(
            "blocked_by",
            []
        ):

            recommendations.append(
                f"{dependency['task_id']} dependency "
                f"risk caused by delayed "
                f"{predecessor['task_id']}."
            )

    if not recommendations:

        recommendations.append(
            "No schedule intervention required "
            "based on current inputs."
        )

    return recommendations


# ============================================================================
# MAIN ENGINE
# ============================================================================

def run() -> None:

    print("=" * 78)
    print(
        "NIRMAN SCHEDULE INTELLIGENCE ENGINE"
    )
    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    # ------------------------------------------------------------------------
    # LOAD CONFIGURATION
    # ------------------------------------------------------------------------

    print(
        "\nLoading schedule configuration..."
    )

    config = load_json(
        CONFIG_PATH
    )

    tasks = config.get(
        "tasks",
        []
    )

    print(
        f"✓ Schedule tasks: {len(tasks)}"
    )

    # ------------------------------------------------------------------------
    # LOAD INFERENCE REPORT
    # ------------------------------------------------------------------------

    print(
        "\nLoading NIRMAN inference..."
    )

    inference = load_json(
        INFERENCE_PATH
    )

    inference_data = inference.get(
        "inference",
        {}
    )

    # ------------------------------------------------------------------------
    # REFERENCE DATE
    # ------------------------------------------------------------------------

    observation_window = (
        inference_data.get(
            "observation_window",
            {}
        )
    )

    reference_date_raw = (
        observation_window.get(
            "t2"
        )
    )

    if reference_date_raw:

        reference_date = parse_date(
            reference_date_raw
        )

    else:

        reference_date = date.today()

    print(
        f"✓ Reference date: "
        f"{reference_date.isoformat()}"
    )

    # ------------------------------------------------------------------------
    # LOAD QUANTITY-WEIGHTED PROGRESS
    # ------------------------------------------------------------------------

    print(
        "\nLoading quantity-weighted progress..."
    )

    quantity_data = load_json(
        QUANTITY_PROGRESS_PATH
    )

    discipline_progress = (
        quantity_data.get(
            "discipline_progress",
            {}
        )
    )

    project_progress = (
        quantity_data.get(
            "project_progress",
            {}
        )
    )

    project_completion = float(
        project_progress.get(
            "completion_percent",
            0.0
        )
    )

    print(
        f"✓ Project progress: "
        f"{project_completion:.2f}%"
    )

    print(
        "✓ Task progress source: "
        "QUANTITY_WEIGHTED_DISCIPLINE_PROGRESS"
    )

    # ------------------------------------------------------------------------
    # BUILD TASK RESULTS
    # ------------------------------------------------------------------------

    print(
        "\nCalculating task status..."
    )

    task_results = []

    for task in tasks:

        discipline = normalize_discipline(
            task.get(
                "discipline",
                ""
            )
        )

        discipline_data = (
            get_discipline_progress(
                discipline_progress,
                discipline
            )
        )

        expected = planned_progress(
            task["planned_start"],
            task["planned_end"],
            reference_date
        )

        # ------------------------------------------------------------
        # No discipline progress available
        # ------------------------------------------------------------

        if discipline_data is None:

            result = {
                "task_id":
                    task["task_id"],

                "task_name":
                    task["name"],

                "discipline":
                    discipline,

                "planned_start":
                    task["planned_start"],

                "planned_end":
                    task["planned_end"],

                "expected_progress":
                    expected,

                "actual_progress":
                    None,

                "schedule_deviation":
                    None,

                "status":
                    "DATA_UNAVAILABLE",

                "predecessors":
                    task.get(
                        "predecessors",
                        []
                    ),

                "progress_source":
                    "NO_DISCIPLINE_PROGRESS_AVAILABLE"
            }

        # ------------------------------------------------------------
        # Discipline progress available
        # ------------------------------------------------------------

        else:

            actual_progress = float(
                discipline_data.get(
                    "completion_percent",
                    0.0
                )
            )

            result = calculate_task_status(
                task,
                actual_progress,
                reference_date
            )

            result["progress_source"] = (
                "QUANTITY_WEIGHTED_DISCIPLINE_PROGRESS"
            )

            result["progress_confidence"] = (
                discipline_data.get(
                    "confidence"
                )
            )

            result["evidence_coverage"] = (
                discipline_data.get(
                    "evidence_coverage"
                )
            )

            result["object_count"] = (
                discipline_data.get(
                    "object_count"
                )
            )

            result["expected_quantity"] = (
                discipline_data.get(
                    "expected_quantity"
                )
            )

            result["completed_equivalent_quantity"] = (
                discipline_data.get(
                    "completed_equivalent_quantity"
                )
            )

            result["status_counts"] = (
                discipline_data.get(
                    "status_counts",
                    {}
                )
            )

        task_results.append(
            result
        )

    # ------------------------------------------------------------------------
    # DEPENDENCY ANALYSIS
    # ------------------------------------------------------------------------

    dependencies = dependency_analysis(
        task_results,
        tasks
    )

    # ------------------------------------------------------------------------
    # RECOMMENDATIONS
    # ------------------------------------------------------------------------

    recommendations = (
        generate_recommendations(
            task_results,
            dependencies
        )
    )

    # ------------------------------------------------------------------------
    # OPTIONAL RISK REPORT
    # ------------------------------------------------------------------------

    risk = None

    if RISK_PATH.exists():

        try:

            risk = load_json(
                RISK_PATH
            )

        except Exception:

            risk = None

    # ------------------------------------------------------------------------
    # REPORT
    # ------------------------------------------------------------------------

    report = {

        "nirman_version":
            VERSION,

        "generated_at":
            __import__(
                "datetime"
            ).datetime.now().isoformat(),

        "model_status":
            "DISCIPLINE_AWARE_SCHEDULE_INTELLIGENCE",

        "data_policy": {

            "schedule_source":
                "EXTERNAL_SCHEDULE_CONFIGURATION",

            "progress_source":
                "QUANTITY_WEIGHTED_DISCIPLINE_PROGRESS",

            "bim_schedule_fields_available":
                False,

            "quantity_weighted_progress_used":
                True,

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

        "project":
            config.get(
                "project",
                {}
            ),

        "reference_date":
            reference_date.isoformat(),

        "project_progress":
            project_completion,

        "task_count":
            len(task_results),

        "tasks":
            task_results,

        "dependencies":
            dependencies,

        "recommendations":
            recommendations,

        "risk_report_available":
            risk is not None,

        "source_files": {

            "schedule_configuration":
                str(
                    CONFIG_PATH
                ),

            "quantity_weighted_progress":
                str(
                    QUANTITY_PROGRESS_PATH
                ),

            "inference_report":
                str(
                    INFERENCE_PATH
                )
        },

        "limitations": [

            "Task progress is derived from "
            "quantity-weighted discipline progress.",

            "Schedule configuration is externally "
            "provided and is not extracted from a "
            "construction scheduling system.",

            "Quantity-weighted progress is not "
            "equivalent to human-verified construction "
            "ground truth.",

            "No reality class is used as a schedule label.",

            "No reality evidence score is used as a label.",

            "No model prediction is used as a label."
        ]
    }

    save_json(
        OUTPUT_PATH,
        report
    )

    # ------------------------------------------------------------------------
    # TERMINAL OUTPUT
    # ------------------------------------------------------------------------

    print(
        "\n" + "=" * 78
    )

    print(
        "NIRMAN SCHEDULE INTELLIGENCE"
    )

    print(
        "=" * 78
    )

    for result in task_results:

        print(
            f"\n{result['task_id']} "
            f"{result['task_name']}"
        )

        print(
            f"  Discipline: "
            f"{result['discipline']}"
        )

        print(
            f"  Expected : "
            f"{result['expected_progress']:.1f}%"
        )

        if result["actual_progress"] is None:

            print(
                "  Actual   : "
                "DATA UNAVAILABLE"
            )

            print(
                "  Deviation: DATA UNAVAILABLE"
            )

        else:

            print(
                f"  Actual   : "
                f"{result['actual_progress']:.1f}%"
            )

            sign = (
                "+"
                if result["schedule_deviation"] >= 0
                else ""
            )

            print(
                f"  Deviation: "
                f"{sign}"
                f"{result['schedule_deviation']:.1f}%"
            )

        print(
            f"  Status   : "
            f"{result['status']}"
        )

        if (
            result.get(
                "progress_confidence"
            ) is not None
        ):

            print(
                f"  Confidence: "
                f"{float(result['progress_confidence']):.3f}"
            )

        if (
            result.get(
                "evidence_coverage"
            ) is not None
        ):

            print(
                f"  Evidence coverage: "
                f"{float(result['evidence_coverage']):.3f}"
            )

    print(
        "\nRECOMMENDATIONS"
    )

    for recommendation in recommendations:

        print(
            f"  • {recommendation}"
        )

    print(
        "\nMODEL STATUS:"
    )

    print(
        "  DISCIPLINE_AWARE_SCHEDULE_INTELLIGENCE"
    )

    print(
        "\nDATA POLICY:"
    )

    print(
        "  ✓ Discipline-specific progress used"
    )

    print(
        "  ✓ Quantity-weighted progress used"
    )

    print(
        "  ✓ Synthetic ground truth excluded"
    )

    print(
        "  ✓ Reality class excluded as label"
    )

    print(
        "  ✓ Reality evidence excluded as label"
    )

    print(
        "  ✓ Model prediction excluded as label"
    )

    print(
        "\nOUTPUT:"
    )

    print(
        OUTPUT_PATH
    )

    print(
        "=" * 78
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":

    try:

        run()

    except KeyboardInterrupt:

        print(
            "\nSchedule analysis cancelled."
        )

    except Exception as exc:

        print(
            "\nERROR:"
        )

        print(
            f"  {type(exc).__name__}: {exc}"
        )

        raise
