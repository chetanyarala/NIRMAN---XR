from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List


def safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


# =============================================================================
# NIRMAN RECOVERY & DECISION INTELLIGENCE ENGINE
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCHEDULE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_schedule_intelligence_report.json"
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
    / "nirman_recovery_intelligence_report.json"
)

VERSION = "NIRMAN-RECOVERY-1.0"


# =============================================================================
# FILE UTILITIES
# =============================================================================

def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}"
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


# =============================================================================
# PRIORITY ENGINE
# =============================================================================

def calculate_priority(
    task: Dict[str, Any]
) -> Dict[str, Any]:

    deviation = safe_float(
        task.get(
            "schedule_deviation",
            0.0
        )
    )

    confidence = safe_float(
        task.get(
            "confidence",
            0.0
        )
    )

    evidence = safe_float(
        task.get(
            "evidence_coverage",
            0.0
        )
    )

    predecessors = task.get(
        "predecessors",
        []
    )

    # -------------------------------------------------------------------------
    # Severity
    # -------------------------------------------------------------------------

    if deviation <= -30:
        severity = "CRITICAL"
        severity_score = 100.0

    elif deviation <= -15:
        severity = "HIGH"
        severity_score = 80.0

    elif deviation < -5:
        severity = "MEDIUM"
        severity_score = 60.0

    elif deviation < 5:
        severity = "LOW"
        severity_score = 30.0

    else:
        severity = "AHEAD"
        severity_score = 0.0

    # -------------------------------------------------------------------------
    # Dependency contribution
    # -------------------------------------------------------------------------

    dependency_score = min(
        len(predecessors) * 10.0,
        30.0
    )

    # -------------------------------------------------------------------------
    # Priority
    #
    # We deliberately keep this interpretable.
    # This is decision logic, not a fabricated ML prediction.
    # -------------------------------------------------------------------------

    priority_score = (
        severity_score * 0.75
        + dependency_score * 0.25
    )

    priority_score = round(
        min(priority_score, 100.0),
        2
    )

    # -------------------------------------------------------------------------
    # Confidence-adjusted priority
    # -------------------------------------------------------------------------

    confidence_factor = (
        0.5
        + 0.5 * confidence
    )

    confidence_adjusted_score = round(
        priority_score * confidence_factor,
        2
    )

    return {
        "severity": severity,
        "severity_score": severity_score,
        "dependency_score": dependency_score,
        "priority_score": priority_score,
        "confidence": confidence,
        "evidence_coverage": evidence,
        "confidence_adjusted_priority":
            confidence_adjusted_score
    }


# =============================================================================
# RECOVERY ACTION ENGINE
# =============================================================================

def recovery_actions(
    task: Dict[str, Any],
    priority: Dict[str, Any]
) -> List[str]:

    severity = priority["severity"]

    actions: List[str] = []

    task_name = task.get(
        "task_name",
        "Unknown task"
    )

    if severity == "CRITICAL":

        actions.extend([
            f"Immediate management review for {task_name}.",
            "Identify the primary production bottleneck.",
            "Evaluate additional manpower or equipment.",
            "Re-sequence dependent activities where possible.",
            "Increase progress monitoring frequency."
        ])

    elif severity == "HIGH":

        actions.extend([
            f"Prioritize recovery planning for {task_name}.",
            "Review available resources.",
            "Check predecessor and dependency constraints.",
            "Increase monitoring frequency."
        ])

    elif severity == "MEDIUM":

        actions.extend([
            f"Monitor {task_name} closely.",
            "Review causes of schedule deviation.",
            "Prepare corrective action if deviation increases."
        ])

    elif severity == "LOW":

        actions.extend([
            f"Continue normal monitoring of {task_name}."
        ])

    else:

        actions.extend([
            f"{task_name} is ahead of the planned schedule.",
            "Maintain current execution conditions."
        ])

    return actions


# =============================================================================
# RECOVERY ESTIMATE
# =============================================================================

def estimate_recovery(
    task: Dict[str, Any]
) -> Dict[str, Any]:

    deviation = safe_float(
        task.get(
            "schedule_deviation",
            0.0
        )
    )

    actual = safe_float(
        task.get(
            "actual_progress",
            0.0
        )
    )

    expected = safe_float(
        task.get(
            "expected_progress",
            0.0
        )
    )

    gap = max(
        expected - actual,
        0.0
    )

    # -------------------------------------------------------------------------
    # This is an interpretable planning estimate.
    #
    # We assume a nominal recovery capacity of 5 percentage points
    # per planning interval. This is NOT learned from data.
    # -------------------------------------------------------------------------

    nominal_recovery_rate = 5.0

    if gap <= 0:

        estimated_recovery_intervals = 0.0

    else:

        estimated_recovery_intervals = round(
            gap / nominal_recovery_rate,
            2
        )

    if gap <= 0:
        recovery_status = "NO_RECOVERY_REQUIRED"

    elif gap <= 5:
        recovery_status = "MINOR_RECOVERY"

    elif gap <= 20:
        recovery_status = "MODERATE_RECOVERY"

    else:
        recovery_status = "MAJOR_RECOVERY"

    return {
        "schedule_gap_percent": round(
            gap,
            2
        ),
        "nominal_recovery_rate_percent":
            nominal_recovery_rate,
        "estimated_recovery_intervals":
            estimated_recovery_intervals,
        "recovery_status":
            recovery_status
    }


# =============================================================================
# DEPENDENCY IMPACT
# =============================================================================

def dependency_impact(
    task: Dict[str, Any],
    all_tasks: List[Dict[str, Any]]
) -> Dict[str, Any]:

    task_id = task.get(
        "task_id"
    )

    downstream = []

    for candidate in all_tasks:

        predecessors = candidate.get(
            "predecessors",
            []
        )

        if task_id in predecessors:

            downstream.append({
                "task_id":
                    candidate.get(
                        "task_id"
                    ),
                "task_name":
                    candidate.get(
                        "task_name"
                    ),
                "status":
                    candidate.get(
                        "status"
                    )
            })

    return {
        "downstream_task_count":
            len(downstream),

        "downstream_tasks":
            downstream,

        "dependency_impact":
            (
                "HIGH"
                if len(downstream) >= 2
                else
                "MEDIUM"
                if len(downstream) == 1
                else
                "LOW"
            )
    }


# =============================================================================
# DECISION ENGINE
# =============================================================================

def generate_decision(
    task: Dict[str, Any],
    priority: Dict[str, Any],
    recovery: Dict[str, Any],
    dependency: Dict[str, Any]
) -> str:

    severity = priority["severity"]

    downstream_count = dependency[
        "downstream_task_count"
    ]

    if severity == "CRITICAL":

        if downstream_count > 0:

            return (
                "URGENT RECOVERY: "
                "stabilize this task before downstream "
                "activities are further affected."
            )

        return (
            "URGENT RECOVERY: "
            "immediate corrective action required."
        )

    if severity == "HIGH":

        if downstream_count > 0:

            return (
                "HIGH PRIORITY: "
                "recover this task and protect "
                "downstream schedule dependencies."
            )

        return (
            "HIGH PRIORITY: "
            "initiate a corrective recovery plan."
        )

    if severity == "MEDIUM":

        return (
            "MONITOR: "
            "track deviation and prepare corrective "
            "action if the gap widens."
        )

    if severity == "LOW":

        return (
            "NORMAL MONITORING: "
            "no immediate recovery intervention required."
        )

    return (
        "AHEAD OF SCHEDULE: "
        "maintain current execution conditions."
    )


# =============================================================================
# GLOBAL RECOVERY STRATEGY
# =============================================================================

def generate_global_strategy(
    results: List[Dict[str, Any]]
) -> Dict[str, Any]:

    critical = [
        r for r in results
        if r["priority"]["severity"] == "CRITICAL"
    ]

    high = [
        r for r in results
        if r["priority"]["severity"] == "HIGH"
    ]

    medium = [
        r for r in results
        if r["priority"]["severity"] == "MEDIUM"
    ]

    ahead = [
        r for r in results
        if r["priority"]["severity"] == "AHEAD"
    ]

    if critical:

        strategy = (
            "CRITICAL RECOVERY MODE: "
            "address critical tasks first, "
            "then protect downstream dependencies."
        )

    elif high:

        strategy = (
            "ACTIVE RECOVERY MODE: "
            "prioritize high-severity tasks and "
            "monitor downstream dependencies."
        )

    elif medium:

        strategy = (
            "CONTROLLED MONITORING MODE: "
            "track medium-risk tasks and intervene "
            "if deviations increase."
        )

    else:

        strategy = (
            "STABLE EXECUTION MODE: "
            "no immediate schedule recovery "
            "intervention is required."
        )

    return {
        "strategy": strategy,
        "critical_tasks": len(critical),
        "high_priority_tasks": len(high),
        "medium_priority_tasks": len(medium),
        "ahead_tasks": len(ahead)
    }


# =============================================================================
# MAIN ENGINE
# =============================================================================

def run() -> None:

    print("=" * 78)
    print(
        "NIRMAN RECOVERY & DECISION INTELLIGENCE ENGINE"
    )
    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    # -------------------------------------------------------------------------
    # Load schedule intelligence
    # -------------------------------------------------------------------------

    print(
        "\nLoading schedule intelligence..."
    )

    schedule = load_json(
        SCHEDULE_PATH
    )

    tasks = schedule.get(
        "tasks",
        []
    )

    print(
        f"✓ Schedule tasks: {len(tasks)}"
    )

    # -------------------------------------------------------------------------
    # Optional risk report
    # -------------------------------------------------------------------------

    risk_report = None

    if RISK_PATH.exists():

        risk_report = load_json(
            RISK_PATH
        )

        print(
            "✓ Risk report loaded"
        )

    # -------------------------------------------------------------------------
    # Process tasks
    # -------------------------------------------------------------------------

    print(
        "\nBuilding recovery decisions..."
    )

    results: List[Dict[str, Any]] = []

    for task in tasks:

        priority = calculate_priority(
            task
        )

        recovery = estimate_recovery(
            task
        )

        dependency = dependency_impact(
            task,
            tasks
        )

        decision = generate_decision(
            task,
            priority,
            recovery,
            dependency
        )

        actions = recovery_actions(
            task,
            priority
        )

        result = {
            "task_id":
                task.get("task_id"),

            "task_name":
                task.get("task_name"),

            "discipline":
                task.get("discipline"),

            "status":
                task.get("status"),

            "expected_progress":
                safe_float(
                    task.get(
                        "expected_progress",
                        0.0
                    )
                ),

            "actual_progress":
                safe_float(
                    task.get(
                        "actual_progress",
                        0.0
                    )
                ),

            "schedule_deviation":
                safe_float(
                    task.get(
                        "schedule_deviation",
                        0.0
                    )
                ),

            "priority":
                priority,

            "recovery":
                recovery,

            "dependency":
                dependency,

            "decision":
                decision,

            "recommended_actions":
                actions
        }

        results.append(
            result
        )

    global_strategy = (
        generate_global_strategy(
            results
        )
    )

    # -------------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------------

    report = {

        "nirman_version":
            VERSION,

        "model_status":
            "RULE_BASED_RECOVERY_DECISION_ENGINE",

        "decision_type":
            "INTERPRETABLE_SCHEDULE_RECOVERY",

        "data_policy": {

            "synthetic_ground_truth_used":
                False,

            "human_ground_truth_modified":
                False,

            "reality_class_used_as_label":
                False,

            "reality_evidence_used_as_label":
                False,

            "model_prediction_used_as_label":
                False,

            "ml_prediction_used_for_recovery":
                False,

            "note":
                (
                    "Recovery decisions are generated from "
                    "schedule deviation, task dependencies, "
                    "progress confidence and interpretable "
                    "planning rules."
                )
        },

        "reference_date":
            schedule.get(
                "reference_date"
            ),

        "project":
            schedule.get(
                "project",
                {}
            ),

        "global_strategy":
            global_strategy,

        "tasks":
            results,

        "risk_input_available":
            risk_report is not None
    }

    save_json(
        OUTPUT_PATH,
        report
    )

    # -------------------------------------------------------------------------
    # Console output
    # -------------------------------------------------------------------------

    print(
        "\n" + "=" * 78
    )

    print(
        "NIRMAN RECOVERY INTELLIGENCE"
    )

    print(
        "=" * 78
    )

    for result in results:

        priority = result["priority"]
        recovery = result["recovery"]
        dependency = result["dependency"]

        print(
            f"\n{result['task_id']} "
            f"{result['task_name']}"
        )

        print(
            f"  Discipline: "
            f"{result['discipline']}"
        )

        print(
            f"  Actual    : "
            f"{result['actual_progress']:.1f}%"
        )

        print(
            f"  Expected  : "
            f"{result['expected_progress']:.1f}%"
        )

        print(
            f"  Deviation : "
            f"{result['schedule_deviation']:+.1f}%"
        )

        print(
            f"  Priority  : "
            f"{priority['severity']}"
        )

        print(
            f"  Score     : "
            f"{priority['confidence_adjusted_priority']:.1f}/100"
        )

        print(
            f"  Recovery  : "
            f"{recovery['recovery_status']}"
        )

        print(
            f"  Downstream: "
            f"{dependency['downstream_task_count']}"
        )

        print(
            f"  Decision  : "
            f"{result['decision']}"
        )

        print(
            "  Actions:"
        )

        for action in result[
            "recommended_actions"
        ]:

            print(
                f"    • {action}"
            )

    print(
        "\n" + "=" * 78
    )

    print(
        "GLOBAL STRATEGY"
    )

    print(
        f"  {global_strategy['strategy']}"
    )

    print(
        f"  Critical tasks : "
        f"{global_strategy['critical_tasks']}"
    )

    print(
        f"  High priority  : "
        f"{global_strategy['high_priority_tasks']}"
    )

    print(
        f"  Medium priority: "
        f"{global_strategy['medium_priority_tasks']}"
    )

    print(
        f"  Ahead tasks    : "
        f"{global_strategy['ahead_tasks']}"
    )

    print(
        "\nMODEL STATUS:"
    )

    print(
        "  RULE_BASED_RECOVERY_DECISION_ENGINE"
    )

    print(
        "\nDATA POLICY:"
    )

    print(
        "  ✓ Schedule deviation used"
    )

    print(
        "  ✓ Discipline-aware progress used"
    )

    print(
        "  ✓ Dependency graph used"
    )

    print(
        "  ✓ Confidence retained"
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


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    try:

        run()

    except KeyboardInterrupt:

        print(
            "\nRecovery analysis cancelled."
        )

    except Exception as exc:

        print(
            "\nERROR:"
        )

        print(
            f"  {type(exc).__name__}: {exc}"
        )

        raise
