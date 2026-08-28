from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


# ============================================================
# NIRMAN DECISION & EXPLAINABILITY ENGINE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROGRESS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "quantity_weighted_progress.json"
)

SCHEDULE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_schedule_intelligence_report.json"
)

RECOVERY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_recovery_intelligence_report.json"
)

OPTIMIZATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_constrained_optimization_report.json"
)

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_scenario_simulation_report.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_decision_report.json"
)

VERSION = "NIRMAN-DECISION-1.0"


# ============================================================
# UTILITIES
# ============================================================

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


def safe_float(
    value: Any,
    default: float = 0.0
) -> float:

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ============================================================
# PROGRESS EXTRACTION
# ============================================================

def extract_project_progress(
    progress: Dict[str, Any]
) -> Dict[str, Any]:

    project = progress.get(
        "project_progress",
        {}
    )

    return {
        "completion_percent":
            safe_float(
                project.get(
                    "completion_percent"
                )
            ),

        "confidence":
            safe_float(
                project.get(
                    "confidence"
                )
            ),

        "evidence_coverage":
            safe_float(
                project.get(
                    "evidence_coverage"
                )
            ),

        "object_count":
            int(
                safe_float(
                    project.get(
                        "object_count"
                    )
                )
            ),

        "baseline_object_count":
            int(
                safe_float(
                    project.get(
                        "baseline_object_count"
                    )
                )
            )
    }


# ============================================================
# SCHEDULE ANALYSIS
# ============================================================

def extract_schedule(
    schedule: Dict[str, Any]
) -> Dict[str, Any]:

    tasks = schedule.get(
        "tasks",
        []
    )

    delayed = []
    at_risk = []
    ahead = []

    for task in tasks:

        status = task.get(
            "status",
            "UNKNOWN"
        )

        if status == "DELAYED":
            delayed.append(task)

        elif status == "AT_RISK":
            at_risk.append(task)

        elif status == "AHEAD":
            ahead.append(task)

    return {
        "tasks": tasks,
        "delayed": delayed,
        "at_risk": at_risk,
        "ahead": ahead
    }


# ============================================================
# BOTTLENECK DETECTION
# ============================================================

def identify_bottleneck(
    schedule_data: Dict[str, Any]
) -> Dict[str, Any]:

    delayed = schedule_data["delayed"]

    if not delayed:

        return {
            "exists": False,
            "task_id": None,
            "task_name": None,
            "discipline": None,
            "schedule_gap": 0.0
        }

    bottleneck = min(
        delayed,
        key=lambda task:
            safe_float(
                task.get(
                    "schedule_deviation"
                ),
                0.0
            )
    )

    return {
        "exists": True,
        "task_id":
            bottleneck.get(
                "task_id"
            ),
        "task_name":
            bottleneck.get(
                "task_name"
            ),
        "discipline":
            bottleneck.get(
                "discipline"
            ),
        "schedule_gap":
            abs(
                safe_float(
                    bottleneck.get(
                        "schedule_deviation"
                    )
                )
            )
    }


# ============================================================
# DOWNSTREAM IMPACT
# ============================================================

def calculate_downstream_impact(
    recovery: Dict[str, Any]
) -> List[Dict[str, Any]]:

    impact = []

    for task in recovery.get(
        "tasks",
        []
    ):

        dependency = task.get(
            "dependency",
            {}
        )

        downstream_tasks = dependency.get(
            "downstream_tasks",
            []
        )

        if downstream_tasks:

            impact.append({
                "task_id":
                    task.get(
                        "task_id"
                    ),

                "task_name":
                    task.get(
                        "task_name"
                    ),

                "downstream_count":
                    len(
                        downstream_tasks
                    ),

                "downstream_tasks":
                    downstream_tasks,

                "dependency_impact":
                    dependency.get(
                        "dependency_impact",
                        "UNKNOWN"
                    )
            })

    return impact


# ============================================================
# RECOVERY SUMMARY
# ============================================================

def extract_recovery(
    recovery: Dict[str, Any]
) -> Dict[str, Any]:

    tasks = recovery.get(
        "tasks",
        []
    )

    critical = []
    high = []
    medium = []
    ahead = []

    for task in tasks:

        priority = task.get(
            "priority",
            {}
        )

        severity = priority.get(
            "severity",
            "UNKNOWN"
        )

        if severity == "CRITICAL":
            critical.append(task)

        elif severity == "HIGH":
            high.append(task)

        elif severity == "MEDIUM":
            medium.append(task)

        elif severity == "AHEAD":
            ahead.append(task)

    return {
        "critical_tasks": critical,
        "high_priority_tasks": high,
        "medium_priority_tasks": medium,
        "ahead_tasks": ahead
    }


# ============================================================
# RESOURCE SUMMARY
# ============================================================

def extract_resource_plan(
    optimization: Dict[str, Any]
) -> Dict[str, Any]:

    tasks = optimization.get(
        "tasks",
        []
    )

    allocations = []

    for task in tasks:

        allocation = safe_float(
            task.get(
                "allocated_crews",
                task.get(
                    "allocated_resources",
                    0
                )
            )
        )

        if allocation > 0:

            allocations.append({
                "task_id":
                    task.get(
                        "task_id"
                    ),

                "task_name":
                    task.get(
                        "task_name"
                    ),

                "discipline":
                    task.get(
                        "discipline"
                    ),

                "priority":
                    task.get(
                        "priority"
                    ),

                "allocated_crews":
                    int(
                        allocation
                    ),

                "decision":
                    task.get(
                        "decision"
                    )
            })

    strategy = optimization.get(
        "global_strategy",
        {}
    )

    return {
        "allocations": allocations,
        "available_crews":
            strategy.get(
                "available_crews",
                optimization.get(
                    "available_crews",
                    0
                )
            ),
        "allocated_crews":
            strategy.get(
                "allocated_crews",
                0
            ),
        "unused_crews":
            strategy.get(
                "unused_crews",
                0
            )
    }


# ============================================================
# SCENARIO SUMMARY
# ============================================================

def extract_scenario(
    scenario: Dict[str, Any]
) -> Dict[str, Any]:

    recommended = scenario.get(
        "recommended_scenario",
        {}
    )

    if not recommended:

        # Compatibility with possible alternate schema
        recommended = scenario.get(
            "recommended_recovery_scenario",
            {}
        )

    scenarios = scenario.get(
        "scenarios",
        []
    )

    return {
        "scenario_count":
            len(scenarios),

        "recommended":
            recommended,

        "scenarios":
            scenarios
    }


# ============================================================
# DECISION LOGIC
# ============================================================

def determine_project_health(
    schedule_data: Dict[str, Any],
    recovery_data: Dict[str, Any]
) -> str:

    if recovery_data["critical_tasks"]:
        return "CRITICAL"

    if schedule_data["delayed"]:
        return "AT_RISK"

    if schedule_data["at_risk"]:
        return "MONITOR"

    return "ON_TRACK"


def build_explanation(
    project_progress: Dict[str, Any],
    schedule_data: Dict[str, Any],
    bottleneck: Dict[str, Any],
    downstream: List[Dict[str, Any]],
    resource_plan: Dict[str, Any],
    scenario_data: Dict[str, Any]
) -> List[str]:

    explanations = []

    if bottleneck["exists"]:

        explanations.append(
            f"{bottleneck['task_name']} is the "
            f"primary schedule bottleneck with a "
            f"{bottleneck['schedule_gap']:.1f}% "
            f"schedule gap."
        )

    if downstream:

        for item in downstream:

            explanations.append(
                f"{item['task_name']} affects "
                f"{item['downstream_count']} "
                f"downstream task(s)."
            )

    if resource_plan["available_crews"]:

        explanations.append(
            f"{resource_plan['available_crews']} "
            f"recovery crew(s) are available, so "
            f"resource allocation is constrained."
        )

    recommended = scenario_data["recommended"]

    if recommended:

        plan = recommended.get(
            "plan",
            recommended.get(
                "scenario_name",
                "recommended scenario"
            )
        )

        explanations.append(
            f"{plan} was selected after comparing "
            f"alternative recovery scenarios."
        )

    if project_progress["evidence_coverage"] > 0:

        explanations.append(
            "The decision uses evidence-derived "
            "quantity-weighted progress rather than "
            "synthetic ground-truth labels."
        )

    return explanations


# ============================================================
# RECOMMENDED ACTIONS
# ============================================================

def build_actions(
    bottleneck: Dict[str, Any],
    resource_plan: Dict[str, Any],
    scenario_data: Dict[str, Any]
) -> List[str]:

    actions = []

    if bottleneck["exists"]:

        actions.append(
            f"Prioritize recovery of "
            f"{bottleneck['task_name']}."
        )

    for allocation in resource_plan["allocations"]:

        actions.append(
            f"Allocate {allocation['allocated_crews']} "
            f"recovery crew(s) to "
            f"{allocation['task_name']}."
        )

    recommended = scenario_data["recommended"]

    if recommended:

        actions.append(
            "Use the recommended scenario as a "
            "planning option and validate it with "
            "the site/project manager before execution."
        )

    actions.append(
        "Continue collecting dated site observations "
        "to improve temporal progress estimation."
    )

    return actions


# ============================================================
# MAIN ENGINE
# ============================================================

def run() -> None:

    print("=" * 78)
    print(
        "NIRMAN DECISION & EXPLAINABILITY ENGINE"
    )
    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    # --------------------------------------------------------
    # LOAD INPUTS
    # --------------------------------------------------------

    print(
        "\nLoading quantity-weighted progress..."
    )

    progress = load_json(
        PROGRESS_PATH
    )

    project_progress = (
        extract_project_progress(
            progress
        )
    )

    print(
        f"✓ Project progress: "
        f"{project_progress['completion_percent']:.2f}%"
    )

    print(
        "\nLoading schedule intelligence..."
    )

    schedule = load_json(
        SCHEDULE_PATH
    )

    schedule_data = extract_schedule(
        schedule
    )

    print(
        f"✓ Schedule tasks: "
        f"{len(schedule_data['tasks'])}"
    )

    print(
        "\nLoading recovery intelligence..."
    )

    recovery = load_json(
        RECOVERY_PATH
    )

    recovery_data = extract_recovery(
        recovery
    )

    print(
        f"✓ Recovery tasks: "
        f"{len(recovery.get('tasks', []))}"
    )

    print(
        "\nLoading constrained optimization..."
    )

    optimization = load_json(
        OPTIMIZATION_PATH
    )

    resource_plan = extract_resource_plan(
        optimization
    )

    print(
        f"✓ Available recovery crews: "
        f"{resource_plan['available_crews']}"
    )

    print(
        "\nLoading scenario simulation..."
    )

    scenario = load_json(
        SCENARIO_PATH
    )

    scenario_data = extract_scenario(
        scenario
    )

    print(
        f"✓ Scenarios compared: "
        f"{scenario_data['scenario_count']}"
    )

    # --------------------------------------------------------
    # ANALYSIS
    # --------------------------------------------------------

    bottleneck = identify_bottleneck(
        schedule_data
    )

    downstream = calculate_downstream_impact(
        recovery
    )

    project_health = determine_project_health(
        schedule_data,
        recovery_data
    )

    explanations = build_explanation(
        project_progress,
        schedule_data,
        bottleneck,
        downstream,
        resource_plan,
        scenario_data
    )

    actions = build_actions(
        bottleneck,
        resource_plan,
        scenario_data
    )

    recommended = scenario_data["recommended"]

    # --------------------------------------------------------
    # RECOMMENDED SCENARIO
    # --------------------------------------------------------

    recommended_scenario = {
        "scenario_id":
            recommended.get(
                "scenario_id",
                recommended.get(
                    "id"
                )
            ),

        "plan":
            recommended.get(
                "plan",
                recommended.get(
                    "scenario_name"
                )
            ),

        "allocation":
            recommended.get(
                "allocation",
                {}
            ),

        "decision_score":
            safe_float(
                recommended.get(
                    "decision_score"
                )
            ),

        "remaining_gap":
            safe_float(
                recommended.get(
                    "remaining_gap"
                )
            ),

        "gap_reduction":
            safe_float(
                recommended.get(
                    "gap_reduction"
                )
            )
    }

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    report = {

        "nirman_version":
            VERSION,

        "generated_at":
            datetime.now().isoformat(),

        "model_status":
            "EXPLAINABLE_DECISION_SUPPORT",

        "project_health":
            project_health,

        "project_progress":
            project_progress,

        "bottleneck":
            bottleneck,

        "schedule_summary": {
            "total_tasks":
                len(
                    schedule_data["tasks"]
                ),

            "delayed_tasks":
                len(
                    schedule_data["delayed"]
                ),

            "at_risk_tasks":
                len(
                    schedule_data["at_risk"]
                ),

            "ahead_tasks":
                len(
                    schedule_data["ahead"]
                )
        },

        "downstream_impact":
            downstream,

        "resource_plan":
            resource_plan,

        "scenario_analysis": {

            "scenarios_compared":
                scenario_data["scenario_count"],

            "recommended":
                recommended_scenario
        },

        "explanation":
            explanations,

        "recommended_actions":
            actions,

        "decision_boundary": {

            "observed_evidence":
                [
                    "Quantity-weighted progress",
                    "Discipline-specific progress",
                    "Schedule configuration",
                    "Dependency graph",
                    "Available recovery resources"
                ],

            "simulated_information":
                [
                    "Recovery scenario outcomes",
                    "Scenario decision score",
                    "Simulated gap reduction"
                ],

            "not_claimed":
                [
                    "Validated construction productivity prediction",
                    "Guaranteed recovery outcome",
                    "Real-world causal effect of resource allocation"
                ]
        },

        "data_policy": {

            "quantity_weighted_progress_used":
                True,

            "discipline_specific_progress_used":
                True,

            "schedule_intelligence_used":
                True,

            "dependency_graph_used":
                True,

            "resource_constraints_used":
                True,

            "scenario_simulation_used":
                True,

            "synthetic_ground_truth_used_as_label":
                False,

            "reality_class_used_as_label":
                False,

            "reality_evidence_used_as_label":
                False,

            "model_prediction_used_as_label":
                False,

            "human_ground_truth_modified":
                False
        }
    }

    save_json(
        OUTPUT_PATH,
        report
    )

    # --------------------------------------------------------
    # CONSOLE OUTPUT
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "NIRMAN EXPLAINABLE PROJECT DECISION"
    )
    print("=" * 78)

    print(
        f"\nPROJECT HEALTH : "
        f"{project_health}"
    )

    print(
        f"PROJECT PROGRESS: "
        f"{project_progress['completion_percent']:.2f}%"
    )

    print(
        f"PROGRESS CONFIDENCE: "
        f"{project_progress['confidence']:.3f}"
    )

    print(
        f"EVIDENCE COVERAGE: "
        f"{project_progress['evidence_coverage']:.3f}"
    )

    print(
        "\nPRIMARY BOTTLENECK"
    )

    if bottleneck["exists"]:

        print(
            f"  Task       : "
            f"{bottleneck['task_name']}"
        )

        print(
            f"  Discipline : "
            f"{bottleneck['discipline']}"
        )

        print(
            f"  Schedule gap: "
            f"{bottleneck['schedule_gap']:.1f}%"
        )

    else:

        print(
            "  ✓ No critical bottleneck detected."
        )

    print(
        "\nDOWNSTREAM IMPACT"
    )

    if downstream:

        for item in downstream:

            print(
                f"  • "
                f"{item['task_name']} affects "
                f"{item['downstream_count']} "
                f"downstream task(s)."
            )

    else:

        print(
            "  ✓ No downstream dependency impact."
        )

    print(
        "\nRESOURCE PLAN"
    )

    print(
        f"  Available crews : "
        f"{resource_plan['available_crews']}"
    )

    print(
        f"  Allocated crews : "
        f"{resource_plan['allocated_crews']}"
    )

    print(
        f"  Unused crews    : "
        f"{resource_plan['unused_crews']}"
    )

    for allocation in resource_plan["allocations"]:

        print(
            f"  • "
            f"{allocation['task_name']} "
            f"← "
            f"{allocation['allocated_crews']} crew(s)"
        )

    print(
        "\nRECOMMENDED SCENARIO"
    )

    if recommended:

        print(
            f"  Scenario : "
            f"{recommended_scenario['scenario_id']}"
        )

        print(
            f"  Plan     : "
            f"{recommended_scenario['plan']}"
        )

        print(
            f"  Allocation: "
            f"{recommended_scenario['allocation']}"
        )

        print(
            f"  Decision score: "
            f"{recommended_scenario['decision_score']:.2f}/100"
        )

        print(
            f"  Simulated gap reduction: "
            f"{recommended_scenario['gap_reduction']:.1f}%"
        )

    else:

        print(
            "  No recommended scenario available."
        )

    print(
        "\nWHY THIS DECISION?"
    )

    for explanation in explanations:

        print(
            f"  • {explanation}"
        )

    print(
        "\nRECOMMENDED ACTIONS"
    )

    for action in actions:

        print(
            f"  • {action}"
        )

    print(
        "\nIMPORTANT BOUNDARY"
    )

    print(
        "  • Recovery results are scenario simulations."
    )

    print(
        "  • They are not validated productivity predictions."
    )

    print(
        "  • Final intervention should be validated by "
        "the project/site manager."
    )

    print(
        "\nMODEL STATUS:"
    )

    print(
        "  EXPLAINABLE_DECISION_SUPPORT"
    )

    print(
        "\nDATA POLICY:"
    )

    print(
        "  ✓ Quantity-weighted progress used"
    )

    print(
        "  ✓ Discipline-specific progress used"
    )

    print(
        "  ✓ Schedule intelligence used"
    )

    print(
        "  ✓ Dependency graph used"
    )

    print(
        "  ✓ Resource constraints used"
    )

    print(
        "  ✓ Scenario simulation used"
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

    print("=" * 78)


if __name__ == "__main__":

    try:
        run()

    except KeyboardInterrupt:

        print(
            "\nDecision analysis cancelled."
        )

    except Exception as exc:

        print(
            "\nERROR:"
        )

        print(
            f"  {type(exc).__name__}: {exc}"
        )

        raise
