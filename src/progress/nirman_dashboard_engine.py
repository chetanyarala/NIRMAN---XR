from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


# =============================================================================
# NIRMAN PROJECT INTELLIGENCE DASHBOARD ENGINE
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VERSION = "NIRMAN-DASHBOARD-1.0"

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

DECISION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_decision_report.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_dashboard_state.json"
)


# =============================================================================
# IO
# =============================================================================

def load_json(path: Path) -> Dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}"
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

    with path.open("w", encoding="utf-8") as f:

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


# =============================================================================
# MAIN DASHBOARD BUILDER
# =============================================================================

def run() -> None:

    print("=" * 78)
    print(
        "NIRMAN PROJECT INTELLIGENCE DASHBOARD ENGINE"
    )
    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    # -------------------------------------------------------------------------
    # LOAD REPORTS
    # -------------------------------------------------------------------------

    print(
        "\nLoading NIRMAN intelligence reports..."
    )

    progress = load_json(
        PROGRESS_PATH
    )

    print(
        "✓ Quantity-weighted progress loaded"
    )

    schedule = load_json(
        SCHEDULE_PATH
    )

    print(
        "✓ Schedule intelligence loaded"
    )

    recovery = load_json(
        RECOVERY_PATH
    )

    print(
        "✓ Recovery intelligence loaded"
    )

    optimization = load_json(
        OPTIMIZATION_PATH
    )

    print(
        "✓ Resource optimization loaded"
    )

    scenario = load_json(
        SCENARIO_PATH
    )

    print(
        "✓ Scenario simulation loaded"
    )

    decision = load_json(
        DECISION_PATH
    )

    print(
        "✓ Explainable decision loaded"
    )

    # -------------------------------------------------------------------------
    # PROJECT PROGRESS
    # -------------------------------------------------------------------------

    project_progress = progress.get(
        "project_progress",
        {}
    )

    completion_percent = safe_float(
        project_progress.get(
            "completion_percent",
            0.0
        )
    )

    confidence = safe_float(
        project_progress.get(
            "confidence",
            0.0
        )
    )

    evidence_coverage = safe_float(
        project_progress.get(
            "evidence_coverage",
            0.0
        )
    )

    # -------------------------------------------------------------------------
    # DISCIPLINE PROGRESS
    # -------------------------------------------------------------------------

    discipline_progress = {}

    for discipline, data in progress.get(
        "discipline_progress",
        {}
    ).items():

        discipline_progress[
            discipline
        ] = {

            "completion_percent":
                safe_float(
                    data.get(
                        "completion_percent",
                        0.0
                    )
                ),

            "confidence":
                safe_float(
                    data.get(
                        "confidence",
                        0.0
                    )
                ),

            "evidence_coverage":
                safe_float(
                    data.get(
                        "evidence_coverage",
                        0.0
                    )
                ),

            "object_count":
                int(
                    safe_float(
                        data.get(
                            "object_count",
                            0
                        )
                    )
                )
        }

    # -------------------------------------------------------------------------
    # SCHEDULE
    # -------------------------------------------------------------------------

    schedule_tasks = schedule.get(
        "tasks",
        []
    )

    delayed_tasks = [
        task
        for task in schedule_tasks
        if task.get("status") == "DELAYED"
    ]

    at_risk_tasks = [
        task
        for task in schedule_tasks
        if task.get("status") == "AT_RISK"
    ]

    ahead_tasks = [
        task
        for task in schedule_tasks
        if task.get("status") == "AHEAD"
    ]

    # -------------------------------------------------------------------------
    # PRIMARY BOTTLENECK
    # -------------------------------------------------------------------------

    bottleneck = decision.get(
        "primary_bottleneck"
    )

    # -------------------------------------------------------------------------
    # RESOURCE PLAN
    # -------------------------------------------------------------------------

    resource_plan = decision.get(
        "resource_plan",
        {}
    )

    # -------------------------------------------------------------------------
    # SCENARIOS
    # -------------------------------------------------------------------------

    scenario_comparison = decision.get(
        "scenario_comparison",
        {}
    )

    scenarios = scenario_comparison.get(
        "ranked_scenarios",
        []
    )

    recommended_scenario = decision.get(
        "recommended_scenario",
        {}
    )

    # -------------------------------------------------------------------------
    # BUILD DASHBOARD STATE
    # -------------------------------------------------------------------------

    dashboard = {

        "nirman_version":
            VERSION,

        "dashboard_type":
            "PROJECT_INTELLIGENCE",

        "project": {

            "name":
                progress.get(
                    "project",
                    {}
                ).get(
                    "name",
                    "NIRMAN DEMO PROJECT"
                ),

            "reference_date":
                schedule.get(
                    "reference_date"
                )

        },

        "project_health": {

            "status":
                decision.get(
                    "project_health",
                    "UNKNOWN"
                ),

            "completion_percent":
                completion_percent,

            "confidence":
                confidence,

            "evidence_coverage":
                evidence_coverage

        },

        "discipline_progress":
            discipline_progress,

        "schedule": {

            "task_count":
                len(schedule_tasks),

            "delayed_count":
                len(delayed_tasks),

            "at_risk_count":
                len(at_risk_tasks),

            "ahead_count":
                len(ahead_tasks),

            "tasks":
                schedule_tasks

        },

        "primary_bottleneck":
            bottleneck,

        "dependency_impact":
            decision.get(
                "dependency_impact",
                []
            ),

        "resource_plan":
            resource_plan,

        "recovery": {

            "task_count":
                len(
                    recovery.get(
                        "tasks",
                        []
                    )
                ),

            "tasks":
                recovery.get(
                    "tasks",
                    []
                )

        },

        "scenario_analysis": {

            "scenario_count":
                len(scenarios),

            "ranked_scenarios":
                scenarios,

            "recommended":
                recommended_scenario

        },

        "decision": {

            "strategy":
                decision.get(
                    "global_strategy"
                ),

            "why":
                decision.get(
                    "why_this_decision",
                    []
                ),

            "recommended_actions":
                decision.get(
                    "recommended_actions",
                    []
                )

        },

        "model_status": {

            "dashboard":
                "PROJECT_INTELLIGENCE_DASHBOARD",

            "progress":
                progress.get(
                    "nirman_version"
                ),

            "schedule":
                schedule.get(
                    "model_status"
                ),

            "recovery":
                recovery.get(
                    "model_status"
                ),

            "optimization":
                optimization.get(
                    "model_status"
                ),

            "scenario":
                scenario.get(
                    "model_status"
                ),

            "decision":
                decision.get(
                    "model_status"
                )

        },

        "data_policy": {

            "quantity_weighted_progress_used":
                True,

            "discipline_specific_progress_used":
                True,

            "schedule_intelligence_used":
                True,

            "recovery_intelligence_used":
                True,

            "resource_constraints_used":
                True,

            "scenario_simulation_used":
                True,

            "explainable_decision_used":
                True,

            "synthetic_ground_truth_used":
                False,

            "reality_class_used_as_label":
                False,

            "reality_evidence_used_as_label":
                False,

            "model_prediction_used_as_label":
                False

        }

    }

    # -------------------------------------------------------------------------
    # PRINT DASHBOARD
    # -------------------------------------------------------------------------

    print(
        "\n" + "=" * 78
    )

    print(
        "NIRMAN PROJECT INTELLIGENCE DASHBOARD"
    )

    print(
        "=" * 78
    )

    print(
        "\nPROJECT HEALTH"
    )

    print(
        f"  Status            : "
        f"{dashboard['project_health']['status']}"
    )

    print(
        f"  Progress          : "
        f"{completion_percent:.2f}%"
    )

    print(
        f"  Confidence        : "
        f"{confidence:.3f}"
    )

    print(
        f"  Evidence coverage : "
        f"{evidence_coverage:.3f}"
    )

    print(
        "\nDISCIPLINE PROGRESS"
    )

    for discipline, data in discipline_progress.items():

        print(
            f"  {discipline:<15} "
            f"{data['completion_percent']:>6.2f}% "
            f"(confidence "
            f"{data['confidence']:.3f})"
        )

    print(
        "\nSCHEDULE STATUS"
    )

    print(
        f"  Total tasks : "
        f"{len(schedule_tasks)}"
    )

    print(
        f"  Delayed     : "
        f"{len(delayed_tasks)}"
    )

    print(
        f"  At risk     : "
        f"{len(at_risk_tasks)}"
    )

    print(
        f"  Ahead       : "
        f"{len(ahead_tasks)}"
    )

    print(
        "\nPRIMARY BOTTLENECK"
    )

    if bottleneck:

        print(
            f"  Task       : "
            f"{bottleneck.get('task_name')}"
        )

        print(
            f"  Discipline : "
            f"{bottleneck.get('discipline')}"
        )

        print(
            f"  Schedule gap: "
            f"{abs(safe_float(bottleneck.get('schedule_deviation'))):.2f}%"
        )

    else:

        print(
            "  ✓ No active bottleneck."
        )

    print(
        "\nRESOURCE PLAN"
    )

    print(
        f"  Available crews : "
        f"{resource_plan.get('available_crews', 0)}"
    )

    print(
        f"  Allocated crews : "
        f"{resource_plan.get('allocated_crews', 0)}"
    )

    print(
        f"  Unused crews    : "
        f"{resource_plan.get('unused_crews', 0)}"
    )

    for task_id, crews in resource_plan.get(
        "allocation",
        {}
    ).items():

        print(
            f"  • {task_id} ← "
            f"{crews} crew(s)"
        )

    print(
        "\nSCENARIO ANALYSIS"
    )

    print(
        f"  Scenarios compared: "
        f"{len(scenarios)}"
    )

    print(
        f"  Recommended       : "
        f"{recommended_scenario.get('scenario_id')}"
    )

    print(
        f"  Plan              : "
        f"{recommended_scenario.get('name')}"
    )

    print(
        f"  Decision score    : "
        f"{safe_float(recommended_scenario.get('decision_score')):.2f}/100"
    )

    print(
        f"  Gap reduction     : "
        f"{safe_float(recommended_scenario.get('simulated_gap_reduction')):.2f}%"
    )

    print(
        "\nRECOMMENDED ACTIONS"
    )

    for action in decision.get(
        "recommended_actions",
        []
    ):

        print(
            f"  • {action}"
        )

    print(
        "\nDATA POLICY"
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
        "  ✓ Recovery intelligence used"
    )

    print(
        "  ✓ Resource constraints used"
    )

    print(
        "  ✓ Scenario simulation used"
    )

    print(
        "  ✓ Explainable decision used"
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

    # -------------------------------------------------------------------------
    # SAVE
    # -------------------------------------------------------------------------

    save_json(
        OUTPUT_PATH,
        dashboard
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
            "\nDashboard generation cancelled."
        )

    except Exception as exc:

        print(
            "\nERROR:"
        )

        print(
            f"  {type(exc).__name__}: {exc}"
        )

        raise
