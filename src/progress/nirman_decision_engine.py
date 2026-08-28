from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


# =============================================================================
# NIRMAN DECISION & EXPLAINABILITY ENGINE
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VERSION = "NIRMAN-DECISION-2.0"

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


# =============================================================================
# BASIC IO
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

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )


# =============================================================================
# HELPERS
# =============================================================================

def safe_float(
    value: Any,
    default: float = 0.0
) -> float:

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_project_progress(
    progress: Dict[str, Any]
) -> float:

    project = progress.get(
        "project_progress",
        {}
    )

    return safe_float(
        project.get(
            "completion_percent",
            project.get("completion", 0.0)
        )
    )


def get_project_confidence(
    progress: Dict[str, Any]
) -> float:

    project = progress.get(
        "project_progress",
        {}
    )

    confidence = safe_float(
        project.get(
            "confidence",
            0.0
        )
    )

    # Convert percentage confidence to [0,1] if required.
    if confidence > 1.0:
        confidence /= 100.0

    return max(
        0.0,
        min(1.0, confidence)
    )


def get_evidence_coverage(
    progress: Dict[str, Any]
) -> float:

    project = progress.get(
        "project_progress",
        {}
    )

    coverage = safe_float(
        project.get(
            "evidence_coverage",
            0.0
        )
    )

    if coverage > 1.0:
        coverage /= 100.0

    return max(
        0.0,
        min(1.0, coverage)
    )


# =============================================================================
# PROJECT HEALTH
# =============================================================================

def project_health(
    progress_percent: float,
    schedule_tasks: List[Dict[str, Any]]
) -> str:

    delayed = [
        task for task in schedule_tasks
        if task.get("status") == "DELAYED"
    ]

    critical_gap = max(
        [
            abs(
                safe_float(
                    task.get(
                        "schedule_deviation",
                        0.0
                    )
                )
            )
            for task in delayed
        ],
        default=0.0
    )

    if critical_gap >= 30.0:
        return "CRITICAL"

    if len(delayed) >= 2:
        return "HIGH_RISK"

    if delayed:
        return "AT_RISK"

    if progress_percent >= 75.0:
        return "HEALTHY"

    return "MONITOR"


# =============================================================================
# BOTTLENECK
# =============================================================================

def find_primary_bottleneck(
    schedule_tasks: List[Dict[str, Any]]
) -> Dict[str, Any] | None:

    delayed = [
        task for task in schedule_tasks
        if safe_float(
            task.get(
                "schedule_deviation",
                0.0
            )
        ) < 0.0
    ]

    if not delayed:
        return None

    return min(
        delayed,
        key=lambda task: safe_float(
            task.get(
                "schedule_deviation",
                0.0
            )
        )
    )


# =============================================================================
# DEPENDENCY IMPACT
# =============================================================================

def build_dependency_impact(
    recovery: Dict[str, Any]
) -> List[Dict[str, Any]]:

    results = []

    for task in recovery.get(
        "tasks",
        []
    ):

        dependency = task.get(
            "dependency",
            {}
        )

        downstream_count = int(
            safe_float(
                dependency.get(
                    "downstream_task_count",
                    0
                )
            )
        )

        if downstream_count <= 0:
            continue

        results.append({
            "task_id": task.get(
                "task_id"
            ),
            "task_name": task.get(
                "task_name"
            ),
            "downstream_task_count":
                downstream_count,
            "downstream_tasks":
                dependency.get(
                    "downstream_tasks",
                    []
                ),
            "dependency_impact":
                dependency.get(
                    "dependency_impact",
                    "UNKNOWN"
                )
        })

    return results


# =============================================================================
# RESOURCE PLAN
# =============================================================================

def build_resource_plan(
    optimization: Dict[str, Any]
) -> Dict[str, Any]:

    tasks = optimization.get(
        "tasks",
        []
    )

    allocation = {}

    for task in tasks:

        allocated = int(
            safe_float(
                task.get(
                    "allocated_crews",
                    0
                )
            )
        )

        if allocated > 0:

            allocation[
                task.get("task_id")
            ] = allocated

    global_strategy = optimization.get(
        "global_strategy",
        {}
    )

    available = int(
        safe_float(
            global_strategy.get(
                "available_crews",
                optimization.get(
                    "available_recovery_crews",
                    0
                )
            )
        )
    )

    allocated_total = sum(
        allocation.values()
    )

    return {
        "available_crews": available,
        "allocated_crews": allocated_total,
        "unused_crews": max(
            0,
            available - allocated_total
        ),
        "allocation": allocation
    }


# =============================================================================
# SCENARIO PARSING
# =============================================================================

def extract_scenarios(
    scenario_report: Dict[str, Any]
) -> List[Dict[str, Any]]:

    """
    The scenario simulator writes alternatives under:

        ranked_scenarios

    Each scenario contains:

        scenario_id
        name
        description
        allocation
        task_results
        metrics

    Do not expect a top-level "scenarios" field.
    """

    ranked = scenario_report.get(
        "ranked_scenarios",
        []
    )

    if not isinstance(
        ranked,
        list
    ):
        return []

    return ranked


def extract_recommended_scenario(
    scenario_report: Dict[str, Any],
    scenarios: List[Dict[str, Any]]
) -> Dict[str, Any] | None:

    recommended = scenario_report.get(
        "recommended_scenario"
    )

    if isinstance(
        recommended,
        dict
    ):
        return recommended

    if scenarios:
        return scenarios[0]

    return None


# =============================================================================
# DECISION EXPLANATION
# =============================================================================

def build_why_decision(
    bottleneck: Dict[str, Any] | None,
    dependency_impact: List[Dict[str, Any]],
    resource_plan: Dict[str, Any],
    recommended: Dict[str, Any] | None,
    progress_percent: float
) -> List[str]:

    reasons = []

    if bottleneck:

        task_name = bottleneck.get(
            "task_name",
            bottleneck.get(
                "task_id",
                "Unknown task"
            )
        )

        gap = abs(
            safe_float(
                bottleneck.get(
                    "schedule_deviation",
                    0.0
                )
            )
        )

        reasons.append(
            f"{task_name} is the primary "
            f"schedule bottleneck with a "
            f"{gap:.1f}% schedule gap."
        )

    for impact in dependency_impact:

        reasons.append(
            f"{impact['task_name']} affects "
            f"{impact['downstream_task_count']} "
            f"downstream task(s)."
        )

    available = resource_plan[
        "available_crews"
    ]

    if available > 0:

        reasons.append(
            f"{available} recovery crew(s) "
            f"are available, so resource "
            f"allocation is constrained."
        )

    if recommended:

        reasons.append(
            "The recommended scenario was "
            "selected after comparing "
            "alternative recovery scenarios."
        )

    reasons.append(
        "The decision uses evidence-derived "
        "quantity-weighted progress rather "
        "than synthetic ground-truth labels."
    )

    return reasons


# =============================================================================
# ACTIONS
# =============================================================================

def build_recommended_actions(
    bottleneck: Dict[str, Any] | None,
    resource_plan: Dict[str, Any],
    recommended: Dict[str, Any] | None
) -> List[str]:

    actions = []

    if bottleneck:

        task_name = bottleneck.get(
            "task_name",
            bottleneck.get(
                "task_id",
                "primary bottleneck"
            )
        )

        actions.append(
            f"Prioritize recovery of "
            f"{task_name}."
        )

    allocation = {}

    if recommended:

        allocation = recommended.get(
            "allocation",
            {}
        )

    # Prefer the scenario allocation because
    # it represents the final recommended plan.
    if not allocation:

        allocation = resource_plan.get(
            "allocation",
            {}
        )

    for task_id, crew_count in allocation.items():

        if int(
            safe_float(
                crew_count
            )
        ) <= 0:
            continue

        actions.append(
            f"Allocate {int(crew_count)} "
            f"recovery crew(s) to {task_id}."
        )

    actions.append(
        "Use the recommended scenario as "
        "a planning option and validate it "
        "with the site/project manager "
        "before execution."
    )

    actions.append(
        "Continue collecting dated site "
        "observations to improve temporal "
        "progress estimation."
    )

    return actions


# =============================================================================
# MAIN ENGINE
# =============================================================================

def run() -> None:

    print("=" * 78)
    print(
        "NIRMAN DECISION & EXPLAINABILITY ENGINE"
    )
    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    # -------------------------------------------------------------------------
    # PROGRESS
    # -------------------------------------------------------------------------

    print(
        "\nLoading quantity-weighted progress..."
    )

    progress = load_json(
        PROGRESS_PATH
    )

    progress_percent = get_project_progress(
        progress
    )

    progress_confidence = get_project_confidence(
        progress
    )

    evidence_coverage = get_evidence_coverage(
        progress
    )

    print(
        f"✓ Project progress: "
        f"{progress_percent:.2f}%"
    )

    # -------------------------------------------------------------------------
    # SCHEDULE
    # -------------------------------------------------------------------------

    print(
        "\nLoading schedule intelligence..."
    )

    schedule = load_json(
        SCHEDULE_PATH
    )

    schedule_tasks = schedule.get(
        "tasks",
        []
    )

    print(
        f"✓ Schedule tasks: "
        f"{len(schedule_tasks)}"
    )

    # -------------------------------------------------------------------------
    # RECOVERY
    # -------------------------------------------------------------------------

    print(
        "\nLoading recovery intelligence..."
    )

    recovery = load_json(
        RECOVERY_PATH
    )

    recovery_tasks = recovery.get(
        "tasks",
        []
    )

    print(
        f"✓ Recovery tasks: "
        f"{len(recovery_tasks)}"
    )

    # -------------------------------------------------------------------------
    # OPTIMIZATION
    # -------------------------------------------------------------------------

    print(
        "\nLoading constrained optimization..."
    )

    optimization = load_json(
        OPTIMIZATION_PATH
    )

    resource_plan = build_resource_plan(
        optimization
    )

    print(
        f"✓ Available recovery crews: "
        f"{resource_plan['available_crews']}"
    )

    # -------------------------------------------------------------------------
    # SCENARIOS
    # -------------------------------------------------------------------------

    print(
        "\nLoading scenario simulation..."
    )

    scenario_report = load_json(
        SCENARIO_PATH
    )

    scenarios = extract_scenarios(
        scenario_report
    )

    recommended = extract_recommended_scenario(
        scenario_report,
        scenarios
    )

    print(
        f"✓ Scenarios compared: "
        f"{len(scenarios)}"
    )

    # -------------------------------------------------------------------------
    # ANALYSIS
    # -------------------------------------------------------------------------

    health = project_health(
        progress_percent,
        schedule_tasks
    )

    bottleneck = find_primary_bottleneck(
        schedule_tasks
    )

    dependency_impact = build_dependency_impact(
        recovery
    )

    why_decision = build_why_decision(
        bottleneck,
        dependency_impact,
        resource_plan,
        recommended,
        progress_percent
    )

    recommended_actions = build_recommended_actions(
        bottleneck,
        resource_plan,
        recommended
    )

    # -------------------------------------------------------------------------
    # SCENARIO METRICS
    # -------------------------------------------------------------------------

    recommended_metrics = {}

    if recommended:

        recommended_metrics = recommended.get(
            "metrics",
            {}
        )

    scenario_id = (
        recommended.get(
            "scenario_id"
        )
        if recommended
        else None
    )

    scenario_name = (
        recommended.get(
            "name"
        )
        if recommended
        else None
    )

    scenario_description = (
        recommended.get(
            "description"
        )
        if recommended
        else None
    )

    scenario_allocation = (
        recommended.get(
            "allocation",
            {}
        )
        if recommended
        else {}
    )

    decision_score = safe_float(
        recommended_metrics.get(
            "decision_score",
            0.0
        )
    )

    gap_reduction = safe_float(
        recommended_metrics.get(
            "gap_reduction",
            0.0
        )
    )

    remaining_gap = safe_float(
        recommended_metrics.get(
            "remaining_schedule_gap",
            0.0
        )
    )

    # -------------------------------------------------------------------------
    # GLOBAL STRATEGY
    # -------------------------------------------------------------------------

    if bottleneck:

        strategy = (
            "Prioritize the primary bottleneck, "
            "protect downstream dependencies, "
            "and use the highest-scoring feasible "
            "recovery scenario."
        )

    else:

        strategy = (
            "Maintain current execution while "
            "continuing evidence collection and "
            "schedule monitoring."
        )

    # -------------------------------------------------------------------------
    # REPORT
    # -------------------------------------------------------------------------

    report = {

        "nirman_version": VERSION,

        "model_status":
            "EXPLAINABLE_DECISION_SUPPORT",

        "decision_type":
            "PROJECT_LEVEL_RECOVERY_DECISION",

        "reference_date":
            schedule.get(
                "reference_date"
            ),

        "project":
            progress.get(
                "project",
                {}
            ),

        "project_health":
            health,

        "project_progress":
            progress_percent,

        "progress_confidence":
            progress_confidence,

        "evidence_coverage":
            evidence_coverage,

        "primary_bottleneck": (
            {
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
                "schedule_deviation":
                    safe_float(
                        bottleneck.get(
                            "schedule_deviation"
                        )
                    )
            }
            if bottleneck
            else None
        ),

        "dependency_impact":
            dependency_impact,

        "resource_plan":
            resource_plan,

        "recommended_scenario": {

            "scenario_id":
                scenario_id,

            "name":
                scenario_name,

            "description":
                scenario_description,

            "allocation":
                scenario_allocation,

            "decision_score":
                decision_score,

            "simulated_gap_reduction":
                gap_reduction,

            "remaining_schedule_gap":
                remaining_gap

        },

        "why_this_decision":
            why_decision,

        "recommended_actions":
            recommended_actions,

        "global_strategy":
            strategy,

        "scenario_comparison": {

            "scenario_count":
                len(scenarios),

            "ranked_scenarios": [

                {
                    "scenario_id":
                        scenario.get(
                            "scenario_id"
                        ),

                    "name":
                        scenario.get(
                            "name"
                        ),

                    "decision_score":
                        safe_float(
                            scenario.get(
                                "metrics",
                                {}
                            ).get(
                                "decision_score",
                                0.0
                            )
                        ),

                    "gap_reduction":
                        safe_float(
                            scenario.get(
                                "metrics",
                                {}
                            ).get(
                                "gap_reduction",
                                0.0
                            )
                        ),

                    "remaining_schedule_gap":
                        safe_float(
                            scenario.get(
                                "metrics",
                                {}
                            ).get(
                                "remaining_schedule_gap",
                                0.0
                            )
                        ),

                    "resource_utilization_percent":
                        safe_float(
                            scenario.get(
                                "metrics",
                                {}
                            ).get(
                                "resource_utilization_percent",
                                0.0
                            )
                        ),

                    "allocation":
                        scenario.get(
                            "allocation",
                            {}
                        )
                }

                for scenario in scenarios

            ]
        },

        "important_boundary": [

            "Recovery results are scenario simulations.",

            "They are not validated productivity predictions.",

            "Final intervention should be validated "
            "by the project/site manager."

        ],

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
    # CONSOLE OUTPUT
    # -------------------------------------------------------------------------

    print("\n" + "=" * 78)
    print(
        "NIRMAN EXPLAINABLE PROJECT DECISION"
    )
    print("=" * 78)

    print(
        f"\nPROJECT HEALTH : {health}"
    )

    print(
        f"PROJECT PROGRESS: "
        f"{progress_percent:.2f}%"
    )

    print(
        f"PROGRESS CONFIDENCE: "
        f"{progress_confidence:.3f}"
    )

    print(
        f"EVIDENCE COVERAGE: "
        f"{evidence_coverage:.3f}"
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
            f"{abs(safe_float(bottleneck.get('schedule_deviation'))):.1f}%"
        )

    else:

        print(
            "  ✓ No current schedule bottleneck."
        )

    print(
        "\nDOWNSTREAM IMPACT"
    )

    if dependency_impact:

        for impact in dependency_impact:

            print(
                f"  • {impact['task_name']} "
                f"affects "
                f"{impact['downstream_task_count']} "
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

    for task_id, crews in resource_plan[
        "allocation"
    ].items():

        print(
            f"  • {task_id} ← "
            f"{crews} crew(s)"
        )

    print(
        "\nSCENARIOS COMPARED"
    )

    print(
        f"  Total scenarios: "
        f"{len(scenarios)}"
    )

    for index, scenario in enumerate(
        scenarios[:6],
        start=1
    ):

        metrics = scenario.get(
            "metrics",
            {}
        )

        print(
            f"  {index}. "
            f"{scenario.get('scenario_id')} "
            f"{scenario.get('name')} "
            f"→ "
            f"{safe_float(metrics.get('decision_score')):.2f}/100"
        )

    print(
        "\nRECOMMENDED SCENARIO"
    )

    print(
        f"  Scenario : "
        f"{scenario_id}"
    )

    print(
        f"  Plan     : "
        f"{scenario_name}"
    )

    print(
        f"  Allocation: "
        f"{scenario_allocation}"
    )

    print(
        f"  Decision score: "
        f"{decision_score:.2f}/100"
    )

    print(
        f"  Simulated gap reduction: "
        f"{gap_reduction:.2f}%"
    )

    print(
        f"  Remaining schedule gap: "
        f"{remaining_gap:.2f}%"
    )

    print(
        "\nWHY THIS DECISION?"
    )

    for reason in why_decision:

        print(
            f"  • {reason}"
        )

    print(
        "\nRECOMMENDED ACTIONS"
    )

    for action in recommended_actions:

        print(
            f"  • {action}"
        )

    print(
        "\nIMPORTANT BOUNDARY"
    )

    for boundary in report[
        "important_boundary"
    ]:

        print(
            f"  • {boundary}"
        )

    print(
        "\nGLOBAL STRATEGY"
    )

    print(
        f"  {strategy}"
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

    save_json(
        OUTPUT_PATH,
        report
    )

    print(
        "\nOUTPUT:"
    )

    print(
        OUTPUT_PATH
    )

    print("=" * 78)


# =============================================================================
# ENTRY POINT
# =============================================================================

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
