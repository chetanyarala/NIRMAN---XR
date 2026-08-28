from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


# =============================================================================
# NIRMAN RESOURCE OPTIMIZATION ENGINE
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RECOVERY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_recovery_intelligence_report.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_resource_optimization_report.json"
)

VERSION = "NIRMAN-RESOURCE-1.0"


# =============================================================================
# FILE UTILITIES
# =============================================================================

def load_json(path: Path) -> Dict[str, Any]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8"
    ) as f:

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
# RECOVERY SCENARIO GENERATION
# =============================================================================

def generate_scenarios(
    task: Dict[str, Any]
) -> List[Dict[str, Any]]:

    gap = float(
        task.get(
            "recovery",
            {}
        ).get(
            "schedule_gap_percent",
            0.0
        )
    )

    severity = task.get(
        "priority",
        {}
    ).get(
        "severity",
        "UNKNOWN"
    )

    if gap <= 0:

        return [
            {
                "scenario": "NO_INTERVENTION",
                "additional_crews": 0,
                "overtime": False,
                "recovery_rate": 0.0,
                "estimated_intervals": 0.0,
                "resource_load": 0.0,
                "impact": "NONE"
            }
        ]

    scenarios = [

        {
            "scenario": "BASELINE",
            "additional_crews": 0,
            "overtime": False,
            "recovery_rate": 5.0,
            "resource_load": 1.0,
            "impact": "LOW"
        },

        {
            "scenario": "ONE_ADDITIONAL_CREW",
            "additional_crews": 1,
            "overtime": False,
            "recovery_rate": 7.5,
            "resource_load": 1.5,
            "impact": "MEDIUM"
        },

        {
            "scenario": "TWO_ADDITIONAL_CREWS",
            "additional_crews": 2,
            "overtime": False,
            "recovery_rate": 10.0,
            "resource_load": 2.0,
            "impact": "HIGH"
        },

        {
            "scenario": "OVERTIME",
            "additional_crews": 0,
            "overtime": True,
            "recovery_rate": 7.0,
            "resource_load": 1.3,
            "impact": "MEDIUM"
        }
    ]

    for scenario in scenarios:

        rate = scenario[
            "recovery_rate"
        ]

        if rate > 0:

            intervals = round(
                gap / rate,
                2
            )

        else:

            intervals = 0.0

        scenario[
            "estimated_intervals"
        ] = intervals

        # ---------------------------------------------------------------------
        # Simple interpretable optimization score.
        #
        # Higher recovery speed is beneficial.
        # Higher resource load is costly.
        # ---------------------------------------------------------------------

        recovery_benefit = min(
            intervals,
            20.0
        )

        resource_cost = (
            scenario["resource_load"]
            * 2.0
        )

        if scenario["overtime"]:

            resource_cost += 1.0

        optimization_score = round(
            (
                recovery_benefit
                + resource_cost
            ),
            2
        )

        # Critical tasks receive stronger preference for faster recovery.
        if severity == "CRITICAL":

            optimization_score = round(
                optimization_score
                - min(
                    scenario["recovery_rate"]
                    * 0.15,
                    3.0
                ),
                2
            )

        scenario[
            "optimization_score"
        ] = optimization_score

    return scenarios


# =============================================================================
# SCENARIO SELECTION
# =============================================================================

def select_best_scenario(
    scenarios: List[Dict[str, Any]]
) -> Dict[str, Any]:

    if not scenarios:

        raise ValueError(
            "No resource scenarios available."
        )

    # -------------------------------------------------------------------------
    # For recovery planning, prioritize:
    #
    # 1. Faster recovery
    # 2. Lower resource demand
    #
    # The score is deliberately interpretable.
    # -------------------------------------------------------------------------

    best = min(
        scenarios,
        key=lambda x: (
            x["estimated_intervals"],
            x["resource_load"]
        )
    )

    return best


# =============================================================================
# RESOURCE RECOMMENDATION
# =============================================================================

def recommendation_for(
    task: Dict[str, Any],
    best: Dict[str, Any]
) -> str:

    name = task.get(
        "task_name",
        "Unknown task"
    )

    severity = task.get(
        "priority",
        {}
    ).get(
        "severity",
        "UNKNOWN"
    )

    if best["scenario"] == "NO_INTERVENTION":

        return (
            f"No additional resources are recommended "
            f"for {name}."
        )

    if best["scenario"] == "BASELINE":

        return (
            f"Continue baseline resources for {name} "
            f"while monitoring schedule recovery."
        )

    if best["scenario"] == "ONE_ADDITIONAL_CREW":

        return (
            f"Deploy one additional crew to {name} "
            f"to accelerate recovery."
        )

    if best["scenario"] == "TWO_ADDITIONAL_CREWS":

        return (
            f"Deploy two additional crews to {name} "
            f"because the schedule gap requires accelerated recovery."
        )

    if best["scenario"] == "OVERTIME":

        return (
            f"Consider controlled overtime for {name} "
            f"to accelerate recovery without adding crews."
        )

    return (
        f"Review resource allocation for {name}."
    )


# =============================================================================
# GLOBAL RESOURCE STRATEGY
# =============================================================================

def global_resource_strategy(
    results: List[Dict[str, Any]]
) -> Dict[str, Any]:

    intervention_tasks = [
        r for r in results
        if r["selected_scenario"][
            "scenario"
        ] != "NO_INTERVENTION"
    ]

    additional_crews = sum(
        r["selected_scenario"][
            "additional_crews"
        ]
        for r in intervention_tasks
    )

    overtime_tasks = [
        r for r in intervention_tasks
        if r["selected_scenario"][
            "overtime"
        ]
    ]

    critical = [
        r for r in results
        if r["severity"] == "CRITICAL"
    ]

    if critical:

        strategy = (
            "PRIORITY RESOURCE ALLOCATION: "
            "allocate recovery resources to critical "
            "tasks before lower-priority activities."
        )

    elif intervention_tasks:

        strategy = (
            "TARGETED RESOURCE ALLOCATION: "
            "deploy additional resources only where "
            "schedule recovery is required."
        )

    else:

        strategy = (
            "NO ADDITIONAL RESOURCE INTERVENTION: "
            "current execution conditions are sufficient."
        )

    return {

        "strategy":
            strategy,

        "tasks_requiring_intervention":
            len(intervention_tasks),

        "additional_crews_required":
            additional_crews,

        "overtime_tasks":
            len(overtime_tasks)
    }


# =============================================================================
# MAIN ENGINE
# =============================================================================

def run() -> None:

    print("=" * 78)

    print(
        "NIRMAN RESOURCE OPTIMIZATION ENGINE"
    )

    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    # -------------------------------------------------------------------------
    # Load recovery intelligence
    # -------------------------------------------------------------------------

    print(
        "\nLoading recovery intelligence..."
    )

    recovery = load_json(
        RECOVERY_PATH
    )

    tasks = recovery.get(
        "tasks",
        []
    )

    print(
        f"✓ Recovery tasks: {len(tasks)}"
    )

    # -------------------------------------------------------------------------
    # Generate scenarios
    # -------------------------------------------------------------------------

    print(
        "\nGenerating resource scenarios..."
    )

    results: List[Dict[str, Any]] = []

    for task in tasks:

        scenarios = generate_scenarios(
            task
        )

        best = select_best_scenario(
            scenarios
        )

        recommendation = recommendation_for(
            task,
            best
        )

        result = {

            "task_id":
                task.get("task_id"),

            "task_name":
                task.get("task_name"),

            "discipline":
                task.get("discipline"),

            "severity":
                task.get(
                    "priority",
                    {}
                ).get(
                    "severity"
                ),

            "schedule_deviation":
                task.get(
                    "schedule_deviation",
                    0.0
                ),

            "schedule_gap":
                task.get(
                    "recovery",
                    {}
                ).get(
                    "schedule_gap_percent",
                    0.0
                ),

            "dependency_impact":
                task.get(
                    "dependency",
                    {}
                ).get(
                    "dependency_impact",
                    "LOW"
                ),

            "scenarios":
                scenarios,

            "selected_scenario":
                best,

            "recommendation":
                recommendation
        }

        results.append(
            result
        )

    # -------------------------------------------------------------------------
    # Global strategy
    # -------------------------------------------------------------------------

    strategy = global_resource_strategy(
        results
    )

    # -------------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------------

    report = {

        "nirman_version":
            VERSION,

        "model_status":
            "INTERPRETABLE_RESOURCE_OPTIMIZATION",

        "optimization_type":
            "RULE_BASED_RECOVERY_RESOURCE_SCENARIO_ANALYSIS",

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

            "note":
                (
                    "Resource scenarios are generated "
                    "using interpretable planning assumptions. "
                    "They are not presented as learned real-world "
                    "construction productivity estimates."
                )
        },

        "reference_date":
            recovery.get(
                "reference_date"
            ),

        "project":
            recovery.get(
                "project",
                {}
            ),

        "global_strategy":
            strategy,

        "tasks":
            results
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
        "NIRMAN RESOURCE OPTIMIZATION"
    )

    print(
        "=" * 78
    )

    for result in results:

        selected = result[
            "selected_scenario"
        ]

        print(
            f"\n{result['task_id']} "
            f"{result['task_name']}"
        )

        print(
            f"  Discipline : "
            f"{result['discipline']}"
        )

        print(
            f"  Severity   : "
            f"{result['severity']}"
        )

        print(
            f"  Schedule gap: "
            f"{result['schedule_gap']:.1f}%"
        )

        print(
            f"  Dependency : "
            f"{result['dependency_impact']}"
        )

        print(
            "\n  SELECTED RESOURCE SCENARIO"
        )

        print(
            f"    {selected['scenario']}"
        )

        print(
            f"    Additional crews : "
            f"{selected['additional_crews']}"
        )

        print(
            f"    Overtime         : "
            f"{selected['overtime']}"
        )

        print(
            f"    Recovery rate    : "
            f"{selected['recovery_rate']:.1f}%"
            "/interval"
        )

        print(
            f"    Estimated intervals: "
            f"{selected['estimated_intervals']:.2f}"
        )

        print(
            f"    Resource load    : "
            f"{selected['resource_load']:.2f}"
        )

        print(
            "\n  RECOMMENDATION"
        )

        print(
            f"    • {result['recommendation']}"
        )

    print(
        "\n" + "=" * 78
    )

    print(
        "GLOBAL RESOURCE STRATEGY"
    )

    print(
        f"  {strategy['strategy']}"
    )

    print(
        f"  Tasks requiring intervention: "
        f"{strategy['tasks_requiring_intervention']}"
    )

    print(
        f"  Additional crews required: "
        f"{strategy['additional_crews_required']}"
    )

    print(
        f"  Overtime tasks: "
        f"{strategy['overtime_tasks']}"
    )

    print(
        "\nMODEL STATUS:"
    )

    print(
        "  INTERPRETABLE_RESOURCE_OPTIMIZATION"
    )

    print(
        "\nDATA POLICY:"
    )

    print(
        "  ✓ Schedule intelligence used"
    )

    print(
        "  ✓ Recovery intelligence used"
    )

    print(
        "  ✓ Dependency impact used"
    )

    print(
        "  ✓ Resource scenarios generated"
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
            "\nResource optimization cancelled."
        )

    except Exception as exc:

        print(
            "\nERROR:"
        )

        print(
            f"  {type(exc).__name__}: {exc}"
        )

        raise
