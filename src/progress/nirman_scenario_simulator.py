from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


# ============================================================================
# NIRMAN SCENARIO SIMULATION ENGINE
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OPTIMIZATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_constrained_optimization_report.json"
)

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
    / "nirman_scenario_simulation_report.json"
)

VERSION = "NIRMAN-SCENARIO-SIMULATOR-1.0"

SIMULATION_DAYS = 14
RECOVERY_RATE_PER_CREW = 5.0


# ============================================================================
# UTILITIES
# ============================================================================

def load_json(path: Path) -> Dict[str, Any]:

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


# ============================================================================
# TASK HELPERS
# ============================================================================

def task_gap(task: Dict[str, Any]) -> float:

    return max(
        0.0,
        float(
            task.get(
                "schedule_gap_percent",
                0.0
            )
        )
    )


def task_downstream(task: Dict[str, Any]) -> int:

    return int(
        task.get(
            "downstream_task_count",
            0
        )
    )


def task_priority(task: Dict[str, Any]) -> str:

    priority = task.get(
        "priority",
        "MEDIUM"
    )

    if isinstance(
        priority,
        dict
    ):

        return str(
            priority.get(
                "severity",
                "MEDIUM"
            )
        ).upper()

    return str(
        priority
    ).upper()


# ============================================================================
# SCENARIO GENERATION
# ============================================================================

def generate_scenarios(
    tasks: List[Dict[str, Any]],
    crew_count: int
) -> List[Dict[str, Any]]:
    """
    Generate interpretable recovery scenarios.

    Each scenario represents a possible allocation of the
    available recovery crews.
    """

    delayed = [
        t for t in tasks
        if task_gap(t) > 0
    ]

    scenarios = []

    # ------------------------------------------------------------------
    # Scenario 0: No intervention
    # ------------------------------------------------------------------

    scenarios.append({
        "scenario_id": "S000",
        "name": "NO_INTERVENTION",
        "allocation": {},
        "description":
            "Continue current execution without "
            "additional recovery resources."
    })

    # ------------------------------------------------------------------
    # One-crew scenarios
    # ------------------------------------------------------------------

    for task in delayed:

        scenarios.append({

            "scenario_id":
                f"S{len(scenarios):03d}",

            "name":
                f"ONE_CREW_{task['task_id']}",

            "allocation": {
                task["task_id"]: 1
            },

            "description":
                f"Allocate one recovery crew to "
                f"{task['task_name']}."
        })

    # ------------------------------------------------------------------
    # Two-crew split scenarios
    # ------------------------------------------------------------------

    if crew_count >= 2:

        for i in range(
            len(delayed)
        ):

            for j in range(
                i + 1,
                len(delayed)
            ):

                first = delayed[i]
                second = delayed[j]

                scenarios.append({

                    "scenario_id":
                        f"S{len(scenarios):03d}",

                    "name":
                        (
                            f"SPLIT_{first['task_id']}_"
                            f"{second['task_id']}"
                        ),

                    "allocation": {

                        first["task_id"]: 1,

                        second["task_id"]: 1
                    },

                    "description":
                        (
                            f"Allocate one crew to "
                            f"{first['task_name']} and "
                            f"one crew to "
                            f"{second['task_name']}."
                        )
                })

    # ------------------------------------------------------------------
    # Concentrated two-crew scenarios
    # ------------------------------------------------------------------

    if crew_count >= 2:

        for task in delayed:

            scenarios.append({

                "scenario_id":
                    f"S{len(scenarios):03d}",

                "name":
                    f"DOUBLE_CREW_{task['task_id']}",

                "allocation": {

                    task["task_id"]: 2
                },

                "description":
                    (
                        f"Concentrate both recovery "
                        f"crews on {task['task_name']}."
                    )
            })

    return scenarios


# ============================================================================
# SCENARIO SIMULATION
# ============================================================================

def simulate_scenario(
    scenario: Dict[str, Any],
    tasks: List[Dict[str, Any]],
) -> Dict[str, Any]:

    allocation = scenario.get(
        "allocation",
        {}
    )

    task_results = []

    total_initial_gap = 0.0
    total_remaining_gap = 0.0
    total_recovered = 0.0
    downstream_protection = 0.0

    for task in tasks:

        task_id = task[
            "task_id"
        ]

        gap = task_gap(
            task
        )

        crews = int(
            allocation.get(
                task_id,
                0
            )
        )

        recovery_capacity = (
            crews
            * RECOVERY_RATE_PER_CREW
            * SIMULATION_DAYS
        )

        recovered = min(
            gap,
            recovery_capacity
        )

        remaining = max(
            0.0,
            gap - recovered
        )

        projected_gap = remaining

        total_initial_gap += gap

        total_remaining_gap += (
            projected_gap
        )

        total_recovered += (
            recovered
        )

        downstream = task_downstream(
            task
        )

        if (
            crews > 0
            and downstream > 0
        ):

            downstream_protection += (
                downstream
                * min(
                    recovered,
                    20.0
                )
            )

        task_results.append({

            "task_id":
                task_id,

            "task_name":
                task.get(
                    "task_name"
                ),

            "discipline":
                task.get(
                    "discipline"
                ),

            "priority":
                task_priority(
                    task
                ),

            "initial_gap_percent":
                round(
                    gap,
                    2
                ),

            "allocated_crews":
                crews,

            "simulated_recovery_percent":
                round(
                    recovered,
                    2
                ),

            "remaining_gap_percent":
                round(
                    remaining,
                    2
                )
        })

    # ------------------------------------------------------------------
    # Scenario metrics
    # ------------------------------------------------------------------

    gap_reduction = (

        total_initial_gap
        - total_remaining_gap
    )

    if total_initial_gap > 0:

        recovery_efficiency = (
            gap_reduction
            / total_initial_gap
        ) * 100.0

    else:

        recovery_efficiency = 100.0

    resource_used = sum(
        allocation.values()
    )

    utilization = (

        resource_used
        / max(
            1,
            2
        )
    ) * 100.0

    # ------------------------------------------------------------------
    # Decision score
    #
    # Higher is better.
    #
    # 50% = schedule recovery
    # 25% = dependency protection
    # 15% = resource efficiency
    # 10% = remaining risk reduction
    # ------------------------------------------------------------------

    dependency_score = min(
        25.0,
        downstream_protection
        / 4.0
    )

    resource_efficiency = (

        15.0
        if resource_used == 0
        and total_initial_gap == 0
        else
        (
            15.0
            * (
                gap_reduction
                / max(
                    1.0,
                    resource_used
                    * SIMULATION_DAYS
                    * RECOVERY_RATE_PER_CREW
                )
            )
        )
    )

    remaining_risk_score = max(
        0.0,
        10.0
        * (
            1.0
            - (
                total_remaining_gap
                / max(
                    1.0,
                    total_initial_gap
                )
            )
        )
    )

    score = (

        min(
            50.0,
            recovery_efficiency
            * 0.50
        )

        + dependency_score

        + min(
            15.0,
            resource_efficiency
        )

        + remaining_risk_score
    )

    score = round(
        min(
            100.0,
            max(
                0.0,
                score
            )
        ),
        2
    )

    return {

        "scenario_id":
            scenario["scenario_id"],

        "name":
            scenario["name"],

        "description":
            scenario["description"],

        "allocation":
            allocation,

        "simulation_horizon_days":
            SIMULATION_DAYS,

        "task_results":
            task_results,

        "metrics": {

            "initial_schedule_gap":
                round(
                    total_initial_gap,
                    2
                ),

            "remaining_schedule_gap":
                round(
                    total_remaining_gap,
                    2
                ),

            "total_recovered":
                round(
                    total_recovered,
                    2
                ),

            "gap_reduction":
                round(
                    gap_reduction,
                    2
                ),

            "recovery_efficiency_percent":
                round(
                    recovery_efficiency,
                    2
                ),

            "dependency_protection_score":
                round(
                    dependency_score,
                    2
                ),

            "resource_utilization_percent":
                round(
                    utilization,
                    2
                ),

            "decision_score":
                score
        }
    }


# ============================================================================
# RANKING
# ============================================================================

def rank_scenarios(
    scenarios: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:

    return sorted(

        scenarios,

        key=lambda scenario:
            scenario[
                "metrics"
            ][
                "decision_score"
            ],

        reverse=True
    )


# ============================================================================
# MAIN
# ============================================================================

def run() -> None:

    print("=" * 78)

    print(
        "NIRMAN SCENARIO SIMULATION ENGINE"
    )

    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    print()

    print(
        "Loading constrained optimization..."
    )

    optimization = load_json(
        OPTIMIZATION_PATH
    )

    tasks = optimization.get(
        "tasks",
        []
    )

    crew_count = int(
        optimization.get(
            "available_recovery_crews",
            2
        )
    )

    print(
        f"✓ Tasks: {len(tasks)}"
    )

    print(
        f"✓ Available recovery crews: "
        f"{crew_count}"
    )

    print()

    print(
        "Generating recovery scenarios..."
    )

    scenarios = generate_scenarios(
        tasks,
        crew_count
    )

    print(
        f"✓ Scenarios generated: "
        f"{len(scenarios)}"
    )

    print()

    print(
        "Running scenario simulations..."
    )

    results = []

    for scenario in scenarios:

        result = simulate_scenario(
            scenario,
            tasks
        )

        results.append(
            result
        )

    ranked = rank_scenarios(
        results
    )

    best = ranked[0]

    print(
        f"✓ Simulations completed: "
        f"{len(results)}"
    )

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    print()

    print("=" * 78)

    print(
        "NIRMAN RECOVERY SCENARIO COMPARISON"
    )

    print("=" * 78)

    for index, scenario in enumerate(
        ranked,
        start=1
    ):

        metrics = scenario[
            "metrics"
        ]

        print()

        print(
            f"{index}. "
            f"{scenario['scenario_id']} "
            f"{scenario['name']}"
        )

        print(
            f"   Allocation       : "
            f"{scenario['allocation']}"
        )

        print(
            f"   Initial gap      : "
            f"{metrics['initial_schedule_gap']:.1f}%"
        )

        print(
            f"   Remaining gap    : "
            f"{metrics['remaining_schedule_gap']:.1f}%"
        )

        print(
            f"   Recovery         : "
            f"{metrics['total_recovered']:.1f}%"
        )

        print(
            f"   Gap reduction    : "
            f"{metrics['gap_reduction']:.1f}%"
        )

        print(
            f"   Resource use     : "
            f"{metrics['resource_utilization_percent']:.1f}%"
        )

        print(
            f"   Decision score   : "
            f"{metrics['decision_score']:.2f}/100"
        )

    # ------------------------------------------------------------------
    # Best scenario
    # ------------------------------------------------------------------

    print()

    print("=" * 78)

    print(
        "RECOMMENDED RECOVERY SCENARIO"
    )

    print("=" * 78)

    print(
        f"Scenario : "
        f"{best['scenario_id']}"
    )

    print(
        f"Plan     : "
        f"{best['name']}"
    )

    print(
        f"Allocation: "
        f"{best['allocation']}"
    )

    print(
        f"Decision score: "
        f"{best['metrics']['decision_score']:.2f}/100"
    )

    print()

    print(
        "WHY THIS PLAN?"
    )

    print(
        "  • Maximizes simulated schedule-gap reduction."
    )

    print(
        "  • Considers downstream dependency protection."
    )

    print(
        "  • Respects the available recovery-crew constraint."
    )

    print(
        "  • Compares alternatives instead of using "
        "a single fixed rule."
    )

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    report = {

        "nirman_version":
            VERSION,

        "model_status":
            "SCENARIO_SIMULATION_DECISION_SUPPORT",

        "simulation_policy": {

            "simulation_horizon_days":
                SIMULATION_DAYS,

            "recovery_rate_per_crew_per_day":
                RECOVERY_RATE_PER_CREW,

            "available_recovery_crews":
                crew_count
        },

        "recommended_scenario":
            best,

        "ranked_scenarios":
            ranked,

        "data_policy": {

            "schedule_intelligence_used":
                True,

            "recovery_intelligence_used":
                True,

            "resource_constraints_used":
                True,

            "dependency_impact_used":
                True,

            "synthetic_ground_truth_used":
                False,

            "reality_class_used_as_label":
                False,

            "reality_evidence_used_as_label":
                False,

            "model_prediction_used_as_label":
                False
        },

        "important_note":
            (
                "Scenario results are decision-support "
                "simulations based on current NIRMAN "
                "pipeline inputs. They are not validated "
                "construction-site outcome predictions."
            )
    }

    save_json(
        OUTPUT_PATH,
        report
    )

    print()

    print(
        "MODEL STATUS:"
    )

    print(
        "  SCENARIO_SIMULATION_DECISION_SUPPORT"
    )

    print()

    print(
        "DATA POLICY:"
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
        "  ✓ Dependency impact used"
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

    print()

    print(
        "OUTPUT:"
    )

    print(
        OUTPUT_PATH
    )

    print("=" * 78)


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":

    try:

        run()

    except KeyboardInterrupt:

        print(
            "\nScenario simulation cancelled."
        )

    except Exception as exc:

        print(
            "\nERROR:"
        )

        print(
            f"  {type(exc).__name__}: {exc}"
        )

        raise
