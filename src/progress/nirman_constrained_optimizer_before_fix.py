from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RECOVERY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_recovery_intelligence_report.json"
)

RESOURCE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_resource_optimization_report.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_constrained_optimization_report.json"
)

VERSION = "NIRMAN-CONSTRAINED-OPTIMIZER-1.0"

# Demo project resource constraint.
# Change this value when real resource availability is known.
AVAILABLE_CREWS = 2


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
            ensure_ascii=False,
        )


def priority_rank(priority: str) -> int:
    ranking = {
        "CRITICAL": 4,
        "HIGH": 3,
        "MEDIUM": 2,
        "AHEAD": 1,
    }

    return ranking.get(priority, 0)


def intervention_need(task: Dict[str, Any]) -> float:
    """
    Higher score = greater need for scarce recovery resources.
    """

    score = 0.0

    priority = task.get("priority", "MEDIUM")
    score += priority_rank(priority) * 20.0

    deviation = float(
        task.get("deviation", 0.0)
    )

    if deviation < 0:
        score += abs(deviation)

    downstream = int(
        task.get("downstream_tasks", 0)
    )

    score += downstream * 10.0

    confidence = float(
        task.get("confidence", 0.0)
    )

    # Higher confidence slightly increases decision priority.
    score += confidence * 5.0

    return round(score, 2)


def build_candidates(
    recovery: Dict[str, Any],
    resources: Dict[str, Any],
) -> List[Dict[str, Any]]:

    recovery_tasks = recovery.get(
        "tasks",
        []
    )

    resource_tasks = resources.get(
        "tasks",
        []
    )

    resource_map = {
        task.get("task_id"): task
        for task in resource_tasks
    }

    candidates = []

    for task in recovery_tasks:

        task_id = task.get(
            "task_id"
        )

        resource_task = resource_map.get(
            task_id,
            {}
        )

        priority = task.get(
            "priority",
            "MEDIUM"
        )

        deviation = float(
            task.get(
                "schedule_deviation",
                task.get("deviation", 0.0)
            )
        )

        confidence = float(
            task.get(
                "confidence",
                0.0
            )
        )

        downstream = int(
            task.get(
                "downstream_tasks",
                task.get("downstream", 0)
            )
        )

        scenario = resource_task.get(
            "selected_scenario",
            resource_task.get(
                "scenario",
                "NO_INTERVENTION"
            )
        )

        candidates.append({
            "task_id": task_id,
            "task_name": task.get(
                "task_name",
                task.get("name", task_id)
            ),
            "discipline": task.get(
                "discipline",
                "UNKNOWN"
            ),
            "priority": priority,
            "deviation": deviation,
            "confidence": confidence,
            "downstream_tasks": downstream,
            "recommended_scenario": scenario,
            "need_score": intervention_need({
                "priority": priority,
                "deviation": deviation,
                "downstream_tasks": downstream,
                "confidence": confidence,
            }),
        })

    return candidates


def allocate_crews(
    candidates: List[Dict[str, Any]],
    available_crews: int,
) -> List[Dict[str, Any]]:

    ordered = sorted(
        candidates,
        key=lambda x: x["need_score"],
        reverse=True,
    )

    remaining = available_crews
    allocations = []

    for task in ordered:

        needs_recovery = (
            task["deviation"] < 0
            and task["priority"] != "AHEAD"
        )

        if not needs_recovery:

            allocated = 0

        elif remaining > 0:

            allocated = 1
            remaining -= 1

        else:

            allocated = 0

        if allocated > 0:

            decision = (
                "ALLOCATE_RECOVERY_CREW"
            )

            reason = (
                "Scarce resource allocated according "
                "to schedule severity, downstream impact "
                "and task priority."
            )

        elif needs_recovery:

            decision = (
                "RESOURCE_CONSTRAINED"
            )

            reason = (
                "Task requires recovery but available "
                "crew capacity has already been allocated "
                "to higher-priority work."
            )

        else:

            decision = (
                "NO_ADDITIONAL_RESOURCE"
            )

            reason = (
                "Task does not currently require "
                "additional recovery resources."
            )

        result = dict(task)

        result.update({
            "allocated_crews": allocated,
            "decision": decision,
            "decision_reason": reason,
        })

        allocations.append(result)

    return allocations


def dependency_impact(
    allocations: List[Dict[str, Any]],
) -> List[str]:

    messages = []

    allocated_ids = {
        task["task_id"]
        for task in allocations
        if task["allocated_crews"] > 0
    }

    for task in allocations:

        if task["priority"] == "CRITICAL":

            if task["task_id"] in allocated_ids:

                messages.append(
                    f"{task['task_id']} receives recovery "
                    f"resources because it is critical."
                )

            else:

                messages.append(
                    f"WARNING: {task['task_id']} is critical "
                    f"but remains resource constrained."
                )

        if task["downstream_tasks"] > 0:

            messages.append(
                f"{task['task_id']} has "
                f"{task['downstream_tasks']} downstream "
                f"activity connection(s)."
            )

    return messages


def global_strategy(
    allocations: List[Dict[str, Any]],
    available_crews: int,
) -> Dict[str, Any]:

    used = sum(
        task["allocated_crews"]
        for task in allocations
    )

    constrained = [
        task["task_id"]
        for task in allocations
        if task["decision"] == "RESOURCE_CONSTRAINED"
    ]

    critical = [
        task["task_id"]
        for task in allocations
        if task["priority"] == "CRITICAL"
    ]

    return {
        "available_crews": available_crews,
        "allocated_crews": used,
        "unused_crews": available_crews - used,
        "critical_tasks": critical,
        "resource_constrained_tasks": constrained,
        "optimization_objective": (
            "MINIMIZE_PROJECT_DELAY"
        ),
        "strategy": (
            "Allocate scarce recovery resources to the "
            "highest-impact delayed activities while "
            "protecting downstream dependencies."
        ),
    }


def run() -> None:

    print("=" * 78)
    print(
        "NIRMAN RESOURCE-CONSTRAINED OPTIMIZATION ENGINE"
    )
    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    print(
        "\nAvailable recovery crews:"
    )

    print(
        f"✓ {AVAILABLE_CREWS}"
    )

    print(
        "\nLoading recovery intelligence..."
    )

    recovery = load_json(
        RECOVERY_PATH
    )

    print(
        f"✓ Recovery tasks: "
        f"{len(recovery.get('tasks', []))}"
    )

    print(
        "\nLoading resource scenarios..."
    )

    resources = load_json(
        RESOURCE_PATH
    )

    print(
        "✓ Resource scenarios loaded"
    )

    print(
        "\nBuilding constrained optimization..."
    )

    candidates = build_candidates(
        recovery,
        resources,
    )

    allocations = allocate_crews(
        candidates,
        AVAILABLE_CREWS,
    )

    impacts = dependency_impact(
        allocations
    )

    strategy = global_strategy(
        allocations,
        AVAILABLE_CREWS,
    )

    report = {
        "nirman_version": VERSION,

        "model_status": (
            "RESOURCE_CONSTRAINED_RECOVERY_OPTIMIZATION"
        ),

        "optimization": {
            "objective": "MINIMIZE_PROJECT_DELAY",
            "available_crews": AVAILABLE_CREWS,
            "allocated_crews":
                strategy["allocated_crews"],
            "unused_crews":
                strategy["unused_crews"],
        },

        "task_allocations": allocations,

        "dependency_impact": impacts,

        "global_strategy": strategy,

        "data_policy": {
            "schedule_intelligence_used": True,
            "recovery_intelligence_used": True,
            "resource_constraints_used": True,
            "dependency_impact_used": True,
            "synthetic_ground_truth_excluded": True,
            "reality_class_excluded_as_label": True,
            "reality_evidence_excluded_as_label": True,
            "model_prediction_excluded_as_label": True,
        },
    }

    save_json(
        OUTPUT_PATH,
        report
    )

    print(
        "\n"
        + "=" * 78
    )

    print(
        "NIRMAN CONSTRAINED RESOURCE OPTIMIZATION"
    )

    print(
        "=" * 78
    )

    for task in allocations:

        print(
            f"\n{task['task_id']} "
            f"{task['task_name']}"
        )

        print(
            f"  Priority       : "
            f"{task['priority']}"
        )

        print(
            f"  Schedule gap   : "
            f"{abs(task['deviation']):.1f}%"
            if task["deviation"] < 0
            else
            f"  Schedule gap   : "
            f"0.0%"
        )

        print(
            f"  Need score     : "
            f"{task['need_score']:.2f}"
        )

        print(
            f"  Allocated crews: "
            f"{task['allocated_crews']}"
        )

        print(
            f"  Decision       : "
            f"{task['decision']}"
        )

        print(
            f"  Reason         : "
            f"{task['decision_reason']}"
        )

    print(
        "\n"
        + "=" * 78
    )

    print(
        "GLOBAL STRATEGY"
    )

    print(
        f"  Available crews : "
        f"{strategy['available_crews']}"
    )

    print(
        f"  Allocated crews : "
        f"{strategy['allocated_crews']}"
    )

    print(
        f"  Unused crews    : "
        f"{strategy['unused_crews']}"
    )

    if strategy["resource_constrained_tasks"]:

        print(
            "  Resource constrained: "
            + ", ".join(
                strategy[
                    "resource_constrained_tasks"
                ]
            )
        )

    print(
        "\nMODEL STATUS:"
    )

    print(
        "  RESOURCE_CONSTRAINED_RECOVERY_OPTIMIZATION"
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
        "  ✓ Resource constraint explicitly modeled"
    )

    print(
        "  ✓ Dependency impact considered"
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
            "\nOptimization cancelled."
        )

    except Exception as exc:

        print(
            "\nERROR:"
        )

        print(
            f"  {type(exc).__name__}: {exc}"
        )

        raise
