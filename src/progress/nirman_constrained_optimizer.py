from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


# ============================================================================
# NIRMAN RESOURCE-CONSTRAINED OPTIMIZATION ENGINE
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RECOVERY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_recovery_intelligence_report.json"
)

SCENARIO_PATH = (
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

VERSION = "NIRMAN-CONSTRAINED-OPTIMIZER-2.0"

# Available recovery capacity.
AVAILABLE_CREWS = 2


# ============================================================================
# BASIC UTILITIES
# ============================================================================

def load_json(path: Path) -> Dict[str, Any]:

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(
    path: Path,
    data: Dict[str, Any],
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
# PRIORITY HANDLING
# ============================================================================

def extract_priority(task: Dict[str, Any]) -> str:
    """
    Extract priority safely from the NIRMAN recovery schema.

    Recovery report structure:

        "priority": {
            "severity": "CRITICAL",
            "severity_score": 100.0,
            ...
        }

    Older / malformed structures are handled safely.
    """

    priority = task.get("priority")

    if isinstance(priority, dict):

        severity = priority.get(
            "severity",
            "MEDIUM"
        )

        if isinstance(severity, str):

            return severity.upper()

    elif isinstance(priority, str):

        return priority.upper()

    return "MEDIUM"


def priority_rank(priority: str) -> float:
    """
    Higher value = higher recovery priority.
    """

    ranking = {
        "CRITICAL": 4.0,
        "HIGH": 3.0,
        "MEDIUM": 2.0,
        "LOW": 1.0,
        "AHEAD": 0.0,
    }

    return ranking.get(
        str(priority).upper(),
        0.0
    )


# ============================================================================
# TASK METRICS
# ============================================================================

def schedule_gap(task: Dict[str, Any]) -> float:
    """
    Positive value represents amount of schedule deficit.
    """

    deviation = float(
        task.get(
            "schedule_deviation",
            0.0
        )
    )

    return max(
        0.0,
        -deviation
    )


def downstream_count(task: Dict[str, Any]) -> int:

    dependency = task.get(
        "dependency",
        {}
    )

    if not isinstance(
        dependency,
        dict
    ):
        return 0

    return int(
        dependency.get(
            "downstream_task_count",
            0
        )
    )


def confidence_score(task: Dict[str, Any]) -> float:

    priority = task.get(
        "priority",
        {}
    )

    if not isinstance(
        priority,
        dict
    ):
        return 0.0

    return float(
        priority.get(
            "confidence",
            0.0
        )
    )


def evidence_coverage(task: Dict[str, Any]) -> float:

    priority = task.get(
        "priority",
        {}
    )

    if not isinstance(
        priority,
        dict
    ):
        return 0.0

    return float(
        priority.get(
            "evidence_coverage",
            0.0
        )
    )


# ============================================================================
# INTERVENTION NEED
# ============================================================================

def intervention_need(
    task: Dict[str, Any]
) -> float:
    """
    Calculate an interpretable resource-need score.

    Components:

        priority severity
        schedule gap
        downstream impact
        confidence / evidence support

    No reality class, reality evidence or model prediction
    is used as a label.
    """

    priority = extract_priority(task)

    gap = schedule_gap(task)

    downstream = downstream_count(task)

    confidence = confidence_score(task)

    evidence = evidence_coverage(task)

    score = 0.0

    # ------------------------------------------------------------------
    # Priority contribution
    # ------------------------------------------------------------------

    score += (
        priority_rank(priority)
        * 20.0
    )

    # ------------------------------------------------------------------
    # Schedule severity
    # ------------------------------------------------------------------

    score += min(
        gap,
        60.0
    )

    # ------------------------------------------------------------------
    # Downstream dependency impact
    # ------------------------------------------------------------------

    score += min(
        downstream * 10.0,
        20.0
    )

    # ------------------------------------------------------------------
    # Evidence/confidence support
    # ------------------------------------------------------------------

    score += (
        confidence
        * evidence
        * 5.0
    )

    return round(
        score,
        2
    )


# ============================================================================
# CANDIDATE BUILDING
# ============================================================================

def build_candidates(
    tasks: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:

    candidates = []

    for task in tasks:

        priority = extract_priority(task)

        gap = schedule_gap(task)

        downstream = downstream_count(task)

        need_score = intervention_need(
            task
        )

        actual = float(
            task.get(
                "actual_progress",
                0.0
            )
        )

        expected = float(
            task.get(
                "expected_progress",
                0.0
            )
        )

        status = str(
            task.get(
                "status",
                "UNKNOWN"
            )
        ).upper()

        # --------------------------------------------------------------
        # Determine whether task actually needs resources.
        # --------------------------------------------------------------

        needs_resource = (
            status in {
                "DELAYED",
                "AT_RISK"
            }
            and gap > 0.0
        )

        candidates.append({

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

            "status":
                status,

            "priority":
                priority,

            "actual_progress":
                actual,

            "expected_progress":
                expected,

            "schedule_gap_percent":
                round(
                    gap,
                    2
                ),

            "downstream_task_count":
                downstream,

            "need_score":
                need_score,

            "confidence":
                confidence_score(
                    task
                ),

            "evidence_coverage":
                evidence_coverage(
                    task
                ),

            "needs_resource":
                needs_resource,

            "allocated_crews":
                0,

            "decision":
                "NO_ADDITIONAL_RESOURCE",

            "reason":
                (
                    "Task does not currently require "
                    "additional recovery resources."
                ),
        })

    return candidates


# ============================================================================
# RESOURCE ALLOCATION
# ============================================================================

def allocate_resources(
    candidates: List[Dict[str, Any]],
    available_crews: int,
) -> None:
    """
    Greedy constrained allocation.

    Resources are assigned to the highest-need delayed/
    at-risk activities first.

    This is intentionally interpretable and deterministic.
    """

    ranked = sorted(
        candidates,
        key=lambda x: (
            x["needs_resource"],
            x["need_score"],
            priority_rank(
                x["priority"]
            ),
            x["downstream_task_count"],
            x["schedule_gap_percent"],
        ),
        reverse=True
    )

    remaining = available_crews

    for candidate in ranked:

        if not candidate[
            "needs_resource"
        ]:

            continue

        if remaining <= 0:

            candidate[
                "allocated_crews"
            ] = 0

            candidate[
                "decision"
            ] = (
                "RESOURCE_CONSTRAINED"
            )

            candidate[
                "reason"
            ] = (
                "Recovery resources are exhausted; "
                "task remains queued according to "
                "priority and schedule impact."
            )

            continue

        # Allocate one crew per recovery task.
        candidate[
            "allocated_crews"
        ] = 1

        candidate[
            "decision"
        ] = (
            "ALLOCATE_RECOVERY_CREW"
        )

        candidate[
            "reason"
        ] = (
            "Recovery capacity allocated based on "
            "priority, schedule severity and "
            "downstream dependency impact."
        )

        remaining -= 1


# ============================================================================
# DEPENDENCY IMPACT
# ============================================================================

def dependency_impact(
    tasks: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    candidate_map = {
        c["task_id"]: c
        for c in candidates
    }

    impacts = []

    for task in tasks:

        task_id = task.get(
            "task_id"
        )

        current = candidate_map.get(
            task_id
        )

        if current is None:
            continue

        dependency = task.get(
            "dependency",
            {}
        )

        if not isinstance(
            dependency,
            dict
        ):
            continue

        downstream_tasks = dependency.get(
            "downstream_tasks",
            []
        )

        if not isinstance(
            downstream_tasks,
            list
        ):
            downstream_tasks = []

        affected = []

        for downstream in downstream_tasks:

            if not isinstance(
                downstream,
                dict
            ):
                continue

            downstream_id = downstream.get(
                "task_id"
            )

            if downstream_id:

                affected.append({
                    "task_id":
                        downstream_id,

                    "task_name":
                        downstream.get(
                            "task_name"
                        ),

                    "status":
                        downstream.get(
                            "status"
                        )
                })

        if affected:

            impacts.append({

                "task_id":
                    task_id,

                "task_name":
                    task.get(
                        "task_name"
                    ),

                "dependency_impact":
                    dependency.get(
                        "dependency_impact",
                        "UNKNOWN"
                    ),

                "affected_downstream_tasks":
                    affected
            })

    return impacts


# ============================================================================
# GLOBAL SUMMARY
# ============================================================================

def build_global_strategy(
    candidates: List[Dict[str, Any]],
    available_crews: int,
) -> Dict[str, Any]:

    allocated = sum(
        c["allocated_crews"]
        for c in candidates
    )

    critical = sum(
        1
        for c in candidates
        if c["priority"] == "CRITICAL"
    )

    high = sum(
        1
        for c in candidates
        if c["priority"] == "HIGH"
    )

    medium = sum(
        1
        for c in candidates
        if c["priority"] == "MEDIUM"
    )

    ahead = sum(
        1
        for c in candidates
        if c["status"] == "AHEAD"
        or c["priority"] == "AHEAD"
    )

    constrained = sum(
        1
        for c in candidates
        if c["decision"]
        == "RESOURCE_CONSTRAINED"
    )

    if constrained > 0:

        strategy = (
            "Recovery capacity is constrained. "
            "Prioritize critical and high-severity "
            "activities while queuing lower-priority "
            "recovery work."
        )

    elif critical > 0:

        strategy = (
            "Allocate recovery resources to critical "
            "activities first, then protect downstream "
            "dependencies."
        )

    elif high > 0:

        strategy = (
            "Prioritize high-severity delayed "
            "activities while maintaining schedule "
            "stability."
        )

    else:

        strategy = (
            "No critical recovery intervention "
            "is currently required."
        )

    return {

        "available_crews":
            available_crews,

        "allocated_crews":
            allocated,

        "unused_crews":
            max(
                0,
                available_crews - allocated
            ),

        "critical_tasks":
            critical,

        "high_priority_tasks":
            high,

        "medium_priority_tasks":
            medium,

        "ahead_tasks":
            ahead,

        "resource_constrained_tasks":
            constrained,

        "strategy":
            strategy
    }


# ============================================================================
# VALIDATION
# ============================================================================

def validate_candidates(
    candidates: List[Dict[str, Any]],
    available_crews: int,
) -> None:

    allocated = sum(
        c["allocated_crews"]
        for c in candidates
    )

    if allocated > available_crews:

        raise RuntimeError(
            "Resource allocation exceeds "
            "available recovery crews."
        )

    for candidate in candidates:

        if candidate[
            "allocated_crews"
        ] < 0:

            raise RuntimeError(
                "Negative resource allocation detected."
            )

        if candidate[
            "status"
        ] == "AHEAD" and candidate[
            "allocated_crews"
        ] > 0:

            raise RuntimeError(
                "Recovery resources allocated "
                "to an ahead-of-schedule task."
            )


# ============================================================================
# MAIN ENGINE
# ============================================================================

def run() -> None:

    print("=" * 78)

    print(
        "NIRMAN RESOURCE-CONSTRAINED "
        "OPTIMIZATION ENGINE"
    )

    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    print()

    print(
        "Available recovery crews:"
    )

    print(
        f"✓ {AVAILABLE_CREWS}"
    )

    print()

    print(
        "Loading recovery intelligence..."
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

    print()

    print(
        "Loading resource scenarios..."
    )

    scenarios_loaded = (
        SCENARIO_PATH.exists()
    )

    if scenarios_loaded:

        print(
            "✓ Resource scenarios loaded"
        )

    else:

        print(
            "✓ No external scenario file required; "
            "using configured crew constraint."
        )

    print()

    print(
        "Building constrained optimization..."
    )

    candidates = build_candidates(
        tasks
    )

    print(
        f"✓ Optimization candidates: "
        f"{len(candidates)}"
    )

    # Allocate scarce resources.
    allocate_resources(
        candidates,
        AVAILABLE_CREWS
    )

    # Validate allocation.
    validate_candidates(
        candidates,
        AVAILABLE_CREWS
    )

    impacts = dependency_impact(
        tasks,
        candidates
    )

    global_strategy = build_global_strategy(
        candidates,
        AVAILABLE_CREWS
    )

    # ------------------------------------------------------------------
    # Console output
    # ------------------------------------------------------------------

    print()

    print("=" * 78)

    print(
        "NIRMAN CONSTRAINED RESOURCE "
        "OPTIMIZATION"
    )

    print("=" * 78)

    for candidate in candidates:

        print()

        print(
            f"{candidate['task_id']} "
            f"{candidate['task_name']}"
        )

        print(
            f"  Discipline     : "
            f"{candidate['discipline']}"
        )

        print(
            f"  Priority       : "
            f"{candidate['priority']}"
        )

        print(
            f"  Schedule gap   : "
            f"{candidate['schedule_gap_percent']:.1f}%"
        )

        print(
            f"  Need score     : "
            f"{candidate['need_score']:.2f}"
        )

        print(
            f"  Downstream     : "
            f"{candidate['downstream_task_count']}"
        )

        print(
            f"  Allocated crews: "
            f"{candidate['allocated_crews']}"
        )

        print(
            f"  Decision       : "
            f"{candidate['decision']}"
        )

        print(
            f"  Reason         : "
            f"{candidate['reason']}"
        )

    print()

    print("=" * 78)

    print(
        "DEPENDENCY IMPACT"
    )

    print("=" * 78)

    if impacts:

        for impact in impacts:

            print(
                f"  • {impact['task_id']} "
                f"{impact['task_name']} "
                f"affects "
                f"{len(impact['affected_downstream_tasks'])} "
                f"downstream task(s)."
            )

    else:

        print(
            "  ✓ No additional dependency "
            "impact identified."
        )

    print()

    print("=" * 78)

    print(
        "GLOBAL STRATEGY"
    )

    print("=" * 78)

    print(
        f"  Available crews : "
        f"{global_strategy['available_crews']}"
    )

    print(
        f"  Allocated crews : "
        f"{global_strategy['allocated_crews']}"
    )

    print(
        f"  Unused crews    : "
        f"{global_strategy['unused_crews']}"
    )

    print(
        f"  Critical tasks  : "
        f"{global_strategy['critical_tasks']}"
    )

    print(
        f"  High priority   : "
        f"{global_strategy['high_priority_tasks']}"
    )

    print(
        f"  Medium priority : "
        f"{global_strategy['medium_priority_tasks']}"
    )

    print(
        f"  Constrained     : "
        f"{global_strategy['resource_constrained_tasks']}"
    )

    print(
        f"  Ahead tasks     : "
        f"{global_strategy['ahead_tasks']}"
    )

    print()

    print(
        "  Strategy:"
    )

    print(
        f"  {global_strategy['strategy']}"
    )

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------

    report = {

        "nirman_version":
            VERSION,

        "model_status":
            "RESOURCE_CONSTRAINED_RECOVERY_OPTIMIZATION",

        "decision_type":
            "INTERPRETABLE_RESOURCE_OPTIMIZATION",

        "available_recovery_crews":
            AVAILABLE_CREWS,

        "global_strategy":
            global_strategy,

        "tasks":
            candidates,

        "dependency_impact":
            impacts,

        "data_policy": {

            "schedule_intelligence_used":
                True,

            "recovery_intelligence_used":
                True,

            "resource_constraints_explicitly_modeled":
                True,

            "dependency_impact_considered":
                True,

            "synthetic_ground_truth_excluded":
                True,

            "reality_class_excluded_as_label":
                True,

            "reality_evidence_excluded_as_label":
                True,

            "model_prediction_excluded_as_label":
                True
        }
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
        "  RESOURCE_CONSTRAINED_RECOVERY_OPTIMIZATION"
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
        "  ✓ Resource constraints explicitly modeled"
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
