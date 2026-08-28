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

VERSION = "NIRMAN-CONSTRAINED-OPTIMIZER-1.1"

# ---------------------------------------------------------------------------
# PROJECT RESOURCE CONSTRAINT
# ---------------------------------------------------------------------------
# This represents the maximum number of additional recovery crews available
# for the current optimization cycle.
#
# Change this when actual resource availability is known.
# ---------------------------------------------------------------------------

AVAILABLE_CREWS = 2


# ============================================================================
# JSON HELPERS
# ============================================================================

def load_json(path: Path) -> Dict[str, Any]:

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


# ============================================================================
# NORMALIZATION
# ============================================================================

def normalize_priority(
    priority: Any
) -> str:

    """
    Convert different NIRMAN priority formats into a single string.

    Supported examples:

        "CRITICAL"

    or:

        {
            "level": "CRITICAL"
        }

    or:

        {
            "priority": "CRITICAL"
        }

    or:

        {
            "status": "CRITICAL"
        }
    """

    if isinstance(
        priority,
        str
    ):

        return priority.upper().strip()

    if isinstance(
        priority,
        dict
    ):

        for key in (
            "level",
            "priority",
            "name",
            "status",
            "value"
        ):

            value = priority.get(
                key
            )

            if isinstance(
                value,
                str
            ):

                return value.upper().strip()

    return "MEDIUM"


def priority_rank(
    priority: Any
) -> int:

    normalized = normalize_priority(
        priority
    )

    ranking = {

        "CRITICAL": 4,

        "HIGH": 3,

        "MEDIUM": 2,

        "AT_RISK": 2,

        "LOW": 1,

        "AHEAD": 1,

        "ON_TRACK": 1,
    }

    return ranking.get(
        normalized,
        0
    )


# ============================================================================
# SAFE VALUE EXTRACTION
# ============================================================================

def safe_float(
    value: Any,
    default: float = 0.0
) -> float:

    try:

        if isinstance(
            value,
            dict
        ):

            for key in (
                "value",
                "score",
                "percent",
                "completion",
                "deviation"
            ):

                if key in value:

                    return float(
                        value[key]
                    )

            return default

        return float(
            value
        )

    except (
        TypeError,
        ValueError
    ):

        return default


def safe_int(
    value: Any,
    default: int = 0
) -> int:

    try:

        if isinstance(
            value,
            dict
        ):

            for key in (
                "count",
                "value",
                "number"
            ):

                if key in value:

                    return int(
                        value[key]
                    )

            return default

        return int(
            value
        )

    except (
        TypeError,
        ValueError
    ):

        return default


# ============================================================================
# INTERVENTION NEED SCORE
# ============================================================================

def intervention_need(
    task: Dict[str, Any]
) -> float:

    """
    Calculate an interpretable priority score.

    The score is NOT an ML prediction.

    It combines:

        priority
        schedule deviation
        downstream dependency impact
        confidence
    """

    score = 0.0

    priority = normalize_priority(
        task.get(
            "priority",
            "MEDIUM"
        )
    )

    # Priority contribution
    score += (
        priority_rank(priority)
        * 20.0
    )

    # Schedule deviation contribution
    deviation = safe_float(
        task.get(
            "deviation",
            0.0
        )
    )

    if deviation < 0:

        score += abs(
            deviation
        )

    # Downstream dependency contribution
    downstream = safe_int(
        task.get(
            "downstream_tasks",
            0
        )
    )

    score += (
        downstream
        * 10.0
    )

    # Confidence contribution
    confidence = safe_float(
        task.get(
            "confidence",
            0.0
        )
    )

    score += (
        confidence
        * 5.0
    )

    return round(
        score,
        2
    )


# ============================================================================
# RECOVERY DATA EXTRACTION
# ============================================================================

def extract_recovery_tasks(
    recovery: Dict[str, Any]
) -> List[Dict[str, Any]]:

    """
    Extract task records from the recovery report.

    Handles the current NIRMAN recovery schema while remaining tolerant
    of small schema differences between module versions.
    """

    tasks = recovery.get(
        "tasks",
        []
    )

    if not isinstance(
        tasks,
        list
    ):

        return []

    return tasks


# ============================================================================
# RESOURCE SCENARIO EXTRACTION
# ============================================================================

def extract_resource_tasks(
    resources: Dict[str, Any]
) -> List[Dict[str, Any]]:

    tasks = resources.get(
        "tasks",
        []
    )

    if not isinstance(
        tasks,
        list
    ):

        return []

    return tasks


# ============================================================================
# BUILD OPTIMIZATION CANDIDATES
# ============================================================================

def build_candidates(
    recovery: Dict[str, Any],
    resources: Dict[str, Any]
) -> List[Dict[str, Any]]:

    recovery_tasks = extract_recovery_tasks(
        recovery
    )

    resource_tasks = extract_resource_tasks(
        resources
    )

    resource_map = {}

    for task in resource_tasks:

        task_id = task.get(
            "task_id"
        )

        if task_id:

            resource_map[
                task_id
            ] = task

    candidates = []

    for task in recovery_tasks:

        task_id = task.get(
            "task_id"
        )

        if not task_id:
            continue

        # ---------------------------------------------------------------
        # NORMALIZE PRIORITY
        # ---------------------------------------------------------------

        priority = normalize_priority(
            task.get(
                "priority",
                "MEDIUM"
            )
        )

        # ---------------------------------------------------------------
        # DEVIATION
        # ---------------------------------------------------------------

        deviation = safe_float(
            task.get(
                "schedule_deviation",
                task.get(
                    "deviation",
                    0.0
                )
            )
        )

        # ---------------------------------------------------------------
        # CONFIDENCE
        # ---------------------------------------------------------------

        confidence = safe_float(
            task.get(
                "confidence",
                0.0
            )
        )

        # ---------------------------------------------------------------
        # DOWNSTREAM IMPACT
        # ---------------------------------------------------------------

        downstream = safe_int(
            task.get(
                "downstream_tasks",
                task.get(
                    "downstream",
                    0
                )
            )
        )

        # ---------------------------------------------------------------
        # RESOURCE SCENARIO
        # ---------------------------------------------------------------

        resource_task = resource_map.get(
            task_id,
            {}
        )

        scenario = resource_task.get(
            "selected_scenario",
            resource_task.get(
                "scenario",
                "NO_INTERVENTION"
            )
        )

        if isinstance(
            scenario,
            dict
        ):

            scenario = (
                scenario.get(
                    "name"
                )
                or scenario.get(
                    "type"
                )
                or "NO_INTERVENTION"
            )

        # ---------------------------------------------------------------
        # NEED SCORE
        # ---------------------------------------------------------------

        score_input = {

            "priority": priority,

            "deviation": deviation,

            "downstream_tasks":
                downstream,

            "confidence":
                confidence,
        }

        need_score = intervention_need(
            score_input
        )

        # ---------------------------------------------------------------
        # CANDIDATE
        # ---------------------------------------------------------------

        candidates.append({

            "task_id":
                task_id,

            "task_name":
                task.get(
                    "task_name",
                    task.get(
                        "name",
                        task_id
                    )
                ),

            "discipline":
                task.get(
                    "discipline",
                    "UNKNOWN"
                ),

            "priority":
                priority,

            "deviation":
                deviation,

            "confidence":
                confidence,

            "downstream_tasks":
                downstream,

            "recommended_scenario":
                scenario,

            "need_score":
                need_score,
        })

    return candidates


# ============================================================================
# RESOURCE ALLOCATION
# ============================================================================

def allocate_crews(
    candidates: List[Dict[str, Any]],
    available_crews: int
) -> List[Dict[str, Any]]:

    """
    Allocate scarce recovery crews according to interpretable priority.

    Rules:

        1. Delayed tasks are eligible.
        2. AHEAD tasks receive no recovery crew.
        3. Higher priority receives resources first.
        4. Higher downstream impact increases priority.
        5. Each task receives at most one crew in this allocation cycle.
    """

    ordered = sorted(

        candidates,

        key=lambda task: (
            task["need_score"],
            priority_rank(
                task["priority"]
            ),
            task["downstream_tasks"],
        ),

        reverse=True
    )

    remaining = max(
        0,
        int(
            available_crews
        )
    )

    allocations = []

    for task in ordered:

        deviation = safe_float(
            task.get(
                "deviation",
                0.0
            )
        )

        priority = normalize_priority(
            task.get(
                "priority",
                "MEDIUM"
            )
        )

        needs_recovery = (

            deviation < 0

            and priority
            not in {
                "AHEAD",
                "ON_TRACK"
            }
        )

        # ---------------------------------------------------------------
        # ALLOCATION
        # ---------------------------------------------------------------

        if not needs_recovery:

            allocated = 0

            decision = (
                "NO_ADDITIONAL_RESOURCE"
            )

            reason = (
                "Task does not currently require "
                "additional recovery resources."
            )

        elif remaining > 0:

            allocated = 1

            remaining -= 1

            decision = (
                "ALLOCATE_RECOVERY_CREW"
            )

            reason = (
                "Scarce recovery capacity allocated "
                "based on schedule severity, task "
                "priority and downstream impact."
            )

        else:

            allocated = 0

            decision = (
                "RESOURCE_CONSTRAINED"
            )

            reason = (
                "Task requires recovery, but all "
                "available recovery crews have already "
                "been allocated to higher-impact work."
            )

        result = dict(
            task
        )

        result.update({

            "allocated_crews":
                allocated,

            "decision":
                decision,

            "decision_reason":
                reason,
        })

        allocations.append(
            result
        )

    return allocations


# ============================================================================
# DEPENDENCY IMPACT
# ============================================================================

def dependency_impact(
    allocations: List[Dict[str, Any]]
) -> List[str]:

    messages = []

    allocated_ids = {

        task["task_id"]

        for task in allocations

        if task.get(
            "allocated_crews",
            0
        ) > 0
    }

    for task in allocations:

        task_id = task.get(
            "task_id"
        )

        priority = normalize_priority(
            task.get(
                "priority",
                "MEDIUM"
            )
        )

        downstream = safe_int(
            task.get(
                "downstream_tasks",
                0
            )
        )

        if priority == "CRITICAL":

            if task_id in allocated_ids:

                messages.append(
                    f"{task_id} receives recovery "
                    f"resources because it is critical."
                )

            else:

                messages.append(
                    f"WARNING: {task_id} is critical "
                    f"but remains resource constrained."
                )

        if downstream > 0:

            messages.append(
                f"{task_id} has {downstream} "
                f"downstream activity connection(s)."
            )

    return messages


# ============================================================================
# GLOBAL STRATEGY
# ============================================================================

def global_strategy(
    allocations: List[Dict[str, Any]],
    available_crews: int
) -> Dict[str, Any]:

    allocated = sum(

        safe_int(
            task.get(
                "allocated_crews",
                0
            )
        )

        for task in allocations
    )

    constrained = [

        task["task_id"]

        for task in allocations

        if task.get(
            "decision"
        )
        == "RESOURCE_CONSTRAINED"
    ]

    critical = [

        task["task_id"]

        for task in allocations

        if normalize_priority(
            task.get(
                "priority",
                "MEDIUM"
            )
        )
        == "CRITICAL"
    ]

    high = [

        task["task_id"]

        for task in allocations

        if normalize_priority(
            task.get(
                "priority",
                "MEDIUM"
            )
        )
        == "HIGH"
    ]

    ahead = [

        task["task_id"]

        for task in allocations

        if normalize_priority(
            task.get(
                "priority",
                "MEDIUM"
            )
        )
        == "AHEAD"
    ]

    return {

        "available_crews":
            available_crews,

        "allocated_crews":
            allocated,

        "unused_crews":
            max(
                0,
                available_crews
                - allocated
            ),

        "critical_tasks":
            critical,

        "high_priority_tasks":
            high,

        "resource_constrained_tasks":
            constrained,

        "ahead_tasks":
            ahead,

        "optimization_objective":
            "MINIMIZE_PROJECT_DELAY",

        "strategy":
            (
                "Allocate scarce recovery resources "
                "to the highest-impact delayed activities "
                "while protecting downstream dependencies."
            ),
    }


# ============================================================================
# MAIN ENGINE
# ============================================================================

def run() -> None:

    print(
        "=" * 78
    )

    print(
        "NIRMAN RESOURCE-CONSTRAINED "
        "OPTIMIZATION ENGINE"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    print(
        "\nAvailable recovery crews:"
    )

    print(
        f"✓ {AVAILABLE_CREWS}"
    )

    # -----------------------------------------------------------------------
    # RECOVERY INTELLIGENCE
    # -----------------------------------------------------------------------

    print(
        "\nLoading recovery intelligence..."
    )

    if not RECOVERY_PATH.exists():

        raise FileNotFoundError(
            f"Recovery report not found:\n"
            f"{RECOVERY_PATH}"
        )

    recovery = load_json(
        RECOVERY_PATH
    )

    print(
        f"✓ Recovery tasks: "
        f"{len(recovery.get('tasks', []))}"
    )

    # -----------------------------------------------------------------------
    # RESOURCE INTELLIGENCE
    # -----------------------------------------------------------------------

    print(
        "\nLoading resource scenarios..."
    )

    if not RESOURCE_PATH.exists():

        raise FileNotFoundError(
            f"Resource optimization report not found:\n"
            f"{RESOURCE_PATH}"
        )

    resources = load_json(
        RESOURCE_PATH
    )

    print(
        "✓ Resource scenarios loaded"
    )

    # -----------------------------------------------------------------------
    # OPTIMIZATION
    # -----------------------------------------------------------------------

    print(
        "\nBuilding constrained optimization..."
    )

    candidates = build_candidates(
        recovery,
        resources
    )

    print(
        f"✓ Optimization candidates: "
        f"{len(candidates)}"
    )

    allocations = allocate_crews(
        candidates,
        AVAILABLE_CREWS
    )

    impacts = dependency_impact(
        allocations
    )

    strategy = global_strategy(
        allocations,
        AVAILABLE_CREWS
    )

    # -----------------------------------------------------------------------
    # REPORT
    # -----------------------------------------------------------------------

    report = {

        "nirman_version":
            VERSION,

        "model_status":
            (
                "RESOURCE_CONSTRAINED_"
                "RECOVERY_OPTIMIZATION"
            ),

        "optimization": {

            "objective":
                "MINIMIZE_PROJECT_DELAY",

            "available_crews":
                AVAILABLE_CREWS,

            "allocated_crews":
                strategy[
                    "allocated_crews"
                ],

            "unused_crews":
                strategy[
                    "unused_crews"
                ],
        },

        "task_allocations":
            allocations,

        "dependency_impact":
            impacts,

        "global_strategy":
            strategy,

        "data_policy": {

            "schedule_intelligence_used":
                True,

            "recovery_intelligence_used":
                True,

            "resource_constraints_used":
                True,

            "dependency_impact_used":
                True,

            "synthetic_ground_truth_excluded":
                True,

            "reality_class_excluded_as_label":
                True,

            "reality_evidence_excluded_as_label":
                True,

            "model_prediction_excluded_as_label":
                True,
        },
    }

    save_json(
        OUTPUT_PATH,
        report
    )

    # -----------------------------------------------------------------------
    # CONSOLE OUTPUT
    # -----------------------------------------------------------------------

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
            f"  Discipline     : "
            f"{task['discipline']}"
        )

        print(
            f"  Priority       : "
            f"{task['priority']}"
        )

        deviation = safe_float(
            task.get(
                "deviation",
                0.0
            )
        )

        if deviation < 0:

            print(
                f"  Schedule gap   : "
                f"{abs(deviation):.1f}%"
            )

        else:

            print(
                "  Schedule gap   : "
                "0.0%"
            )

        print(
            f"  Need score     : "
            f"{task['need_score']:.2f}"
        )

        print(
            f"  Downstream     : "
            f"{task['downstream_tasks']}"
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
        "DEPENDENCY IMPACT"
    )

    print(
        "=" * 78
    )

    if impacts:

        for message in impacts:

            print(
                f"  • {message}"
            )

    else:

        print(
            "  ✓ No additional dependency "
            "impact identified."
        )

    print(
        "\n"
        + "=" * 78
    )

    print(
        "GLOBAL STRATEGY"
    )

    print(
        "=" * 78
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

    print(
        f"  Critical tasks  : "
        f"{len(strategy['critical_tasks'])}"
    )

    print(
        f"  High priority   : "
        f"{len(strategy['high_priority_tasks'])}"
    )

    print(
        f"  Constrained     : "
        f"{len(strategy['resource_constrained_tasks'])}"
    )

    print(
        f"  Ahead tasks     : "
        f"{len(strategy['ahead_tasks'])}"
    )

    print(
        f"\n  Strategy:"
    )

    print(
        f"  {strategy['strategy']}"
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
