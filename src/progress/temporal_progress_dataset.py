from __future__ import annotations

"""
NIRMAN — TEMPORAL PROGRESS DATASET ENGINE

Version 2.0

Purpose
-------
Combines:

    Multimodal static features
            +
    Human-verified dated observations
            ↓
    Temporal training dataset

GROUND-TRUTH POLICY
-------------------
Only observations from:

    verified_temporal_observations.json

with:

    target_source =
    HUMAN_VERIFIED_CONSTRUCTION_OBSERVATION

are accepted as ground truth.

Reality class, reality evidence, and model predictions
are NEVER used as labels.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(__file__).resolve().parents[2]

PROGRESS = (
    ROOT
    / "data"
    / "processed"
    / "progress"
)

MULTIMODAL_PATH = (
    PROGRESS
    / "multimodal_features.json"
)

VERIFIED_OBSERVATIONS_PATH = (
    PROGRESS
    / "verified_temporal_observations.json"
)

OUTPUT_PATH = (
    PROGRESS
    / "temporal_progress_dataset.json"
)

TRAINING_OUTPUT_PATH = (
    PROGRESS
    / "temporal_training_dataset.json"
)

VERSION = "NIRMAN-TEMPORAL-DATASET-2.0"

HUMAN_SOURCE = (
    "HUMAN_VERIFIED_CONSTRUCTION_OBSERVATION"
)


# ======================================================================
# BASIC HELPERS
# ======================================================================

def load_json(path: Path) -> Dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def save_json(
    path: Path,
    data: Dict[str, Any],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


def validate_date(
    value: Any,
) -> str:

    if not isinstance(
        value,
        str,
    ):
        raise ValueError(
            "observation_date must be a string"
        )

    datetime.strptime(
        value,
        "%Y-%m-%d",
    )

    return value


def validate_completion(
    value: Any,
) -> float:

    if value is None:
        raise ValueError(
            "target_completion cannot be None"
        )

    value = float(value)

    if not 0.0 <= value <= 100.0:
        raise ValueError(
            "target_completion must be "
            "between 0 and 100"
        )

    return value


def validate_confidence(
    value: Any,
) -> float:

    value = float(value)

    if not 0.0 <= value <= 1.0:
        raise ValueError(
            "verification_confidence must be "
            "between 0 and 1"
        )

    return value


# ======================================================================
# VERIFIED OBSERVATION LOADER
# ======================================================================

def load_verified_observations() -> List[Dict[str, Any]]:
    print(
        "Loading human-verified "
        "temporal observations..."
    )

    data = load_json(
        VERIFIED_OBSERVATIONS_PATH
    )

    observations = data.get(
        "observations",
        [],
    )

    if not isinstance(
        observations,
        list,
    ):
        raise ValueError(
            "'observations' must be a list"
        )

    verified = []

    for obs in observations:

        if not isinstance(
            obs,
            dict,
        ):
            continue

        # --------------------------------------------------------------
        # Ground-truth source protection.
        # --------------------------------------------------------------

        if obs.get(
            "target_source"
        ) != HUMAN_SOURCE:

            continue

        bim_id = obs.get(
            "bim_global_id"
        )

        if not bim_id:
            continue

        date = validate_date(
            obs.get(
                "observation_date"
            )
        )

        completion = validate_completion(
            obs.get(
                "target_completion"
            )
        )

        confidence = validate_confidence(
            obs.get(
                "verification_confidence",
                1.0,
            )
        )

        verified.append(
            {
                "bim_global_id":
                    str(bim_id),

                "name":
                    obs.get(
                        "name",
                        "",
                    ),

                "ifc_class":
                    obs.get(
                        "ifc_class",
                        "",
                    ),

                "storey":
                    obs.get(
                        "storey",
                        "",
                    ),

                "discipline":
                    obs.get(
                        "discipline",
                        "",
                    ),

                "observation_date":
                    date,

                "target_completion":
                    completion,

                "target_source":
                    HUMAN_SOURCE,

                "verification_confidence":
                    confidence,

                "verification_notes":
                    obs.get(
                        "verification_notes",
                        "",
                    ),

                # ------------------------------------------------------
                # Explicit leakage protection.
                # ------------------------------------------------------

                "reality_class":
                    None,

                "reality_evidence":
                    None,

                "model_prediction":
                    None,
            }
        )

    print(
        f"✓ Human-verified observations: "
        f"{len(verified)}"
    )

    return verified


# ======================================================================
# DUPLICATE / SORTING
# ======================================================================

def clean_and_sort_observations(
    observations: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    unique = {}

    duplicates = 0

    for obs in observations:

        key = (
            obs["bim_global_id"],
            obs["observation_date"],
        )

        if key in unique:
            duplicates += 1
            continue

        unique[key] = obs

    if duplicates:
        print(
            f"✓ Removed duplicate observations: "
            f"{duplicates}"
        )

    result = list(
        unique.values()
    )

    result.sort(
        key=lambda x: (
            x["bim_global_id"],
            x["observation_date"],
        )
    )

    return result


# ======================================================================
# GROUP BY BIM OBJECT
# ======================================================================

def group_observations(
    observations: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:

    groups: Dict[
        str,
        List[Dict[str, Any]]
    ] = {}

    for obs in observations:

        bim_id = obs[
            "bim_global_id"
        ]

        groups.setdefault(
            bim_id,
            [],
        ).append(
            obs
        )

    for bim_id in groups:

        groups[bim_id].sort(
            key=lambda x:
                x["observation_date"]
        )

    return groups


# ======================================================================
# TEMPORAL PAIRS
# ======================================================================

def generate_temporal_pairs(
    groups: Dict[
        str,
        List[Dict[str, Any]]
    ],
    multimodal_lookup: Dict[
        str,
        Dict[str, Any]
    ],
) -> List[Dict[str, Any]]:

    pairs = []

    for bim_id, observations in groups.items():

        if len(observations) < 2:
            continue

        static_features = (
            multimodal_lookup.get(
                bim_id
            )
        )

        if static_features is None:
            continue

        for i in range(
            len(observations) - 1
        ):

            current = observations[i]

            for j in range(
                i + 1,
                len(observations)
            ):

                future = observations[j]

                date_1 = datetime.strptime(
                    current[
                        "observation_date"
                    ],
                    "%Y-%m-%d",
                )

                date_2 = datetime.strptime(
                    future[
                        "observation_date"
                    ],
                    "%Y-%m-%d",
                )

                delta_days = (
                    date_2 - date_1
                ).days

                if delta_days <= 0:
                    continue

                completion_change = (
                    future[
                        "target_completion"
                    ]
                    -
                    current[
                        "target_completion"
                    ]
                )

                pairs.append(
                    {
                        "bim_global_id":
                            bim_id,

                        "name":
                            static_features.get(
                                "name",
                                current.get(
                                    "name",
                                    "",
                                ),
                            ),

                        "ifc_class":
                            static_features.get(
                                "ifc_class",
                                current.get(
                                    "ifc_class",
                                    "",
                                ),
                            ),

                        "storey":
                            static_features.get(
                                "storey",
                                current.get(
                                    "storey",
                                    "",
                                ),
                            ),

                        "discipline":
                            static_features.get(
                                "discipline",
                                current.get(
                                    "discipline",
                                    "",
                                ),
                            ),

                        "observation_date_t1":
                            current[
                                "observation_date"
                            ],

                        "observation_date_t2":
                            future[
                                "observation_date"
                            ],

                        "days_between":
                            delta_days,

                        "completion_t1":
                            current[
                                "target_completion"
                            ],

                        "completion_t2":
                            future[
                                "target_completion"
                            ],

                        "completion_change":
                            completion_change,

                        "confidence_t1":
                            current[
                                "verification_confidence"
                            ],

                        "confidence_t2":
                            future[
                                "verification_confidence"
                            ],

                        "target_source_t1":
                            HUMAN_SOURCE,

                        "target_source_t2":
                            HUMAN_SOURCE,

                        # --------------------------------------------------
                        # Static multimodal features.
                        # --------------------------------------------------

                        "multimodal_features":
                            static_features,
                    }
                )

    return pairs


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running temporal-dataset tests..."
    )

    # Date
    assert validate_date(
        "2026-08-28"
    ) == "2026-08-28"

    # Completion
    assert validate_completion(
        60
    ) == 60.0

    # Confidence
    assert validate_confidence(
        0.9
    ) == 0.9

    # Pair logic
    groups = {
        "TEST": [
            {
                "bim_global_id":
                    "TEST",
                "observation_date":
                    "2026-08-01",
                "target_completion":
                    20.0,
                "verification_confidence":
                    0.9,
            },
            {
                "bim_global_id":
                    "TEST",
                "observation_date":
                    "2026-08-10",
                "target_completion":
                    50.0,
                "verification_confidence":
                    0.9,
            },
        ]
    }

    lookup = {
        "TEST": {
            "bim_global_id":
                "TEST",
            "name":
                "TEST",
            "ifc_class":
                "IfcWall",
            "storey":
                "GROUND",
            "discipline":
                "ARCHITECTURAL",
        }
    }

    pairs = generate_temporal_pairs(
        groups,
        lookup,
    )

    assert len(pairs) == 1

    assert (
        pairs[0]["completion_change"]
        == 30.0
    )

    # Ground-truth protection
    assert (
        pairs[0]["target_source_t1"]
        == HUMAN_SOURCE
    )

    assert (
        pairs[0]["target_source_t2"]
        == HUMAN_SOURCE
    )

    print(
        "✓ Date validation test passed"
    )

    print(
        "✓ Completion validation test passed"
    )

    print(
        "✓ Confidence validation test passed"
    )

    print(
        "✓ Temporal pair test passed"
    )

    print(
        "✓ Ground-truth protection test passed"
    )

    print(
        "✓ All temporal-dataset tests passed"
    )


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN TEMPORAL PROGRESS DATASET ENGINE"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    run_tests()

    print()

    # --------------------------------------------------------------
    # Load multimodal data.
    # --------------------------------------------------------------

    print(
        "Loading multimodal feature dataset..."
    )

    multimodal_data = load_json(
        MULTIMODAL_PATH
    )

    multimodal_objects = (
        multimodal_data.get(
            "objects",
            [],
        )
    )

    multimodal_lookup = {}

    for obj in multimodal_objects:

        bim_id = obj.get(
            "bim_global_id"
        )

        if bim_id:
            multimodal_lookup[
                str(bim_id)
            ] = obj

    print(
        f"✓ Multimodal feature objects: "
        f"{len(multimodal_lookup)}"
    )

    # --------------------------------------------------------------
    # Load human observations.
    # --------------------------------------------------------------

    observations = (
        load_verified_observations()
    )

    observations = (
        clean_and_sort_observations(
            observations
        )
    )

    groups = group_observations(
        observations
    )

    # --------------------------------------------------------------
    # Statistics.
    # --------------------------------------------------------------

    objects_with_observations = (
        len(groups)
    )

    objects_with_multiple_dates = sum(
        1
        for items in groups.values()
        if len(items) >= 2
    )

    # --------------------------------------------------------------
    # Build temporal-ready object records.
    # --------------------------------------------------------------

    temporal_objects = []

    for bim_id, items in groups.items():

        static = multimodal_lookup.get(
            bim_id
        )

        if static is None:
            continue

        temporal_objects.append(
            {
                "bim_global_id":
                    bim_id,

                "name":
                    static.get(
                        "name",
                        items[0].get(
                            "name",
                            "",
                        ),
                    ),

                "ifc_class":
                    static.get(
                        "ifc_class",
                        items[0].get(
                            "ifc_class",
                            "",
                        ),
                    ),

                "storey":
                    static.get(
                        "storey",
                        items[0].get(
                            "storey",
                            "",
                        ),
                    ),

                "discipline":
                    static.get(
                        "discipline",
                        items[0].get(
                            "discipline",
                            "",
                        ),
                    ),

                "temporal_observations":
                    items,

                # --------------------------------------------------
                # No single target is used here.
                # The temporal sequence is the ground truth.
                # --------------------------------------------------

                "target_completion":
                    None,

                "target_source":
                    HUMAN_SOURCE,
            }
        )

    # --------------------------------------------------------------
    # Generate training pairs.
    # --------------------------------------------------------------

    pairs = generate_temporal_pairs(
        groups,
        multimodal_lookup,
    )

    # --------------------------------------------------------------
    # Build output.
    # --------------------------------------------------------------

    training_ready = (
        len(pairs) > 0
    )

    output = {

        "nirman_version":
            VERSION,

        "generated_at":
            datetime.now().isoformat(),

        "purpose":
            (
                "Temporal construction-progress "
                "dataset using multimodal features "
                "and human-verified dated observations."
            ),

        "ground_truth_policy":
            {
                "source":
                    HUMAN_SOURCE,

                "reality_class_is_label":
                    False,

                "reality_evidence_is_label":
                    False,

                "model_prediction_is_label":
                    False,

                "human_verified_completion_required":
                    True,
            },

        "summary":
            {
                "multimodal_objects":
                    len(multimodal_lookup),

                "verified_observations":
                    len(observations),

                "objects_with_observations":
                    objects_with_observations,

                "objects_with_multiple_dates":
                    objects_with_multiple_dates,

                "training_pairs":
                    len(pairs),

                "training_ready":
                    training_ready,
            },

        "temporal_schema":
            {
                "observation_date":
                    "YYYY-MM-DD",

                "target_completion":
                    "0-100% human verified",

                "verification_confidence":
                    "0-1 human confidence",

                "training_pair":
                    "t1 -> t2 temporal progression",
            },

        "objects":
            temporal_objects,

        "training_pairs":
            pairs,

        "next_stage":
            (
                "MULTIMODAL TEMPORAL ML/DL TRAINING"
                if training_ready
                else
                "COLLECT MULTIPLE DATED OBSERVATIONS"
            ),
    }

    save_json(
        OUTPUT_PATH,
        output,
    )

    training_output = {

        "nirman_version":
            VERSION,

        "generated_at":
            datetime.now().isoformat(),

        "training_ready":
            training_ready,

        "pair_count":
            len(pairs),

        "pairs":
            pairs,

        "ground_truth_policy":
            {
                "target_source":
                    HUMAN_SOURCE,

                "reality_class_used_as_label":
                    False,

                "reality_evidence_used_as_label":
                    False,

                "model_prediction_used_as_label":
                    False,
            },
    }

    save_json(
        TRAINING_OUTPUT_PATH,
        training_output,
    )

    # --------------------------------------------------------------
    # Console summary.
    # --------------------------------------------------------------

    print()

    print(
        "=" * 78
    )

    print(
        "NIRMAN TEMPORAL PROGRESS DATASET"
    )

    print(
        "=" * 78
    )

    print(
        f"Multimodal objects          : "
        f"{len(multimodal_lookup)}"
    )

    print(
        f"Verified observations       : "
        f"{len(observations)}"
    )

    print(
        f"Objects with observations   : "
        f"{objects_with_observations}"
    )

    print(
        f"Objects with multiple dates : "
        f"{objects_with_multiple_dates}"
    )

    print(
        f"Training pairs              : "
        f"{len(pairs)}"
    )

    print(
        f"Training ready              : "
        f"{training_ready}"
    )

    print()

    print(
        "GROUND-TRUTH POLICY"
    )

    print(
        "  ✓ Human-verified completion"
    )

    print(
        "  ✓ Observation date"
    )

    print(
        "  ✓ Verification confidence"
    )

    print(
        "  ✗ Reality class as label"
    )

    print(
        "  ✗ Reality evidence as label"
    )

    print(
        "  ✗ Model prediction as label"
    )

    print()

    print(
        "OUTPUT"
    )

    print(
        f"  {OUTPUT_PATH}"
    )

    print(
        f"  {TRAINING_OUTPUT_PATH}"
    )

    print()

    print(
        "NEXT STAGE"
    )

    if training_ready:

        print(
            "  MULTIMODAL TEMPORAL ML/DL TRAINING"
        )

    else:

        print(
            "  Collect another dated observation "
            "for the same BIM objects."
        )

        print(
            "  Then rerun this dataset generator."
        )

        print(
            "  Training requires at least one "
            "valid t1 → t2 pair."
        )

    print(
        "=" * 78
    )

    return output


if __name__ == "__main__":

    try:

        run()

    except KeyboardInterrupt:

        print(
            "\nProcess cancelled."
        )

    except Exception as exc:

        print(
            "\nERROR:"
        )

        print(
            str(exc)
        )

        raise
