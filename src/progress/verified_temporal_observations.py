"""
NIRMAN VERIFIED TEMPORAL OBSERVATIONS
=====================================

Creates and validates human-verified dated construction-progress
observations.

IMPORTANT:
- Reality classes are NOT ground truth.
- Evidence scores are NOT ground truth.
- Model predictions are NOT ground truth.
- target_completion must come from an explicitly verified observation.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parents[2]
PROGRESS = ROOT / "data" / "processed" / "progress"

MULTIMODAL_PATH = PROGRESS / "multimodal_features.json"
OUTPUT_PATH = PROGRESS / "verified_temporal_observations.json"
TRAINING_PATH = PROGRESS / "temporal_training_dataset.json"

VERSION = "NIRMAN-TEMPORAL-OBS-1.0"


# ======================================================================
# HELPERS
# ======================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


# ======================================================================
# VALIDATION
# ======================================================================

def valid_date(value: str) -> bool:
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except Exception:
        return False


def validate_completion(value: Any) -> bool:
    try:
        value = float(value)
    except Exception:
        return False

    return 0.0 <= value <= 100.0


def validate_observation(
    observation: Dict[str, Any],
    valid_object_ids: set[str],
) -> tuple[bool, str]:

    required = [
        "bim_global_id",
        "observation_date",
        "target_completion",
        "verification_source",
        "verifier",
        "confidence",
    ]

    for key in required:
        if key not in observation:
            return False, f"Missing field: {key}"

    object_id = str(
        observation["bim_global_id"]
    )

    if object_id not in valid_object_ids:
        return False, "Unknown BIM object ID"

    if not valid_date(
        str(observation["observation_date"])
    ):
        return False, "Invalid observation date"

    if not validate_completion(
        observation["target_completion"]
    ):
        return False, "target_completion must be between 0 and 100"

    try:
        confidence = float(
            observation["confidence"]
        )
    except Exception:
        return False, "Invalid confidence"

    if not 0.0 <= confidence <= 1.0:
        return False, "confidence must be between 0 and 1"

    source = str(
        observation["verification_source"]
    ).upper()

    forbidden_sources = {
        "REALITY_CLASS",
        "HEURISTIC",
        "MODEL_PREDICTION",
        "EVIDENCE_SCORE",
        "AUTOMATIC_INFERENCE",
    }

    if source in forbidden_sources:
        return False, (
            "Heuristic/model-derived values cannot "
            "be used as ground truth"
        )

    return True, "VALID"


# ======================================================================
# LOAD BIM OBJECTS
# ======================================================================

def load_valid_object_ids() -> set[str]:
    if not MULTIMODAL_PATH.exists():
        raise FileNotFoundError(
            f"Missing: {MULTIMODAL_PATH}"
        )

    data = load_json(
        MULTIMODAL_PATH
    )

    objects = data.get(
        "objects",
        []
    )

    ids = set()

    for obj in objects:
        if isinstance(obj, dict):
            object_id = obj.get(
                "bim_global_id"
            )

            if object_id:
                ids.add(str(object_id))

    return ids


# ======================================================================
# OBSERVATION CREATION
# ======================================================================

def create_observation(
    bim_global_id: str,
    observation_date: str,
    target_completion: float,
    verification_source: str,
    verifier: str,
    confidence: float,
    notes: str = "",
) -> Dict[str, Any]:

    return {
        "bim_global_id": str(
            bim_global_id
        ),
        "observation_date": str(
            observation_date
        ),
        "target_completion": float(
            target_completion
        ),
        "verification_source": str(
            verification_source
        ),
        "verifier": str(
            verifier
        ),
        "confidence": float(
            confidence
        ),
        "notes": str(
            notes
        ),
        "created_at": now_iso(),
    }


# ======================================================================
# TEMPORAL SEQUENCES
# ======================================================================

def build_temporal_sequences(
    observations: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:

    grouped: Dict[
        str,
        List[Dict[str, Any]]
    ] = {}

    for observation in observations:

        object_id = str(
            observation["bim_global_id"]
        )

        grouped.setdefault(
            object_id,
            []
        ).append(
            observation
        )

    for object_id in grouped:

        grouped[object_id].sort(
            key=lambda x: x[
                "observation_date"
            ]
        )

    return grouped


# ======================================================================
# TRAINING PAIRS
# ======================================================================

def build_training_pairs(
    sequences: Dict[
        str,
        List[Dict[str, Any]]
    ],
) -> List[Dict[str, Any]]:

    pairs = []

    for object_id, sequence in sequences.items():

        for i in range(
            len(sequence) - 1
        ):

            previous = sequence[i]
            current = sequence[i + 1]

            previous_date = datetime.fromisoformat(
                previous[
                    "observation_date"
                ].replace("Z", "+00:00")
            )

            current_date = datetime.fromisoformat(
                current[
                    "observation_date"
                ].replace("Z", "+00:00")
            )

            delta_days = (
                current_date -
                previous_date
            ).total_seconds() / 86400.0

            if delta_days <= 0:
                continue

            progress_delta = (
                float(
                    current[
                        "target_completion"
                    ]
                )
                -
                float(
                    previous[
                        "target_completion"
                    ]
                )
            )

            pairs.append(
                {
                    "bim_global_id": object_id,
                    "observation_t0": previous[
                        "observation_date"
                    ],
                    "observation_t1": current[
                        "observation_date"
                    ],
                    "completion_t0": float(
                        previous[
                            "target_completion"
                        ]
                    ),
                    "completion_t1": float(
                        current[
                            "target_completion"
                        ]
                    ),
                    "progress_delta": float(
                        progress_delta
                    ),
                    "delta_days": float(
                        delta_days
                    ),
                }
            )

    return pairs


# ======================================================================
# OUTPUT
# ======================================================================

def build_output(
    valid_object_ids: set[str],
) -> Dict[str, Any]:

    observations: List[
        Dict[str, Any]
    ] = []

    sequences = build_temporal_sequences(
        observations
    )

    training_pairs = build_training_pairs(
        sequences
    )

    return {
        "nirman_version": VERSION,
        "generated_at": now_iso(),
        "purpose": (
            "Verified temporal construction-progress "
            "observation dataset"
        ),
        "input": str(
            MULTIMODAL_PATH
        ),
        "object_count": len(
            valid_object_ids
        ),
        "observation_count": len(
            observations
        ),
        "objects_with_observations": len(
            sequences
        ),
        "training_pair_count": len(
            training_pairs
        ),
        "training_ready": bool(
            len(training_pairs) > 0
        ),
        "observations": observations,
        "temporal_sequences": sequences,
        "training_pairs": training_pairs,
        "ground_truth_policy": {
            "reality_class_is_label": False,
            "evidence_score_is_label": False,
            "model_prediction_is_label": False,
            "target_completion_requires_verification": True,
        },
        "limitations": [
            "No verified temporal observations have been collected yet.",
            "Current multimodal features cannot by themselves create ground truth.",
            "A temporal ML/DL model must not be trained on heuristic completion values.",
        ],
        "next_stage": {
            "module": (
                "multimodal_temporal_training.py"
            ),
            "condition": (
                "Collect multiple dated verified observations "
                "for the same BIM objects."
            ),
        },
    }


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running verified-temporal-observation tests..."
    )

    sample_ids = {
        "TEST_OBJECT"
    }

    observation = create_observation(
        "TEST_OBJECT",
        "2026-08-28",
        50.0,
        "HUMAN_VERIFIED_SITE_OBSERVATION",
        "TEAM_MEMBER",
        0.95,
        "Verified construction state",
    )

    valid, message = validate_observation(
        observation,
        sample_ids,
    )

    assert valid, message

    print(
        "✓ Observation schema test passed"
    )

    assert validate_completion(
        0
    )

    assert validate_completion(
        100
    )

    assert not validate_completion(
        -1
    )

    assert not validate_completion(
        101
    )

    print(
        "✓ Completion validation test passed"
    )

    fake = dict(
        observation
    )

    fake[
        "verification_source"
    ] = "MODEL_PREDICTION"

    valid, _ = validate_observation(
        fake,
        sample_ids,
    )

    assert not valid

    print(
        "✓ Ground-truth protection test passed"
    )

    sequences = build_temporal_sequences(
        [
            observation,
            create_observation(
                "TEST_OBJECT",
                "2026-09-10",
                80.0,
                "HUMAN_VERIFIED_SITE_OBSERVATION",
                "TEAM_MEMBER",
                0.95,
            ),
        ]
    )

    pairs = build_training_pairs(
        sequences
    )

    assert len(pairs) == 1
    assert pairs[0][
        "progress_delta"
    ] == 30.0

    print(
        "✓ Temporal-pair generation test passed"
    )

    print(
        "✓ All verified-temporal-observation tests passed"
    )


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print("=" * 78)
    print(
        "NIRMAN VERIFIED TEMPORAL OBSERVATIONS ENGINE"
    )
    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    run_tests()

    print()
    print(
        "Loading multimodal feature dataset..."
    )

    valid_object_ids = load_valid_object_ids()

    print(
        f"✓ Valid BIM objects: "
        f"{len(valid_object_ids)}"
    )

    output = build_output(
        valid_object_ids
    )

    save_json(
        OUTPUT_PATH,
        output
    )

    save_json(
        TRAINING_PATH,
        {
            "nirman_version": VERSION,
            "generated_at": now_iso(),
            "training_ready": output[
                "training_ready"
            ],
            "training_pairs": output[
                "training_pairs"
            ],
        },
    )

    print()
    print("=" * 78)
    print(
        "NIRMAN VERIFIED TEMPORAL OBSERVATIONS SUMMARY"
    )
    print("=" * 78)

    print(
        f"Objects available       : "
        f"{len(valid_object_ids)}"
    )

    print(
        f"Verified observations   : "
        f"{len(output['observations'])}"
    )

    print(
        f"Objects with observations: "
        f"{output['objects_with_observations']}"
    )

    print(
        f"Training pairs           : "
        f"{output['training_pair_count']}"
    )

    print(
        "Training ready           : "
        f"{output['training_ready']}"
    )

    print()
    print(
        "GROUND TRUTH POLICY"
    )

    print(
        "  ✓ Human-verified temporal completion only"
    )

    print(
        "  ✗ Reality class is NOT ground truth"
    )

    print(
        "  ✗ Evidence score is NOT ground truth"
    )

    print(
        "  ✗ Model prediction is NOT ground truth"
    )

    print()
    print(
        "OUTPUT"
    )

    print(
        f"  {OUTPUT_PATH}"
    )

    print(
        f"  {TRAINING_PATH}"
    )

    print()
    print(
        "NEXT STAGE"
    )

    print(
        "  MULTIMODAL TEMPORAL ML/DL TRAINING"
    )

    print("=" * 78)

    return output


if __name__ == "__main__":
    run()
