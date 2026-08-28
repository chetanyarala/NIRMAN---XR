from __future__ import annotations

"""
NIRMAN SYNTHETIC TEMPORAL OBSERVATION GENERATOR
================================================

Purpose
-------
Generate clearly marked SYNTHETIC construction-progress observations
for development and pipeline testing.

IMPORTANT
---------
This file NEVER modifies:

    data/processed/progress/verified_temporal_observations.json

Synthetic observations are stored separately in:

    data/processed/progress/synthetic_temporal_observations.json

Synthetic data MUST NOT be presented as real construction-site
ground truth.

The synthetic records are useful for:
    - testing temporal-pair generation
    - testing feature fusion
    - testing ML training code
    - demonstrating the NIRMAN pipeline
    - developing the prototype before real observations exist
"""

import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List


# ============================================================================
# PATHS
# ============================================================================

ROOT = Path(__file__).resolve().parents[2]

PROGRESS_DIR = (
    ROOT
    / "data"
    / "processed"
    / "progress"
)

FEATURE_PATH = (
    PROGRESS_DIR
    / "multimodal_features.json"
)

OUTPUT_PATH = (
    PROGRESS_DIR
    / "synthetic_temporal_observations.json"
)


# ============================================================================
# CONFIGURATION
# ============================================================================

VERSION = "NIRMAN-SYNTHETIC-OBS-1.0"

# Number of BIM objects to use.
NUM_OBJECTS = 12

# Number of observations per BIM object.
OBSERVATIONS_PER_OBJECT = 3

# First synthetic observation date.
START_DATE = date(2026, 8, 1)

# Days between synthetic observations.
DATE_INTERVAL = 7

# Reproducible random generator.
RANDOM_SEED = 42


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON object from disk."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required file does not exist:\n{path}"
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
    """Save JSON with readable formatting."""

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


# ============================================================================
# BIM OBJECT LOADING
# ============================================================================

def extract_bim_objects(
    data: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Extract BIM objects from the multimodal feature dataset.

    The generator intentionally looks for common NIRMAN dataset layouts
    instead of assuming one exact structure.
    """

    objects = data.get(
        "objects",
        [],
    )

    if not isinstance(objects, list):
        raise ValueError(
            "Expected 'objects' to be a list "
            "in the multimodal feature dataset."
        )

    valid = []

    for obj in objects:

        if not isinstance(obj, dict):
            continue

        bim_id = obj.get(
            "bim_global_id"
        )

        if not bim_id:
            continue

        valid.append(obj)

    return valid


# ============================================================================
# SYNTHETIC PROGRESS GENERATION
# ============================================================================

def generate_progress_sequence(
    rng: random.Random,
) -> List[float]:
    """
    Generate a plausible construction-progress sequence.

    The sequence is monotonically increasing because construction
    completion should normally progress forward.

    Example:

        35% → 58% → 76%

    These values are SYNTHETIC and are not real ground truth.
    """

    first = rng.uniform(
        15.0,
        55.0,
    )

    second = first + rng.uniform(
        10.0,
        30.0,
    )

    third = second + rng.uniform(
        8.0,
        25.0,
    )

    values = [
        first,
        second,
        third,
    ]

    values = [
        min(
            max(
                value,
                0.0,
            ),
            100.0,
        )
        for value in values
    ]

    return [
        round(
            value,
            1,
        )
        for value in values
    ]


# ============================================================================
# SYNTHETIC OBSERVATION CREATION
# ============================================================================

def create_observation(
    obj: Dict[str, Any],
    observation_date: date,
    completion: float,
    confidence: float,
) -> Dict[str, Any]:
    """
    Create one explicitly synthetic observation.
    """

    return {
        "bim_global_id": obj.get(
            "bim_global_id"
        ),

        "name": obj.get(
            "name",
            "",
        ),

        "ifc_class": obj.get(
            "ifc_class",
            "",
        ),

        "storey": obj.get(
            "storey",
            "UNKNOWN",
        ),

        "discipline": obj.get(
            "discipline",
            "UNKNOWN",
        ),

        "observation_date": (
            observation_date.isoformat()
        ),

        "target_completion": completion,

        "target_source": (
            "SYNTHETIC_DEMO_DATA"
        ),

        "verification_confidence": confidence,

        "verification_notes": (
            "SYNTHETIC DATA — "
            "NOT A REAL CONSTRUCTION-SITE OBSERVATION"
        ),

        # Explicitly null so these fields cannot accidentally
        # become training labels.
        "reality_class": None,
        "reality_evidence": None,
        "model_prediction": None,

        # Additional provenance fields.
        "is_synthetic": True,

        "synthetic_generator_version": VERSION,
    }


# ============================================================================
# GENERATOR
# ============================================================================

def generate_dataset() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN SYNTHETIC TEMPORAL OBSERVATION GENERATOR"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    print()

    print(
        "Loading multimodal feature dataset..."
    )

    data = load_json(
        FEATURE_PATH
    )

    objects = extract_bim_objects(
        data
    )

    print(
        f"✓ Available BIM objects: {len(objects)}"
    )

    if len(objects) < NUM_OBJECTS:

        raise RuntimeError(
            f"Need at least {NUM_OBJECTS} BIM objects, "
            f"but only {len(objects)} were found."
        )

    rng = random.Random(
        RANDOM_SEED
    )

    # Select deterministic objects.
    selected_objects = objects[
        :NUM_OBJECTS
    ]

    observations: List[
        Dict[str, Any]
    ] = []

    print()

    print(
        "Generating synthetic observations..."
    )

    for object_index, obj in enumerate(
        selected_objects,
        start=1,
    ):

        sequence = generate_progress_sequence(
            rng
        )

        print(
            f"  Object {object_index:02d}: "
            f"{obj.get('bim_global_id')}"
        )

        for observation_index in range(
            OBSERVATIONS_PER_OBJECT
        ):

            observation_date = (
                START_DATE
                + timedelta(
                    days=(
                        observation_index
                        * DATE_INTERVAL
                    )
                )
            )

            completion = sequence[
                observation_index
            ]

            confidence = round(
                rng.uniform(
                    0.80,
                    0.98,
                ),
                2,
            )

            observation = create_observation(
                obj=obj,
                observation_date=observation_date,
                completion=completion,
                confidence=confidence,
            )

            observations.append(
                observation
            )

    # ------------------------------------------------------------------------
    # OUTPUT STRUCTURE
    # ------------------------------------------------------------------------

    output = {

        "nirman_version": VERSION,

        "dataset_type": (
            "SYNTHETIC_DEVELOPMENT_DATASET"
        ),

        "generated_at": (
            date.today().isoformat()
        ),

        "synthetic_data_warning": (
            "ALL OBSERVATIONS IN THIS FILE ARE "
            "SYNTHETIC AND MUST NOT BE REPRESENTED "
            "AS REAL CONSTRUCTION-SITE GROUND TRUTH."
        ),

        "generation_config": {
            "random_seed": RANDOM_SEED,
            "num_objects": NUM_OBJECTS,
            "observations_per_object": (
                OBSERVATIONS_PER_OBJECT
            ),
            "date_interval_days": (
                DATE_INTERVAL
            ),
        },

        "ground_truth_policy": {

            "target_source": (
                "SYNTHETIC_DEMO_DATA"
            ),

            "synthetic_data": True,

            "reality_class_used_as_label": False,

            "reality_evidence_used_as_label": False,

            "model_prediction_used_as_label": False,
        },

        "summary": {

            "synthetic_observations": (
                len(observations)
            ),

            "objects_observed": (
                len(selected_objects)
            ),

            "temporal_pairs_expected": (
                len(selected_objects)
                * (
                    OBSERVATIONS_PER_OBJECT
                    - 1
                )
            ),
        },

        "observations": observations,
    }

    save_json(
        OUTPUT_PATH,
        output,
    )

    print()

    print(
        "=" * 78
    )

    print(
        "SYNTHETIC DATASET CREATED"
    )

    print(
        "=" * 78
    )

    print(
        f"Objects                 : "
        f"{len(selected_objects)}"
    )

    print(
        f"Observations            : "
        f"{len(observations)}"
    )

    print(
        f"Expected temporal pairs : "
        f"{len(selected_objects) * (OBSERVATIONS_PER_OBJECT - 1)}"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "  ✓ Synthetic records are explicitly marked."
    )

    print(
        "  ✓ Human ground truth remains untouched."
    )

    print(
        "  ✓ Reality class is NOT used as a label."
    )

    print(
        "  ✓ Reality evidence is NOT used as a label."
    )

    print(
        "  ✓ Model prediction is NOT used as a label."
    )

    print()

    print(
        "OUTPUT:"
    )

    print(
        OUTPUT_PATH
    )

    print(
        "=" * 78
    )

    return output


# ============================================================================
# TESTS
# ============================================================================

def run_tests() -> None:

    print(
        "Running synthetic-data tests..."
    )

    # Test 1: synthetic provenance.
    test_obj = {
        "bim_global_id": "TEST-ID",
        "name": "TEST OBJECT",
        "ifc_class": "IfcWall",
        "storey": "GROUND",
        "discipline": "ARCHITECTURAL",
    }

    test_observation = create_observation(
        obj=test_obj,
        observation_date=date(
            2026,
            8,
            1,
        ),
        completion=25.0,
        confidence=0.9,
    )

    assert (
        test_observation["is_synthetic"]
        is True
    )

    assert (
        test_observation["target_source"]
        == "SYNTHETIC_DEMO_DATA"
    )

    print(
        "✓ Synthetic provenance test passed"
    )

    # Test 2: reality fields must remain null.
    assert (
        test_observation["reality_class"]
        is None
    )

    assert (
        test_observation["reality_evidence"]
        is None
    )

    assert (
        test_observation["model_prediction"]
        is None
    )

    print(
        "✓ Ground-truth isolation test passed"
    )

    # Test 3: progress values must be valid.
    sequence = generate_progress_sequence(
        random.Random(42)
    )

    assert len(sequence) == 3

    assert all(
        0.0 <= value <= 100.0
        for value in sequence
    )

    print(
        "✓ Completion-range test passed"
    )

    # Test 4: sequence should progress forward.
    assert (
        sequence[0]
        <= sequence[1]
        <= sequence[2]
    )

    print(
        "✓ Temporal progression test passed"
    )

    print(
        "✓ All synthetic-data tests passed"
    )


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    run_tests()

    print()

    generate_dataset()


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nSynthetic generation cancelled."
        )
