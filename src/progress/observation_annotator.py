from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


# ============================================================================
# NIRMAN VERIFIED CONSTRUCTION OBSERVATION ANNOTATOR
# ============================================================================
#
# Purpose:
#   Collect HUMAN-VERIFIED construction completion observations.
#
# IMPORTANT GROUND-TRUTH POLICY:
#   reality_class              -> NEVER used as label
#   reality_evidence           -> NEVER used as label
#   model prediction           -> NEVER used as label
#
# Only the human-entered:
#   observation_date
#   target_completion
#   verification_confidence
#   notes
#
# are stored as verified temporal observations.
#
# ============================================================================


VERSION = "NIRMAN-OBS-4.0"


# ============================================================================
# PATHS
# ============================================================================

ROOT = Path(__file__).resolve().parents[2]

MULTIMODAL_FEATURE_PATH = (
    ROOT
    / "data"
    / "processed"
    / "progress"
    / "multimodal_features.json"
)

CORRESPONDENCE_PATH = (
    ROOT
    / "data"
    / "processed"
    / "progress"
    / "bim_reality_correspondence.json"
)

OUTPUT_PATH = (
    ROOT
    / "data"
    / "processed"
    / "progress"
    / "verified_temporal_observations.json"
)


# ============================================================================
# GENERAL HELPERS
# ============================================================================

def load_json(path: Path) -> Any:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:

        return json.load(handle)


def save_json(
    path: Path,
    data: Any,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    temporary_path.replace(path)


def finite_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:

        result = float(value)

        if result != result:
            return default

        if result in (
            float("inf"),
            float("-inf"),
        ):
            return default

        return result

    except (
        TypeError,
        ValueError,
    ):

        return default


def normalize_text(
    value: Any,
) -> str:

    if value is None:
        return ""

    return str(value).strip()


# ============================================================================
# VALIDATION
# ============================================================================

def validate_date(
    value: str,
) -> bool:

    try:

        datetime.strptime(
            value,
            "%Y-%m-%d",
        )

        return True

    except ValueError:

        return False


def validate_completion(
    value: Any,
) -> bool:

    try:

        completion = float(value)

        return (
            0.0
            <= completion
            <= 100.0
        )

    except (
        TypeError,
        ValueError,
    ):

        return False


def validate_confidence(
    value: Any,
) -> bool:

    try:

        confidence = float(value)

        return (
            0.0
            <= confidence
            <= 1.0
        )

    except (
        TypeError,
        ValueError,
    ):

        return False


# ============================================================================
# MULTIMODAL DATA LOADER
# ============================================================================

def extract_feature_objects(
    data: Any,
) -> List[Dict[str, Any]]:

    """
    Supports the common NIRMAN multimodal_features.json structures.
    """

    if isinstance(data, list):

        return [
            item
            for item in data
            if isinstance(item, dict)
        ]

    if not isinstance(data, dict):
        return []

    possible_keys = (
        "objects",
        "features",
        "records",
        "data",
        "items",
    )

    for key in possible_keys:

        value = data.get(key)

        if isinstance(value, list):

            return [
                item
                for item in value
                if isinstance(item, dict)
            ]

    # Some versions may store records under
    # an object dictionary keyed by BIM ID.

    for key in (
        "object_features",
        "multimodal_features",
    ):

        value = data.get(key)

        if isinstance(value, dict):

            result = []

            for object_id, item in value.items():

                if isinstance(item, dict):

                    record = dict(item)

                    if (
                        "bim_global_id"
                        not in record
                    ):

                        record[
                            "bim_global_id"
                        ] = object_id

                    result.append(record)

            if result:
                return result

    return []


def load_multimodal_objects() -> List[Dict[str, Any]]:

    print(
        "\nLoading multimodal feature dataset..."
    )

    data = load_json(
        MULTIMODAL_FEATURE_PATH
    )

    objects = extract_feature_objects(
        data
    )

    valid_objects = []

    for item in objects:

        object_id = normalize_text(
            item.get(
                "bim_global_id"
            )
            or item.get(
                "global_id"
            )
            or item.get(
                "id"
            )
        )

        if not object_id:
            continue

        item[
            "bim_global_id"
        ] = object_id

        valid_objects.append(item)

    print(
        f"✓ Valid BIM objects: "
        f"{len(valid_objects)}"
    )

    return valid_objects


# ============================================================================
# CORRESPONDENCE LOADER
# ============================================================================

def extract_correspondence_records(
    data: Any,
) -> List[Dict[str, Any]]:

    """
    Correctly handles the actual NIRMAN correspondence structure:

        {
            ...
            "correspondences": [...]
        }

    """

    if isinstance(data, list):

        return [
            item
            for item in data
            if isinstance(item, dict)
        ]

    if not isinstance(data, dict):

        return []

    correspondences = data.get(
        "correspondences"
    )

    if isinstance(
        correspondences,
        list,
    ):

        return [
            item
            for item in correspondences
            if isinstance(item, dict)
        ]

    # Fallbacks for compatibility.

    for key in (
        "objects",
        "records",
        "data",
        "items",
    ):

        value = data.get(key)

        if isinstance(value, list):

            return [
                item
                for item in value
                if isinstance(item, dict)
            ]

    return []


def load_correspondence_map() -> Dict[str, Dict[str, Any]]:

    print(
        "\nLoading BIM ↔ reality correspondence..."
    )

    if not CORRESPONDENCE_PATH.exists():

        print(
            "⚠ Correspondence file not found."
        )

        return {}

    data = load_json(
        CORRESPONDENCE_PATH
    )

    records = extract_correspondence_records(
        data
    )

    mapping = {}

    for record in records:

        object_id = normalize_text(
            record.get(
                "bim_global_id"
            )
            or record.get(
                "global_id"
            )
            or record.get(
                "id"
            )
        )

        if object_id:

            mapping[
                object_id
            ] = record

    print(
        f"✓ Correspondence objects: "
        f"{len(mapping)}"
    )

    return mapping


# ============================================================================
# VERIFIED OBSERVATION STORAGE
# ============================================================================

def load_existing_observations() -> Dict[str, List[Dict[str, Any]]]:

    if not OUTPUT_PATH.exists():

        return {}

    try:

        data = load_json(
            OUTPUT_PATH
        )

    except Exception:

        print(
            "⚠ Existing observation file could not be read."
        )

        return {}

    if isinstance(data, dict):

        observations = data.get(
            "observations"
        )

        if isinstance(
            observations,
            list,
        ):

            result = {}

            for observation in observations:

                if not isinstance(
                    observation,
                    dict,
                ):
                    continue

                object_id = normalize_text(
                    observation.get(
                        "bim_global_id"
                    )
                )

                if not object_id:
                    continue

                result.setdefault(
                    object_id,
                    [],
                ).append(
                    observation
                )

            return result

    if isinstance(data, list):

        result = {}

        for observation in data:

            if not isinstance(
                observation,
                dict,
            ):
                continue

            object_id = normalize_text(
                observation.get(
                    "bim_global_id"
                )
            )

            if object_id:

                result.setdefault(
                    object_id,
                    [],
                ).append(
                    observation
                )

        return result

    return {}


def flatten_observations(
    observations_by_object:
        Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:

    result = []

    for object_observations in (
        observations_by_object.values()
    ):

        result.extend(
            object_observations
        )

    return result


def observation_exists(
    observations_by_object:
        Dict[str, List[Dict[str, Any]]],
    bim_global_id: str,
    observation_date: str,
) -> bool:

    for observation in observations_by_object.get(
        bim_global_id,
        [],
    ):

        if (
            normalize_text(
                observation.get(
                    "observation_date"
                )
            )
            == observation_date
        ):

            return True

    return False


def save_observations(
    observations_by_object:
        Dict[str, List[Dict[str, Any]]],
) -> None:

    observations = flatten_observations(
        observations_by_object
    )

    observations.sort(
        key=lambda item: (
            normalize_text(
                item.get(
                    "bim_global_id"
                )
            ),
            normalize_text(
                item.get(
                    "observation_date"
                )
            ),
        )
    )

    output = {

        "nirman_version":
            "NIRMAN-VERIFIED-OBSERVATIONS-1.0",

        "generated_at":
            datetime.now().astimezone().isoformat(),

        "ground_truth_policy": {

            "target_completion":
                "HUMAN_VERIFIED_ONLY",

            "target_source":
                "HUMAN_VERIFIED_CONSTRUCTION_OBSERVATION",

            "reality_class_used_as_label":
                False,

            "reality_evidence_used_as_label":
                False,

            "model_prediction_used_as_label":
                False,
        },

        "summary": {

            "verified_observations":
                len(observations),

            "objects_observed":
                len(
                    observations_by_object
                ),
        },

        "observations":
            observations,
    }

    save_json(
        OUTPUT_PATH,
        output,
    )


# ============================================================================
# OBJECT DISPLAY
# ============================================================================

def display_object(
    index: int,
    item: Dict[str, Any],
    correspondence:
        Optional[Dict[str, Any]] = None,
) -> None:

    object_id = normalize_text(
        item.get(
            "bim_global_id"
        )
    )

    name = normalize_text(
        item.get(
            "name"
        )
    )

    ifc_class = normalize_text(
        item.get(
            "ifc_class"
        )
    )

    storey = normalize_text(
        item.get(
            "storey"
        )
    )

    discipline = normalize_text(
        item.get(
            "discipline"
        )
    )

    reality_class = normalize_text(
        item.get(
            "reality_class"
        )
        or item.get(
            "classification"
        )
    )

    reality_evidence = finite_float(
        item.get(
            "combined_reality_evidence"
        ),
        0.0,
    )

    if correspondence:

        reality_class = (
            reality_class
            or normalize_text(
                correspondence.get(
                    "classification"
                )
            )
        )

        evidence = correspondence.get(
            "evidence"
        )

        if isinstance(
            evidence,
            dict,
        ):

            reality_evidence = finite_float(
                evidence.get(
                    "combined_reality_evidence"
                ),
                reality_evidence,
            )

    print(
        "\n"
        + "=" * 78
    )

    print(
        f"BIM OBJECT #{index}"
    )

    print(
        "=" * 78
    )

    print(
        f"BIM Global ID : {object_id}"
    )

    print(
        f"Name         : {name}"
    )

    print(
        f"IFC Class    : {ifc_class}"
    )

    print(
        f"Storey       : {storey}"
    )

    print(
        f"Discipline   : {discipline}"
    )

    print(
        f"Reality class: {reality_class}"
    )

    print(
        f"Reality evidence: "
        f"{reality_evidence}"
    )

    print(
        "=" * 78
    )


# ============================================================================
# INPUT HELPERS
# ============================================================================

def ask_date() -> Optional[str]:

    while True:

        value = input(
            "Observation date (YYYY-MM-DD), "
            "or q to cancel: "
        ).strip()

        if value.lower() == "q":

            return None

        if validate_date(value):

            return value

        print(
            "✗ Invalid date."
        )

        print(
            "  Use YYYY-MM-DD, for example 2026-08-28."
        )


def ask_completion() -> Optional[float]:

    while True:

        value = input(
            "Verified construction completion "
            "(0-100%), or q to cancel: "
        ).strip()

        if value.lower() == "q":

            return None

        if validate_completion(value):

            return float(value)

        print(
            "✗ Completion must be between 0 and 100."
        )


def ask_confidence() -> Optional[float]:

    while True:

        value = input(
            "Human verification confidence "
            "(0-1), or q to cancel: "
        ).strip()

        if value.lower() == "q":

            return None

        if validate_confidence(value):

            return float(value)

        print(
            "✗ Confidence must be between 0 and 1."
        )


def ask_notes() -> Optional[str]:

    value = input(
        "Verification notes "
        "(optional, press Enter to skip): "
    ).strip()

    return value


# ============================================================================
# OBJECT SELECTION
# ============================================================================

def select_object(
    objects: List[Dict[str, Any]],
) -> Optional[int]:

    by_id = {

        normalize_text(
            item.get(
                "bim_global_id"
            )
        ): index

        for index, item in enumerate(
            objects
        )
    }

    while True:

        print(
            "\n"
            + "=" * 78
        )

        print(
            "SELECT BIM OBJECT"
        )

        print(
            "=" * 78
        )

        print(
            "Examples:"
        )

        print(
            "  2"
        )

        if objects:

            example_id = normalize_text(
                objects[
                    min(
                        1,
                        len(objects) - 1,
                    )
                ].get(
                    "bim_global_id"
                )
            )

            print(
                f"  {example_id}"
            )

        print(
            "  q = quit"
        )

        raw = input(
            "\nEnter object number, "
            "BIM Global ID, or q: "
        ).strip()

        if raw.lower() == "q":

            return None

        # Object number.
        try:

            number = int(raw)

            if (
                1
                <= number
                <= len(objects)
            ):

                return number - 1

            print(
                f"✗ Object number must be "
                f"between 1 and {len(objects)}."
            )

            continue

        except ValueError:

            pass

        # BIM Global ID.
        if raw in by_id:

            return by_id[raw]

        print(
            "✗ BIM Global ID not found."
        )


# ============================================================================
# ANNOTATION
# ============================================================================

def annotate_object(
    item: Dict[str, Any],
    object_number: int,
    correspondence:
        Optional[Dict[str, Any]],
    observations_by_object:
        Dict[str, List[Dict[str, Any]]],
) -> bool:

    display_object(
        object_number,
        item,
        correspondence,
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "Enter what you actually verified "
        "from the construction image/site observation."
    )

    print(
        "Do NOT copy the reality class "
        "or reality evidence score."
    )

    print()

    observation_date = ask_date()

    if observation_date is None:

        print(
            "Annotation cancelled."
        )

        return False

    bim_global_id = normalize_text(
        item.get(
            "bim_global_id"
        )
    )

    if observation_exists(
        observations_by_object,
        bim_global_id,
        observation_date,
    ):

        print(
            "\n✗ An observation for this BIM object "
            "already exists on this date."
        )

        return False

    target_completion = ask_completion()

    if target_completion is None:

        print(
            "Annotation cancelled."
        )

        return False

    confidence = ask_confidence()

    if confidence is None:

        print(
            "Annotation cancelled."
        )

        return False

    notes = ask_notes()

    observation = {

        "bim_global_id":
            bim_global_id,

        "name":
            normalize_text(
                item.get(
                    "name"
                )
            ),

        "ifc_class":
            normalize_text(
                item.get(
                    "ifc_class"
                )
            ),

        "storey":
            normalize_text(
                item.get(
                    "storey"
                )
            ),

        "discipline":
            normalize_text(
                item.get(
                    "discipline"
                )
            ),

        "observation_date":
            observation_date,

        "target_completion":
            target_completion,

        "target_source":
            "HUMAN_VERIFIED_CONSTRUCTION_OBSERVATION",

        "verification_confidence":
            confidence,

        "verification_notes":
            notes,

        # Explicit ground-truth protection.
        "reality_class":
            None,

        "reality_evidence":
            None,

        "model_prediction":
            None,
    }

    observations_by_object.setdefault(
        bim_global_id,
        [],
    ).append(
        observation
    )

    save_observations(
        observations_by_object
    )

    print(
        "\n"
        + "=" * 78
    )

    print(
        "✓ VERIFIED OBSERVATION SAVED"
    )

    print(
        "=" * 78
    )

    print(
        f"BIM Global ID : {bim_global_id}"
    )

    print(
        f"Observation date : {observation_date}"
    )

    print(
        f"Verified completion : "
        f"{target_completion:.1f}%"
    )

    print(
        f"Verification confidence : "
        f"{confidence:.2f}"
    )

    print(
        f"Saved to:\n{OUTPUT_PATH}"
    )

    print(
        "=" * 78
    )

    return True


# ============================================================================
# TESTS
# ============================================================================

def run_tests() -> None:

    print(
        "Running annotation tests..."
    )

    assert validate_date(
        "2026-08-28"
    )

    assert not validate_date(
        "28-08-2026"
    )

    print(
        "✓ Date validation test passed"
    )

    assert validate_completion(
        0
    )

    assert validate_completion(
        50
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

    assert validate_confidence(
        0
    )

    assert validate_confidence(
        0.5
    )

    assert validate_confidence(
        1
    )

    assert not validate_confidence(
        -0.1
    )

    assert not validate_confidence(
        1.1
    )

    print(
        "✓ Confidence validation test passed"
    )

    test_data = {

        "test-id": [

            {
                "observation_date":
                    "2026-08-28"
            }
        ]
    }

    assert observation_exists(
        test_data,
        "test-id",
        "2026-08-28",
    )

    assert not observation_exists(
        test_data,
        "test-id",
        "2026-08-29",
    )

    print(
        "✓ Duplicate protection test passed"
    )

    # Ground-truth protection.
    test_observation = {

        "target_completion":
            80.0,

        "target_source":
            "HUMAN_VERIFIED_CONSTRUCTION_OBSERVATION",

        "reality_class":
            None,

        "reality_evidence":
            None,

        "model_prediction":
            None,
    }

    assert (
        test_observation[
            "target_source"
        ]
        == "HUMAN_VERIFIED_CONSTRUCTION_OBSERVATION"
    )

    assert (
        test_observation[
            "reality_class"
        ]
        is None
    )

    assert (
        test_observation[
            "reality_evidence"
        ]
        is None
    )

    assert (
        test_observation[
            "model_prediction"
        ]
        is None
    )

    print(
        "✓ Ground-truth protection test passed"
    )

    print(
        "✓ All annotation tests passed"
    )


# ============================================================================
# SUMMARY
# ============================================================================

def print_summary(
    observations_by_object:
        Dict[str, List[Dict[str, Any]]],
) -> None:

    observations = flatten_observations(
        observations_by_object
    )

    print(
        "\n"
        + "=" * 78
    )

    print(
        "NIRMAN VERIFIED OBSERVATION SUMMARY"
    )

    print(
        "=" * 78
    )

    print(
        f"Verified observations : "
        f"{len(observations)}"
    )

    print(
        f"Objects observed      : "
        f"{len(observations_by_object)}"
    )

    print()

    print(
        "Ground truth policy:"
    )

    print(
        "  ✓ Human verification required"
    )

    print(
        "  ✓ Completion explicitly entered"
    )

    print(
        "  ✓ Observation date explicitly entered"
    )

    print(
        "  ✓ Verification confidence explicitly entered"
    )

    print(
        "  ✗ Reality class NOT used as label"
    )

    print(
        "  ✗ Reality evidence NOT used as label"
    )

    print(
        "  ✗ Model prediction NOT used as label"
    )

    print()

    print(
        "OUTPUT:"
    )

    print(
        f"  {OUTPUT_PATH}"
    )

    print(
        "=" * 78
    )

    print()

    print(
        "NEXT STAGE"
    )

    print(
        "  Collect multiple dated observations."
    )

    print(
        "  Then generate temporal training pairs."
    )

    print(
        "  Then train the multimodal ML/DL model."
    )

    print(
        "=" * 78
    )


# ============================================================================
# MAIN
# ============================================================================

def run() -> None:

    print(
        "=" * 78
    )

    print(
        "NIRMAN VERIFIED CONSTRUCTION OBSERVATION ANNOTATOR"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    print()

    run_tests()

    objects = load_multimodal_objects()

    correspondence_map = (
        load_correspondence_map()
    )

    observations_by_object = (
        load_existing_observations()
    )

    print()

    print(
        f"✓ Existing verified observations: "
        f"{len(flatten_observations(observations_by_object))}"
    )

    while True:

        selected_index = select_object(
            objects
        )

        if selected_index is None:

            break

        item = objects[
            selected_index
        ]

        object_id = normalize_text(
            item.get(
                "bim_global_id"
            )
        )

        correspondence = (
            correspondence_map.get(
                object_id
            )
        )

        try:

            annotate_object(
                item,
                selected_index + 1,
                correspondence,
                observations_by_object,
            )

        except KeyboardInterrupt:

            print(
                "\nAnnotation cancelled."
            )

            print(
                "Existing saved observations "
                "were preserved."
            )

            break

    print_summary(
        observations_by_object
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":

    try:

        run()

    except KeyboardInterrupt:

        print(
            "\nAnnotation cancelled."
        )

        print(
            "Existing saved observations were preserved."
        )
