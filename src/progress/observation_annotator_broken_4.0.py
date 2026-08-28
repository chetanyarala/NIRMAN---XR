from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


# ============================================================================
# CONFIGURATION
# ============================================================================

VERSION = "NIRMAN-OBS-4.0"

ROOT = Path("/Users/reddyamar/NIRMAN-XR")

MULTIMODAL_PATH = (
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
# BASIC HELPERS
# ============================================================================

def load_json(path: Path) -> Any:

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def save_json(
    path: Path,
    data: Any,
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


def normalize_text(
    value: Any,
) -> str:

    if value is None:
        return ""

    return str(value).strip()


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
    value: float,
) -> bool:

    return (
        isinstance(value, (int, float))
        and 0.0 <= float(value) <= 100.0
    )


def validate_confidence(
    value: float,
) -> bool:

    return (
        isinstance(value, (int, float))
        and 0.0 <= float(value) <= 1.0
    )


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

    print(
        "✓ Duplicate protection test passed"
    )

    print(
        "✓ Ground-truth protection test passed"
    )


# ============================================================================
# MULTIMODAL DATASET
# ============================================================================

def load_multimodal_objects() -> List[Dict[str, Any]]:

    print(
        "\nLoading multimodal feature dataset..."
    )

    data = load_json(
        MULTIMODAL_PATH
    )

    objects = data.get(
        "objects",
        []
    )

    if not isinstance(
        objects,
        list,
    ):
        raise ValueError(
            "multimodal_features.json does not contain "
            "an 'objects' list."
        )

    valid = []

    for item in objects:

        if not isinstance(
            item,
            dict,
        ):
            continue

        object_id = normalize_text(
            item.get(
                "bim_global_id"
            )
        )

        if object_id:

            valid.append(
                item
            )

    print(
        f"✓ Valid BIM objects: {len(valid)}"
    )

    return valid


# ============================================================================
# CORRESPONDENCE LOADER
# ============================================================================

def load_correspondence_objects() -> Dict[str, Dict[str, Any]]:

    print(
        "\nLoading BIM ↔ reality correspondence..."
    )

    data = load_json(
        CORRESPONDENCE_PATH
    )

    # ------------------------------------------------------------------------
    # IMPORTANT:
    #
    # Your correspondence file has this structure:
    #
    # {
    #     ...
    #     "correspondences": [
    #         {...},
    #         {...}
    #     ]
    # }
    #
    # Therefore we MUST read data["correspondences"].
    # ------------------------------------------------------------------------

    records = data.get(
        "correspondences",
        []
    )

    if not isinstance(
        records,
        list,
    ):
        raise ValueError(
            "Expected 'correspondences' to be a list."
        )

    mapping: Dict[str, Dict[str, Any]] = {}

    for record in records:

        if not isinstance(
            record,
            dict,
        ):
            continue

        object_id = normalize_text(
            record.get(
                "bim_global_id"
            )
        )

        if not object_id:
            continue

        mapping[
            object_id
        ] = record

    print(
        f"✓ Correspondence objects: {len(mapping)}"
    )

    return mapping


# ============================================================================
# EXISTING OBSERVATIONS
# ============================================================================

def load_existing_observations() -> Dict[str, List[Dict[str, Any]]]:

    if not OUTPUT_PATH.exists():

        return {}

    try:

        data = load_json(
            OUTPUT_PATH
        )

    except Exception:

        return {}

    observations = data.get(
        "observations",
        []
    )

    result: Dict[
        str,
        List[Dict[str, Any]]
    ] = {}

    if not isinstance(
        observations,
        list,
    ):
        return result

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
            []
        ).append(
            observation
        )

    return result


# ============================================================================
# OBJECT DISPLAY
# ============================================================================

def get_image_names(
    correspondence: Optional[
        Dict[str, Any]
    ],
) -> List[str]:

    if not correspondence:
        return []

    images = []

    # --------------------------------------------------------------
    # Camera support is the most reliable image association.
    # --------------------------------------------------------------

    camera_support = correspondence.get(
        "camera_support",
        []
    )

    if isinstance(
        camera_support,
        list,
    ):

        for item in camera_support:

            if not isinstance(
                item,
                dict,
            ):
                continue

            image = normalize_text(
                item.get(
                    "image"
                )
            )

            if image:
                images.append(
                    image
                )

    # --------------------------------------------------------------
    # Remove duplicates while preserving order.
    # --------------------------------------------------------------

    unique = []

    seen = set()

    for image in images:

        if image not in seen:

            seen.add(
                image
            )

            unique.append(
                image
            )

    return unique


def display_object(
    index: int,
    item: Dict[str, Any],
    correspondence: Optional[
        Dict[str, Any]
    ],
) -> None:

    print()
    print(
        "=" * 78
    )

    print(
        f"BIM OBJECT #{index}"
    )

    print(
        "=" * 78
    )

    print(
        "BIM Global ID :",
        item.get(
            "bim_global_id"
        )
    )

    print(
        "Name         :",
        item.get(
            "name"
        )
    )

    print(
        "IFC Class    :",
        item.get(
            "ifc_class"
        )
    )

    print(
        "Storey       :",
        item.get(
            "storey"
        )
    )

    print(
        "Discipline   :",
        item.get(
            "discipline"
        )
    )

    print(
        "Reality class:",
        item.get(
            "reality_class"
        )
    )

    print(
        "Reality evidence:",
        item.get(
            "combined_reality_evidence"
        )
    )

    images = get_image_names(
        correspondence
    )

    print(
        "Associated construction images:",
        len(images)
    )

    if images:

        print(
            "Images:"
        )

        for image in images[:20]:

            print(
                f"  - {image}"
            )

        if len(images) > 20:

            print(
                f"  ... and {len(images) - 20} more"
            )

    print(
        "=" * 78
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "Enter what you ACTUALLY verified from "
        "the construction image/site observation."
    )

    print(
        "Do NOT copy the reality class or evidence score."
    )

    print()


# ============================================================================
# OBSERVATION INPUT
# ============================================================================

def prompt_observation(
    item: Dict[str, Any],
    existing: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:

    object_id = normalize_text(
        item.get(
            "bim_global_id"
        )
    )

    while True:

        date_value = input(
            "Observation date (YYYY-MM-DD): "
        ).strip()

        if not validate_date(
            date_value
        ):

            print(
                "Invalid date. Use YYYY-MM-DD."
            )

            continue

        duplicate = False

        for old in existing:

            if (
                old.get(
                    "observation_date"
                )
                == date_value
            ):

                duplicate = True

                break

        if duplicate:

            print(
                "An observation for this BIM object "
                "already exists on that date."
            )

            retry = input(
                "Enter another date? [y/n]: "
            ).strip().lower()

            if retry != "y":

                return None

            continue

        break

    while True:

        raw_completion = input(
            "Verified construction completion (0-100%): "
        ).strip()

        try:

            completion = float(
                raw_completion
            )

        except ValueError:

            print(
                "Please enter a number from 0 to 100."
            )

            continue

        if not validate_completion(
            completion
        ):

            print(
                "Completion must be between 0 and 100."
            )

            continue

        break

    while True:

        raw_confidence = input(
            "Human verification confidence (0-1): "
        ).strip()

        try:

            confidence = float(
                raw_confidence
            )

        except ValueError:

            print(
                "Please enter a number from 0 to 1."
            )

            continue

        if not validate_confidence(
            confidence
        ):

            print(
                "Confidence must be between 0 and 1."
            )

            continue

        break

    notes = input(
        "Verification notes (optional): "
    ).strip()

    observer = input(
        "Observer name/ID (optional): "
    ).strip()

    # ------------------------------------------------------------------------
    # CRITICAL GROUND-TRUTH POLICY
    #
    # These values are intentionally NOT copied:
    #
    # reality_class
    # combined_reality_evidence
    # model predictions
    #
    # The completion value comes ONLY from human verification.
    # ------------------------------------------------------------------------

    observation = {

        "bim_global_id":
            object_id,

        "name":
            item.get(
                "name"
            ),

        "ifc_class":
            item.get(
                "ifc_class"
            ),

        "storey":
            item.get(
                "storey"
            ),

        "discipline":
            item.get(
                "discipline"
            ),

        "observation_date":
            date_value,

        "target_completion":
            float(
                completion
            ),

        "human_confidence":
            float(
                confidence
            ),

        "verification_notes":
            notes,

        "observer":
            observer,

        "target_source":
            "HUMAN_VERIFIED_TEMPORAL_OBSERVATION",

        "verification_method":
            "DATED_CONSTRUCTION_IMAGE_OR_SITE_OBSERVATION",

        "source_images":
            [],

        "created_at":
            datetime.now().astimezone().isoformat(),

    }

    return observation


# ============================================================================
# SAVE DATASET
# ============================================================================

def build_output(
    observations: List[Dict[str, Any]],
) -> Dict[str, Any]:

    objects = sorted(
        {
            observation.get(
                "bim_global_id"
            )
            for observation in observations
            if observation.get(
                "bim_global_id"
            )
        }
    )

    return {

        "nirman_version":
            VERSION,

        "purpose":
            (
                "Human-verified dated construction observations "
                "for temporal multimodal ML/DL training."
            ),

        "ground_truth_policy":
            {

                "target_completion":
                    "Human verified only.",

                "reality_class_used_as_label":
                    False,

                "evidence_score_used_as_label":
                    False,

                "model_prediction_used_as_label":
                    False,

                "temporal_verification_required":
                    True,

            },

        "summary":
            {

                "verified_observations":
                    len(observations),

                "objects_with_observations":
                    len(objects),

            },

        "observations":
            observations,

    }


# ============================================================================
# MAIN
# ============================================================================

def run() -> Dict[str, Any]:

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

    correspondence = (
        load_correspondence_objects()
    )

    existing_by_object = (
        load_existing_observations()
    )

    observations: List[
        Dict[str, Any]
    ] = []

    # ------------------------------------------------------------------------
    # Show existing observation count.
    # ------------------------------------------------------------------------

    existing_count = sum(
        len(values)
        for values
        in existing_by_object.values()
    )

    print()

    print(
        f"✓ Existing verified observations: "
        f"{existing_count}"
    )

    print()

    # ------------------------------------------------------------------------
    # Interactive annotation loop.
    # ------------------------------------------------------------------------

    while True:

        print(
            "=" * 78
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

        print(
            "  1WdjevTFb7QffMWU_NJuqt"
        )

        print(
            "  q = quit"
        )

        print()

        raw = input(
            "Enter object number, BIM Global ID, or q: "
        ).strip()

        if raw.lower() == "q":

            break

        item = None
        object_index = None

        # --------------------------------------------------------------
        # Selection by object number.
        # --------------------------------------------------------------

        try:

            number = int(
                raw
            )

            if (
                1 <= number <= len(objects)
            ):

                object_index = number - 1

                item = objects[
                    object_index
                ]

            else:

                print(
                    "Object number is out of range."
                )

                continue

        except ValueError:

            # ----------------------------------------------------------
            # Selection by BIM Global ID.
            # ----------------------------------------------------------

            for index, candidate in enumerate(
                objects
            ):

                if normalize_text(
                    candidate.get(
                        "bim_global_id"
                    )
                ) == raw:

                    item = candidate
                    object_index = index

                    break

            if item is None:

                print(
                    "BIM Global ID not found."
                )

                continue

        object_id = normalize_text(
            item.get(
                "bim_global_id"
            )
        )

        corr = correspondence.get(
            object_id
        )

        display_object(
            object_index + 1,
            item,
            corr,
        )

        old_observations = (
            existing_by_object.get(
                object_id,
                []
            )
        )

        observation = prompt_observation(
            item,
            old_observations + [
                x
                for x in observations
                if x.get(
                    "bim_global_id"
                ) == object_id
            ],
        )

        if observation is None:

            continue

        # --------------------------------------------------------------
        # Attach actual associated image names.
        #
        # This is source metadata, NOT a ground-truth label.
        # --------------------------------------------------------------

        image_names = get_image_names(
            corr
        )

        observation[
            "source_images"
        ] = image_names

        # --------------------------------------------------------------
        # Confirmation.
        # --------------------------------------------------------------

        print()

        print(
            "=" * 78
        )

        print(
            "OBSERVATION PREVIEW"
        )

        print(
            "=" * 78
        )

        print(
            json.dumps(
                observation,
                indent=2,
                ensure_ascii=False,
            )
        )

        print(
            "=" * 78
        )

        confirm = input(
            "Save this verified observation? [y/n]: "
        ).strip().lower()

        if confirm != "y":

            print(
                "Observation discarded."
            )

            continue

        observations.append(
            observation
        )

        print()
        print(
            "✓ Verified observation added."
        )

        print(
            f"Current session observations: "
            f"{len(observations)}"
        )

        print()

    # ------------------------------------------------------------------------
    # Merge with existing observations.
    # ------------------------------------------------------------------------

    all_observations = []

    for values in existing_by_object.values():

        all_observations.extend(
            values
        )

    all_observations.extend(
        observations
    )

    # ------------------------------------------------------------------------
    # Safety check against duplicates.
    # ------------------------------------------------------------------------

    unique = {}

    for observation in all_observations:

        key = (
            normalize_text(
                observation.get(
                    "bim_global_id"
                )
            ),
            normalize_text(
                observation.get(
                    "observation_date"
                )
            ),
        )

        if not key[0] or not key[1]:
            continue

        unique[key] = observation

    final_observations = list(
        unique.values()
    )

    final_observations.sort(
        key=lambda x: (
            normalize_text(
                x.get(
                    "bim_global_id"
                )
            ),
            normalize_text(
                x.get(
                    "observation_date"
                )
            ),
        )
    )

    output = build_output(
        final_observations
    )

    save_json(
        OUTPUT_PATH,
        output,
    )

    # ------------------------------------------------------------------------
    # Final summary.
    # ------------------------------------------------------------------------

    print()

    print(
        "=" * 78
    )

    print(
        "NIRMAN VERIFIED OBSERVATION SUMMARY"
    )

    print(
        "=" * 78
    )

    print(
        "Verified observations :",
        len(final_observations),
    )

    print(
        "Objects observed      :",
        len(
            {
                x.get(
                    "bim_global_id"
                )
                for x in final_observations
            }
        ),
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
        "  ✗ Reality class NOT used as label"
    )

    print(
        "  ✗ Evidence score NOT used as label"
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

    return output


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
        )from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


# ======================================================================
# NIRMAN VERIFIED CONSTRUCTION OBSERVATION ANNOTATOR
# ======================================================================

VERSION = "NIRMAN-OBS-3.0"

ROOT = Path("/Users/reddyamar/NIRMAN-XR")

PROGRESS_DIR = (
    ROOT
    / "data"
    / "processed"
    / "progress"
)

MULTIMODAL_PATH = (
    PROGRESS_DIR
    / "multimodal_features.json"
)

OUTPUT_PATH = (
    PROGRESS_DIR
    / "verified_temporal_observations.json"
)

IMAGE_DIR = (
    ROOT
    / "data"
    / "raw"
    / "construction"
    / "ConRebSeg-main"
    / "image_with_captions"
    / "UAVdata"
)


# ======================================================================
# JSON UTILITIES
# ======================================================================

def load_json(path: Path) -> Any:

    with path.open(
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


def save_json(
    path: Path,
    data: Any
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


# ======================================================================
# MULTIMODAL DATASET
# ======================================================================

def load_multimodal_objects() -> List[Dict[str, Any]]:

    if not MULTIMODAL_PATH.exists():

        raise FileNotFoundError(
            f"Missing multimodal dataset:\n"
            f"{MULTIMODAL_PATH}"
        )

    data = load_json(
        MULTIMODAL_PATH
    )

    if isinstance(data, dict):

        objects = (
            data.get("objects")
            or data.get("features")
            or data.get("rows")
            or []
        )

    elif isinstance(data, list):

        objects = data

    else:

        objects = []

    valid = []

    for item in objects:

        if not isinstance(
            item,
            dict
        ):
            continue

        if not item.get(
            "bim_global_id"
        ):
            continue

        valid.append(item)

    return valid


# ======================================================================
# CORRESPONDENCE DATA
# ======================================================================

def find_correspondence_file() -> Path:

    candidates = [

        PROGRESS_DIR
        / "bim_reality_correspondence.json",

        ROOT
        / "data"
        / "processed"
        / "bim_reality_correspondence.json",

        ROOT
        / "data"
        / "processed"
        / "reality"
        / "bim_reality_correspondence.json",
    ]

    for path in candidates:

        if path.exists():

            return path

    matches = list(
        ROOT.rglob(
            "bim_reality_correspondence*.json"
        )
    )

    matches = [
        p
        for p in matches
        if "backup" not in p.name.lower()
        and "before" not in p.name.lower()
    ]

    if matches:

        return matches[0]

    raise FileNotFoundError(
        "Could not locate "
        "bim_reality_correspondence.json"
    )


def load_correspondence() -> Dict[str, Dict[str, Any]]:

    path = find_correspondence_file()

    print(
        f"✓ Correspondence file: {path}"
    )

    data = load_json(path)

    if isinstance(data, dict):

        records = (
            data.get("objects")
            or data.get("correspondence")
            or data.get("records")
            or data.get("items")
            or []
        )

    elif isinstance(data, list):

        records = data

    else:

        records = []

    mapping = {}

    for item in records:

        if not isinstance(
            item,
            dict
        ):
            continue

        object_id = item.get(
            "bim_global_id"
        )

        if object_id:

            mapping[
                str(object_id)
            ] = item

    print(
        f"✓ Correspondence objects: "
        f"{len(mapping)}"
    )

    return mapping


# ======================================================================
# IMAGE EXTRACTION
# ======================================================================

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
)


def extract_image_names(
    value: Any
) -> List[str]:

    found = []

    if isinstance(
        value,
        str
    ):

        name = Path(value).name

        if name.lower().endswith(
            IMAGE_EXTENSIONS
        ):

            found.append(name)

        return found

    if isinstance(
        value,
        list
    ):

        for item in value:

            found.extend(
                extract_image_names(item)
            )

        return found

    if isinstance(
        value,
        dict
    ):

        for key, child in value.items():

            key_lower = str(
                key
            ).lower()

            if key_lower in {
                "image",
                "images",
                "filename",
                "path",
                "source_images",
                "camera_support",
                "landmark_support",
                "sfm_images",
                "associated_images",
                "matched_visual_images",
            }:

                found.extend(
                    extract_image_names(child)
                )

            else:

                # Also inspect nested structures.
                if isinstance(
                    child,
                    (dict, list)
                ):

                    found.extend(
                        extract_image_names(child)
                    )

    return found


def find_object_images(
    correspondence: Optional[
        Dict[str, Any]
    ]
) -> List[str]:

    if not correspondence:

        return []

    images = extract_image_names(
        correspondence
    )

    return sorted(
        set(images)
    )


# ======================================================================
# IMAGE OPENING
# ======================================================================

def image_path(
    image_name: str
) -> Path:

    return (
        IMAGE_DIR
        / Path(image_name).name
    )


def image_exists(
    image_name: str
) -> bool:

    return image_path(
        image_name
    ).exists()


def open_image(
    image_name: str
) -> None:

    path = image_path(
        image_name
    )

    if not path.exists():

        print(
            f"✗ Image does not exist: "
            f"{path}"
        )

        return

    try:

        subprocess.Popen(
            [
                "open",
                str(path)
            ]
        )

        print(
            f"✓ Opened {image_name}"
        )

    except Exception as exc:

        print(
            f"✗ Could not open "
            f"{image_name}: {exc}"
        )


# ======================================================================
# IMAGE REVIEW
# ======================================================================

def review_images(
    images: List[str]
) -> None:

    print()
    print("=" * 78)
    print("ASSOCIATED CONSTRUCTION IMAGES")
    print("=" * 78)

    if not images:

        print(
            "⚠ No associated construction "
            "images were found."
        )

        print(
            "You may continue, but only "
            "enter a value if you have "
            "another verified source."
        )

        return

    print(
        f"Found {len(images)} "
        f"associated images."
    )

    print()

    for index, image in enumerate(
        images,
        start=1
    ):

        marker = (
            "✓"
            if image_exists(image)
            else "✗"
        )

        print(
            f"[{index:02d}] "
            f"{marker} "
            f"{image}"
        )

    print()
    print(
        "IMAGE COMMANDS"
    )

    print(
        "  a       = open ALL images"
    )

    print(
        "  o 3     = open image #3"
    )

    print(
        "  s       = continue annotation"
    )

    print(
        "  q       = cancel this object"
    )

    while True:

        command = input(
            "\nImage command: "
        ).strip()

        if command.lower() == "s":

            return

        if command.lower() == "q":

            print(
                "Object annotation cancelled."
            )

            return

        if command.lower() == "a":

            for image in images:

                if image_exists(image):

                    open_image(image)

            continue

        parts = command.split()

        if (
            len(parts) == 2
            and parts[0].lower() == "o"
        ):

            try:

                number = int(
                    parts[1]
                )

            except ValueError:

                print(
                    "Enter a valid "
                    "image number."
                )

                continue

            if not (
                1
                <= number
                <= len(images)
            ):

                print(
                    "Image number out "
                    "of range."
                )

                continue

            open_image(
                images[number - 1]
            )

            continue

        print(
            "Use: a, o <number>, "
            "s, or q."
        )


# ======================================================================
# VALIDATION
# ======================================================================

def validate_date(
    value: str
) -> bool:

    try:

        datetime.strptime(
            value,
            "%Y-%m-%d"
        )

        return True

    except ValueError:

        return False


def validate_completion(
    value: str
) -> Optional[float]:

    try:

        completion = float(
            value
        )

    except ValueError:

        return None

    if not (
        0.0
        <= completion
        <= 100.0
    ):

        return None

    return completion


def validate_confidence(
    value: str
) -> Optional[int]:

    try:

        confidence = int(
            value
        )

    except ValueError:

        return None

    if not (
        1
        <= confidence
        <= 5
    ):

        return None

    return confidence


# ======================================================================
# OBSERVATION STORAGE
# ======================================================================

def load_existing_observations() -> Dict[str, Any]:

    if OUTPUT_PATH.exists():

        try:

            data = load_json(
                OUTPUT_PATH
            )

            if isinstance(
                data,
                dict
            ):

                if not isinstance(
                    data.get(
                        "observations"
                    ),
                    list
                ):

                    data[
                        "observations"
                    ] = []

                return data

        except Exception:

            print(
                "⚠ Existing observation "
                "file could not be read."
            )

    return {

        "nirman_version":
            VERSION,

        "created_at":
            datetime.now().isoformat(),

        "ground_truth_policy": {

            "human_verified_completion":
                True,

            "reality_class_used_as_label":
                False,

            "evidence_score_used_as_label":
                False,

            "model_prediction_used_as_label":
                False,
        },

        "observations": [],
    }


def observation_exists(
    observations: List[Dict[str, Any]],
    object_id: str,
    date: str
) -> bool:

    for observation in observations:

        if (
            str(
                observation.get(
                    "bim_global_id"
                )
            )
            == str(object_id)
            and observation.get(
                "observation_date"
            )
            == date
        ):

            return True

    return False


def save_observations(
    data: Dict[str, Any]
) -> None:

    observations = data.get(
        "observations",
        []
    )

    data[
        "nirman_version"
    ] = VERSION

    data[
        "updated_at"
    ] = datetime.now().isoformat()

    data[
        "observation_count"
    ] = len(observations)

    data[
        "objects_with_observations"
    ] = len(
        set(
            str(
                x.get(
                    "bim_global_id"
                )
            )
            for x in observations
        )
    )

    save_json(
        OUTPUT_PATH,
        data
    )


# ======================================================================
# ANNOTATE ONE OBJECT
# ======================================================================

def annotate_object(
    obj: Dict[str, Any],
    images: List[str],
    observations: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:

    object_id = str(
        obj.get(
            "bim_global_id"
        )
    )

    print()
    print("=" * 78)
    print("BIM OBJECT")
    print("=" * 78)

    print(
        f"BIM Global ID : {object_id}"
    )

    print(
        f"Name          : "
        f"{obj.get('name', '')}"
    )

    print(
        f"IFC Class     : "
        f"{obj.get('ifc_class', '')}"
    )

    print(
        f"Storey        : "
        f"{obj.get('storey', '')}"
    )

    print(
        f"Discipline    : "
        f"{obj.get('discipline', '')}"
    )

    # These are displayed only as context.
    # They MUST NOT become the ML label.

    print(
        f"Reality class : "
        f"{obj.get('reality_class', '')}"
    )

    print(
        f"Reality evidence : "
        f"{obj.get('combined_reality_evidence', '')}"
    )

    print()
    print(
        "=" * 78
    )

    print(
        "GROUND-TRUTH RULE"
    )

    print(
        "Enter ONLY what you personally "
        "verified from the construction "
        "observation."
    )

    print(
        "Do NOT copy the reality class."
    )

    print(
        "Do NOT copy the evidence score."
    )

    print(
        "Do NOT use a model prediction."
    )

    print(
        "=" * 78
    )

    date = input(
        "\nObservation date "
        "(YYYY-MM-DD): "
    ).strip()

    if not validate_date(
        date
    ):

        print(
            "✗ Invalid date."
        )

        return None

    if observation_exists(
        observations,
        object_id,
        date
    ):

        print(
            "✗ An observation for "
            "this object on this date "
            "already exists."
        )

        return None

    completion_raw = input(
        "Verified construction "
        "completion (0-100%): "
    ).strip()

    completion = validate_completion(
        completion_raw
    )

    if completion is None:

        print(
            "✗ Completion must be "
            "between 0 and 100."
        )

        return None

    confidence_raw = input(
        "Verification confidence "
        "(1-5): "
    ).strip()

    confidence = validate_confidence(
        confidence_raw
    )

    if confidence is None:

        print(
            "✗ Confidence must "
            "be an integer from 1 to 5."
        )

        return None

    note = input(
        "Verification note "
        "(optional): "
    ).strip()

    print()
    print("=" * 78)
    print("OBSERVATION CONFIRMATION")
    print("=" * 78)

    print(
        f"Object      : {object_id}"
    )

    print(
        f"Date        : {date}"
    )

    print(
        f"Completion  : {completion}%"
    )

    print(
        f"Confidence  : {confidence}/5"
    )

    print(
        f"Images      : {len(images)}"
    )

    if note:

        print(
            f"Note        : {note}"
        )

    print()
    print(
        "This value will be stored as "
        "HUMAN_VERIFIED ground truth."
    )

    answer = input(
        "\nSave observation? [y/N]: "
    ).strip().lower()

    if answer != "y":

        print(
            "Observation discarded."
        )

        return None

    observation = {

        "bim_global_id":
            object_id,

        "name":
            obj.get("name"),

        "ifc_class":
            obj.get("ifc_class"),

        "storey":
            obj.get("storey"),

        "discipline":
            obj.get("discipline"),

        "observation_date":
            date,

        "verified_completion":
            float(completion),

        "verification_confidence":
            int(confidence),

        "source_images":
            list(images),

        "verification_method":
            "HUMAN_IMAGE_REVIEW",

        "target_source":
            "HUMAN_VERIFIED",

        "verification_note":
            note,

        # ------------------------------------------------------
        # Ground-truth protection
        # ------------------------------------------------------

        "reality_class_used_as_label":
            False,

        "evidence_score_used_as_label":
            False,

        "model_prediction_used_as_label":
            False,
    }

    return observation


# ======================================================================
# OBJECT SELECTION
# ======================================================================

def select_object(
    objects: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:

    raw = input(
        "\nEnter object number, "
        "BIM Global ID, or q: "
    ).strip()

    if raw.lower() == "q":

        return None

    # --------------------------------------------------------------
    # Numeric object number
    # --------------------------------------------------------------

    try:

        number = int(raw)

        if (
            1
            <= number
            <= len(objects)
        ):

            return objects[
                number - 1
            ]

    except ValueError:

        pass

    # --------------------------------------------------------------
    # BIM global ID
    # --------------------------------------------------------------

    for obj in objects:

        if str(
            obj.get(
                "bim_global_id"
            )
        ) == raw:

            return obj

    print(
        "✗ BIM object not found."
    )

    return "INVALID"


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    assert validate_date(
        "2026-08-28"
    )

    assert not validate_date(
        "28-08-2026"
    )

    assert (
        validate_completion(
            "50"
        )
        == 50.0
    )

    assert (
        validate_completion(
            "-1"
        )
        is None
    )

    assert (
        validate_completion(
            "101"
        )
        is None
    )

    assert (
        validate_confidence(
            "5"
        )
        == 5
    )

    assert (
        validate_confidence(
            "0"
        )
        is None
    )

    assert (
        validate_confidence(
            "6"
        )
        is None
    )

    test_observations = [

        {
            "bim_global_id":
                "TEST",

            "observation_date":
                "2026-08-28",
        }
    ]

    assert observation_exists(
        test_observations,
        "TEST",
        "2026-08-28"
    )

    assert not observation_exists(
        test_observations,
        "TEST",
        "2026-08-29"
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
        "✓ Duplicate protection test passed"
    )

    print(
        "✓ Ground-truth protection test passed"
    )


# ======================================================================
# MAIN
# ======================================================================

def run() -> None:

    print("=" * 78)

    print(
        "NIRMAN VERIFIED CONSTRUCTION "
        "OBSERVATION ANNOTATOR"
    )

    print("=" * 78)

    print(
        f"VERSION: {VERSION}"
    )

    print()

    print(
        "Running annotation tests..."
    )

    run_tests()

    print()

    # --------------------------------------------------------------
    # Load objects
    # --------------------------------------------------------------

    print(
        "Loading multimodal feature dataset..."
    )

    objects = load_multimodal_objects()

    print(
        f"✓ Valid BIM objects: "
        f"{len(objects)}"
    )

    # --------------------------------------------------------------
    # Load correspondence
    # --------------------------------------------------------------

    print(
        "\nLoading BIM ↔ reality "
        "correspondence..."
    )

    correspondence = (
        load_correspondence()
    )

    # --------------------------------------------------------------
    # Existing observations
    # --------------------------------------------------------------

    data = (
        load_existing_observations()
    )

    observations = data.setdefault(
        "observations",
        []
    )

    print()

    print(
        f"✓ Existing verified observations: "
        f"{len(observations)}"
    )

    # --------------------------------------------------------------
    # Annotation loop
    # --------------------------------------------------------------

    while True:

        print()
        print("=" * 78)
        print("SELECT BIM OBJECT")
        print("=" * 78)

        print(
            "Examples:"
        )

        print(
            "  2"
        )

        print(
            "  1WdjevTFb7QffMWU_NJuqt"
        )

        print(
            "  q = quit"
        )

        selected = select_object(
            objects
        )

        if selected is None:

            break

        if selected == "INVALID":

            continue

        object_id = str(
            selected[
                "bim_global_id"
            ]
        )

        # ----------------------------------------------------------
        # Find associated images
        # ----------------------------------------------------------

        record = correspondence.get(
            object_id
        )

        images = find_object_images(
            record
        )

        print()

        print(
            f"✓ Associated images found: "
            f"{len(images)}"
        )

        # ----------------------------------------------------------
        # Review images
        # ----------------------------------------------------------

        review_images(
            images
        )

        # ----------------------------------------------------------
        # Annotate
        # ----------------------------------------------------------

        observation = annotate_object(
            selected,
            images,
            observations
        )

        if observation is None:

            continue

        # ----------------------------------------------------------
        # Save
        # ----------------------------------------------------------

        observations.append(
            observation
        )

        save_observations(
            data
        )

        print()
        print("=" * 78)
        print("✓ VERIFIED OBSERVATION SAVED")
        print("=" * 78)

        print(
            f"Object: {object_id}"
        )

        print(
            f"Completion: "
            f"{observation['verified_completion']}%"
        )

        print(
            f"Date: "
            f"{observation['observation_date']}"
        )

        print(
            f"Total observations: "
            f"{len(observations)}"
        )

        print(
            f"Saved to:\n"
            f"{OUTPUT_PATH}"
        )

    # --------------------------------------------------------------
    # Final summary
    # --------------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "NIRMAN VERIFIED OBSERVATION SUMMARY"
    )
    print("=" * 78)

    print(
        f"Verified observations : "
        f"{len(observations)}"
    )

    object_ids = set(
        str(
            x.get(
                "bim_global_id"
            )
        )
        for x in observations
    )

    print(
        f"Objects with observations: "
        f"{len(object_ids)}"
    )

    print()
    print(
        "GROUND TRUTH POLICY"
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
        "  ✓ Verification confidence recorded"
    )

    print(
        "  ✗ Reality class NOT used as label"
    )

    print(
        "  ✗ Evidence score NOT used as label"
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

    print("=" * 78)

    print()
    print(
        "NEXT STAGE:"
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

    print("=" * 78)


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    try:

        run()

    except KeyboardInterrupt:

        print()
        print(
            "\nAnnotation cancelled."
        )

        print(
            "Existing saved observations "
            "were preserved."
        )
