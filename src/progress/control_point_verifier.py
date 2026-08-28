"""
NIRMAN BIM <-> SfM CONTROL POINT VERIFIER

Version: NIRMAN-CONTROL-VERIFIER-2.0

Purpose
-------
Human verification of candidate BIM <-> SfM correspondences.

This module:
    - loads the NIRMAN control-point candidate queue
    - reads the authoritative SfM image_root
    - resolves SfM image references correctly
    - allows human visual verification
    - saves verified BIM/SfM control points
    - prevents duplicate BIM/SfM control points
    - prepares the data required by bim_sfm_registration.py

This module DOES NOT:
    - use raw BIM/SfM coordinate distance as evidence
    - automatically declare BIM/SfM matches
    - estimate the BIM/SfM transform
    - mark BIM objects as installed

Registration is performed separately by:
    bim_sfm_registration.py
"""

from __future__ import annotations

import json
import math
import os
import webbrowser

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROGRESS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
)

CANDIDATE_PATH = (
    PROGRESS
    / "control_point_candidates.json"
)

SFM_PATH = (
    PROGRESS
    / "sfm_reconstruction.json"
)

OUTPUT_PATH = (
    PROGRESS
    / "bim_sfm_control_points.json"
)


VERSION = "NIRMAN-CONTROL-VERIFIER-2.0"

MIN_CONTROL_POINTS = 4

DEFAULT_SESSION_LIMIT = 20


# ======================================================================
# BASIC UTILITIES
# ======================================================================

def now_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def clear_screen() -> None:
    os.system("clear")


def pause() -> None:
    input(
        "\nPress ENTER to continue..."
    )


def load_json(
    path: Path,
) -> Dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            f"Expected JSON object:\n{path}"
        )

    return data


def save_json(
    path: Path,
    data: Dict[str, Any],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )

    temporary.replace(
        path
    )


# ======================================================================
# VECTOR VALIDATION
# ======================================================================

def valid_xyz(
    value: Any,
) -> bool:

    if not isinstance(
        value,
        (list, tuple),
    ):
        return False

    if len(value) != 3:
        return False

    try:

        values = [
            float(x)
            for x in value
        ]

    except Exception:

        return False

    return all(
        math.isfinite(x)
        for x in values
    )


def format_xyz(
    value: Any,
) -> str:

    if not valid_xyz(
        value
    ):
        return "UNAVAILABLE"

    return (
        "["
        + ", ".join(
            f"{float(x):.6f}"
            for x in value
        )
        + "]"
    )


# ======================================================================
# SFM IMAGE ROOT
# ======================================================================

def load_sfm_image_root() -> Path:
    """
    Read the authoritative image directory from:

        sfm_reconstruction.json
            -> inputs
                -> image_root

    This is important because NIRMAN's SfM reconstruction uses:

        data/raw/construction/
        ConRebSeg-main/
        image_with_captions/
        UAVdata/

    rather than data/raw directly.
    """

    data = load_json(
        SFM_PATH
    )

    inputs = data.get(
        "inputs",
        {}
    )

    if not isinstance(
        inputs,
        dict,
    ):
        raise ValueError(
            "Invalid SfM JSON: inputs is not a dictionary."
        )

    image_root = inputs.get(
        "image_root"
    )

    if not image_root:
        raise ValueError(
            "Invalid SfM JSON: "
            "inputs.image_root is missing."
        )

    root = Path(
        str(image_root)
    ).expanduser()

    if not root.is_absolute():

        root = (
            PROJECT_ROOT
            / root
        )

    root = root.resolve()

    if not root.exists():

        raise FileNotFoundError(
            "SfM image root does not exist:\n"
            f"{root}"
        )

    if not root.is_dir():

        raise NotADirectoryError(
            "SfM image root is not a directory:\n"
            f"{root}"
        )

    return root


# ======================================================================
# IMAGE RESOLUTION
# ======================================================================

def find_image(
    image_name: str,
    image_root: Path,
) -> Optional[Path]:
    """
    Resolve an SfM image reference.

    Supports:
        452.jpg
        454.jpg
        455.jpg

    and case differences such as:
        452.JPG
        452.jpg
    """

    if not image_name:
        return None

    image_name = str(
        image_name
    ).strip()

    # --------------------------------------------------------------
    # Absolute path
    # --------------------------------------------------------------

    supplied = Path(
        image_name
    )

    if supplied.is_absolute():

        if supplied.exists():
            return supplied.resolve()

        return None

    # --------------------------------------------------------------
    # Direct relative path
    # --------------------------------------------------------------

    direct = (
        image_root
        / image_name
    )

    if direct.exists():
        return direct.resolve()

    # --------------------------------------------------------------
    # Case-insensitive filename search
    # --------------------------------------------------------------

    target = (
        Path(image_name)
        .name
        .lower()
    )

    try:

        for path in image_root.iterdir():

            if not path.is_file():
                continue

            if path.name.lower() == target:

                return path.resolve()

    except OSError:

        return None

    return None


def resolve_candidate_images(
    candidate: Dict[str, Any],
    image_root: Path,
) -> List[Tuple[str, Optional[Path]]]:
    """
    Return every SfM image reference together with
    its resolved filesystem path.
    """

    result = []

    sfm = candidate.get(
        "sfm",
        {}
    )

    images = sfm.get(
        "images",
        []
    )

    if not isinstance(
        images,
        list,
    ):
        return result

    for image_name in images:

        if not isinstance(
            image_name,
            str,
        ):
            continue

        path = find_image(
            image_name,
            image_root,
        )

        result.append(
            (
                image_name,
                path,
            )
        )

    return result


def open_candidate_images(
    candidate: Dict[str, Any],
    image_root: Path,
) -> int:

    resolved = resolve_candidate_images(
        candidate,
        image_root,
    )

    opened = 0

    for _, path in resolved:

        if path is None:
            continue

        try:

            webbrowser.open(
                path.as_uri()
            )

            opened += 1

        except Exception:
            pass

    return opened


# ======================================================================
# CANDIDATE VALIDATION
# ======================================================================

def validate_candidate(
    candidate: Dict[str, Any],
) -> bool:

    if not isinstance(
        candidate,
        dict,
    ):
        return False

    sfm = candidate.get(
        "sfm"
    )

    bim = candidate.get(
        "bim"
    )

    if not isinstance(
        sfm,
        dict,
    ):
        return False

    if not isinstance(
        bim,
        dict,
    ):
        return False

    track_id = sfm.get(
        "track_id"
    )

    bim_id = bim.get(
        "global_id"
    )

    sfm_xyz = sfm.get(
        "xyz"
    )

    bim_xyz = bim.get(
        "centroid"
    )

    if not track_id:
        return False

    if not bim_id:
        return False

    if not valid_xyz(
        sfm_xyz
    ):
        return False

    if not valid_xyz(
        bim_xyz
    ):
        return False

    return True


# ======================================================================
# LOAD CANDIDATE QUEUE
# ======================================================================

def load_review_queue() -> List[Dict[str, Any]]:

    data = load_json(
        CANDIDATE_PATH
    )

    queue = data.get(
        "review_queue",
        []
    )

    if not isinstance(
        queue,
        list,
    ):
        raise ValueError(
            "control_point_candidates.json "
            "does not contain review_queue."
        )

    result = []

    for candidate in queue:

        if validate_candidate(
            candidate
        ):
            result.append(
                candidate
            )

    return result


# ======================================================================
# VERIFIED CONTROL POINTS
# ======================================================================

def load_existing_verified() -> List[Dict[str, Any]]:

    if not OUTPUT_PATH.exists():
        return []

    try:

        data = load_json(
            OUTPUT_PATH
        )

    except Exception:

        return []

    points = data.get(
        "verified_control_points",
        []
    )

    if not isinstance(
        points,
        list,
    ):
        return []

    return [
        p
        for p in points
        if isinstance(
            p,
            dict,
        )
    ]


def existing_ids(
    verified: List[Dict[str, Any]],
) -> Tuple[Set[str], Set[str]]:

    tracks = set()
    bims = set()

    for point in verified:

        track_id = point.get(
            "sfm_track_id"
        )

        bim_id = point.get(
            "bim_global_id"
        )

        if track_id:

            tracks.add(
                str(track_id)
            )

        if bim_id:

            bims.add(
                str(bim_id)
            )

    return tracks, bims


def available_candidates(
    queue: List[Dict[str, Any]],
    verified: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    verified_tracks, verified_bims = (
        existing_ids(
            verified
        )
    )

    result = []

    for candidate in queue:

        sfm = candidate.get(
            "sfm",
            {}
        )

        bim = candidate.get(
            "bim",
            {}
        )

        track_id = str(
            sfm.get(
                "track_id"
            )
        )

        bim_id = str(
            bim.get(
                "global_id"
            )
        )

        if track_id in verified_tracks:
            continue

        if bim_id in verified_bims:
            continue

        result.append(
            candidate
        )

    return result


# ======================================================================
# DISPLAY
# ======================================================================

def print_header() -> None:

    clear_screen()

    print(
        "=" * 78
    )

    print(
        "NIRMAN BIM <-> SFM CONTROL POINT VERIFIER"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    print()


def print_candidate(
    candidate: Dict[str, Any],
    index: int,
    total: int,
    image_root: Path,
) -> None:

    sfm = candidate[
        "sfm"
    ]

    bim = candidate[
        "bim"
    ]

    print_header()

    print(
        f"CANDIDATE {index} / {total}"
    )

    print(
        "-" * 78
    )

    print(
        "Review ID       : "
        f"{candidate.get('review_id', 'UNKNOWN')}"
    )

    print()

    # --------------------------------------------------------------
    # SFM
    # --------------------------------------------------------------

    print(
        "SFM EVIDENCE"
    )

    print(
        f"Track ID        : "
        f"{sfm.get('track_id')}"
    )

    print(
        f"SfM XYZ         : "
        f"{format_xyz(sfm.get('xyz'))}"
    )

    print(
        f"Quality score   : "
        f"{float(sfm.get('quality_score', 0.0)):.4f}"
    )

    print(
        f"Track score     : "
        f"{float(sfm.get('track_score', 0.0)):.4f}"
    )

    print(
        f"Image count     : "
        f"{sfm.get('image_count', 0)}"
    )

    print(
        f"Observations    : "
        f"{sfm.get('observation_count', 0)}"
    )

    print()

    # --------------------------------------------------------------
    # IMAGES
    # --------------------------------------------------------------

    print(
        "SFM IMAGES"
    )

    resolved = resolve_candidate_images(
        candidate,
        image_root,
    )

    if not resolved:

        print(
            "  No image references supplied."
        )

    else:

        for image_name, path in resolved:

            if path is None:

                print(
                    f"  {image_name:<25} MISSING"
                )

            else:

                print(
                    f"  {image_name:<25} FOUND"
                )

                print(
                    f"      {path}"
                )

    print()

    # --------------------------------------------------------------
    # BIM
    # --------------------------------------------------------------

    print(
        "BIM EVIDENCE"
    )

    print(
        f"Global ID       : "
        f"{bim.get('global_id')}"
    )

    print(
        f"Name            : "
        f"{bim.get('name')}"
    )

    print(
        f"IFC class       : "
        f"{bim.get('ifc_class')}"
    )

    print(
        f"Storey          : "
        f"{bim.get('storey')}"
    )

    print(
        f"Discipline      : "
        f"{bim.get('discipline')}"
    )

    print(
        f"BIM centroid    : "
        f"{format_xyz(bim.get('centroid'))}"
    )

    print()

    # --------------------------------------------------------------
    # IMPORTANT
    # --------------------------------------------------------------

    print(
        "IMPORTANT"
    )

    print(
        "  SfM and BIM coordinates belong to"
    )

    print(
        "  independent coordinate systems."
    )

    print(
        "  DO NOT use XYZ distance as evidence."
    )

    print(
        "  Verify the correspondence visually."
    )

    print()

    # --------------------------------------------------------------
    # ACTIONS
    # --------------------------------------------------------------

    print(
        "ACTIONS"
    )

    print(
        "  [o] OPEN    - open SfM images"
    )

    print(
        "  [a] ACCEPT  - confirm visual correspondence"
    )

    print(
        "  [r] REJECT  - reject correspondence"
    )

    print(
        "  [s] SKIP    - decide later"
    )

    print(
        "  [q] QUIT    - save and exit"
    )

    print()


# ======================================================================
# VERIFIED POINT CREATION
# ======================================================================

def create_verified_point(
    candidate: Dict[str, Any],
    notes: str,
) -> Dict[str, Any]:

    sfm = candidate[
        "sfm"
    ]

    bim = candidate[
        "bim"
    ]

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%d%H%M%S%f"
    )

    return {

        "control_point_id":
            f"CONTROL_{timestamp}",

        "review_id":
            candidate.get(
                "review_id"
            ),

        "sfm_track_id":
            str(
                sfm.get(
                    "track_id"
                )
            ),

        "sfm_xyz":
            [
                float(x)
                for x in sfm[
                    "xyz"
                ]
            ],

        "bim_global_id":
            str(
                bim.get(
                    "global_id"
                )
            ),

        "bim_xyz":
            [
                float(x)
                for x in bim[
                    "centroid"
                ]
            ],

        "verification_method":
            "HUMAN_VISUAL_VERIFICATION",

        "verification_status":
            "VERIFIED",

        "verification_notes":
            notes,

        "verified_at":
            now_iso(),

        "coordinate_systems":
            {
                "sfm":
                    "RELATIVE_MONOCULAR_SFM",

                "bim":
                    "IFC_WORLD_COORDINATES",
            },

        "source_images":
            list(
                sfm.get(
                    "images",
                    []
                )
            ),

        "quality_score":
            float(
                sfm.get(
                    "quality_score",
                    0.0
                )
            ),

        "track_score":
            float(
                sfm.get(
                    "track_score",
                    0.0
                )
            ),

        "observation_count":
            int(
                sfm.get(
                    "observation_count",
                    0
                )
            ),

        "image_count":
            int(
                sfm.get(
                    "image_count",
                    0
                )
            ),
    }


# ======================================================================
# OUTPUT FORMAT
# ======================================================================

def build_output(
    verified: List[Dict[str, Any]],
) -> Dict[str, Any]:

    registration_ready = (
        len(verified)
        >= MIN_CONTROL_POINTS
    )

    return {

        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "purpose":
            (
                "Human-verified BIM/SfM control points "
                "for conservative coordinate registration."
            ),

        "coordinate_systems":
            {
                "sfm":
                    "RELATIVE_MONOCULAR_SFM",

                "bim":
                    "IFC_WORLD_COORDINATES",
            },

        "summary":
            {
                "verified_control_points":
                    len(verified),

                "minimum_recommended":
                    MIN_CONTROL_POINTS,

                "registration_ready":
                    registration_ready,

                "verification_method":
                    "HUMAN_VISUAL_VERIFICATION",

                "spatial_distance_used":
                    False,
            },

        "verified_control_points":
            verified,

        "spatial_status":
            {
                "relative_sfm_geometry":
                    True,

                "ifc_world_geometry":
                    True,

                "verified_bim_sfm_correspondences":
                    len(verified) > 0,

                "bim_sfm_registration":
                    False,

                "absolute_scale":
                    False,

                "gps_coordinates":
                    False,
            },

        "important_interpretation":
            [
                (
                    "Control points are accepted only "
                    "through explicit human verification."
                ),

                (
                    "BIM/SfM coordinate distance is "
                    "never used as verification evidence."
                ),

                (
                    "This module does not estimate "
                    "the BIM/SfM transformation."
                ),

                (
                    "Registration is performed by "
                    "bim_sfm_registration.py."
                ),

                (
                    "At least four non-degenerate "
                    "control points are required."
                ),
            ],

        "next_stage":
            (
                "RUN_BIM_SFM_REGISTRATION"
                if registration_ready
                else
                "COLLECT_MORE_VERIFIED_CONTROL_POINTS"
            ),
    }


# ======================================================================
# SAVE
# ======================================================================

def save_verified(
    verified: List[Dict[str, Any]],
) -> None:

    save_json(
        OUTPUT_PATH,
        build_output(
            verified
        )
    )


# ======================================================================
# VERIFICATION SESSION
# ======================================================================

def verify_session(
    queue: List[Dict[str, Any]],
    verified: List[Dict[str, Any]],
    limit: int,
    image_root: Path,
) -> List[Dict[str, Any]]:

    verified_tracks, verified_bims = (
        existing_ids(
            verified
        )
    )

    reviewed = 0

    index = 0

    while index < len(queue):

        if reviewed >= limit:

            print()

            print(
                f"Session limit of {limit} reached."
            )

            break

        candidate = queue[
            index
        ]

        sfm = candidate.get(
            "sfm",
            {}
        )

        bim = candidate.get(
            "bim",
            {}
        )

        track_id = str(
            sfm.get(
                "track_id"
            )
        )

        bim_id = str(
            bim.get(
                "global_id"
            )
        )

        # ----------------------------------------------------------
        # Never reuse a verified track or BIM object.
        # ----------------------------------------------------------

        if (
            track_id in verified_tracks
            or bim_id in verified_bims
        ):

            index += 1

            continue

        print_candidate(
            candidate,
            index + 1,
            len(queue),
            image_root,
        )

        choice = input(
            "Select action [o/a/r/s/q]: "
        ).strip().lower()

        # ----------------------------------------------------------
        # OPEN
        # ----------------------------------------------------------

        if choice == "o":

            opened = open_candidate_images(
                candidate,
                image_root,
            )

            print()

            if opened:

                print(
                    f"✓ Opened {opened} image(s)."
                )

            else:

                print(
                    "⚠ No images could be opened."
                )

            pause()

            continue

        # ----------------------------------------------------------
        # ACCEPT
        # ----------------------------------------------------------

        if choice == "a":

            resolved = resolve_candidate_images(
                candidate,
                image_root,
            )

            found_images = [
                path
                for _, path in resolved
                if path is not None
            ]

            if not found_images:

                print()

                print(
                    "⚠ ACCEPT BLOCKED"
                )

                print(
                    "No SfM images could be resolved."
                )

                print(
                    "You must have image evidence before"
                )

                print(
                    "accepting a control point."
                )

                pause()

                continue

            print()

            print(
                "You are accepting this correspondence."
            )

            print()

            print(
                "Confirm that the visible feature in"
            )

            print(
                "the SfM images corresponds to the"
            )

            print(
                "specified BIM element."
            )

            print()

            confirmation = input(
                "Type YES to confirm: "
            ).strip()

            if confirmation != "YES":

                print()

                print(
                    "Acceptance cancelled."
                )

                pause()

                continue

            notes = input(
                "Verification notes: "
            ).strip()

            point = create_verified_point(
                candidate,
                notes,
            )

            verified.append(
                point
            )

            verified_tracks.add(
                track_id
            )

            verified_bims.add(
                bim_id
            )

            save_verified(
                verified
            )

            print()

            print(
                "✓ CONTROL POINT ACCEPTED"
            )

            print(
                f"✓ Verified points: "
                f"{len(verified)}"
            )

            if len(verified) >= MIN_CONTROL_POINTS:

                print()

                print(
                    "✓ REGISTRATION THRESHOLD REACHED"
                )

                print(
                    "The dataset can now be passed to"
                )

                print(
                    "bim_sfm_registration.py."
                )

            pause()

            index += 1
            reviewed += 1

            continue

        # ----------------------------------------------------------
        # REJECT
        # ----------------------------------------------------------

        if choice == "r":

            print()

            print(
                "✗ Candidate rejected."
            )

            print(
                f"  SfM track: {track_id}"
            )

            print(
                f"  BIM object: {bim_id}"
            )

            pause()

            index += 1
            reviewed += 1

            continue

        # ----------------------------------------------------------
        # SKIP
        # ----------------------------------------------------------

        if choice == "s":

            print()

            print(
                "→ Candidate skipped."
            )

            index += 1
            reviewed += 1

            continue

        # ----------------------------------------------------------
        # QUIT
        # ----------------------------------------------------------

        if choice == "q":

            print()

            print(
                "Saving current verification state..."
            )

            save_verified(
                verified
            )

            break

        # ----------------------------------------------------------
        # INVALID
        # ----------------------------------------------------------

        print()

        print(
            "Invalid action."
        )

        pause()

    return verified


# ======================================================================
# SUMMARY
# ======================================================================

def print_summary(
    verified: List[Dict[str, Any]],
    queue_count: int,
    image_root: Path,
) -> None:

    print()

    print(
        "=" * 78
    )

    print(
        "NIRMAN CONTROL POINT VERIFICATION SUMMARY"
    )

    print(
        "=" * 78
    )

    print()

    print(
        f"Candidate review records : "
        f"{queue_count}"
    )

    print(
        f"Verified control points  : "
        f"{len(verified)}"
    )

    print(
        f"Required minimum         : "
        f"{MIN_CONTROL_POINTS}"
    )

    print()

    print(
        "SfM IMAGE ROOT"
    )

    print(
        f"  {image_root}"
    )

    print()

    if len(verified) >= MIN_CONTROL_POINTS:

        print(
            "STATUS"
        )

        print(
            "  ✓ REGISTRATION READY"
        )

        print()

        print(
            "NEXT STAGE"
        )

        print(
            "  python -m src.progress.bim_sfm_registration"
        )

    else:

        remaining = (
            MIN_CONTROL_POINTS
            - len(verified)
        )

        print(
            "STATUS"
        )

        print(
            "  ⏳ NOT REGISTRATION READY"
        )

        print(
            f"  Need {remaining} more "
            f"verified control point(s)."
        )

    print()

    print(
        "OUTPUT"
    )

    print(
        f"  {OUTPUT_PATH}"
    )

    print(
        "=" * 78
    )


# ======================================================================
# SELF TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running control-point verifier tests..."
    )

    sample = {

        "review_id":
            "REVIEW_TEST",

        "sfm":
            {
                "track_id":
                    "TRACK_TEST",

                "xyz":
                    [1.0, 2.0, 3.0],

                "quality_score":
                    0.9,

                "track_score":
                    0.9,

                "image_count":
                    2,

                "observation_count":
                    5,

                "images":
                    [
                        "452.jpg",
                        "454.jpg",
                    ],
            },

        "bim":
            {
                "global_id":
                    "BIM_TEST",

                "name":
                    "TEST BIM OBJECT",

                "ifc_class":
                    "IFCWALL",

                "centroid":
                    [4.0, 5.0, 6.0],
            },
    }

    assert valid_xyz(
        [1, 2, 3]
    )

    assert not valid_xyz(
        [1, 2]
    )

    assert validate_candidate(
        sample
    )

    point = create_verified_point(
        sample,
        "test verification",
    )

    assert (
        point[
            "sfm_track_id"
        ]
        == "TRACK_TEST"
    )

    assert (
        point[
            "bim_global_id"
        ]
        == "BIM_TEST"
    )

    assert (
        point[
            "verification_status"
        ]
        == "VERIFIED"
    )

    print(
        "✓ Vector validation test passed"
    )

    print(
        "✓ Candidate schema test passed"
    )

    print(
        "✓ Verified point creation test passed"
    )

    print(
        "✓ All control-point verifier tests passed"
    )


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN BIM <-> SFM CONTROL POINT VERIFICATION ENGINE"
    )

    print(
        "=" * 78
    )

    print()

    run_tests()

    # --------------------------------------------------------------
    # Load authoritative image root.
    # --------------------------------------------------------------

    print()

    print(
        "Loading SfM image root..."
    )

    image_root = load_sfm_image_root()

    print(
        "✓ SfM image root:"
    )

    print(
        f"  {image_root}"
    )

    # --------------------------------------------------------------
    # Verify the three images from the previous candidate.
    # --------------------------------------------------------------

    print()

    print(
        "Checking known SfM images..."
    )

    for image_name in (
        "452.jpg",
        "454.jpg",
        "455.jpg",
    ):

        path = find_image(
            image_name,
            image_root,
        )

        if path is not None:

            print(
                f"✓ {image_name}: {path}"
            )

        else:

            print(
                f"⚠ {image_name}: NOT FOUND"
            )

    # --------------------------------------------------------------
    # Candidate queue.
    # --------------------------------------------------------------

    print()

    print(
        "Loading candidate review queue..."
    )

    queue = load_review_queue()

    print(
        f"✓ Valid review candidates: "
        f"{len(queue)}"
    )

    # --------------------------------------------------------------
    # Existing verified points.
    # --------------------------------------------------------------

    print()

    print(
        "Loading existing verified control points..."
    )

    verified = load_existing_verified()

    print(
        f"✓ Existing verified points: "
        f"{len(verified)}"
    )

    available = available_candidates(
        queue,
        verified,
    )

    print()

    print(
        f"✓ Available candidates for review: "
        f"{len(available)}"
    )

    # --------------------------------------------------------------
    # Nothing to review.
    # --------------------------------------------------------------

    if not available:

        save_verified(
            verified
        )

        print_summary(
            verified,
            len(queue),
            image_root,
        )

        return build_output(
            verified
        )

    # --------------------------------------------------------------
    # Instructions.
    # --------------------------------------------------------------

    print()

    print(
        "VERIFICATION INSTRUCTIONS"
    )

    print(
        "  1. Press [o] to open the SfM images."
    )

    print(
        "  2. Inspect the visible physical feature."
    )

    print(
        "  3. Compare it with the BIM element metadata."
    )

    print(
        "  4. DO NOT compare raw XYZ coordinates."
    )

    print(
        "  5. Accept only high-confidence visual matches."
    )

    print(
        "  6. Prefer control points distributed across the site."
    )

    print()

    # --------------------------------------------------------------
    # Session size.
    # --------------------------------------------------------------

    limit_text = input(
        f"How many candidates to review "
        f"(default {DEFAULT_SESSION_LIMIT}): "
    ).strip()

    if limit_text:

        try:

            limit = max(
                1,
                int(limit_text)
            )

        except ValueError:

            print(
                "Invalid number."
            )

            limit = DEFAULT_SESSION_LIMIT

    else:

        limit = DEFAULT_SESSION_LIMIT

    print()

    # --------------------------------------------------------------
    # Start verification.
    # --------------------------------------------------------------

    verified = verify_session(
        available,
        verified,
        limit,
        image_root,
    )

    save_verified(
        verified
    )

    print_summary(
        verified,
        len(queue),
        image_root,
    )

    return build_output(
        verified
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run()
2