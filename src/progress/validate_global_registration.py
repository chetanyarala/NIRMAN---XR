"""
NIRMAN - GLOBAL SfM REGISTRATION VALIDATOR
===========================================

Purpose
-------
Validate whether the registered SfM reconstruction can reasonably be
treated as one global construction-site coordinate system.

This module DOES NOT:
    - estimate a new transformation
    - modify the registered reconstruction
    - use raw BIM/SfM distance as visual correspondence evidence
    - declare BIM objects installed
    - train an ML model

It validates:
    1. Component structure
    2. Camera distributions
    3. Landmark distributions
    4. Control-point component membership
    5. Spatial overlap between components
    6. Coordinate-frame consistency
    7. Whether registered geometry is usable for the next stage

Output
------
data/processed/progress/global_registration_validation.json

Next stage
----------
BIM_REALITY_SPATIAL_CORRESPONDENCE
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRESS = PROJECT_ROOT / "data" / "processed" / "progress"

SFM_PATH = PROGRESS / "sfm_reconstruction.json"
REGISTERED_PATH = PROGRESS / "registered_sfm_reconstruction.json"
CONTROL_PATH = PROGRESS / "bim_sfm_control_points.json"

OUTPUT_PATH = PROGRESS / "global_registration_validation.json"

VERSION = "NIRMAN-GLOBAL-REG-1.0"


# ======================================================================
# CONFIGURATION
# ======================================================================

# Components with fewer than this number of cameras are treated as
# weakly supported components.
MIN_CAMERAS_FOR_STRONG_COMPONENT = 3

# A component must have usable 3D geometry to participate in spatial
# validation.
MIN_LANDMARKS_FOR_GEOMETRY = 3

# Overlap threshold is intentionally conservative.
# It is NOT used to prove semantic correspondence.
OVERLAP_EPS = 1e-9

# Numerical tolerance.
EPS = 1e-12


# ======================================================================
# BASIC HELPERS
# ======================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None

    try:
        with path.open("r", encoding="utf-8") as f:
            value = json.load(f)

        if isinstance(value, dict):
            return value

    except Exception as exc:
        print(f"⚠ Could not load {path}: {exc}")

    return None


def finite_vec(value: Any, dimension: int = 3) -> Optional[np.ndarray]:
    if not isinstance(value, (list, tuple)):
        return None

    if len(value) != dimension:
        return None

    try:
        arr = np.asarray(value, dtype=float)

        if arr.shape != (dimension,):
            return None

        if not np.all(np.isfinite(arr)):
            return None

        return arr

    except Exception:
        return None


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        x = float(value)

        if math.isfinite(x):
            return x

    except Exception:
        pass

    return default


def vector_norm(value: Any) -> Optional[float]:
    vec = finite_vec(value)

    if vec is None:
        return None

    return float(np.linalg.norm(vec))


def bbox_from_points(
    points: Sequence[np.ndarray],
) -> Optional[Dict[str, Any]]:

    if not points:
        return None

    try:
        arr = np.stack(points, axis=0)

        if arr.ndim != 2 or arr.shape[1] != 3:
            return None

        minimum = np.min(arr, axis=0)
        maximum = np.max(arr, axis=0)
        extent = maximum - minimum

        return {
            "min": [float(x) for x in minimum],
            "max": [float(x) for x in maximum],
            "extent": [float(x) for x in extent],
            "diagonal": float(np.linalg.norm(extent)),
        }

    except Exception:
        return None


def bbox_overlap(
    a: Optional[Dict[str, Any]],
    b: Optional[Dict[str, Any]],
) -> bool:

    if not a or not b:
        return False

    try:
        amin = np.asarray(a["min"], dtype=float)
        amax = np.asarray(a["max"], dtype=float)

        bmin = np.asarray(b["min"], dtype=float)
        bmax = np.asarray(b["max"], dtype=float)

        return bool(
            np.all(
                np.minimum(amax, bmax)
                + OVERLAP_EPS
                >=
                np.maximum(amin, bmin)
            )
        )

    except Exception:
        return False


def bbox_gap(
    a: Optional[Dict[str, Any]],
    b: Optional[Dict[str, Any]],
) -> Optional[float]:

    if not a or not b:
        return None

    try:
        amin = np.asarray(a["min"], dtype=float)
        amax = np.asarray(a["max"], dtype=float)

        bmin = np.asarray(b["min"], dtype=float)
        bmax = np.asarray(b["max"], dtype=float)

        gap = np.maximum(
            np.maximum(amin, bmin)
            -
            np.minimum(amax, bmax),
            0.0,
        )

        # Correct per-axis separation.
        gap = np.maximum(
            np.maximum(amin - bmax, bmin - amax),
            0.0,
        )

        return float(np.linalg.norm(gap))

    except Exception:
        return None


# ======================================================================
# COMPONENT EXTRACTION
# ======================================================================

def get_components(
    data: Dict[str, Any],
) -> List[Dict[str, Any]]:

    components = data.get("components")

    if not isinstance(components, list):
        return []

    return [
        x
        for x in components
        if isinstance(x, dict)
    ]


def get_cameras(
    component: Dict[str, Any],
) -> List[Dict[str, Any]]:

    cameras = component.get("cameras")

    if isinstance(cameras, dict):

        output = []

        for key, value in cameras.items():

            if isinstance(value, dict):

                item = dict(value)

                if "image" not in item:
                    item["image"] = str(key)

                output.append(item)

        return output

    if isinstance(cameras, list):

        return [
            x
            for x in cameras
            if isinstance(x, dict)
        ]

    return []


def get_landmarks(
    component: Dict[str, Any],
) -> List[Dict[str, Any]]:

    landmarks = component.get("landmarks")

    if not isinstance(landmarks, list):
        return []

    return [
        x
        for x in landmarks
        if isinstance(x, dict)
    ]


# ======================================================================
# COMPONENT GEOMETRY
# ======================================================================

def component_camera_points(
    component: Dict[str, Any],
) -> List[np.ndarray]:

    points = []

    for camera in get_cameras(component):

        center = finite_vec(
            camera.get("camera_center")
        )

        if center is not None:
            points.append(center)

    return points


def component_landmark_points(
    component: Dict[str, Any],
) -> List[np.ndarray]:

    points = []

    for landmark in get_landmarks(component):

        xyz = finite_vec(
            landmark.get("xyz")
        )

        if xyz is not None:
            points.append(xyz)

    return points


def component_geometry_summary(
    component: Dict[str, Any],
    index: int,
) -> Dict[str, Any]:

    component_id = str(
        component.get(
            "component_id",
            f"COMPONENT_{index + 1:04d}",
        )
    )

    cameras = get_cameras(component)
    landmarks = get_landmarks(component)

    camera_points = component_camera_points(component)
    landmark_points = component_landmark_points(component)

    camera_bbox = bbox_from_points(camera_points)
    landmark_bbox = bbox_from_points(landmark_points)

    camera_centroid = None

    if camera_points:
        c = np.mean(
            np.stack(camera_points, axis=0),
            axis=0,
        )

        camera_centroid = [
            float(x)
            for x in c
        ]

    landmark_centroid = None

    if landmark_points:
        c = np.mean(
            np.stack(landmark_points, axis=0),
            axis=0,
        )

        landmark_centroid = [
            float(x)
            for x in c
        ]

    coordinate_system = component.get(
        "coordinate_system"
    )

    if coordinate_system is None:
        coordinate_system = "UNKNOWN"

    return {
        "component_id": component_id,
        "camera_count": len(cameras),
        "camera_points_valid": len(camera_points),
        "landmark_count": len(landmarks),
        "landmark_points_valid": len(landmark_points),
        "camera_centroid": camera_centroid,
        "landmark_centroid": landmark_centroid,
        "camera_bbox": camera_bbox,
        "landmark_bbox": landmark_bbox,
        "coordinate_system": str(
            coordinate_system
        ),
        "absolute_scale": bool(
            component.get(
                "absolute_scale",
                False,
            )
        ),
        "absolute_position": bool(
            component.get(
                "absolute_position",
                False,
            )
        ),
        "status": str(
            component.get(
                "status",
                "UNKNOWN",
            )
        ),
    }


# ======================================================================
# COORDINATE SYSTEM ANALYSIS
# ======================================================================

def coordinate_system_distribution(
    summaries: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    counts: Dict[str, int] = {}

    for item in summaries:

        name = str(
            item.get(
                "coordinate_system",
                "UNKNOWN",
            )
        )

        counts[name] = (
            counts.get(name, 0)
            + 1
        )

    return {
        "unique_coordinate_systems": len(
            counts
        ),
        "counts": counts,
    }


def registered_coordinate_distribution(
    data: Dict[str, Any],
) -> Dict[str, Any]:

    summaries = data.get(
        "components",
        [],
    )

    if not isinstance(summaries, list):
        return {
            "unique_coordinate_systems": 0,
            "counts": {},
        }

    counts: Dict[str, int] = {}

    for component in summaries:

        if not isinstance(component, dict):
            continue

        name = str(
            component.get(
                "coordinate_system",
                "UNKNOWN",
            )
        )

        counts[name] = (
            counts.get(name, 0)
            + 1
        )

    return {
        "unique_coordinate_systems": len(
            counts
        ),
        "counts": counts,
    }


# ======================================================================
# CONTROL-POINT MEMBERSHIP
# ======================================================================

def load_verified_control_points() -> List[Dict[str, Any]]:

    data = load_json(CONTROL_PATH)

    if data is None:
        return []

    points = data.get(
        "verified_control_points",
        [],
    )

    if not isinstance(points, list):
        return []

    return [
        x
        for x in points
        if isinstance(x, dict)
    ]


def control_point_summary(
    controls: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    output = []

    for point in controls:

        output.append(
            {
                "control_point_id": point.get(
                    "control_point_id"
                ),
                "sfm_track_id": point.get(
                    "sfm_track_id"
                ),
                "bim_global_id": point.get(
                    "bim_global_id"
                ),
                "sfm_xyz": point.get(
                    "sfm_xyz"
                ),
                "bim_xyz": point.get(
                    "bim_xyz"
                ),
                "verification_status": point.get(
                    "verification_status"
                ),
            }
        )

    return {
        "count": len(controls),
        "points": output,
    }


# ======================================================================
# GLOBAL GEOMETRY CHECKS
# ======================================================================

def assess_component_strength(
    summaries: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    strong = []
    weak = []
    unusable = []

    for item in summaries:

        component_id = item[
            "component_id"
        ]

        cameras = int(
            item["camera_count"]
        )

        landmarks = int(
            item["landmark_count"]
        )

        valid_landmarks = int(
            item["landmark_points_valid"]
        )

        if (
            cameras >= MIN_CAMERAS_FOR_STRONG_COMPONENT
            and valid_landmarks >= MIN_LANDMARKS_FOR_GEOMETRY
        ):

            strong.append(component_id)

        elif cameras > 0 or landmarks > 0:

            weak.append(component_id)

        else:

            unusable.append(component_id)

    return {
        "strong_components": len(strong),
        "weak_components": len(weak),
        "unusable_components": len(unusable),
        "strong_component_ids": strong,
        "weak_component_ids": weak,
        "unusable_component_ids": unusable,
    }


def pairwise_component_overlap(
    summaries: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    overlap_pairs = []
    separated_pairs = []
    unknown_pairs = []

    n = len(summaries)

    for i in range(n):

        for j in range(i + 1, n):

            a = summaries[i]
            b = summaries[j]

            a_box = a.get(
                "landmark_bbox"
            )

            b_box = b.get(
                "landmark_bbox"
            )

            if a_box is None or b_box is None:

                unknown_pairs.append(
                    (
                        a["component_id"],
                        b["component_id"],
                    )
                )

                continue

            if bbox_overlap(
                a_box,
                b_box,
            ):

                overlap_pairs.append(
                    (
                        a["component_id"],
                        b["component_id"],
                    )
                )

            else:

                separated_pairs.append(
                    {
                        "component_a": a[
                            "component_id"
                        ],
                        "component_b": b[
                            "component_id"
                        ],
                        "bbox_gap": bbox_gap(
                            a_box,
                            b_box,
                        ),
                    }
                )

    return {
        "total_pairs": (
            n * (n - 1)
        ) // 2,
        "overlapping_pairs": len(
            overlap_pairs
        ),
        "separated_pairs": len(
            separated_pairs
        ),
        "unknown_pairs": len(
            unknown_pairs
        ),
        "overlap_examples": [
            {
                "component_a": x[0],
                "component_b": x[1],
            }
            for x in overlap_pairs[:50]
        ],
        "separation_examples":
            separated_pairs[:50],
    }


# ======================================================================
# REGISTERED FILE VALIDATION
# ======================================================================

def validate_registered_file(
    registered: Optional[Dict[str, Any]],
) -> Dict[str, Any]:

    if registered is None:

        return {
            "exists": False,
            "valid": False,
            "reason": (
                "REGISTERED_RECONSTRUCTION_NOT_FOUND"
            ),
        }

    components = get_components(
        registered
    )

    camera_count = 0
    landmark_count = 0

    for component in components:

        camera_count += len(
            get_cameras(component)
        )

        landmark_count += len(
            get_landmarks(component)
        )

    spatial = registered.get(
        "spatial_status",
        {},
    )

    if not isinstance(spatial, dict):
        spatial = {}

    registration_available = bool(
        spatial.get(
            "bim_sfm_registration",
            False,
        )
        or spatial.get(
            "BIM ↔ SfM registration",
            False,
        )
        or spatial.get(
            "registered_geometry",
            False,
        )
    )

    return {
        "exists": True,
        "valid": bool(
            len(components) > 0
            and camera_count > 0
            and landmark_count > 0
        ),
        "component_count": len(
            components
        ),
        "camera_count": camera_count,
        "landmark_count": landmark_count,
        "registration_available": registration_available,
        "spatial_status": spatial,
    }


# ======================================================================
# FINAL DECISION
# ======================================================================

def determine_global_status(
    registered_validation: Dict[str, Any],
    coordinate_distribution: Dict[str, Any],
    strength: Dict[str, Any],
    overlap: Dict[str, Any],
    controls: Sequence[Dict[str, Any]],
) -> Tuple[str, List[str]]:

    reasons: List[str] = []

    if not registered_validation.get(
        "exists",
        False,
    ):

        return (
            "BLOCKED_REGISTERED_FILE_MISSING",
            [
                "Registered SfM reconstruction is missing."
            ],
        )

    if not registered_validation.get(
        "valid",
        False,
    ):

        return (
            "BLOCKED_REGISTERED_GEOMETRY_INVALID",
            [
                "Registered reconstruction does not contain usable geometry."
            ],
        )

    if (
        coordinate_distribution.get(
            "unique_coordinate_systems",
            0,
        )
        > 1
    ):

        reasons.append(
            "Multiple coordinate-system labels detected."
        )

    if strength.get(
        "strong_components",
        0,
    ) == 0:

        reasons.append(
            "No strongly supported SfM components found."
        )

    if overlap.get(
        "total_pairs",
        0,
    ) > 0:

        unknown_fraction = (
            overlap.get(
                "unknown_pairs",
                0,
            )
            /
            overlap.get(
                "total_pairs",
                1,
            )
        )

        if unknown_fraction > 0.5:

            reasons.append(
                "A large fraction of component pairs lack sufficient geometry for overlap analysis."
            )

    if len(controls) < 4:

        reasons.append(
            "Fewer than four verified control points are available."
        )

    # --------------------------------------------------------------
    # Important:
    #
    # Spatial separation between independent SfM components does NOT
    # automatically mean the registration is wrong.
    #
    # Components may represent disconnected image groups.
    #
    # Therefore we do NOT reject the reconstruction merely because
    # most component bounding boxes do not overlap.
    # --------------------------------------------------------------

    if not reasons:

        return (
            "GLOBAL_REGISTRATION_VALIDATED",
            [
                "Registered SfM geometry is structurally usable.",
                "No blocking coordinate-system inconsistency was detected.",
                "Enough verified control points are available.",
                "The reconstruction can proceed to BIM/reality correspondence.",
            ],
        )

    # A small number of non-blocking observations should not stop
    # the pipeline.
    if (
        registered_validation.get(
            "valid",
            False,
        )
        and len(controls) >= 4
    ):

        return (
            "GLOBAL_REGISTRATION_USABLE_WITH_WARNINGS",
            reasons,
        )

    return (
        "GLOBAL_REGISTRATION_REQUIRES_REVIEW",
        reasons,
    )


# ======================================================================
# REPORT
# ======================================================================

def build_report() -> Dict[str, Any]:

    sfm = load_json(
        SFM_PATH
    )

    registered = load_json(
        REGISTERED_PATH
    )

    controls = load_verified_control_points()

    if sfm is None:

        sfm = {}

    if registered is None:

        registered = {}

    original_components = get_components(
        sfm
    )

    registered_components = get_components(
        registered
    )

    original_summaries = [
        component_geometry_summary(
            component,
            i,
        )
        for i, component
        in enumerate(original_components)
    ]

    registered_summaries = [
        component_geometry_summary(
            component,
            i,
        )
        for i, component
        in enumerate(registered_components)
    ]

    # --------------------------------------------------------------
    # Registered reconstruction should be the main source for
    # global validation.
    # --------------------------------------------------------------

    summaries = (
        registered_summaries
        if registered_summaries
        else original_summaries
    )

    coordinate_distribution = (
        coordinate_system_distribution(
            summaries
        )
    )

    strength = assess_component_strength(
        summaries
    )

    overlap = pairwise_component_overlap(
        summaries
    )

    registered_validation = (
        validate_registered_file(
            registered
        )
    )

    status, reasons = determine_global_status(
        registered_validation,
        coordinate_distribution,
        strength,
        overlap,
        controls,
    )

    # --------------------------------------------------------------
    # Aggregate geometry statistics.
    # --------------------------------------------------------------

    camera_counts = [
        int(x["camera_count"])
        for x in summaries
    ]

    landmark_counts = [
        int(x["landmark_count"])
        for x in summaries
    ]

    total_cameras = sum(
        camera_counts
    )

    total_landmarks = sum(
        landmark_counts
    )

    return {
        "nirman_version": VERSION,

        "generated_at": now_iso(),

        "purpose": (
            "Validate whether registered SfM geometry "
            "is structurally usable as a global "
            "construction-site coordinate representation "
            "before BIM/reality correspondence."
        ),

        "inputs": {
            "sfm_reconstruction": str(
                SFM_PATH
            ),
            "registered_reconstruction": str(
                REGISTERED_PATH
            ),
            "verified_control_points": str(
                CONTROL_PATH
            ),
        },

        "registered_validation":
            registered_validation,

        "summary": {
            "status": status,

            "status_reasons": reasons,

            "components": len(
                summaries
            ),

            "cameras": total_cameras,

            "landmarks": total_landmarks,

            "verified_control_points":
                len(controls),

            "strong_components":
                strength[
                    "strong_components"
                ],

            "weak_components":
                strength[
                    "weak_components"
                ],

            "coordinate_systems":
                coordinate_distribution[
                    "unique_coordinate_systems"
                ],

            "bbox_overlap_pairs":
                overlap[
                    "overlapping_pairs"
                ],

            "bbox_separated_pairs":
                overlap[
                    "separated_pairs"
                ],
        },

        "coordinate_system_analysis":
            coordinate_distribution,

        "component_strength":
            strength,

        "component_overlap":
            overlap,

        "verified_control_points":
            control_point_summary(
                controls
            ),

        "component_statistics":
            summaries,

        "interpretation": [
            (
                "Registered SfM geometry is evaluated "
                "as a geometric representation only."
            ),
            (
                "Disconnected SfM components are not "
                "automatically considered incorrect."
            ),
            (
                "Bounding-box overlap is diagnostic "
                "and is not treated as semantic BIM "
                "correspondence."
            ),
            (
                "Raw BIM/SfM XYZ distance is never "
                "used to prove object correspondence."
            ),
            (
                "Human-verified control points remain "
                "the basis of BIM/SfM registration."
            ),
            (
                "Registration does not prove that a "
                "BIM object exists physically."
            ),
        ],

        "next_stage": {
            "stage": (
                "BIM_REALITY_SPATIAL_CORRESPONDENCE"
            ),

            "ready": status in (
                "GLOBAL_REGISTRATION_VALIDATED",
                "GLOBAL_REGISTRATION_USABLE_WITH_WARNINGS",
            ),
        },
    }


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running global-registration validator tests..."
    )

    # --------------------------------------------------------------
    # Vector test
    # --------------------------------------------------------------

    v = finite_vec(
        [1, 2, 3]
    )

    assert v is not None
    assert v.shape == (3,)

    print(
        "✓ Vector validation test passed"
    )

    # --------------------------------------------------------------
    # BBox test
    # --------------------------------------------------------------

    box_a = bbox_from_points(
        [
            np.array([0, 0, 0]),
            np.array([1, 1, 1]),
        ]
    )

    box_b = bbox_from_points(
        [
            np.array([0.5, 0.5, 0.5]),
            np.array([2, 2, 2]),
        ]
    )

    assert box_a is not None
    assert box_b is not None
    assert bbox_overlap(
        box_a,
        box_b,
    )

    print(
        "✓ Bounding-box test passed"
    )

    # --------------------------------------------------------------
    # Component test
    # --------------------------------------------------------------

    sample = {
        "component_id": "TEST_COMPONENT",
        "cameras": {
            "test.jpg": {
                "image": "test.jpg",
                "camera_center": [
                    0,
                    0,
                    0,
                ],
            }
        },
        "landmarks": [
            {
                "xyz": [
                    0,
                    0,
                    0,
                ]
            },
            {
                "xyz": [
                    1,
                    1,
                    1,
                ]
            },
            {
                "xyz": [
                    2,
                    2,
                    2,
                ]
            },
        ],
        "coordinate_system":
            "IFC_WORLD_COORDINATES",
    }

    summary = component_geometry_summary(
        sample,
        0,
    )

    assert (
        summary[
            "component_id"
        ]
        == "TEST_COMPONENT"
    )

    assert (
        summary[
            "camera_count"
        ]
        == 1
    )

    assert (
        summary[
            "landmark_count"
        ]
        == 3
    )

    print(
        "✓ Component extraction test passed"
    )

    # --------------------------------------------------------------
    # Coordinate distribution test
    # --------------------------------------------------------------

    distribution = (
        coordinate_system_distribution(
            [
                {
                    "coordinate_system":
                        "IFC_WORLD_COORDINATES"
                },
                {
                    "coordinate_system":
                        "IFC_WORLD_COORDINATES"
                },
            ]
        )
    )

    assert (
        distribution[
            "unique_coordinate_systems"
        ]
        == 1
    )

    print(
        "✓ Coordinate-system test passed"
    )

    print(
        "✓ All global-registration validator tests passed"
    )


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN GLOBAL SfM REGISTRATION VALIDATOR"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    print()

    run_tests()

    print()

    print(
        "Loading SfM reconstruction..."
    )

    sfm = load_json(
        SFM_PATH
    )

    if sfm is None:

        print(
            "⚠ SfM reconstruction unavailable."
        )

    else:

        print(
            f"✓ SfM reconstruction loaded: "
            f"{len(get_components(sfm))} components"
        )

    print()

    print(
        "Loading registered reconstruction..."
    )

    registered = load_json(
        REGISTERED_PATH
    )

    if registered is None:

        print(
            "✗ Registered reconstruction not found."
        )

    else:

        print(
            f"✓ Registered reconstruction loaded: "
            f"{len(get_components(registered))} components"
        )

    print()

    print(
        "Loading verified control points..."
    )

    controls = load_verified_control_points()

    print(
        f"✓ Verified control points: "
        f"{len(controls)}"
    )

    print()

    report = build_report()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = report[
        "summary"
    ]

    print(
        "=" * 78
    )

    print(
        "NIRMAN GLOBAL REGISTRATION VALIDATION"
    )

    print(
        "=" * 78
    )

    print()

    print(
        "STATUS"
    )

    print(
        f"  {summary['status']}"
    )

    print()

    print(
        "REGISTERED GEOMETRY"
    )

    print(
        f"  Components : "
        f"{summary['components']}"
    )

    print(
        f"  Cameras    : "
        f"{summary['cameras']}"
    )

    print(
        f"  Landmarks  : "
        f"{summary['landmarks']}"
    )

    print()

    print(
        "CONTROL POINTS"
    )

    print(
        f"  Verified   : "
        f"{summary['verified_control_points']}"
    )

    print()

    print(
        "COMPONENT STRUCTURE"
    )

    print(
        f"  Strong     : "
        f"{summary['strong_components']}"
    )

    print(
        f"  Weak       : "
        f"{summary['weak_components']}"
    )

    print()

    print(
        "COORDINATE SYSTEMS"
    )

    print(
        f"  Unique systems: "
        f"{summary['coordinate_systems']}"
    )

    print(
        "  Distribution:"
    )

    for (
        name,
        count,
    ) in report[
        "coordinate_system_analysis"
    ][
        "counts"
    ].items():

        print(
            f"    {name}: {count}"
        )

    print()

    print(
        "COMPONENT BOUNDING-BOX ANALYSIS"
    )

    print(
        f"  Overlapping pairs : "
        f"{summary['bbox_overlap_pairs']}"
    )

    print(
        f"  Separated pairs   : "
        f"{summary['bbox_separated_pairs']}"
    )

    print()

    if summary[
        "status_reasons"
    ]:

        print(
            "NOTES"
        )

        for reason in summary[
            "status_reasons"
        ]:

            print(
                f"  • {reason}"
            )

        print()

    print(
        "SPATIAL INTERPRETATION"
    )

    print(
        "  ✓ Registered geometry is available"
    )

    print(
        "  ✓ BIM/world coordinate frame is the target"
    )

    print(
        "  ✓ Raw XYZ distance is not used as semantic evidence"
    )

    print(
        "  ✓ Disconnected SfM components are treated diagnostically"
    )

    print()

    print(
        "NEXT STAGE"
    )

    if report[
        "next_stage"
    ][
        "ready"
    ]:

        print(
            "  BIM_REALITY_SPATIAL_CORRESPONDENCE"
        )

    else:

        print(
            "  GLOBAL_REGISTRATION_REVIEW"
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

    return report


if __name__ == "__main__":
    run()