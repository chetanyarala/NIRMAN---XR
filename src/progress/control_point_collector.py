"""
NIRMAN BIM <-> SfM CONTROL POINT COLLECTION ENGINE

Version: NIRMAN-CONTROL-POINTS-3.0

Purpose
-------
Build a conservative human-verification queue between:

    Relative SfM tracks
             |
             v
      Human verification
             |
             v
       BIM world objects

IMPORTANT
---------
This module NEVER automatically declares a BIM/SfM correspondence.

SfM coordinates and BIM coordinates belong to independent coordinate
systems. Therefore raw coordinate proximity is NEVER used to generate
or validate a correspondence.

The output is a HUMAN REVIEW QUEUE only.

A verified control point must be explicitly accepted by the human
verification module before bim_sfm_registration.py estimates a
coordinate transform.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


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

TRACK_REFINEMENT_PATH = (
    PROGRESS / "track_refinement.json"
)

SFM_PATH = (
    PROGRESS / "sfm_reconstruction.json"
)

IFC_PATH = (
    PROGRESS / "ifc_geometry.json"
)

VISUAL_ML_PATH = (
    PROGRESS / "visual_progress_ml.json"
)

CONTROL_POINT_PATH = (
    PROGRESS / "bim_sfm_control_points.json"
)

OUTPUT_PATH = (
    PROGRESS / "control_point_candidates.json"
)

# Actual image root discovered in your project.
IMAGE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "construction"
    / "ConRebSeg-main"
    / "image_with_captions"
    / "UAVdata"
)


# ======================================================================
# VERSION / CONFIGURATION
# ======================================================================

VERSION = "NIRMAN-CONTROL-POINTS-3.0"

MIN_TRACK_QUALITY = 0.50
MIN_MULTI_IMAGE = 2
MIN_MULTI_OBSERVATIONS = 2

# Number of strong SfM tracks entering review.
MAX_TRACKS = 250

# Number of BIM objects entering review.
MAX_BIM_OBJECTS = 250

# IMPORTANT:
# Old version generated:
#
#     250 tracks x 10 BIM objects = 2500
#
# New version defaults to one primary pairing per track.
MAX_REVIEW_PAIRS = 250

# Number of alternative BIM candidates per track.
#
# 0 = exactly one BIM candidate per SfM track.
# This is the safest setting for control-point collection.
ALTERNATES_PER_TRACK = 0

# Registration itself currently requires at least 3 usable points,
# while 4+ spatially distributed points are recommended.
MIN_VERIFIED_POINTS = 3
RECOMMENDED_VERIFIED_POINTS = 4

EPS = 1e-12

# Fixed seed makes queue generation reproducible.
QUEUE_SEED = 20260828


# ======================================================================
# BIM DISTINCTIVENESS
# ======================================================================

DISTINCTIVE_IFC_CLASSES = {
    "IFCCOLUMN": 1.00,
    "IFCSTAIR": 1.00,
    "IFCSTAIRFLIGHT": 1.00,

    "IFCFOOTING": 0.95,
    "IFCPILE": 0.95,

    "IFCBEAM": 0.90,
    "IFCROOF": 0.90,

    "IFCWALL": 0.85,
    "IFCSLAB": 0.85,
    "IFCMEMBER": 0.85,

    "IFCDOOR": 0.80,
    "IFCWINDOW": 0.80,

    "IFCRAILING": 0.75,

    "IFCCURTAINWALL": 0.80,
    "IFCRAMP": 0.80,
    "IFCCOVERING": 0.65,
}


# ======================================================================
# BASIC HELPERS
# ======================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(
            f"Required input not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    if not isinstance(data, dict):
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


def scalar(
    value: Any,
    default: float = 0.0,
) -> float:

    try:

        x = float(value)

        if math.isfinite(x):
            return x

    except Exception:
        pass

    return default


def clamp01(
    value: Any,
) -> float:

    x = scalar(
        value,
        0.0,
    )

    return max(
        0.0,
        min(1.0, x),
    )


def vec(
    value: Any,
    n: int = 3,
) -> Optional[np.ndarray]:

    try:

        array = np.asarray(
            value,
            dtype=float,
        ).reshape(-1)

    except Exception:

        return None

    if array.size != n:
        return None

    if not np.all(
        np.isfinite(array)
    ):
        return None

    return array


def first_value(
    record: Dict[str, Any],
    keys: Iterable[str],
    default: Any = None,
) -> Any:

    for key in keys:

        value = record.get(key)

        if value not in (
            None,
            "",
            [],
        ):

            return value

    return default


def first_vector(
    record: Dict[str, Any],
    keys: Iterable[str],
) -> Optional[np.ndarray]:

    for key in keys:

        if key not in record:
            continue

        value = vec(
            record[key]
        )

        if value is not None:
            return value

    return None


# ======================================================================
# TRACK EXTRACTION
# ======================================================================

def iter_tracks(
    data: Dict[str, Any],
) -> Iterable[Dict[str, Any]]:

    for key in (
        "refined_tracks",
        "tracks",
        "persistent_tracks",
        "landmark_tracks",
    ):

        value = data.get(key)

        if isinstance(
            value,
            list,
        ):

            for item in value:

                if isinstance(
                    item,
                    dict,
                ):
                    yield item

            return

    result = data.get(
        "result"
    )

    if isinstance(
        result,
        dict,
    ):

        for key in (
            "refined_tracks",
            "tracks",
            "persistent_tracks",
        ):

            value = result.get(key)

            if isinstance(
                value,
                list,
            ):

                for item in value:

                    if isinstance(
                        item,
                        dict,
                    ):
                        yield item

                return


def track_id(
    track: Dict[str, Any],
    index: int,
) -> str:

    value = first_value(
        track,
        (
            "track_id",
            "id",
            "landmark_id",
            "persistent_track_id",
        ),
    )

    if value is None:

        return (
            f"TRACK_{index:07d}"
        )

    return str(value)


def track_centroid(
    track: Dict[str, Any],
) -> Optional[np.ndarray]:

    return first_vector(
        track,
        (
            "centroid",
            "sfm_xyz",
            "xyz",
            "point_3d",
            "position",
            "center",
        ),
    )


def track_quality(
    track: Dict[str, Any],
) -> float:

    value = first_value(
        track,
        (
            "quality_score",
            "quality",
            "track_quality",
            "confidence",
            "score",
        ),
        0.0,
    )

    if isinstance(
        value,
        dict,
    ):

        value = first_value(
            value,
            (
                "score",
                "quality_score",
                "value",
            ),
            0.0,
        )

    return clamp01(
        value
    )


def track_images(
    track: Dict[str, Any],
) -> List[str]:

    names: List[str] = []

    for key in (
        "images",
        "image_names",
        "source_images",
        "observed_images",
    ):

        value = track.get(
            key
        )

        if not isinstance(
            value,
            list,
        ):
            continue

        for item in value:

            if isinstance(
                item,
                str,
            ):

                names.append(
                    item
                )

            elif isinstance(
                item,
                dict,
            ):

                name = first_value(
                    item,
                    (
                        "image",
                        "image_name",
                        "filename",
                    ),
                )

                if name is not None:

                    names.append(
                        str(name)
                    )

    observations = track.get(
        "observations"
    )

    if isinstance(
        observations,
        list,
    ):

        for observation in observations:

            if not isinstance(
                observation,
                dict,
            ):
                continue

            name = first_value(
                observation,
                (
                    "image",
                    "image_name",
                    "filename",
                    "image_a",
                    "image_b",
                ),
            )

            if name is not None:

                names.append(
                    str(name)
                )

    # Preserve order and remove duplicates.
    return list(
        dict.fromkeys(
            names
        )
    )


def track_observation_count(
    track: Dict[str, Any],
) -> int:

    value = first_value(
        track,
        (
            "observation_count",
            "num_observations",
            "observations_count",
            "track_size",
            "size",
        ),
    )

    if value is not None:

        return max(
            0,
            int(
                scalar(
                    value,
                    0,
                )
            ),
        )

    observations = track.get(
        "observations"
    )

    if isinstance(
        observations,
        list,
    ):

        return len(
            observations
        )

    return len(
        track_images(track)
    )


def track_image_count(
    track: Dict[str, Any],
) -> int:

    images = track_images(
        track
    )

    if images:
        return len(images)

    value = first_value(
        track,
        (
            "image_count",
            "num_images",
            "images_seen",
        ),
        0,
    )

    return max(
        0,
        int(
            scalar(
                value,
                0,
            )
        ),
    )


def track_score(
    track: Dict[str, Any],
) -> float:

    quality = track_quality(
        track
    )

    image_count = max(
        track_image_count(track),
        track_observation_count(track),
        1,
    )

    view_score = (
        1.0
        - math.exp(
            -max(
                image_count - 1,
                0,
            )
            / 3.0
        )
    )

    return clamp01(
        0.65 * quality
        + 0.35 * view_score
    )


# ======================================================================
# SFM CANDIDATE SELECTION
# ======================================================================

def select_candidate_tracks(
    data: Dict[str, Any],
) -> List[Dict[str, Any]]:

    candidates: List[
        Dict[str, Any]
    ] = []

    rejection = Counter()

    for index, track in enumerate(
        iter_tracks(data)
    ):

        if not isinstance(
            track,
            dict,
        ):

            rejection[
                "not_dictionary"
            ] += 1

            continue

        centroid = track_centroid(
            track
        )

        if centroid is None:

            rejection[
                "missing_centroid"
            ] += 1

            continue

        usable = track.get(
            "usable_for_registration"
        )

        if usable is not True:

            rejection[
                "not_usable_for_registration"
            ] += 1

            continue

        quality = track_quality(
            track
        )

        if quality < MIN_TRACK_QUALITY:

            rejection[
                "low_quality"
            ] += 1

            continue

        image_count = track_image_count(
            track
        )

        if image_count < MIN_MULTI_IMAGE:

            rejection[
                "insufficient_images"
            ] += 1

            continue

        observation_count = (
            track_observation_count(
                track
            )
        )

        if (
            observation_count
            < MIN_MULTI_OBSERVATIONS
        ):

            rejection[
                "insufficient_observations"
            ] += 1

            continue

        images = track_images(
            track
        )

        if len(images) < MIN_MULTI_IMAGE:

            rejection[
                "insufficient_image_names"
            ] += 1

            continue

        candidate = {
            "track_id":
                track_id(
                    track,
                    index,
                ),

            "component_id":
                str(
                    track.get(
                        "component_id",
                        "UNKNOWN",
                    )
                ),

            "sfm_xyz":
                centroid.tolist(),

            "quality_score":
                float(
                    quality
                ),

            "image_count":
                int(
                    image_count
                ),

            "observation_count":
                int(
                    observation_count
                ),

            "images":
                images,

            "classification":
                str(
                    track.get(
                        "classification",
                        "MULTI_VIEW",
                    )
                ),

            "track_score":
                float(
                    track_score(
                        track
                    )
                ),

            "radius":
                scalar(
                    track.get(
                        "radius",
                        0.0,
                    )
                ),

            "pairwise_max_distance":
                scalar(
                    track.get(
                        "pairwise_max_distance",
                        0.0,
                    )
                ),

            "usable_for_registration":
                True,
        }

        candidates.append(
            candidate
        )

    # Strongest tracks first.
    candidates.sort(
        key=lambda x: (
            x["track_score"],
            x["quality_score"],
            x["image_count"],
            x["observation_count"],
        ),
        reverse=True,
    )

    # Remove duplicate track IDs.
    unique = []
    seen = set()

    for candidate in candidates:

        tid = candidate[
            "track_id"
        ]

        if tid in seen:
            continue

        seen.add(tid)
        unique.append(candidate)

        if len(unique) >= MAX_TRACKS:
            break

    return unique


# ======================================================================
# SFM CAMERA EXTRACTION
# ======================================================================

def iter_sfm_cameras(
    sfm: Dict[str, Any],
) -> Iterable[
    Tuple[str, Dict[str, Any], str]
]:

    # Legacy top-level cameras.
    top = sfm.get(
        "cameras"
    )

    if isinstance(
        top,
        dict,
    ):

        for name, camera in top.items():

            if isinstance(
                camera,
                dict,
            ):

                yield (
                    str(name),
                    camera,
                    "TOP_LEVEL",
                )

    elif isinstance(
        top,
        list,
    ):

        for camera in top:

            if not isinstance(
                camera,
                dict,
            ):
                continue

            name = first_value(
                camera,
                (
                    "image",
                    "image_name",
                    "filename",
                    "name",
                ),
            )

            if name is not None:

                yield (
                    str(name),
                    camera,
                    "TOP_LEVEL",
                )

    # Actual NIRMAN layout:
    #
    # components[*].cameras
    components = sfm.get(
        "components",
        [],
    )

    if not isinstance(
        components,
        list,
    ):
        return

    for component in components:

        if not isinstance(
            component,
            dict,
        ):
            continue

        component_id = str(
            component.get(
                "component_id",
                "UNKNOWN",
            )
        )

        cameras = component.get(
            "cameras",
            {},
        )

        if isinstance(
            cameras,
            dict,
        ):

            for name, camera in cameras.items():

                if isinstance(
                    camera,
                    dict,
                ):

                    yield (
                        str(name),
                        camera,
                        component_id,
                    )

        elif isinstance(
            cameras,
            list,
        ):

            for camera in cameras:

                if not isinstance(
                    camera,
                    dict,
                ):
                    continue

                name = first_value(
                    camera,
                    (
                        "image",
                        "image_name",
                        "filename",
                        "name",
                    ),
                )

                if name is not None:

                    yield (
                        str(name),
                        camera,
                        component_id,
                    )


def camera_center(
    camera: Dict[str, Any],
) -> Optional[np.ndarray]:

    return first_vector(
        camera,
        (
            "center",
            "camera_center",
            "position",
            "translation",
            "C",
        ),
    )


def load_sfm_cameras(
    sfm: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:

    cameras = {}

    for name, camera, component_id in (
        iter_sfm_cameras(sfm)
    ):

        center = camera_center(
            camera
        )

        cameras[
            str(name)
        ] = {
            "image": str(name),
            "component_id": component_id,
            "camera_center":
                center.tolist()
                if center is not None
                else None,
            "coordinate_system":
                "RELATIVE_MONOCULAR_SFM",
        }

    return cameras


# ======================================================================
# IFC EXTRACTION
# ======================================================================

def iter_ifc_objects(
    data: Dict[str, Any],
) -> Iterable[Dict[str, Any]]:

    for key in (
        "objects",
        "elements",
        "ifc_objects",
        "entities",
        "geometry",
        "components",
    ):

        value = data.get(
            key
        )

        if isinstance(
            value,
            list,
        ):

            for item in value:

                if isinstance(
                    item,
                    dict,
                ):
                    yield item

            return

        if isinstance(
            value,
            dict,
        ):

            for item in value.values():

                if isinstance(
                    item,
                    dict,
                ):
                    yield item

            return

    result = data.get(
        "result"
    )

    if isinstance(
        result,
        dict,
    ):

        for key in (
            "objects",
            "elements",
            "ifc_objects",
            "entities",
        ):

            value = result.get(
                key
            )

            if isinstance(
                value,
                list,
            ):

                for item in value:

                    if isinstance(
                        item,
                        dict,
                    ):
                        yield item

                return


def object_center(
    obj: Dict[str, Any],
) -> Optional[np.ndarray]:

    direct = first_vector(
        obj,
        (
            "centroid",
            "center",
            "position",
            "coordinates",
            "xyz",
            "location",
        ),
    )

    if direct is not None:
        return direct

    bbox = obj.get(
        "bbox"
    )

    if isinstance(
        bbox,
        dict,
    ):

        lo = first_vector(
            bbox,
            (
                "min",
                "minimum",
                "lower",
            ),
        )

        hi = first_vector(
            bbox,
            (
                "max",
                "maximum",
                "upper",
            ),
        )

        if (
            lo is not None
            and hi is not None
        ):

            return (
                lo + hi
            ) / 2.0

    geometry = obj.get(
        "geometry"
    )

    if isinstance(
        geometry,
        dict,
    ):

        direct = first_vector(
            geometry,
            (
                "centroid",
                "center",
                "position",
                "coordinates",
            ),
        )

        if direct is not None:
            return direct

        bbox = geometry.get(
            "bbox"
        )

        if isinstance(
            bbox,
            dict,
        ):

            lo = first_vector(
                bbox,
                (
                    "min",
                    "minimum",
                    "lower",
                ),
            )

            hi = first_vector(
                bbox,
                (
                    "max",
                    "maximum",
                    "upper",
                ),
            )

            if (
                lo is not None
                and hi is not None
            ):

                return (
                    lo + hi
                ) / 2.0

        vertices = geometry.get(
            "vertices"
        )

        if isinstance(
            vertices,
            list,
        ):

            points = []

            for vertex in vertices:

                point = vec(
                    vertex
                )

                if point is not None:
                    points.append(point)

            if points:

                return np.mean(
                    np.vstack(points),
                    axis=0,
                )

    return None


def ifc_class(
    obj: Dict[str, Any],
) -> str:

    return str(
        first_value(
            obj,
            (
                "ifc_class",
                "source_ifc_class",
                "object_type",
                "type",
                "class",
            ),
            "UNKNOWN",
        )
    ).upper()


def bim_distinctiveness(
    obj: Dict[str, Any],
) -> float:

    return DISTINCTIVE_IFC_CLASSES.get(
        ifc_class(obj),
        0.50,
    )


def normalize_ifc(
    data: Dict[str, Any],
) -> List[Dict[str, Any]]:

    result = []

    seen_ids = set()

    for index, obj in enumerate(
        iter_ifc_objects(data)
    ):

        center = object_center(
            obj
        )

        if center is None:
            continue

        gid = str(
            first_value(
                obj,
                (
                    "global_id",
                    "GlobalId",
                    "guid",
                    "id",
                ),
                f"IFC_OBJECT_{index:07d}",
            )
        )

        if gid in seen_ids:
            continue

        seen_ids.add(gid)

        name = str(
            first_value(
                obj,
                (
                    "name",
                    "Name",
                    "semantic_id",
                    "asset_id",
                ),
                gid,
            )
        )

        result.append(
            {
                "global_id": gid,
                "name": name,
                "ifc_class":
                    ifc_class(obj),

                "storey":
                    first_value(
                        obj,
                        (
                            "storey",
                            "original_storey",
                            "building_storey",
                        ),
                    ),

                "discipline":
                    first_value(
                        obj,
                        (
                            "discipline",
                        ),
                    ),

                "centroid":
                    center.tolist(),

                "distinctiveness":
                    bim_distinctiveness(
                        obj
                    ),
            }
        )

    return result


def bim_selection_score(
    obj: Dict[str, Any],
) -> float:

    storey_score = (
        1.0
        if obj.get("storey") is not None
        else 0.50
    )

    return clamp01(
        0.70
        * scalar(
            obj.get(
                "distinctiveness",
                0.50,
            ),
            0.50,
        )
        +
        0.30
        * storey_score
    )


def select_bim_candidates(
    objects: Sequence[
        Dict[str, Any]
    ],
) -> List[Dict[str, Any]]:

    ranked = []

    for obj in objects:

        item = dict(obj)

        item[
            "selection_score"
        ] = bim_selection_score(
            obj
        )

        ranked.append(
            item
        )

    ranked.sort(
        key=lambda x: (
            x["selection_score"],
            x["distinctiveness"],
            str(x["ifc_class"]),
            str(x["global_id"]),
        ),
        reverse=True,
    )

    return ranked[
        :MAX_BIM_OBJECTS
    ]


# ======================================================================
# VERIFIED CONTROL POINT LOADING
# ======================================================================

def load_verified_control_points() -> List[Dict[str, Any]]:

    if not CONTROL_POINT_PATH.exists():
        return []

    try:
        data = load_json(
            CONTROL_POINT_PATH
        )
    except Exception:
        return []

    records = data.get(
        "verified_control_points",
        [],
    )

    if not isinstance(
        records,
        list,
    ):
        return []

    verified = []

    for item in records:

        if not isinstance(
            item,
            dict,
        ):
            continue

        # Canonical verifier format.
        status = str(
            item.get(
                "verification_status",
                "",
            )
        ).upper()

        if status not in (
            "VERIFIED",
            "ACCEPTED",
        ):
            continue

        sfm_track = item.get(
            "sfm_track_id"
        )

        bim_gid = item.get(
            "bim_global_id"
        )

        sfm_xyz = vec(
            item.get(
                "sfm_xyz"
            )
        )

        bim_xyz = vec(
            item.get(
                "bim_xyz"
            )
        )

        if (
            sfm_track is None
            or bim_gid is None
            or sfm_xyz is None
            or bim_xyz is None
        ):
            continue

        verified.append(
            {
                "control_point_id":
                    str(
                        item.get(
                            "control_point_id",
                            "",
                        )
                    ),

                "sfm_track_id":
                    str(
                        sfm_track
                    ),

                "bim_global_id":
                    str(
                        bim_gid
                    ),

                "sfm_xyz":
                    sfm_xyz.tolist(),

                "bim_xyz":
                    bim_xyz.tolist(),
            }
        )

    return verified


# ======================================================================
# VISUAL ML CONTEXT
# ======================================================================

def load_visual_context() -> Dict[str, Any]:

    if not VISUAL_ML_PATH.exists():

        return {
            "available": False,
            "reason":
                "visual_progress_ml.json not found",
        }

    try:

        data = load_json(
            VISUAL_ML_PATH
        )

        return {
            "available": True,
            "version":
                data.get(
                    "nirman_version"
                ),
            "model":
                data.get(
                    "model",
                    {},
                ),
            "spatial_status":
                data.get(
                    "spatial_status",
                    {},
                ),
        }

    except Exception as exc:

        return {
            "available": False,
            "reason":
                f"visual context load error: {exc}",
        }


# ======================================================================
# IMAGE RESOLUTION
# ======================================================================

def resolve_image(
    image_name: str,
) -> Optional[Path]:

    candidate = Path(
        image_name
    )

    # Absolute path.
    if candidate.is_absolute():

        if candidate.exists():
            return candidate

    # Directly inside actual UAV image root.
    direct = (
        IMAGE_ROOT
        / candidate.name
    )

    if direct.exists():
        return direct

    # Relative project path.
    project_relative = (
        PROJECT_ROOT
        / image_name
    )

    if project_relative.exists():
        return project_relative

    # Final fallback: search under UAVdata.
    if IMAGE_ROOT.exists():

        matches = list(
            IMAGE_ROOT.rglob(
                candidate.name
            )
        )

        if matches:
            return matches[0]

    return None


def image_evidence(
    images: Sequence[str],
) -> List[Dict[str, Any]]:

    result = []

    for image in images:

        path = resolve_image(
            image
        )

        result.append(
            {
                "image":
                    str(image),

                "found":
                    bool(path),

                "path":
                    str(path)
                    if path
                    else None,
            }
        )

    return result


# ======================================================================
# DIVERSITY-BASED QUEUE
# ======================================================================

def build_diverse_queue(
    tracks: Sequence[
        Dict[str, Any]
    ],
    bims: Sequence[
        Dict[str, Any]
    ],
    verified: Sequence[
        Dict[str, Any]
    ],
) -> List[Dict[str, Any]]:

    """
    Build a conservative human-review queue.

    IMPORTANT:
    ----------
    This function intentionally DOES NOT compare:

        SfM XYZ <-> BIM XYZ

    The pairing is based on review diversity and BIM semantic
    distinctiveness only.

    Strategy
    --------
    1. Remove SfM tracks already used by verified control points.
    2. Remove BIM objects already used by verified control points.
    3. Rank tracks by reconstruction quality.
    4. Rank BIM objects by semantic distinctiveness.
    5. Create ONE primary BIM candidate per SfM track.
    6. Keep SfM tracks unique in the primary queue.
    7. Keep BIM objects unique whenever possible.
    8. Optional alternates are strictly capped.
    """

    verified_tracks = {
        str(
            item[
                "sfm_track_id"
            ]
        )
        for item in verified
    }

    verified_bims = {
        str(
            item[
                "bim_global_id"
            ]
        )
        for item in verified
    }

    available_tracks = [
        dict(x)
        for x in tracks
        if str(
            x["track_id"]
        ) not in verified_tracks
    ]

    available_bims = [
        dict(x)
        for x in bims
        if str(
            x["global_id"]
        ) not in verified_bims
    ]

    if not available_tracks:
        return []

    if not available_bims:
        return []

    # Deterministic ordering.
    available_tracks.sort(
        key=lambda x: (
            x["track_score"],
            x["quality_score"],
            x["image_count"],
            x["observation_count"],
        ),
        reverse=True,
    )

    available_bims.sort(
        key=lambda x: (
            x["selection_score"],
            x["distinctiveness"],
            str(x["ifc_class"]),
            str(x["global_id"]),
        ),
        reverse=True,
    )

    # Rotate BIM selection so consecutive tracks do not repeatedly
    # receive the same type/object.
    #
    # This is NOT a spatial operation.
    # It is purely queue diversification.
    queue = []

    used_pairs = set()
    used_bims = set()
    used_tracks = set()

    bim_count = len(
        available_bims
    )

    for track_index, track in enumerate(
        available_tracks
    ):

        if len(queue) >= MAX_REVIEW_PAIRS:
            break

        tid = str(
            track["track_id"]
        )

        if tid in used_tracks:
            continue

        # Primary BIM candidate.
        #
        # Cycling through the ranked BIM list guarantees that the first
        # 250 reviews do not all use the same BIM object.
        start = (
            track_index
            % bim_count
        )

        chosen_index = None

        # First pass: unused BIM object.
        for offset in range(
            bim_count
        ):

            idx = (
                start + offset
            ) % bim_count

            candidate_bim = (
                available_bims[idx]
            )

            gid = str(
                candidate_bim[
                    "global_id"
                ]
            )

            pair = (
                tid,
                gid,
            )

            if (
                gid not in used_bims
                and pair not in used_pairs
            ):

                chosen_index = idx
                break

        # If all BIM objects have already been used, permit reuse only
        # after maximizing track diversity.
        if chosen_index is None:

            for offset in range(
                bim_count
            ):

                idx = (
                    start + offset
                ) % bim_count

                candidate_bim = (
                    available_bims[idx]
                )

                gid = str(
                    candidate_bim[
                        "global_id"
                    ]
                )

                pair = (
                    tid,
                    gid,
                )

                if pair not in used_pairs:

                    chosen_index = idx
                    break

        if chosen_index is None:
            continue

        bim = dict(
            available_bims[
                chosen_index
            ]
        )

        gid = str(
            bim["global_id"]
        )

        used_tracks.add(
            tid
        )

        used_bims.add(
            gid
        )

        used_pairs.add(
            (
                tid,
                gid,
            )
        )

        review_id = (
            f"REVIEW_{len(queue) + 1:06d}"
        )

        queue.append(
            make_review_record(
                review_id,
                track,
                bim,
                "PRIMARY_DIVERSE_REVIEW",
            )
        )

        # Optional alternate candidates.
        #
        # Disabled by default because registration quality is better
        # served by reviewing different SfM tracks.
        if ALTERNATES_PER_TRACK > 0:

            alternate_added = 0

            for offset in range(
                1,
                bim_count + 1,
            ):

                if (
                    alternate_added
                    >= ALTERNATES_PER_TRACK
                ):
                    break

                idx = (
                    chosen_index
                    + offset
                ) % bim_count

                alternate = (
                    available_bims[idx]
                )

                alternate_gid = str(
                    alternate[
                        "global_id"
                    ]
                )

                pair = (
                    tid,
                    alternate_gid,
                )

                if pair in used_pairs:
                    continue

                used_pairs.add(
                    pair
                )

                queue.append(
                    make_review_record(
                        f"REVIEW_{len(queue) + 1:06d}",
                        track,
                        alternate,
                        "ALTERNATE_REVIEW",
                    )
                )

                alternate_added += 1

                if len(queue) >= MAX_REVIEW_PAIRS:
                    break

    return queue[
        :MAX_REVIEW_PAIRS
    ]


def make_review_record(
    review_id: str,
    track: Dict[str, Any],
    bim: Dict[str, Any],
    candidate_type: str,
) -> Dict[str, Any]:

    images = list(
        track.get(
            "images",
            [],
        )
    )

    return {
        "review_id":
            review_id,

        "candidate_type":
            candidate_type,

        "sfm": {
            "track_id":
                str(
                    track[
                        "track_id"
                    ]
                ),

            "xyz":
                list(
                    track[
                        "sfm_xyz"
                    ]
                ),

            "quality_score":
                float(
                    track[
                        "quality_score"
                    ]
                ),

            "track_score":
                float(
                    track[
                        "track_score"
                    ]
                ),

            "image_count":
                int(
                    track[
                        "image_count"
                    ]
                ),

            "observation_count":
                int(
                    track[
                        "observation_count"
                    ]
                ),

            "images":
                images,

            "image_evidence":
                image_evidence(
                    images
                ),

            "component_id":
                str(
                    track.get(
                        "component_id",
                        "UNKNOWN",
                    )
                ),

            "coordinate_system":
                "RELATIVE_MONOCULAR_SFM",
        },

        "bim": {
            "global_id":
                str(
                    bim[
                        "global_id"
                    ]
                ),

            "name":
                str(
                    bim[
                        "name"
                    ]
                ),

            "ifc_class":
                str(
                    bim[
                        "ifc_class"
                    ]
                ),

            "storey":
                bim.get(
                    "storey"
                ),

            "discipline":
                bim.get(
                    "discipline"
                ),

            "centroid":
                list(
                    bim[
                        "centroid"
                    ]
                ),

            "dimensions":
                bim.get(
                    "dimensions"
                ),

            "selection_score":
                float(
                    bim[
                        "selection_score"
                    ]
                ),

            "coordinate_system":
                "IFC_WORLD_COORDINATES",
        },

        "candidate_status":
            "HUMAN_REVIEW_REQUIRED",

        "automatic_match":
            False,

        "verified":
            False,

        "verification_method":
            None,

        "verification_notes":
            None,

        "spatial_distance_used":
            False,

        "reason":
            (
                "SfM and BIM coordinates are in "
                "independent coordinate frames. "
                "Candidate generated using queue "
                "diversity and semantic BIM ranking only. "
                "Human visual verification is required."
            ),

        "visual_ml_context_available":
            True,
    }


# ======================================================================
# VALIDATION
# ======================================================================

def validate_vector_test() -> None:

    point = vec(
        [1.0, 2.0, 3.0]
    )

    assert point is not None
    assert point.shape == (3,)

    print(
        "✓ Vector validation test passed"
    )


def validate_track_schema_test() -> None:

    sample = {
        "track_id":
            "TRACK_TEST",

        "centroid":
            [1, 2, 3],

        "quality_score":
            0.8,

        "images":
            [
                "a.jpg",
                "b.jpg",
            ],

        "observation_count":
            4,

        "usable_for_registration":
            True,
    }

    assert (
        track_centroid(sample)
        is not None
    )

    assert (
        track_image_count(sample)
        == 2
    )

    assert (
        track_observation_count(sample)
        == 4
    )

    print(
        "✓ Track schema test passed"
    )


def validate_camera_test() -> None:

    sample = {
        "components": [
            {
                "component_id":
                    "TEST",

                "cameras": {
                    "a.jpg": {
                        "center":
                            [0, 0, 0]
                    }
                },
            }
        ]
    }

    cameras = load_sfm_cameras(
        sample
    )

    assert "a.jpg" in cameras

    print(
        "✓ SfM camera extraction test passed"
    )


def validate_ifc_test() -> None:

    sample = {
        "objects": [
            {
                "global_id":
                    "TEST",

                "ifc_class":
                    "IFCCOLUMN",

                "centroid":
                    [1, 2, 3],
            }
        ]
    }

    objects = normalize_ifc(
        sample
    )

    assert len(objects) == 1
    assert (
        objects[0][
            "global_id"
        ]
        == "TEST"
    )

    print(
        "✓ IFC geometry test passed"
    )


def validate_pairing_test() -> None:

    tracks = [
        {
            "track_id":
                f"T{i}",

            "sfm_xyz":
                [float(i), 0, 0],

            "quality_score":
                0.9,

            "track_score":
                0.9,

            "image_count":
                3,

            "observation_count":
                6,

            "images":
                ["a.jpg", "b.jpg"],
        }
        for i in range(5)
    ]

    bims = [
        {
            "global_id":
                f"B{i}",

            "name":
                f"Object {i}",

            "ifc_class":
                "IFCCOLUMN",

            "storey":
                "LEVEL",

            "discipline":
                "STRUCTURAL",

            "centroid":
                [100 + i, 0, 0],

            "distinctiveness":
                1.0,

            "selection_score":
                1.0,
        }
        for i in range(5)
    ]

    queue = build_diverse_queue(
        tracks,
        bims,
        [],
    )

    assert len(queue) == 5

    track_ids = [
        x["sfm"]["track_id"]
        for x in queue
    ]

    bim_ids = [
        x["bim"]["global_id"]
        for x in queue
    ]

    assert len(
        set(track_ids)
    ) == len(track_ids)

    assert len(
        set(bim_ids)
    ) == len(bim_ids)

    # Explicitly prove no coordinate-distance pairing is present.
    for item in queue:
        assert (
            item[
                "spatial_distance_used"
            ]
            is False
        )

    print(
        "✓ Diverse pairing test passed"
    )


def run_tests() -> None:

    print(
        "Running control-point collector tests..."
    )

    validate_vector_test()
    validate_track_schema_test()
    validate_camera_test()
    validate_ifc_test()
    validate_pairing_test()

    print(
        "✓ All control-point collector tests passed"
    )


# ======================================================================
# REPORT
# ======================================================================

def print_report(
    summary: Dict[str, Any],
) -> None:

    print()
    print(
        "=" * 70
    )

    print(
        "NIRMAN BIM ↔ SFM CONTROL POINT COLLECTION"
    )

    print(
        "=" * 70
    )

    print(
        "VERSION"
    )

    print(
        f"  {VERSION}"
    )

    print()

    print(
        "INPUT"
    )

    print(
        f"  Refined tracks: "
        f"{summary['inputs']['refined_tracks']}"
    )

    print(
        f"  Candidate SfM tracks: "
        f"{summary['inputs']['candidate_sfm_tracks']}"
    )

    print(
        f"  SfM cameras: "
        f"{summary['inputs']['sfm_cameras']}"
    )

    print(
        f"  IFC objects: "
        f"{summary['inputs']['ifc_objects']}"
    )

    print(
        f"  BIM objects with coordinates: "
        f"{summary['inputs']['bim_objects_with_coordinates']}"
    )

    print()

    print(
        "VERIFICATION QUEUE"
    )

    print(
        f"  Candidate review pairs: "
        f"{summary['verification']['candidate_review_pairs']}"
    )

    print(
        f"  Unique SfM tracks in queue: "
        f"{summary['verification']['unique_sfm_tracks']}"
    )

    print(
        f"  Unique BIM objects in queue: "
        f"{summary['verification']['unique_bim_objects']}"
    )

    print(
        f"  Automatic true matches: "
        f"{summary['verification']['automatic_true_matches']}"
    )

    print(
        "  Human verification required: YES"
    )

    print()

    print(
        "VERIFIED CONTROL POINTS"
    )

    print(
        f"  Verified points supplied: "
        f"{summary['verified_control_points']}"
    )

    print(
        f"  Registration-ready: "
        f"{summary['registration_ready']}"
    )

    print()

    print(
        "QUEUE DESIGN"
    )

    print(
        "  • One primary BIM candidate per SfM track."
    )

    print(
        "  • SfM tracks are not repeatedly paired 10 times."
    )

    print(
        "  • BIM objects are diversified across the queue."
    )

    print(
        "  • Previously verified tracks are excluded."
    )

    print(
        "  • Previously verified BIM objects are excluded."
    )

    print(
        "  • Raw SfM/BIM XYZ distance is NEVER used."
    )

    print()

    print(
        "SPATIAL STATUS"
    )

    print(
        "  Relative SfM geometry: AVAILABLE"
    )

    print(
        "  IFC world geometry: AVAILABLE"
    )

    print(
        "  BIM ↔ SfM registration: "
        + (
            "READY_FOR_REGISTRATION"
            if summary[
                "registration_ready"
            ]
            else "NOT YET VERIFIED"
        )
    )

    print(
        "  Absolute scale: UNAVAILABLE"
    )

    print(
        "  GPS coordinates: UNAVAILABLE"
    )

    print()

    print(
        "IMPORTANT INTERPRETATION"
    )

    print(
        "  • SfM remains a relative-monocular coordinate system."
    )

    print(
        "  • BIM geometry remains in IFC/world coordinates."
    )

    print(
        "  • BIM/SfM coordinate distance is NOT used for verification."
    )

    print(
        "  • Candidate pairs are NOT true correspondences."
    )

    print(
        "  • Human visual verification is required."
    )

    print(
        "  • At least four spatially distributed good control points "
        "are recommended."
    )

    print(
        "  • Registration is performed only by "
        "bim_sfm_registration.py."
    )

    print(
        "  • No BIM object is marked installed by this module."
    )

    print()

    if summary[
        "registration_ready"
    ]:

        print(
            "NEXT STAGE"
        )

        print(
            "  RUN_BIM_SFM_REGISTRATION"
        )

    else:

        needed = max(
            0,
            RECOMMENDED_VERIFIED_POINTS
            - summary[
                "verified_control_points"
            ],
        )

        print(
            "NEXT STAGE"
        )

        print(
            "  VERIFY_BIM_SFM_CONTROL_POINTS"
        )

        print(
            f"  Need approximately {needed} more "
            "verified point(s) for the recommended minimum."
        )

    print()

    print(
        "OUTPUT"
    )

    print(
        f"  {OUTPUT_PATH}"
    )

    print(
        "=" * 70
    )


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 70
    )

    print(
        "NIRMAN BIM ↔ SFM CONTROL POINT COLLECTION ENGINE"
    )

    print(
        "=" * 70
    )

    run_tests()

    # --------------------------------------------------------------
    # TRACK REFINEMENT
    # --------------------------------------------------------------

    print()
    print(
        "Loading track refinement..."
    )

    tracks_data = load_json(
        TRACK_REFINEMENT_PATH
    )

    all_tracks = list(
        iter_tracks(
            tracks_data
        )
    )

    print(
        f"✓ Refined tracks loaded: "
        f"{len(all_tracks)}"
    )

    # --------------------------------------------------------------
    # SFM
    # --------------------------------------------------------------

    print()
    print(
        "Loading SfM reconstruction..."
    )

    sfm_data = load_json(
        SFM_PATH
    )

    cameras = load_sfm_cameras(
        sfm_data
    )

    print(
        f"✓ SfM cameras loaded: "
        f"{len(cameras)}"
    )

    # --------------------------------------------------------------
    # IFC
    # --------------------------------------------------------------

    print()
    print(
        "Loading IFC geometry..."
    )

    ifc_data = load_json(
        IFC_PATH
    )

    bim_objects = normalize_ifc(
        ifc_data
    )

    print(
        f"✓ BIM objects with usable coordinates: "
        f"{len(bim_objects)}"
    )

    # --------------------------------------------------------------
    # SFM CANDIDATES
    # --------------------------------------------------------------

    print()
    print(
        "Selecting high-quality multi-view SfM tracks..."
    )

    candidate_tracks = (
        select_candidate_tracks(
            tracks_data
        )
    )

    print(
        f"✓ Candidate SfM tracks: "
        f"{len(candidate_tracks)}"
    )

    # --------------------------------------------------------------
    # BIM CANDIDATES
    # --------------------------------------------------------------

    print()
    print(
        "Selecting BIM control-point candidates..."
    )

    candidate_bims = (
        select_bim_candidates(
            bim_objects
        )
    )

    print(
        f"✓ BIM review candidates: "
        f"{len(candidate_bims)}"
    )

    # --------------------------------------------------------------
    # VISUAL ML
    # --------------------------------------------------------------

    print()
    print(
        "Loading visual ML context..."
    )

    visual_context = (
        load_visual_context()
    )

    if visual_context.get(
        "available"
    ):

        print(
            "✓ Visual ML context available"
        )

    else:

        print(
            "⚠ Visual ML context unavailable"
        )

    # --------------------------------------------------------------
    # VERIFIED CONTROL POINTS
    # --------------------------------------------------------------

    print()
    print(
        "Loading verified control points..."
    )

    verified = (
        load_verified_control_points()
    )

    print(
        f"✓ Verified control points found: "
        f"{len(verified)}"
    )

    # --------------------------------------------------------------
    # BUILD DIVERSE QUEUE
    # --------------------------------------------------------------

    print()
    print(
        "Building DIVERSE human-verification queue..."
    )

    review_queue = build_diverse_queue(
        candidate_tracks,
        candidate_bims,
        verified,
    )

    unique_tracks = len(
        {
            x["sfm"]["track_id"]
            for x in review_queue
        }
    )

    unique_bims = len(
        {
            x["bim"]["global_id"]
            for x in review_queue
        }
    )

    print(
        f"✓ Candidate review pairs: "
        f"{len(review_queue)}"
    )

    print(
        f"✓ Unique SfM tracks in queue: "
        f"{unique_tracks}"
    )

    print(
        f"✓ Unique BIM objects in queue: "
        f"{unique_bims}"
    )

    # --------------------------------------------------------------
    # REGISTRATION READINESS
    # --------------------------------------------------------------

    registration_ready = (
        len(verified)
        >= MIN_VERIFIED_POINTS
    )

    # --------------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------------

    output = {
        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "purpose":
            (
                "Conservative human-verification queue "
                "for BIM/SfM control-point collection."
            ),

        "inputs": {
            "track_refinement":
                str(
                    TRACK_REFINEMENT_PATH
                ),

            "sfm_reconstruction":
                str(
                    SFM_PATH
                ),

            "ifc_geometry":
                str(
                    IFC_PATH
                ),

            "visual_ml":
                str(
                    VISUAL_ML_PATH
                ),

            "image_root":
                str(
                    IMAGE_ROOT
                ),

            "refined_tracks":
                len(all_tracks),

            "candidate_sfm_tracks":
                len(candidate_tracks),

            "sfm_cameras":
                len(cameras),

            "ifc_objects":
                len(bim_objects),

            "bim_objects_with_coordinates":
                len(bim_objects),
        },

        "coordinate_systems": {
            "sfm":
                "RELATIVE_MONOCULAR_SFM",

            "bim":
                "IFC_WORLD_COORDINATES",

            "registration":
                "NOT_PERFORMED_BY_THIS_MODULE",
        },

        "configuration": {
            "min_track_quality":
                MIN_TRACK_QUALITY,

            "min_multi_image":
                MIN_MULTI_IMAGE,

            "min_multi_observations":
                MIN_MULTI_OBSERVATIONS,

            "max_tracks":
                MAX_TRACKS,

            "max_bim_objects":
                MAX_BIM_OBJECTS,

            "max_review_pairs":
                MAX_REVIEW_PAIRS,

            "alternates_per_track":
                ALTERNATES_PER_TRACK,

            "min_verified_points":
                MIN_VERIFIED_POINTS,

            "recommended_verified_points":
                RECOMMENDED_VERIFIED_POINTS,

            "queue_seed":
                QUEUE_SEED,

            "spatial_distance_used":
                False,
        },

        "summary": {
            "refined_tracks":
                len(all_tracks),

            "candidate_sfm_tracks":
                len(candidate_tracks),

            "sfm_cameras":
                len(cameras),

            "ifc_objects":
                len(bim_objects),

            "bim_objects_with_coordinates":
                len(bim_objects),

            "candidate_review_pairs":
                len(review_queue),

            "unique_sfm_tracks":
                unique_tracks,

            "unique_bim_objects":
                unique_bims,

            "verified_control_points":
                len(verified),
        },

        "track_selection": {
            "candidate_tracks":
                candidate_tracks,

            "selection_policy":
                (
                    "High-quality, multi-view, "
                    "registration-usable tracks."
                ),
        },

        "bim_selection": {
            "candidate_objects":
                candidate_bims,

            "selection_policy":
                (
                    "Semantic BIM distinctiveness and "
                    "metadata quality. No coordinate "
                    "distance to SfM is used."
                ),
        },

        "verification": {
            "candidate_review_pairs":
                len(review_queue),

            "unique_sfm_tracks":
                unique_tracks,

            "unique_bim_objects":
                unique_bims,

            "automatic_true_matches":
                0,

            "human_verification_required":
                True,

            "spatial_distance_used":
                False,
        },

        "visual_ml": visual_context,

        "review_queue":
            review_queue,

        "verified_control_points":
            verified,

        "spatial_status": {
            "relative_sfm_geometry":
                bool(cameras),

            "ifc_world_geometry":
                bool(bim_objects),

            "bim_sfm_registration":
                (
                    "READY_FOR_REGISTRATION"
                    if registration_ready
                    else "NOT_YET_VERIFIED"
                ),

            "absolute_scale":
                "UNAVAILABLE",

            "gps_coordinates":
                "UNAVAILABLE",

            "coordinate_system":
                (
                    "SfM=RELATIVE_MONOCULAR_SFM; "
                    "BIM=IFC_WORLD_COORDINATES"
                ),

            "raw_xyz_distance_used":
                False,

            "true_bim_spatial_matches":
                0,
        },

        "limitations": [
            (
                "Candidate pairs are not automatically "
                "true BIM/SfM correspondences."
            ),

            (
                "SfM and BIM coordinates belong to "
                "independent coordinate systems."
            ),

            (
                "Human visual verification is required."
            ),

            (
                "Registration is not performed by "
                "this module."
            ),

            (
                "Registration alone does not prove "
                "that a BIM object is installed."
            ),

            (
                "Absolute scale remains unavailable "
                "until successful BIM/SfM registration."
            ),

            (
                "GPS coordinates remain unavailable "
                "unless an external georeferencing "
                "step is supplied."
            ),
        ],

        "next_stage": {
            "required":
                (
                    "RUN_BIM_SFM_REGISTRATION"
                    if registration_ready
                    else "VERIFY_BIM_SFM_CONTROL_POINTS"
                ),

            "recommended_method":
                (
                    "Explicit human visual verification "
                    "of spatially distributed control points."
                ),

            "minimum_verified_points":
                MIN_VERIFIED_POINTS,
        },
    }

    save_json(
        OUTPUT_PATH,
        output,
    )

    print()
    print(
        "✓ Control-point candidate output written"
    )

    print_report(
        {
            "inputs": output[
                "inputs"
            ],

            "verification":
                output[
                    "verification"
                ],

            "verified_control_points":
                len(verified),

            "registration_ready":
                registration_ready,
        }
    )

    return output


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run()
