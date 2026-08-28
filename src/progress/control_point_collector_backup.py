"""
NIRMAN BIM ↔ SfM CONTROL POINT COLLECTION ENGINE

Version: NIRMAN-CONTROL-POINTS-2.0

Purpose
-------
Build a conservative human-verification queue between:

    Relative SfM tracks
             ↕
       Human verification
             ↕
      BIM world objects

IMPORTANT
---------
This module NEVER automatically declares a BIM/SfM correspondence.

The SfM coordinate system is relative-monocular and the BIM coordinate
system is IFC/world coordinates. Therefore raw coordinate proximity is
NOT used to establish a correspondence.

A verified control point must be explicitly supplied by a human before
bim_sfm_registration.py is allowed to estimate a transform.
"""

from __future__ import annotations

import json
import math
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
    PROGRESS
    / "track_refinement.json"
)

SFM_PATH = (
    PROGRESS
    / "sfm_reconstruction.json"
)

IFC_PATH = (
    PROGRESS
    / "ifc_geometry.json"
)

VISUAL_ML_PATH = (
    PROGRESS
    / "visual_progress_ml.json"
)

CONTROL_POINT_PATH = (
    PROGRESS
    / "bim_sfm_control_points.json"
)

OUTPUT_PATH = (
    PROGRESS
    / "control_point_candidates.json"
)


# ======================================================================
# VERSION / CONFIGURATION
# ======================================================================

VERSION = "NIRMAN-CONTROL-POINTS-2.0"

# Track quality threshold.
MIN_TRACK_QUALITY = 0.50

# Multi-view requirement.
MIN_MULTI_IMAGE = 2
MIN_MULTI_OBSERVATIONS = 2

# Maximum number of SfM tracks placed into the human review pool.
MAX_TRACKS = 250

# Maximum number of BIM objects placed into the human review pool.
MAX_BIM_OBJECTS = 250

# Maximum review pairs written to the output.
MAX_REVIEW_PAIRS = 2500

# Minimum number of verified points required by registration.
MIN_VERIFIED_POINTS = 3

# Recommended number for robust registration.
RECOMMENDED_VERIFIED_POINTS = 4

EPS = 1e-12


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

    x = scalar(value, 0.0)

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

    """
    Read the actual NIRMAN track_refinement schema.

    Preferred:
        refined_tracks[]

    Compatibility:
        tracks[]
        persistent_tracks[]
        landmark_tracks[]
        result.refined_tracks[]
    """

    for key in (
        "refined_tracks",
        "tracks",
        "persistent_tracks",
        "landmark_tracks",
    ):

        value = data.get(key)

        if isinstance(value, list):

            for item in value:

                if isinstance(item, dict):
                    yield item

            return

    result = data.get("result")

    if isinstance(result, dict):

        for key in (
            "refined_tracks",
            "tracks",
            "persistent_tracks",
        ):

            value = result.get(key)

            if isinstance(value, list):

                for item in value:

                    if isinstance(item, dict):
                        yield item

                return


# ======================================================================
# TRACK ACCESSORS
# ======================================================================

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

        return f"TRACK_{index:07d}"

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

    # IMPORTANT:
    # Current NIRMAN schema uses:
    #
    #     quality_score
    #
    # Earlier versions sometimes used:
    #     quality
    #     track_quality
    #     confidence
    #     score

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

    # quality may itself be a dictionary.
    if isinstance(value, dict):

        value = first_value(
            value,
            (
                "score",
                "quality_score",
                "value",
            ),
            0.0,
        )

    return clamp01(value)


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

        value = track.get(key)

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

    # Preserve order while removing duplicates.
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
        track_image_count(
            track
        ),
        track_observation_count(
            track
        ),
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

    """
    Select high-quality multi-view tracks.

    This function is deliberately aligned with the actual
    track_refinement.json schema.

    Current example:

        {
            "track_id": "TRACK_0000001",
            "observation_count": 2,
            "image_count": 2,
            "images": [...],
            "quality_score": 0.526,
            "centroid": [...],
            "usable_for_registration": true
        }
    """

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

        # --------------------------------------------------------------
        # Current track refinement explicitly provides this field.
        # --------------------------------------------------------------

        if track.get(
            "usable_for_registration"
        ) is not True:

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

    candidates.sort(
        key=lambda x: (
            x["track_score"],
            x["quality_score"],
            x["image_count"],
            x["observation_count"],
        ),
        reverse=True,
    )

    return candidates[
        :MAX_TRACKS
    ]


# ======================================================================
# SFM CAMERA EXTRACTION
# ======================================================================

def iter_sfm_cameras(
    sfm: Dict[str, Any],
) -> Iterable[
    Tuple[str, Dict[str, Any], str]
]:

    """
    Read cameras from:

        components[*]["cameras"]

    which is the actual NIRMAN SfM schema.
    """

    # Legacy top-level support.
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

    # Actual NIRMAN layout.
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


def load_sfm_cameras(
    sfm: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:

    cameras: Dict[
        str,
        Dict[str, Any],
    ] = {}

    for name, camera, component_id in (
        iter_sfm_cameras(sfm)
    ):

        R = None

        try:

            R = np.asarray(
                camera.get(
                    "rotation"
                ),
                dtype=float,
            ).reshape(
                3,
                3,
            )

        except Exception:
            pass

        t = vec(
            camera.get(
                "translation"
            )
        )

        center = vec(
            camera.get(
                "camera_center"
            )
        )

        # Recover camera center if necessary.
        if (
            center is None
            and R is not None
            and t is not None
        ):

            try:

                center = (
                    -R.T @ t
                )

            except Exception:

                center = None

        if (
            R is None
            or t is None
            or center is None
        ):
            continue

        if not np.all(
            np.isfinite(R)
        ):
            continue

        # Rotation sanity.
        orthogonality = np.linalg.norm(
            R.T @ R
            - np.eye(3)
        )

        determinant = float(
            np.linalg.det(R)
        )

        if orthogonality > 1e-2:
            continue

        if not math.isfinite(
            determinant
        ):
            continue

        cameras[
            str(name)
        ] = {
            "image":
                str(name),

            "component_id":
                component_id,

            "rotation":
                R.tolist(),

            "translation":
                t.tolist(),

            "camera_center":
                center.tolist(),

            "coordinate_system":
                camera.get(
                    "coordinate_system",
                    "RELATIVE_MONOCULAR_SFM",
                ),

            "absolute_scale":
                bool(
                    camera.get(
                        "absolute_scale",
                        False,
                    )
                ),

            "absolute_position":
                bool(
                    camera.get(
                        "absolute_position",
                        False,
                    )
                ),
        }

    return cameras


# ======================================================================
# IFC OBJECT EXTRACTION
# ======================================================================

def iter_ifc_objects(
    data: Dict[str, Any],
) -> Iterable[
    Dict[str, Any]
]:

    for key in (
        "objects",
        "geometry",
        "elements",
        "ifc_objects",
    ):

        value = data.get(
            key
        )

        if isinstance(
            value,
            list,
        ):

            for obj in value:

                if isinstance(
                    obj,
                    dict,
                ):

                    yield obj

            return


def object_center(
    obj: Dict[str, Any],
) -> Optional[np.ndarray]:

    # Preferred current NIRMAN IFC schema.
    geometry = obj.get(
        "geometry"
    )

    if isinstance(
        geometry,
        dict,
    ):

        center = first_vector(
            geometry,
            (
                "centroid",
                "center",
                "position",
            ),
        )

        if center is not None:
            return center

        bbox = geometry.get(
            "bbox"
        )

        if isinstance(
            bbox,
            dict,
        ):

            center = vec(
                bbox.get(
                    "center"
                )
            )

            if center is not None:
                return center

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

                p = vec(
                    vertex
                )

                if p is not None:
                    points.append(p)

            if points:

                return np.mean(
                    np.vstack(points),
                    axis=0,
                )

    # Direct fallback.
    center = first_vector(
        obj,
        (
            "centroid",
            "center",
            "position",
        ),
    )

    if center is not None:
        return center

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
            ),
            "UNKNOWN",
        )
    ).upper()


def normalize_ifc(
    data: Dict[str, Any],
) -> List[Dict[str, Any]]:

    objects: List[
        Dict[str, Any]
    ] = []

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
                ),
                f"IFC_OBJECT_{index:07d}",
            )
        )

        cls = ifc_class(
            obj
        )

        distinctiveness = (
            DISTINCTIVE_IFC_CLASSES.get(
                cls,
                0.50,
            )
        )

        objects.append(
            {
                "global_id":
                    gid,

                "semantic_id":
                    obj.get(
                        "semantic_id"
                    ),

                "asset_id":
                    obj.get(
                        "asset_id"
                    ),

                "name":
                    obj.get(
                        "name"
                    ),

                "ifc_class":
                    cls,

                "object_type":
                    obj.get(
                        "object_type"
                    ),

                "storey":
                    first_value(
                        obj,
                        (
                            "storey",
                            "original_storey",
                        ),
                    ),

                "original_storey":
                    obj.get(
                        "original_storey"
                    ),

                "discipline":
                    obj.get(
                        "discipline"
                    ),

                "storey_confidence":
                    clamp01(
                        obj.get(
                            "storey_confidence",
                            0.0,
                        )
                    ),

                "centroid":
                    center.tolist(),

                "distinctiveness":
                    float(
                        distinctiveness
                    ),

                "coordinate_system":
                    "IFC_WORLD_COORDINATES",
            }
        )

    return objects


# ======================================================================
# BIM CANDIDATE SELECTION
# ======================================================================

def select_bim_candidates(
    objects: Sequence[
        Dict[str, Any]
    ],
) -> List[
    Dict[str, Any]
]:

    ranked = []

    for obj in objects:

        score = (
            0.70
            * scalar(
                obj.get(
                    "distinctiveness",
                    0.50,
                )
            )
            +
            0.30
            * (
                1.0
                if obj.get(
                    "storey"
                ) is not None
                else 0.50
            )
        )

        item = dict(
            obj
        )

        item[
            "selection_score"
        ] = clamp01(
            score
        )

        ranked.append(
            item
        )

    ranked.sort(
        key=lambda x: (
            x[
                "selection_score"
            ],
            x.get(
                "distinctiveness",
                0.0,
            ),
        ),
        reverse=True,
    )

    return ranked[
        :MAX_BIM_OBJECTS
    ]


# ======================================================================
# VISUAL ML CONTEXT
# ======================================================================

def load_visual_context() -> Dict[str, Any]:

    if not VISUAL_ML_PATH.exists():

        return {
            "available":
                False,

            "reason":
                "visual_progress_ml.json not found",
        }

    try:

        data = load_json(
            VISUAL_ML_PATH
        )

    except Exception as exc:

        return {
            "available":
                False,

            "reason":
                str(exc),
        }

    return {
        "available":
            True,

        "version":
            data.get(
                "nirman_version"
            ),

        "model":
            data.get(
                "model"
            ),

        "dataset":
            data.get(
                "dataset"
            ),

        "spatial_status":
            data.get(
                "spatial_status"
            ),
    }


# ======================================================================
# HUMAN VERIFICATION QUEUE
# ======================================================================

def build_verification_queue(
    tracks: Sequence[
        Dict[str, Any]
    ],
    bim_objects: Sequence[
        Dict[str, Any]
    ],
    cameras: Dict[
        str,
        Dict[str, Any]
    ],
    visual_context: Dict[
        str,
        Any
    ],
) -> List[
    Dict[str, Any]
]:

    """
    Build a REVIEW queue.

    IMPORTANT:
        No BIM/SfM spatial distance is calculated here.

    Since SfM and BIM are in independent coordinate frames, this function
    does not pretend that numerical proximity means correspondence.

    The queue instead exposes:
        - SfM track
        - observed images
        - camera evidence
        - track quality
        - BIM object
        - BIM semantic information

    A human must inspect the associated images and BIM representation.
    """

    if not tracks:
        return []

    if not bim_objects:
        return []

    queue = []

    # --------------------------------------------------------------
    # Keep the strongest tracks.
    # --------------------------------------------------------------

    ranked_tracks = sorted(
        tracks,
        key=lambda x: (
            x.get(
                "track_score",
                0.0,
            ),
            x.get(
                "quality_score",
                0.0,
            ),
            x.get(
                "image_count",
                0,
            ),
        ),
        reverse=True,
    )

    # --------------------------------------------------------------
    # Keep the strongest BIM objects.
    # --------------------------------------------------------------

    ranked_bim = sorted(
        bim_objects,
        key=lambda x: (
            x.get(
                "selection_score",
                0.0,
            ),
            x.get(
                "distinctiveness",
                0.0,
            ),
        ),
        reverse=True,
    )

    # --------------------------------------------------------------
    # Construct deterministic review combinations.
    #
    # This is NOT a prediction.
    #
    # It simply makes sure the strongest visual/SfM evidence and the
    # strongest BIM identification candidates are presented to a human.
    # --------------------------------------------------------------

    for track_index, track in enumerate(
        ranked_tracks
    ):

        if len(
            queue
        ) >= MAX_REVIEW_PAIRS:
            break

        images = track.get(
            "images",
            [],
        )

        camera_evidence = []

        for image in images:

            camera = cameras.get(
                str(image)
            )

            if camera is None:
                continue

            camera_evidence.append(
                {
                    "image":
                        str(image),

                    "camera_center":
                        camera.get(
                            "camera_center"
                        ),

                    "component_id":
                        camera.get(
                            "component_id"
                        ),

                    "coordinate_system":
                        camera.get(
                            "coordinate_system",
                            "RELATIVE_MONOCULAR_SFM",
                        ),
                }
            )

        # Rotate through BIM candidates so that the review queue
        # is diverse instead of repeating the first BIM object.
        bim_limit = min(
            10,
            len(ranked_bim),
        )

        for offset in range(
            bim_limit
        ):

            if len(
                queue
            ) >= MAX_REVIEW_PAIRS:
                break

            bim_index = (
                track_index
                + offset
            ) % len(
                ranked_bim
            )

            bim = ranked_bim[
                bim_index
            ]

            queue.append(
                {
                    "review_id":
                        f"REVIEW_{len(queue)+1:06d}",

                    "sfm": {
                        "track_id":
                            track.get(
                                "track_id"
                            ),

                        "xyz":
                            track.get(
                                "sfm_xyz"
                            ),

                        "quality_score":
                            track.get(
                                "quality_score"
                            ),

                        "track_score":
                            track.get(
                                "track_score"
                            ),

                        "image_count":
                            track.get(
                                "image_count"
                            ),

                        "observation_count":
                            track.get(
                                "observation_count"
                            ),

                        "images":
                            images,

                        "camera_evidence":
                            camera_evidence,
                    },

                    "bim": {
                        "global_id":
                            bim.get(
                                "global_id"
                            ),

                        "name":
                            bim.get(
                                "name"
                            ),

                        "ifc_class":
                            bim.get(
                                "ifc_class"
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
                            bim.get(
                                "centroid"
                            ),

                        "dimensions":
                            bim.get(
                                "dimensions"
                            ),

                        "selection_score":
                            bim.get(
                                "selection_score"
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
                            "Human visual verification is required."
                        ),

                    "visual_ml_context_available":
                        bool(
                            visual_context.get(
                                "available",
                                False,
                            )
                        ),
                }
            )

    return queue


# ======================================================================
# VERIFIED CONTROL POINTS
# ======================================================================

def load_verified_control_points() -> List[
    Dict[str, Any]
]:

    if not CONTROL_POINT_PATH.exists():

        return []

    try:

        data = load_json(
            CONTROL_POINT_PATH
        )

    except Exception:

        return []

    rows = data.get(
        "control_points",
        data.get(
            "verified_correspondences",
            [],
        ),
    )

    if not isinstance(
        rows,
        list,
    ):

        return []

    valid = []

    for row in rows:

        if not isinstance(
            row,
            dict,
        ):
            continue

        if row.get(
            "verified"
        ) is not True:

            continue

        bim_xyz = vec(
            row.get(
                "bim_xyz"
            )
        )

        sfm_xyz = vec(
            row.get(
                "sfm_xyz"
            )
        )

        if (
            bim_xyz is None
            or sfm_xyz is None
        ):
            continue

        bim_id = first_value(
            row,
            (
                "bim_global_id",
                "bim_id",
            ),
        )

        sfm_id = first_value(
            row,
            (
                "sfm_track_id",
                "track_id",
            ),
        )

        if (
            bim_id is None
            or sfm_id is None
        ):
            continue

        valid.append(
            {
                **row,

                "bim_global_id":
                    str(
                        bim_id
                    ),

                "sfm_track_id":
                    str(
                        sfm_id
                    ),

                "bim_xyz":
                    bim_xyz.tolist(),

                "sfm_xyz":
                    sfm_xyz.tolist(),
            }
        )

    return valid


def validate_verified_points(
    points: Sequence[
        Dict[str, Any]
    ],
) -> Dict[str, Any]:

    if not points:

        return {
            "valid":
                False,

            "count":
                0,

            "sfm_rank":
                0,

            "bim_rank":
                0,

            "registration_ready":
                False,

            "reason":
                "No verified control points supplied.",
        }

    sfm = np.vstack(
        [
            np.asarray(
                p["sfm_xyz"],
                dtype=float,
            )
            for p in points
        ]
    )

    bim = np.vstack(
        [
            np.asarray(
                p["bim_xyz"],
                dtype=float,
            )
            for p in points
        ]
    )

    sfm_rank = int(
        np.linalg.matrix_rank(
            sfm
            - sfm.mean(
                axis=0
            )
        )
    )

    bim_rank = int(
        np.linalg.matrix_rank(
            bim
            - bim.mean(
                axis=0
            )
        )
    )

    nondegenerate = (
        sfm_rank >= 2
        and bim_rank >= 2
    )

    ready = (
        len(points)
        >= MIN_VERIFIED_POINTS
        and nondegenerate
    )

    return {
        "valid":
            True,

        "count":
            len(points),

        "sfm_rank":
            sfm_rank,

        "bim_rank":
            bim_rank,

        "nondegenerate":
            nondegenerate,

        "registration_ready":
            ready,

        "recommended_points":
            RECOMMENDED_VERIFIED_POINTS,
    }


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running control-point collector tests..."
    )

    # --------------------------------------------------------------
    # Vector test
    # --------------------------------------------------------------

    p = vec(
        [1, 2, 3]
    )

    assert p is not None
    assert p.shape == (
        3,
    )

    print(
        "✓ Vector validation test passed"
    )

    # --------------------------------------------------------------
    # Actual refined-track schema test
    # --------------------------------------------------------------

    synthetic_track = {
        "track_id":
            "TRACK_TEST",

        "component_id":
            "COMPONENT_TEST",

        "observation_count":
            3,

        "image_count":
            3,

        "images":
            [
                "1.jpg",
                "2.jpg",
                "3.jpg",
            ],

        "quality_score":
            0.90,

        "centroid":
            [
                1.0,
                2.0,
                3.0,
            ],

        "radius":
            0.01,

        "pairwise_max_distance":
            0.02,

        "classification":
            "STRONG_MULTI_VIEW",

        "usable_for_registration":
            True,
    }

    synthetic_data = {
        "refined_tracks":
            [
                synthetic_track
            ]
    }

    selected = select_candidate_tracks(
        synthetic_data
    )

    assert len(
        selected
    ) == 1

    assert selected[0][
        "track_id"
    ] == "TRACK_TEST"

    assert selected[0][
        "quality_score"
    ] == 0.90

    print(
        "✓ Track schema test passed"
    )

    # --------------------------------------------------------------
    # Camera structure test
    # --------------------------------------------------------------

    synthetic_sfm = {
        "components": [
            {
                "component_id":
                    "C1",

                "cameras": {
                    "1.jpg": {
                        "image":
                            "1.jpg",

                        "rotation":
                            np.eye(
                                3
                            ).tolist(),

                        "translation":
                            [
                                0,
                                0,
                                0,
                            ],

                        "camera_center":
                            [
                                0,
                                0,
                                0,
                            ],
                    }
                }
            }
        ]
    }

    cams = load_sfm_cameras(
        synthetic_sfm
    )

    assert len(
        cams
    ) == 1

    assert "1.jpg" in cams

    print(
        "✓ SfM camera extraction test passed"
    )

    # --------------------------------------------------------------
    # IFC test
    # --------------------------------------------------------------

    synthetic_ifc = {
        "objects": [
            {
                "global_id":
                    "IFC_TEST",

                "ifc_class":
                    "IFCCOLUMN",

                "geometry": {
                    "centroid":
                        [
                            5,
                            6,
                            7,
                        ]
                }
            }
        ]
    }

    objects = normalize_ifc(
        synthetic_ifc
    )

    assert len(
        objects
    ) == 1

    assert objects[0][
        "global_id"
    ] == "IFC_TEST"

    print(
        "✓ IFC geometry test passed"
    )

    # --------------------------------------------------------------
    # Conservative queue test
    # --------------------------------------------------------------

    queue = build_verification_queue(
        selected,
        objects,
        cams,
        {
            "available":
                True
        },
    )

    assert len(
        queue
    ) > 0

    assert queue[0][
        "automatic_match"
    ] is False

    assert queue[0][
        "verified"
    ] is False

    print(
        "✓ Conservative pairing test passed"
    )

    print(
        "✓ All control-point collector tests passed"
    )


# ======================================================================
# REPORT
# ======================================================================

def print_report(
    result: Dict[str, Any],
) -> None:

    summary = result[
        "summary"
    ]

    verification = result[
        "verification"
    ]

    spatial = result[
        "spatial_status"
    ]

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

    print()
    print(
        "VERSION"
    )

    print(
        "  "
        + result[
            "nirman_version"
        ]
    )

    print()
    print(
        "INPUT"
    )

    print(
        "  Refined tracks:",
        summary[
            "refined_tracks"
        ],
    )

    print(
        "  Candidate SfM tracks:",
        summary[
            "candidate_sfm_tracks"
        ],
    )

    print(
        "  SfM cameras:",
        summary[
            "sfm_cameras"
        ],
    )

    print(
        "  IFC objects:",
        summary[
            "ifc_objects"
        ],
    )

    print(
        "  BIM objects with coordinates:",
        summary[
            "bim_objects_with_coordinates"
        ],
    )

    print()
    print(
        "VERIFICATION QUEUE"
    )

    print(
        "  Candidate review pairs:",
        summary[
            "review_pairs"
        ],
    )

    print(
        "  Automatic true matches: 0"
    )

    print(
        "  Human verification required: YES"
    )

    print()
    print(
        "VERIFIED CONTROL POINTS"
    )

    print(
        "  Verified points supplied:",
        verification[
            "verified_count"
        ],
    )

    print(
        "  Registration-ready:",
        verification[
            "registration_ready"
        ],
    )

    print()
    print(
        "SPATIAL STATUS"
    )

    print(
        "  Relative SfM geometry:",
        "AVAILABLE"
        if spatial[
            "relative_sfm_geometry"
        ]
        else "UNAVAILABLE",
    )

    print(
        "  IFC world geometry:",
        "AVAILABLE"
        if spatial[
            "ifc_world_geometry"
        ]
        else "UNAVAILABLE",
    )

    print(
        "  BIM ↔ SfM registration:",
        "VERIFIED"
        if spatial[
            "bim_sfm_registration"
        ]
        else "NOT YET VERIFIED",
    )

    print(
        "  Absolute scale:",
        "AVAILABLE"
        if spatial[
            "absolute_scale"
        ]
        else "UNAVAILABLE",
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
        "  • At least four good control points are recommended."
    )

    print(
        "  • Registration is performed only by "
        "bim_sfm_registration.py."
    )

    print(
        "  • No BIM object is marked installed by this module."
    )

    print()
    print(
        "NEXT STAGE"
    )

    if verification[
        "registration_ready"
    ]:

        print(
            "  BIM_SFM_COORDINATE_REGISTRATION"
        )

    else:

        print(
            "  VERIFY_BIM_SFM_CONTROL_POINTS"
        )

    print()
    print(
        "OUTPUT"
    )

    print(
        "  "
        + str(
            OUTPUT_PATH
        )
    )

    print(
        "=" * 70
    )


# ======================================================================
# MAIN PIPELINE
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

    print(
        "Running control-point collector tests..."
    )

    run_tests()

    # --------------------------------------------------------------
    # Track refinement
    # --------------------------------------------------------------

    print()
    print(
        "Loading track refinement..."
    )

    track_data = load_json(
        TRACK_REFINEMENT_PATH
    )

    refined_tracks = list(
        iter_tracks(
            track_data
        )
    )

    print(
        "✓ Refined tracks loaded:",
        len(
            refined_tracks
        ),
    )

    # --------------------------------------------------------------
    # SfM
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
        "✓ SfM cameras loaded:",
        len(
            cameras
        ),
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
        "✓ BIM objects with usable coordinates:",
        len(
            bim_objects
        ),
    )

    # --------------------------------------------------------------
    # Candidate SfM tracks
    # --------------------------------------------------------------

    print()
    print(
        "Selecting high-quality multi-view SfM tracks..."
    )

    candidate_tracks = (
        select_candidate_tracks(
            track_data
        )
    )

    print(
        "✓ Candidate SfM tracks:",
        len(
            candidate_tracks
        ),
    )

    # --------------------------------------------------------------
    # BIM candidates
    # --------------------------------------------------------------

    print()
    print(
        "Selecting BIM control-point candidates..."
    )

    candidate_bim = (
        select_bim_candidates(
            bim_objects
        )
    )

    print(
        "✓ BIM review candidates:",
        len(
            candidate_bim
        ),
    )

    # --------------------------------------------------------------
    # Visual ML
    # --------------------------------------------------------------

    print()
    print(
        "Loading visual ML context..."
    )

    visual_context = (
        load_visual_context()
    )

    if visual_context.get(
        "available",
        False,
    ):

        print(
            "✓ Visual ML context available"
        )

    else:

        print(
            "⚠ Visual ML context unavailable:",
            visual_context.get(
                "reason"
            ),
        )

    # --------------------------------------------------------------
    # Verification queue
    # --------------------------------------------------------------

    print()
    print(
        "Building human-verification queue..."
    )

    review_queue = (
        build_verification_queue(
            candidate_tracks,
            candidate_bim,
            cameras,
            visual_context,
        )
    )

    print(
        "✓ Candidate review pairs:",
        len(
            review_queue
        ),
    )

    # --------------------------------------------------------------
    # Verified points
    # --------------------------------------------------------------

    print()
    print(
        "Loading verified control points..."
    )

    verified_points = (
        load_verified_control_points()
    )

    print(
        "✓ Verified control points found:",
        len(
            verified_points
        ),
    )

    verification = (
        validate_verified_points(
            verified_points
        )
    )

    # --------------------------------------------------------------
    # Result
    # --------------------------------------------------------------

    registration_ready = bool(
        verification.get(
            "registration_ready",
            False,
        )
    )

    result = {

        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "purpose":
            (
                "Create a conservative human-verification queue "
                "for BIM ↔ SfM control points."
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

            "verified_control_points":
                str(
                    CONTROL_POINT_PATH
                ),
        },

        "coordinate_systems": {

            "sfm":
                "RELATIVE_MONOCULAR_SFM",

            "bim":
                "IFC_WORLD_COORDINATES",

            "registration":
                (
                    "REGISTERED"
                    if registration_ready
                    else "UNREGISTERED"
                ),
        },

        "summary": {

            "refined_tracks":
                len(
                    refined_tracks
                ),

            "candidate_sfm_tracks":
                len(
                    candidate_tracks
                ),

            "sfm_cameras":
                len(
                    cameras
                ),

            "ifc_objects":
                len(
                    list(
                        iter_ifc_objects(
                            ifc_data
                        )
                    )
                ),

            "bim_objects_with_coordinates":
                len(
                    bim_objects
                ),

            "bim_review_candidates":
                len(
                    candidate_bim
                ),

            "review_pairs":
                len(
                    review_queue
                ),

            "automatic_true_matches":
                0,
        },

        "track_selection": {

            "minimum_quality":
                MIN_TRACK_QUALITY,

            "minimum_images":
                MIN_MULTI_IMAGE,

            "minimum_observations":
                MIN_MULTI_OBSERVATIONS,

            "maximum_candidates":
                MAX_TRACKS,
        },

        "verification": {

            "verified_count":
                len(
                    verified_points
                ),

            "minimum_required":
                MIN_VERIFIED_POINTS,

            "recommended_minimum":
                RECOMMENDED_VERIFIED_POINTS,

            "registration_ready":
                registration_ready,

            "details":
                verification,
        },

        "visual_ml": {

            "available":
                bool(
                    visual_context.get(
                        "available",
                        False,
                    )
                ),

            "context":
                visual_context,
        },

        "review_queue":
            review_queue,

        "verified_control_points":
            verified_points,

        "spatial_status": {

            "relative_sfm_geometry":
                bool(
                    cameras
                ),

            "relative_camera_pose":
                bool(
                    cameras
                ),

            "relative_3d_structure":
                bool(
                    candidate_tracks
                ),

            "ifc_world_geometry":
                bool(
                    bim_objects
                ),

            "bim_sfm_registration":
                registration_ready,

            "absolute_scale":
                registration_ready,

            "gps_coordinates":
                False,

            "true_bim_spatial_matches":
                0,

            "coordinate_system":
                (
                    "BIM_WORLD_AFTER_VERIFIED_REGISTRATION"
                    if registration_ready
                    else "RELATIVE_MONOCULAR_SFM"
                ),
        },

        "limitations": [

            "SfM coordinates are relative-monocular.",

            "BIM coordinates are IFC/world coordinates.",

            "Candidate review pairs are not automatic matches.",

            "Numerical BIM/SfM proximity is not used as evidence.",

            "Human visual verification is required.",

            "Registration requires explicit verified control points.",

            "Registration alone does not prove BIM installation.",
        ],

        "next_stage": {

            "name":
                (
                    "BIM_SFM_COORDINATE_REGISTRATION"
                    if registration_ready
                    else "VERIFY_BIM_SFM_CONTROL_POINTS"
                ),

            "required_inputs": [

                "SfM track/image evidence",

                "IFC world-coordinate geometry",

                "human-verified BIM ↔ SfM control points",

            ],

            "goal":
                (
                    "Estimate a robust similarity transformation "
                    "from relative SfM coordinates into BIM world coordinates."
                ),
        },
    }

    save_json(
        OUTPUT_PATH,
        result,
    )

    print()
    print(
        "✓ Control-point candidate output written"
    )

    print_report(
        result
    )

    return result


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run()
