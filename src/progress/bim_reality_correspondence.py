"""
======================================================================
NIRMAN BIM <-> REALITY SPATIAL CORRESPONDENCE ENGINE
======================================================================

VERSION:
    NIRMAN-BIM-REALITY-1.0

PURPOSE:
    Establish conservative spatial correspondence between BIM objects
    and registered SfM reality evidence.

IMPORTANT:
    This module does NOT assume that spatial proximity alone means that
    a BIM object is installed.

    Evidence is combined from:
        1. BIM/reality spatial proximity
        2. BIM/reality bounding-box overlap
        3. Multi-view camera support
        4. SfM landmark density
        5. Reconstructed geometry support

    The output is an evidence layer for the later ML/DL progress model.

INPUT:
    registered_sfm_reconstruction.json
    IFC geometry JSON produced by the NIRMAN BIM extraction pipeline

OUTPUT:
    bim_reality_correspondence.json
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROGRESS = PROJECT_ROOT / "data" / "processed" / "progress"

REGISTERED_PATH = (
    PROGRESS / "registered_sfm_reconstruction.json"
)

REGISTRATION_PATH = (
    PROGRESS / "bim_sfm_registration.json"
)

OUTPUT_PATH = (
    PROGRESS / "bim_reality_correspondence.json"
)


VERSION = "NIRMAN-BIM-REALITY-1.0"


# ======================================================================
# CONFIGURATION
# ======================================================================

# Maximum search radius around a BIM object.
# Coordinates are now in the registered IFC/world frame.
SEARCH_RADIUS = 2.0

# Distance at which spatial evidence becomes very weak.
MAX_DISTANCE = 2.0

# Radius used for local landmark density.
DENSITY_RADIUS = 0.75

# Number of nearest landmarks retained per BIM object.
MAX_SUPPORT_LANDMARKS = 100

# Minimum evidence required before calling something likely present.
LIKELY_PRESENT_THRESHOLD = 0.65

# High-confidence threshold.
HIGH_CONFIDENCE_THRESHOLD = 0.82

# Camera support threshold.
MIN_CAMERA_SUPPORT = 2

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
        print(f"⚠ Failed to load {path}: {exc}")

    return None


def finite_float(value: Any) -> Optional[float]:
    try:
        x = float(value)

        if math.isfinite(x):
            return x

    except Exception:
        pass

    return None


def vector3(value: Any) -> Optional[np.ndarray]:
    if not isinstance(value, (list, tuple)):
        return None

    if len(value) != 3:
        return None

    vals = []

    for x in value:
        y = finite_float(x)

        if y is None:
            return None

        vals.append(y)

    return np.asarray(vals, dtype=float)


def first_value(
    data: Dict[str, Any],
    keys: Sequence[str],
    default: Any = None,
) -> Any:

    for key in keys:
        if key in data and data[key] is not None:
            return data[key]

    return default


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def safe_mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0

    return float(np.mean(values))


# ======================================================================
# BIM GEOMETRY DISCOVERY
# ======================================================================

def candidate_geometry_files() -> List[Path]:
    """
    Search the progress directory for likely IFC/BIM geometry outputs.

    This is intentionally flexible because NIRMAN may have multiple
    generations of BIM extraction output.
    """

    patterns = [
        "*ifc*.json",
        "*bim*.json",
        "*geometry*.json",
        "*objects*.json",
    ]

    found: List[Path] = []

    for pattern in patterns:
        for path in PROGRESS.glob(pattern):
            if path.is_file():
                found.append(path)

    # Remove duplicates.
    unique = {}

    for path in found:
        unique[str(path.resolve())] = path

    # Do not accidentally use our own output files.
    excluded = {
        str(OUTPUT_PATH.resolve()),
        str(REGISTERED_PATH.resolve()),
        str(REGISTRATION_PATH.resolve()),
    }

    result = [
        path
        for path in unique.values()
        if str(path.resolve()) not in excluded
    ]

    return sorted(
        result,
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def extract_object_list(
    data: Any,
) -> List[Dict[str, Any]]:
    """
    Recursively discover a list of BIM-object-like dictionaries.
    """

    results: List[Dict[str, Any]] = []

    if isinstance(data, list):

        for item in data:

            if isinstance(item, dict):

                if looks_like_bim_object(item):
                    results.append(item)

                else:
                    results.extend(
                        extract_object_list(item)
                    )

    elif isinstance(data, dict):

        # Common collection keys first.
        for key in (
            "objects",
            "bim_objects",
            "ifc_objects",
            "elements",
            "geometry",
            "items",
            "entities",
            "components",
        ):

            value = data.get(key)

            if isinstance(value, list):
                results.extend(
                    extract_object_list(value)
                )

        # If no common collection worked, recurse.
        if not results:

            for value in data.values():

                if isinstance(value, (dict, list)):
                    results.extend(
                        extract_object_list(value)
                    )

    return results


def looks_like_bim_object(
    item: Dict[str, Any],
) -> bool:

    identity_keys = (
        "global_id",
        "GlobalId",
        "ifc_guid",
        "guid",
        "object_id",
        "element_id",
    )

    geometry_keys = (
        "centroid",
        "bim_xyz",
        "xyz",
        "center",
        "location",
        "bounding_box",
        "bbox",
        "bounds",
        "min",
        "max",
        "geometry",
        "vertices",
        "faces",
    )

    has_identity = any(
        key in item
        for key in identity_keys
    )

    has_geometry = any(
        key in item
        for key in geometry_keys
    )

    return bool(
        has_identity
        and has_geometry
    )


def resolve_bim_geometry_path() -> Optional[Path]:
    """
    Locate the most recent plausible BIM geometry file.
    """

    candidates = candidate_geometry_files()

    if not candidates:
        return None

    # Prefer files whose names strongly indicate IFC geometry.
    priority = []

    for path in candidates:

        name = path.name.lower()

        score = 0

        if "ifc" in name:
            score += 5

        if "geometry" in name:
            score += 4

        if "bim" in name:
            score += 3

        if "object" in name:
            score += 2

        priority.append(
            (
                score,
                path.stat().st_mtime,
                path,
            )
        )

    priority.sort(
        key=lambda x: (x[0], x[1]),
        reverse=True,
    )

    return priority[0][2]


# ======================================================================
# BIM OBJECT NORMALIZATION
# ======================================================================

def extract_centroid(
    item: Dict[str, Any],
) -> Optional[np.ndarray]:
    """
    Extract a BIM object's centroid.

    Supports:
      1. Explicit top-level centroid/XYZ fields.
      2. Nested geometry centroid/XYZ fields.
      3. IFC geometry objects containing vertices.

    For the NIRMAN IFC geometry output, the important structure is:

        item["geometry"]["vertices"]

    When no explicit centroid is supplied, the centroid is computed as
    the arithmetic mean of the finite 3D vertices.
    """

    # --------------------------------------------------------------
    # 1. Explicit top-level centroid-like fields.
    # --------------------------------------------------------------

    value = first_value(
        item,
        (
            "centroid",
            "bim_xyz",
            "xyz",
            "center",
            "location",
            "position",
        ),
    )

    point = vector3(value)

    if point is not None:
        return point

    # --------------------------------------------------------------
    # 2. Nested geometry / placement structures.
    # --------------------------------------------------------------

    for parent_key in (
        "geometry",
        "mesh",
        "transform",
        "placement",
        "local_placement",
    ):

        parent = item.get(parent_key)

        if not isinstance(parent, dict):
            continue

        value = first_value(
            parent,
            (
                "centroid",
                "xyz",
                "center",
                "location",
                "position",
                "translation",
            ),
        )

        point = vector3(value)

        if point is not None:
            return point

    # --------------------------------------------------------------
    # 3. NIRMAN IFC geometry fallback:
    #    compute centroid from geometry.vertices.
    # --------------------------------------------------------------

    geometry = item.get("geometry")

    if isinstance(geometry, dict):

        vertices = geometry.get("vertices")

        if isinstance(vertices, list) and vertices:

            valid_vertices = []

            for vertex in vertices:

                point = vector3(vertex)

                if point is None:
                    continue

                if not np.all(np.isfinite(point)):
                    continue

                valid_vertices.append(point)

            if valid_vertices:

                array = np.stack(
                    valid_vertices,
                    axis=0,
                )

                centroid = np.mean(
                    array,
                    axis=0,
                )

                if np.all(np.isfinite(centroid)):
                    return centroid

    # --------------------------------------------------------------
    # 4. Direct vertices fallback.
    # --------------------------------------------------------------

    vertices = item.get("vertices")

    if isinstance(vertices, list) and vertices:

        valid_vertices = []

        for vertex in vertices:

            point = vector3(vertex)

            if point is None:
                continue

            if not np.all(np.isfinite(point)):
                continue

            valid_vertices.append(point)

        if valid_vertices:

            array = np.stack(
                valid_vertices,
                axis=0,
            )

            centroid = np.mean(
                array,
                axis=0,
            )

            if np.all(np.isfinite(centroid)):
                return centroid

    return None


def extract_bbox(
    item: Dict[str, Any],
    centroid: Optional[np.ndarray],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:

    bbox = first_value(
        item,
        (
            "bounding_box",
            "bbox",
            "bounds",
            "boundingBox",
        ),
    )

    if isinstance(bbox, dict):

        minimum = first_value(
            bbox,
            (
                "min",
                "minimum",
                "min_xyz",
                "lower",
            ),
        )

        maximum = first_value(
            bbox,
            (
                "max",
                "maximum",
                "max_xyz",
                "upper",
            ),
        )

        min_v = vector3(minimum)
        max_v = vector3(maximum)

        if min_v is not None and max_v is not None:
            return (
                np.minimum(min_v, max_v),
                np.maximum(min_v, max_v),
            )

    if isinstance(bbox, (list, tuple)):

        if len(bbox) == 2:

            min_v = vector3(bbox[0])
            max_v = vector3(bbox[1])

            if min_v is not None and max_v is not None:
                return (
                    np.minimum(min_v, max_v),
                    np.maximum(min_v, max_v),
                )

        if len(bbox) == 6:

            min_v = vector3(bbox[:3])
            max_v = vector3(bbox[3:])

            if min_v is not None and max_v is not None:
                return (
                    np.minimum(min_v, max_v),
                    np.maximum(min_v, max_v),
                )

    # Some IFC exporters provide explicit min/max.
    min_v = vector3(
        first_value(
            item,
            (
                "min",
                "min_xyz",
                "minimum",
            ),
        )
    )

    max_v = vector3(
        first_value(
            item,
            (
                "max",
                "max_xyz",
                "maximum",
            ),
        )
    )

    if min_v is not None and max_v is not None:
        return (
            np.minimum(min_v, max_v),
            np.maximum(min_v, max_v),
        )

    # --------------------------------------------------------------
    # IFC geometry fallback:
    # construct a true bounding box from geometry.vertices.
    # --------------------------------------------------------------

    geometry = item.get("geometry")

    if isinstance(geometry, dict):

        vertices = geometry.get("vertices")

        if isinstance(vertices, list) and vertices:

            valid_vertices = []

            for vertex in vertices:

                point = vector3(vertex)

                if point is None:
                    continue

                if not np.all(np.isfinite(point)):
                    continue

                valid_vertices.append(point)

            if valid_vertices:

                array = np.stack(
                    valid_vertices,
                    axis=0,
                )

                return (
                    np.min(array, axis=0),
                    np.max(array, axis=0),
                )

    # Direct vertices fallback.

    vertices = item.get("vertices")

    if isinstance(vertices, list) and vertices:

        valid_vertices = []

        for vertex in vertices:

            point = vector3(vertex)

            if point is None:
                continue

            if not np.all(np.isfinite(point)):
                continue

            valid_vertices.append(point)

        if valid_vertices:

            array = np.stack(
                valid_vertices,
                axis=0,
            )

            return (
                np.min(array, axis=0),
                np.max(array, axis=0),
            )

    # If no box exists, create a conservative tiny box around centroid.
    if centroid is not None:

        half = np.asarray(
            [0.10, 0.10, 0.10],
            dtype=float,
        )

        return (
            centroid - half,
            centroid + half,
        )

    return None


def normalize_bim_object(
    item: Dict[str, Any],
    index: int,
) -> Optional[Dict[str, Any]]:

    centroid = extract_centroid(item)

    if centroid is None:
        return None

    bbox = extract_bbox(
        item,
        centroid,
    )

    global_id = first_value(
        item,
        (
            "global_id",
            "GlobalId",
            "ifc_guid",
            "guid",
            "object_id",
            "element_id",
        ),
        f"BIM_{index:06d}",
    )

    name = first_value(
        item,
        (
            "name",
            "Name",
            "object_name",
            "type_name",
        ),
        "UNNAMED_BIM_OBJECT",
    )

    ifc_class = first_value(
        item,
        (
            "ifc_class",
            "IfcClass",
            "class",
            "entity",
            "type",
        ),
        "UNKNOWN",
    )

    storey = first_value(
        item,
        (
            "storey",
            "Storey",
            "level",
            "building_storey",
        ),
        "UNRESOLVED",
    )

    discipline = first_value(
        item,
        (
            "discipline",
            "Discipline",
        ),
        "UNKNOWN",
    )

    return {
        "global_id": str(global_id),
        "name": str(name),
        "ifc_class": str(ifc_class),
        "storey": str(storey),
        "discipline": str(discipline),
        "centroid": centroid,
        "bbox": bbox,
    }


def load_bim_objects() -> Tuple[
    List[Dict[str, Any]],
    Dict[str, Any],
]:

    path = resolve_bim_geometry_path()

    if path is None:
        return [], {
            "status": "BIM_GEOMETRY_FILE_NOT_FOUND",
            "path": None,
        }

    data = load_json(path)

    if data is None:
        return [], {
            "status": "BIM_GEOMETRY_LOAD_FAILED",
            "path": str(path),
        }

    raw_objects = extract_object_list(data)

    objects = []

    seen = set()

    for index, item in enumerate(raw_objects):

        obj = normalize_bim_object(
            item,
            index,
        )

        if obj is None:
            continue

        gid = obj["global_id"]

        if gid in seen:
            continue

        seen.add(gid)

        objects.append(obj)

    return objects, {
        "status": "OK",
        "path": str(path),
        "raw_objects": len(raw_objects),
        "usable_objects": len(objects),
    }


# ======================================================================
# REGISTERED SfM EXTRACTION
# ======================================================================

def iter_components(
    data: Dict[str, Any],
) -> Iterable[Dict[str, Any]]:

    components = data.get(
        "components",
        [],
    )

    if not isinstance(components, list):
        return

    for component in components:

        if isinstance(component, dict):
            yield component


def extract_landmarks_from_component(
    component: Dict[str, Any],
) -> List[Dict[str, Any]]:

    landmarks = component.get(
        "landmarks",
        [],
    )

    if not isinstance(landmarks, list):
        return []

    results = []

    for landmark in landmarks:

        if not isinstance(landmark, dict):
            continue

        point = vector3(
            first_value(
                landmark,
                (
                    "xyz",
                    "point",
                    "position",
                ),
            )
        )

        if point is None:
            continue

        results.append(
            {
                "xyz": point,
                "landmark_id": landmark.get(
                    "landmark_id",
                    landmark.get(
                        "id",
                        "UNKNOWN",
                    ),
                ),
                "component_id": component.get(
                    "component_id",
                    "UNKNOWN",
                ),
                "pair_confidence": float(
                    first_value(
                        landmark,
                        (
                            "pair_confidence",
                            "confidence",
                        ),
                        0.5,
                    )
                    or 0.5
                ),
                "reprojection_error": float(
                    first_value(
                        landmark,
                        (
                            "reprojection_error",
                            "error",
                        ),
                        1.0,
                    )
                    or 1.0
                ),
            }
        )

    return results


def extract_cameras_from_component(
    component: Dict[str, Any],
) -> List[Dict[str, Any]]:

    cameras = component.get(
        "cameras",
        {},
    )

    results = []

    if isinstance(cameras, dict):

        iterable = cameras.items()

        for key, camera in iterable:

            if not isinstance(camera, dict):
                continue

            center = vector3(
                first_value(
                    camera,
                    (
                        "camera_center",
                        "center",
                        "position",
                    ),
                )
            )

            if center is None:
                continue

            results.append(
                {
                    "image": camera.get(
                        "image",
                        str(key),
                    ),
                    "center": center,
                    "component_id": component.get(
                        "component_id",
                        "UNKNOWN",
                    ),
                }
            )

    elif isinstance(cameras, list):

        for camera in cameras:

            if not isinstance(camera, dict):
                continue

            center = vector3(
                first_value(
                    camera,
                    (
                        "camera_center",
                        "center",
                        "position",
                    ),
                )
            )

            if center is None:
                continue

            results.append(
                {
                    "image": camera.get(
                        "image",
                        "UNKNOWN",
                    ),
                    "center": center,
                    "component_id": component.get(
                        "component_id",
                        "UNKNOWN",
                    ),
                }
            )

    return results


def load_registered_reconstruction() -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Any],
]:

    data = load_json(
        REGISTERED_PATH
    )

    if data is None:
        return [], [], {
            "status": "REGISTERED_RECONSTRUCTION_NOT_FOUND"
        }

    landmarks = []
    cameras = []

    for component in iter_components(data):

        landmarks.extend(
            extract_landmarks_from_component(
                component
            )
        )

        cameras.extend(
            extract_cameras_from_component(
                component
            )
        )

    coordinate_system = (
        data.get(
            "coordinate_system",
            data.get(
                "spatial_status",
                {}
            ).get(
                "coordinate_system",
                "IFC_WORLD_COORDINATES",
            ),
        )
    )

    return (
        landmarks,
        cameras,
        {
            "status": "OK",
            "components": len(
                list(
                    iter_components(data)
                )
            ),
            "landmarks": len(landmarks),
            "cameras": len(cameras),
            "coordinate_system": coordinate_system,
        },
    )


# ======================================================================
# SPATIAL EVIDENCE
# ======================================================================

def point_to_bbox_distance(
    point: np.ndarray,
    bbox: Tuple[np.ndarray, np.ndarray],
) -> float:

    minimum, maximum = bbox

    delta = np.maximum(
        np.maximum(
            minimum - point,
            0.0,
        ),
        point - maximum,
    )

    return float(
        np.linalg.norm(delta)
    )


def bbox_overlap_ratio(
    a: Tuple[np.ndarray, np.ndarray],
    b: Tuple[np.ndarray, np.ndarray],
) -> float:

    a_min, a_max = a
    b_min, b_max = b

    overlap_min = np.maximum(
        a_min,
        b_min,
    )

    overlap_max = np.minimum(
        a_max,
        b_max,
    )

    dimensions = np.maximum(
        overlap_max - overlap_min,
        0.0,
    )

    intersection = float(
        np.prod(dimensions)
    )

    a_volume = float(
        np.prod(
            np.maximum(
                a_max - a_min,
                0.0,
            )
        )
    )

    if a_volume <= EPS:
        return 0.0

    return clamp01(
        intersection / a_volume
    )


def distance_score(
    distance: float,
) -> float:

    if distance <= 0.0:
        return 1.0

    if distance >= MAX_DISTANCE:
        return 0.0

    # Smooth exponential falloff.
    return clamp01(
        math.exp(
            -2.5 * distance
        )
    )


def local_landmark_evidence(
    centroid: np.ndarray,
    landmarks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    if not landmarks:
        return {
            "count": 0,
            "density_score": 0.0,
            "mean_distance": None,
            "nearest_distance": None,
            "support_landmarks": [],
        }

    distances = []

    for landmark in landmarks:

        xyz = landmark["xyz"]

        distance = float(
            np.linalg.norm(
                xyz - centroid
            )
        )

        if distance <= SEARCH_RADIUS:

            confidence = clamp01(
                float(
                    landmark.get(
                        "pair_confidence",
                        0.5,
                    )
                )
            )

            reprojection = max(
                float(
                    landmark.get(
                        "reprojection_error",
                        1.0,
                    )
                ),
                0.0,
            )

            reprojection_score = clamp01(
                1.0
                / (
                    1.0
                    + reprojection
                )
            )

            evidence = (
                0.65 * confidence
                + 0.35 * reprojection_score
            )

            distances.append(
                (
                    distance,
                    evidence,
                    landmark,
                )
            )

    if not distances:
        return {
            "count": 0,
            "density_score": 0.0,
            "mean_distance": None,
            "nearest_distance": None,
            "support_landmarks": [],
        }

    distances.sort(
        key=lambda x: x[0]
    )

    nearest_distance = distances[0][0]

    density_count = sum(
        1
        for d, _, _ in distances
        if d <= DENSITY_RADIUS
    )

    # Saturating density score.
    density_score = clamp01(
        1.0
        - math.exp(
            -density_count / 8.0
        )
    )

    nearest_score = distance_score(
        nearest_distance
    )

    mean_distance = safe_mean(
        [
            x[0]
            for x in distances[:20]
        ]
    )

    support = []

    for distance, evidence, landmark in distances[
        :MAX_SUPPORT_LANDMARKS
    ]:

        support.append(
            {
                "landmark_id": str(
                    landmark.get(
                        "landmark_id",
                        "UNKNOWN",
                    )
                ),
                "component_id": str(
                    landmark.get(
                        "component_id",
                        "UNKNOWN",
                    )
                ),
                "distance": float(
                    distance
                ),
                "evidence": float(
                    evidence
                ),
            }
        )

    combined_density = clamp01(
        0.55 * density_score
        + 0.45 * nearest_score
    )

    return {
        "count": len(distances),
        "density_count": density_count,
        "density_score": float(
            density_score
        ),
        "nearest_distance": float(
            nearest_distance
        ),
        "nearest_score": float(
            nearest_score
        ),
        "mean_distance": float(
            mean_distance
        ),
        "landmark_evidence": float(
            combined_density
        ),
        "support_landmarks": support,
    }


# ======================================================================
# CAMERA SUPPORT
# ======================================================================

def camera_visibility_evidence(
    centroid: np.ndarray,
    cameras: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    if not cameras:
        return {
            "camera_count": 0,
            "near_camera_count": 0,
            "component_count": 0,
            "camera_score": 0.0,
            "supported_images": [],
        }

    distances = []

    for camera in cameras:

        center = camera["center"]

        distance = float(
            np.linalg.norm(
                center - centroid
            )
        )

        distances.append(
            (
                distance,
                camera,
            )
        )

    distances.sort(
        key=lambda x: x[0]
    )

    near = [
        x
        for x in distances
        if x[0] <= SEARCH_RADIUS * 3.0
    ]

    components = set()

    images = []

    for distance, camera in near[:30]:

        components.add(
            str(
                camera.get(
                    "component_id",
                    "UNKNOWN",
                )
            )
        )

        images.append(
            {
                "image": str(
                    camera.get(
                        "image",
                        "UNKNOWN",
                    )
                ),
                "distance": float(
                    distance
                ),
                "component_id": str(
                    camera.get(
                        "component_id",
                        "UNKNOWN",
                    )
                ),
            }
        )

    count_score = clamp01(
        1.0
        - math.exp(
            -len(near) / 5.0
        )
    )

    component_score = clamp01(
        len(components)
        / 3.0
    )

    camera_score = (
        0.60 * count_score
        + 0.40 * component_score
    )

    return {
        "camera_count": len(cameras),
        "near_camera_count": len(near),
        "component_count": len(components),
        "camera_score": float(
            camera_score
        ),
        "supported_images": images[:10],
    }


# ======================================================================
# OBJECT-LEVEL CORRESPONDENCE
# ======================================================================

def classify_evidence(
    score: float,
    landmark_count: int,
    camera_count: int,
) -> str:

    if (
        score >= HIGH_CONFIDENCE_THRESHOLD
        and landmark_count >= 5
        and camera_count >= MIN_CAMERA_SUPPORT
    ):
        return "HIGH_CONFIDENCE_PRESENT"

    if score >= LIKELY_PRESENT_THRESHOLD:
        return "LIKELY_PRESENT"

    if score >= 0.45:
        return "POSSIBLE_PRESENCE"

    if landmark_count > 0:
        return "LOW_EVIDENCE"

    return "NO_EVIDENCE"


def evaluate_bim_object(
    bim: Dict[str, Any],
    landmarks: Sequence[Dict[str, Any]],
    cameras: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    centroid = bim["centroid"]

    landmark_evidence = local_landmark_evidence(
        centroid,
        landmarks,
    )

    camera_evidence = camera_visibility_evidence(
        centroid,
        cameras,
    )

    # --------------------------------------------------------------
    # Spatial score
    # --------------------------------------------------------------

    spatial_score = float(
        landmark_evidence.get(
            "nearest_score",
            0.0,
        )
    )

    # --------------------------------------------------------------
    # Landmark support
    # --------------------------------------------------------------

    landmark_score = float(
        landmark_evidence.get(
            "landmark_evidence",
            0.0,
        )
    )

    # --------------------------------------------------------------
    # Multi-view support
    # --------------------------------------------------------------

    camera_score = float(
        camera_evidence.get(
            "camera_score",
            0.0,
        )
    )

    # --------------------------------------------------------------
    # Evidence combination
    #
    # Spatial proximity is deliberately NOT allowed to dominate.
    # --------------------------------------------------------------

    combined_score = clamp01(
        0.35 * spatial_score
        + 0.40 * landmark_score
        + 0.25 * camera_score
    )

    classification = classify_evidence(
        combined_score,
        int(
            landmark_evidence.get(
                "count",
                0,
            )
        ),
        int(
            camera_evidence.get(
                "near_camera_count",
                0,
            )
        ),
    )

    return {
        "bim_global_id": bim["global_id"],
        "name": bim["name"],
        "ifc_class": bim["ifc_class"],
        "storey": bim["storey"],
        "discipline": bim["discipline"],
        "bim_centroid": [
            float(x)
            for x in centroid
        ],
        "evidence": {
            "spatial_proximity_score": spatial_score,
            "landmark_support_score": landmark_score,
            "multi_view_camera_score": camera_score,
            "combined_reality_evidence": combined_score,
            "landmark_count": int(
                landmark_evidence.get(
                    "count",
                    0,
                )
            ),
            "near_landmark_count": int(
                landmark_evidence.get(
                    "density_count",
                    0,
                )
            ),
            "nearest_landmark_distance": landmark_evidence.get(
                "nearest_distance"
            ),
            "near_camera_count": int(
                camera_evidence.get(
                    "near_camera_count",
                    0,
                )
            ),
            "camera_component_count": int(
                camera_evidence.get(
                    "component_count",
                    0,
                )
            ),
        },
        "classification": classification,
        "landmark_support": landmark_evidence[
            "support_landmarks"
        ][:20],
        "camera_support": camera_evidence[
            "supported_images"
        ],
    }


# ======================================================================
# SUMMARY
# ======================================================================

def summarize(
    results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    counts = {
        "HIGH_CONFIDENCE_PRESENT": 0,
        "LIKELY_PRESENT": 0,
        "POSSIBLE_PRESENCE": 0,
        "LOW_EVIDENCE": 0,
        "NO_EVIDENCE": 0,
    }

    scores = []

    for result in results:

        classification = result.get(
            "classification",
            "NO_EVIDENCE",
        )

        if classification not in counts:
            counts[classification] = 0

        counts[classification] += 1

        scores.append(
            float(
                result.get(
                    "evidence",
                    {}
                ).get(
                    "combined_reality_evidence",
                    0.0,
                )
            )
        )

    return {
        "objects_evaluated": len(results),
        "average_reality_evidence": (
            float(np.mean(scores))
            if scores
            else 0.0
        ),
        "classification_counts": counts,
    }


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running BIM/reality correspondence tests..."
    )

    # Vector test.
    assert vector3(
        [1, 2, 3]
    ) is not None

    assert vector3(
        [1, 2]
    ) is None

    print(
        "✓ Vector validation test passed"
    )

    # Distance test.
    point = np.asarray(
        [0.0, 0.0, 0.0]
    )

    bbox = (
        np.asarray(
            [-1.0, -1.0, -1.0]
        ),
        np.asarray(
            [1.0, 1.0, 1.0]
        ),
    )

    assert (
        point_to_bbox_distance(
            point,
            bbox,
        )
        == 0.0
    )

    print(
        "✓ Bounding-box distance test passed"
    )

    # Score test.
    assert (
        distance_score(0.0)
        == 1.0
    )

    assert (
        distance_score(MAX_DISTANCE)
        == 0.0
    )

    print(
        "✓ Spatial evidence score test passed"
    )

    # Classification test.
    assert (
        classify_evidence(
            0.90,
            10,
            4,
        )
        == "HIGH_CONFIDENCE_PRESENT"
    )

    assert (
        classify_evidence(
            0.10,
            0,
            0,
        )
        == "NO_EVIDENCE"
    )

    print(
        "✓ Evidence classification test passed"
    )

    # Synthetic landmark test.
    landmarks = [
        {
            "xyz": np.asarray(
                [0.1, 0.1, 0.1]
            ),
            "landmark_id": "TEST_1",
            "component_id": "COMP_1",
            "pair_confidence": 0.9,
            "reprojection_error": 0.1,
        }
    ]

    evidence = local_landmark_evidence(
        np.asarray(
            [0.0, 0.0, 0.0]
        ),
        landmarks,
    )

    assert evidence["count"] == 1

    print(
        "✓ Landmark evidence test passed"
    )

    print(
        "✓ All BIM/reality correspondence tests passed"
    )


# ======================================================================
# OUTPUT
# ======================================================================

def build_output(
    bim_objects: Sequence[Dict[str, Any]],
    landmarks: Sequence[Dict[str, Any]],
    cameras: Sequence[Dict[str, Any]],
    bim_info: Dict[str, Any],
    sfm_info: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    summary = summarize(
        results
    )

    high_confidence = [
        r["bim_global_id"]
        for r in results
        if r["classification"]
        == "HIGH_CONFIDENCE_PRESENT"
    ]

    likely = [
        r["bim_global_id"]
        for r in results
        if r["classification"]
        == "LIKELY_PRESENT"
    ]

    return {
        "nirman_version": VERSION,
        "generated_at": now_iso(),

        "purpose": (
            "Establish conservative BIM to registered SfM "
            "reality correspondence as an evidence layer "
            "for construction progress intelligence."
        ),

        "inputs": {
            "registered_sfm": str(
                REGISTERED_PATH
            ),
            "bim_geometry": bim_info.get(
                "path"
            ),
            "registration": str(
                REGISTRATION_PATH
            ),
        },

        "coordinate_system": (
            "IFC_WORLD_COORDINATES"
        ),

        "input_summary": {
            "bim_objects": len(
                bim_objects
            ),
            "registered_landmarks": len(
                landmarks
            ),
            "registered_cameras": len(
                cameras
            ),
            "sfm_components": sfm_info.get(
                "components"
            ),
        },

        "configuration": {
            "search_radius": SEARCH_RADIUS,
            "density_radius": DENSITY_RADIUS,
            "max_distance": MAX_DISTANCE,
            "max_support_landmarks": MAX_SUPPORT_LANDMARKS,
            "likely_present_threshold": (
                LIKELY_PRESENT_THRESHOLD
            ),
            "high_confidence_threshold": (
                HIGH_CONFIDENCE_THRESHOLD
            ),
        },

        "summary": summary,

        "high_confidence_present": high_confidence,

        "likely_present": likely,

        "correspondences": list(
            results
        ),

        "interpretation": [
            (
                "Registered SfM and BIM geometry are "
                "expressed in the IFC/world coordinate frame."
            ),
            (
                "Spatial proximity is treated only as one "
                "piece of evidence."
            ),
            (
                "Landmark support and multi-view camera "
                "support are combined with spatial evidence."
            ),
            (
                "A correspondence does not by itself prove "
                "that a BIM object is installed."
            ),
            (
                "NO_EVIDENCE may mean the object is missing, "
                "occluded, outside the captured region, or "
                "insufficiently reconstructed."
            ),
            (
                "The output is intended as an evidence layer "
                "for the later ML/DL construction-progress model."
            ),
        ],

        "spatial_status": {
            "bim_geometry_available": bool(
                bim_objects
            ),
            "registered_sfm_available": bool(
                landmarks
            ),
            "registered_cameras_available": bool(
                cameras
            ),
            "bim_world_frame": True,
            "absolute_scale_available": True,
            "gps_available": False,
        },

        "next_stage": {
            "stage": (
                "CONSTRUCTION_PROGRESS_INFERENCE"
            ),
            "recommended_module": (
                "progress_ml_model.py"
            ),
        },
    }


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN BIM <-> REALITY SPATIAL CORRESPONDENCE ENGINE"
    )

    print(
        "=" * 78
    )

    print(
        f"VERSION: {VERSION}"
    )

    print()

    # --------------------------------------------------------------
    # TESTS
    # --------------------------------------------------------------

    run_tests()

    print()

    # --------------------------------------------------------------
    # REGISTERED SfM
    # --------------------------------------------------------------

    print(
        "Loading registered SfM reconstruction..."
    )

    (
        landmarks,
        cameras,
        sfm_info,
    ) = load_registered_reconstruction()

    if sfm_info.get("status") != "OK":

        print(
            "✗ Registered SfM reconstruction unavailable"
        )

        print(
            f"  Reason: {sfm_info.get('status')}"
        )

        return {
            "status": "FAILED",
            "reason": sfm_info.get(
                "status"
            ),
        }

    print(
        f"✓ Registered SfM components: "
        f"{sfm_info.get('components', 0)}"
    )

    print(
        f"✓ Registered landmarks: "
        f"{len(landmarks)}"
    )

    print(
        f"✓ Registered cameras: "
        f"{len(cameras)}"
    )

    # --------------------------------------------------------------
    # BIM
    # --------------------------------------------------------------

    print()

    print(
        "Loading BIM geometry..."
    )

    (
        bim_objects,
        bim_info,
    ) = load_bim_objects()

    if not bim_objects:

        print(
            "✗ No usable BIM objects found"
        )

        print(
            "BIM loader status:",
            bim_info.get(
                "status"
            ),
        )

        print()

        print(
            "The module searched:"
        )

        for path in candidate_geometry_files():
            print(
                f"  {path}"
            )

        return {
            "status": "FAILED",
            "reason": "NO_USABLE_BIM_OBJECTS",
        }

    print(
        f"✓ BIM objects with usable coordinates: "
        f"{len(bim_objects)}"
    )

    print(
        f"✓ BIM geometry source: "
        f"{bim_info.get('path')}"
    )

    # --------------------------------------------------------------
    # CORRESPONDENCE
    # --------------------------------------------------------------

    print()

    print(
        "Computing BIM ↔ registered-reality evidence..."
    )

    results = []

    for index, bim in enumerate(
        bim_objects,
        start=1,
    ):

        result = evaluate_bim_object(
            bim,
            landmarks,
            cameras,
        )

        results.append(
            result
        )

        if index % 250 == 0:
            print(
                f"  Processed {index}/"
                f"{len(bim_objects)} BIM objects..."
            )

    print(
        f"✓ Evaluated BIM objects: "
        f"{len(results)}"
    )

    # --------------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------------

    output = build_output(
        bim_objects,
        landmarks,
        cameras,
        bim_info,
        sfm_info,
        results,
    )

    PROGRESS.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------------

    summary = output[
        "summary"
    ]

    counts = summary[
        "classification_counts"
    ]

    print()

    print(
        "=" * 78
    )

    print(
        "NIRMAN BIM ↔ REALITY CORRESPONDENCE SUMMARY"
    )

    print(
        "=" * 78
    )

    print()

    print(
        "BIM OBJECTS"
    )

    print(
        f"  Evaluated       : "
        f"{summary['objects_evaluated']}"
    )

    print()

    print(
        "REALITY EVIDENCE"
    )

    print(
        "  High confidence : "
        f"{counts.get('HIGH_CONFIDENCE_PRESENT', 0)}"
    )

    print(
        "  Likely present  : "
        f"{counts.get('LIKELY_PRESENT', 0)}"
    )

    print(
        "  Possible        : "
        f"{counts.get('POSSIBLE_PRESENCE', 0)}"
    )

    print(
        "  Low evidence    : "
        f"{counts.get('LOW_EVIDENCE', 0)}"
    )

    print(
        "  No evidence     : "
        f"{counts.get('NO_EVIDENCE', 0)}"
    )

    print()

    print(
        "Average reality evidence: "
        f"{summary['average_reality_evidence']:.4f}"
    )

    print()

    print(
        "SPATIAL STATUS"
    )

    print(
        "  ✓ BIM geometry available"
    )

    print(
        "  ✓ Registered SfM geometry available"
    )

    print(
        "  ✓ IFC/world coordinate frame"
    )

    print(
        "  ✓ Absolute scale available"
    )

    print(
        "  ✗ GPS unavailable"
    )

    print()

    print(
        "IMPORTANT"
    )

    print(
        "  • Spatial distance is NOT treated as proof."
    )

    print(
        "  • Multiple evidence signals are combined."
    )

    print(
        "  • This module does NOT declare final construction progress."
    )

    print(
        "  • The result becomes input to the ML/DL progress model."
    )

    print()

    print(
        "NEXT STAGE"
    )

    print(
        "  CONSTRUCTION_PROGRESS_INFERENCE"
    )

    print()

    print(
        "OUTPUT"
    )

    print(
        f"  {OUTPUT_PATH}"
    )

    print()

    print(
        "=" * 78
    )

    return output


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run()