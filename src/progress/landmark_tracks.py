"""
NIRMAN — Persistent Multi-View Landmark Track Construction

Version:
    NIRMAN-TRACKS-2.0

Purpose:
    Convert relative-monocular-SfM landmark observations into
    image-aware persistent landmark tracks.

Important:
    This module does NOT perform BIM <-> SfM registration.

    It constructs tracks only inside the relative SfM coordinate
    system produced by sfm_reconstruction.py.

Pipeline:

    SfM landmarks
          |
          v
    pair observations
          |
          v
    duplicate suppression
          |
          v
    geometric compatibility
          |
          v
    image consistency
          |
          v
    Union-Find graph
          |
          v
    persistent multi-view tracks
          |
          v
    quality diagnostics

Input:
    data/processed/progress/sfm_reconstruction.json

Output:
    data/processed/progress/landmark_tracks.json
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict, Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "sfm_reconstruction.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "landmark_tracks.json"
)


# ======================================================================
# VERSION
# ======================================================================

VERSION = "NIRMAN-TRACKS-2.0"


# ======================================================================
# CONFIGURATION
# ======================================================================

# Maximum 3D distance between two observations before they are
# considered geometrically incompatible.
#
# SfM is relative and scale ambiguous, so this is intentionally
# conservative.
MAX_3D_DISTANCE = 0.12


# Pixel distance threshold when two observations refer to the
# same image.
MAX_PIXEL_DISTANCE = 35.0


# Maximum ratio between the smaller and larger local scale.
#
# This is used only when scale information exists.
MAX_SCALE_RATIO = 3.0


# Do not create very large accidental clusters.
MAX_TRACK_SIZE = 200


# A true multi-view track should normally contain at least this
# number of unique images before it is considered strong evidence.
STRONG_TRACK_MIN_IMAGES = 3


# Ignore invalid/non-finite coordinates.
REQUIRE_FINITE_3D = True


# ======================================================================
# DATA STRUCTURES
# ======================================================================

@dataclass
class Observation:
    """
    One pair-based SfM observation.

    One SfM landmark currently contains:

        image_a
        image_b
        pixel_a
        pixel_b
        xyz

    This object expands that into image-level observations.
    """

    observation_id: str

    landmark_id: str

    component_id: str

    xyz: np.ndarray

    image_a: str
    image_b: str

    pixel_a: np.ndarray
    pixel_b: np.ndarray

    confidence: float

    @property
    def images(self) -> Tuple[str, str]:
        return self.image_a, self.image_b


@dataclass
class ImageObservation:
    """
    A single landmark observation in one image.
    """

    observation_id: str

    landmark_id: str

    component_id: str

    image: str

    pixel: np.ndarray

    xyz: np.ndarray

    confidence: float


@dataclass
class Compatibility:
    """
    Result of comparing two observations.
    """

    compatible: bool

    score: float

    distance_3d: float

    shared_images: int

    pixel_distance: Optional[float]

    reason: str


# ======================================================================
# TIME
# ======================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ======================================================================
# BASIC HELPERS
# ======================================================================

def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:
        result = float(value)

        if math.isfinite(result):
            return result

    except Exception:
        pass

    return default


def safe_int(
    value: Any,
    default: int = 0,
) -> int:

    try:
        return int(value)

    except Exception:
        return default


def as_vector(
    value: Any,
    size: int,
) -> Optional[np.ndarray]:

    try:
        array = np.asarray(
            value,
            dtype=np.float64,
        ).reshape(-1)

    except Exception:
        return None

    if array.size != size:
        return None

    if REQUIRE_FINITE_3D and not np.all(
        np.isfinite(array)
    ):
        return None

    return array


def euclidean_distance(
    a: np.ndarray,
    b: np.ndarray,
) -> float:

    return float(
        np.linalg.norm(
            a - b
        )
    )


# ======================================================================
# UNION FIND
# ======================================================================

class UnionFind:
    """
    Standard disjoint-set / Union-Find structure.
    """

    def __init__(
        self,
        size: int,
    ) -> None:

        if size < 0:
            raise ValueError(
                "UnionFind size cannot be negative."
            )

        self.parent = list(
            range(size)
        )

        self.rank = [
            0
            for _ in range(size)
        ]

    def find(
        self,
        x: int,
    ) -> int:

        if x < 0 or x >= len(self.parent):
            raise IndexError(
                f"UnionFind index out of range: {x}"
            )

        if self.parent[x] != x:

            self.parent[x] = self.find(
                self.parent[x]
            )

        return self.parent[x]

    def union(
        self,
        a: int,
        b: int,
    ) -> bool:

        root_a = self.find(a)
        root_b = self.find(b)

        if root_a == root_b:
            return False

        if self.rank[root_a] < self.rank[root_b]:

            self.parent[root_a] = root_b

        elif self.rank[root_a] > self.rank[root_b]:

            self.parent[root_b] = root_a

        else:

            self.parent[root_b] = root_a

            self.rank[root_a] += 1

        return True


# ======================================================================
# LANDMARK EXTRACTION
# ======================================================================

def iter_component_landmarks(
    component: Dict[str, Any],
) -> Iterable[Dict[str, Any]]:
    """
    Yield landmark dictionaries from one SfM component.

    Preferred source:
        component["landmarks"]

    Compatibility fallback:
        nothing is yielded if landmarks are absent.
    """

    landmarks = component.get(
        "landmarks",
        [],
    )

    if not isinstance(
        landmarks,
        list,
    ):
        return

    for landmark in landmarks:

        if isinstance(
            landmark,
            dict,
        ):
            yield landmark


def extract_observations(
    sfm: Dict[str, Any],
) -> Tuple[
    List[Observation],
    Dict[str, int],
]:

    observations: List[Observation] = []

    counters = Counter()

    components = sfm.get(
        "components",
        [],
    )

    if not isinstance(
        components,
        list,
    ):
        return observations, counters

    for component in components:

        if not isinstance(
            component,
            dict,
        ):
            continue

        component_id = str(
            component.get(
                "component_id",
                "UNKNOWN_COMPONENT",
            )
        )

        for landmark in iter_component_landmarks(
            component
        ):

            counters["landmarks_seen"] += 1

            landmark_id = str(
                landmark.get(
                    "landmark_id",
                    "",
                )
            )

            xyz = as_vector(
                landmark.get("xyz"),
                3,
            )

            image_a = landmark.get(
                "source_image_a",
                landmark.get("image_a"),
            )

            image_b = landmark.get(
                "source_image_b",
                landmark.get("image_b"),
            )

            pixel_a = as_vector(
                landmark.get("pixel_a"),
                2,
            )

            pixel_b = as_vector(
                landmark.get("pixel_b"),
                2,
            )

            if not landmark_id:

                counters[
                    "rejected_missing_landmark_id"
                ] += 1

                continue

            if xyz is None:

                counters[
                    "rejected_invalid_xyz"
                ] += 1

                continue

            if not image_a or not image_b:

                counters[
                    "rejected_missing_images"
                ] += 1

                continue

            if pixel_a is None or pixel_b is None:

                counters[
                    "rejected_invalid_pixels"
                ] += 1

                continue

            confidence = safe_float(
                landmark.get(
                    "confidence",
                    0.0,
                )
            )

            observation_id = (
                f"{component_id}:{landmark_id}"
            )

            observations.append(
                Observation(
                    observation_id=observation_id,
                    landmark_id=landmark_id,
                    component_id=component_id,
                    xyz=xyz,
                    image_a=str(image_a),
                    image_b=str(image_b),
                    pixel_a=pixel_a,
                    pixel_b=pixel_b,
                    confidence=confidence,
                )
            )

            counters[
                "accepted_landmarks"
            ] += 1

    return observations, counters


# ======================================================================
# IMAGE-LEVEL EXPANSION
# ======================================================================

def expand_image_observations(
    observations: Sequence[Observation],
) -> List[ImageObservation]:

    result: List[ImageObservation] = []

    for obs in observations:

        result.append(
            ImageObservation(
                observation_id=obs.observation_id,
                landmark_id=obs.landmark_id,
                component_id=obs.component_id,
                image=obs.image_a,
                pixel=obs.pixel_a,
                xyz=obs.xyz,
                confidence=obs.confidence,
            )
        )

        result.append(
            ImageObservation(
                observation_id=obs.observation_id,
                landmark_id=obs.landmark_id,
                component_id=obs.component_id,
                image=obs.image_b,
                pixel=obs.pixel_b,
                xyz=obs.xyz,
                confidence=obs.confidence,
            )
        )

    return result


# ======================================================================
# DUPLICATE DETECTION
# ======================================================================

def landmark_signature(
    obs: Observation,
) -> Tuple:

    xyz = tuple(
        np.round(
            obs.xyz,
            5,
        )
    )

    return (
        obs.component_id,
        obs.image_a,
        obs.image_b,
        xyz,
    )


def remove_duplicate_observations(
    observations: Sequence[Observation],
) -> Tuple[
    List[Observation],
    Dict[str, int],
]:

    seen = {}

    result = []

    counters = Counter()

    for obs in observations:

        signature = landmark_signature(
            obs
        )

        existing = seen.get(
            signature
        )

        if existing is None:

            seen[
                signature
            ] = obs

            result.append(
                obs
            )

            continue

        counters[
            "duplicates_removed"
        ] += 1

        # Keep the higher-confidence observation.
        if (
            obs.confidence
            >
            existing.confidence
        ):

            index = result.index(
                existing
            )

            result[index] = obs

            seen[
                signature
            ] = obs

    counters[
        "unique_observations"
    ] = len(result)

    return result, counters


# ======================================================================
# COMPATIBILITY
# ======================================================================

def shared_images(
    a: Observation,
    b: Observation,
) -> List[str]:

    images_a = {
        a.image_a,
        a.image_b,
    }

    images_b = {
        b.image_a,
        b.image_b,
    }

    return sorted(
        images_a.intersection(
            images_b
        )
    )


def pixel_for_image(
    observation: Observation,
    image: str,
) -> Optional[np.ndarray]:

    if image == observation.image_a:
        return observation.pixel_a

    if image == observation.image_b:
        return observation.pixel_b

    return None


def landmarks_compatible(
    a: Observation,
    b: Observation,
    max_distance: float = MAX_3D_DISTANCE,
) -> Compatibility:
    """
    Decide whether two pair-landmarks may represent the same
    persistent physical feature.

    Requirements:

        1. same SfM component
        2. finite 3D coordinates
        3. sufficiently close 3D positions
        4. if an image is shared, pixel positions must also agree

    This prevents the graph from merging arbitrary nearby geometry.
    """

    if a.component_id != b.component_id:

        return Compatibility(
            compatible=False,
            score=0.0,
            distance_3d=float("inf"),
            shared_images=0,
            pixel_distance=None,
            reason="different_components",
        )

    distance = euclidean_distance(
        a.xyz,
        b.xyz,
    )

    if distance > max_distance:

        return Compatibility(
            compatible=False,
            score=0.0,
            distance_3d=distance,
            shared_images=0,
            pixel_distance=None,
            reason="3d_distance",
        )

    overlap = shared_images(
        a,
        b,
    )

    pixel_distance = None

    if overlap:

        distances = []

        for image in overlap:

            pixel_a = pixel_for_image(
                a,
                image,
            )

            pixel_b = pixel_for_image(
                b,
                image,
            )

            if pixel_a is None or pixel_b is None:
                continue

            distances.append(
                euclidean_distance(
                    pixel_a,
                    pixel_b,
                )
            )

        if distances:

            pixel_distance = float(
                min(distances)
            )

            if (
                pixel_distance
                >
                MAX_PIXEL_DISTANCE
            ):

                return Compatibility(
                    compatible=False,
                    score=0.0,
                    distance_3d=distance,
                    shared_images=len(overlap),
                    pixel_distance=pixel_distance,
                    reason="pixel_distance",
                )

    # Geometric score.
    geometry_score = max(
        0.0,
        1.0
        -
        distance
        /
        max_distance,
    )

    image_score = min(
        1.0,
        len(overlap)
        /
        2.0,
    )

    if pixel_distance is not None:

        pixel_score = max(
            0.0,
            1.0
            -
            pixel_distance
            /
            MAX_PIXEL_DISTANCE,
        )

    else:

        pixel_score = 0.5

    score = (
        0.50 * geometry_score
        +
        0.25 * image_score
        +
        0.25 * pixel_score
    )

    return Compatibility(
        compatible=True,
        score=float(score),
        distance_3d=distance,
        shared_images=len(overlap),
        pixel_distance=pixel_distance,
        reason="compatible",
    )


# ======================================================================
# SPATIAL HASH
# ======================================================================

def spatial_cell(
    xyz: np.ndarray,
    cell_size: float,
) -> Tuple[int, int, int]:

    return tuple(
        np.floor(
            xyz
            /
            cell_size
        ).astype(int)
    )


def neighbouring_cells(
    cell: Tuple[int, int, int],
) -> Iterable[Tuple[int, int, int]]:

    cx, cy, cz = cell

    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):

                yield (
                    cx + dx,
                    cy + dy,
                    cz + dz,
                )


# ======================================================================
# GRAPH CONSTRUCTION
# ======================================================================

def build_track_graph(
    observations: Sequence[Observation],
    max_distance: float = MAX_3D_DISTANCE,
) -> Tuple[
    UnionFind,
    Dict[str, Any],
]:
    """
    Build a spatially-indexed compatibility graph.

    Returns:

        union_find

        diagnostics dictionary

    The old implementation exposed a value called "scale".
    That was unsafe because the actual implementation returned a
    structured object.

    Version 2 explicitly returns diagnostics as a dictionary.
    """

    uf = UnionFind(
        len(observations)
    )

    diagnostics = {
        "candidate_pairs": 0,
        "compatible_pairs": 0,
        "rejected_distance": 0,
        "rejected_pixel": 0,
        "rejected_component": 0,
        "union_operations": 0,
    }

    if not observations:

        return uf, diagnostics

    cell_size = max(
        max_distance,
        1e-9,
    )

    grid: Dict[
        Tuple[int, int, int],
        List[int],
    ] = defaultdict(list)

    for index, obs in enumerate(
        observations
    ):

        cell = spatial_cell(
            obs.xyz,
            cell_size,
        )

        grid[cell].append(
            index
        )

    for index, obs in enumerate(
        observations
    ):

        cell = spatial_cell(
            obs.xyz,
            cell_size,
        )

        for neighbour in neighbouring_cells(
            cell
        ):

            for other_index in grid.get(
                neighbour,
                [],
            ):

                if other_index <= index:
                    continue

                diagnostics[
                    "candidate_pairs"
                ] += 1

                other = observations[
                    other_index
                ]

                compatibility = landmarks_compatible(
                    obs,
                    other,
                    max_distance,
                )

                if not compatibility.compatible:

                    if compatibility.reason == "3d_distance":
                        diagnostics[
                            "rejected_distance"
                        ] += 1

                    elif compatibility.reason == "pixel_distance":
                        diagnostics[
                            "rejected_pixel"
                        ] += 1

                    elif compatibility.reason == "different_components":
                        diagnostics[
                            "rejected_component"
                        ] += 1

                    continue

                diagnostics[
                    "compatible_pairs"
                ] += 1

                if uf.union(
                    index,
                    other_index,
                ):

                    diagnostics[
                        "union_operations"
                    ] += 1

    return uf, diagnostics


# ======================================================================
# TRACK GROUPING
# ======================================================================

def connected_components(
    uf: UnionFind,
    size: int,
) -> Dict[int, List[int]]:

    groups: Dict[
        int,
        List[int],
    ] = defaultdict(list)

    for index in range(size):

        root = uf.find(
            index
        )

        groups[root].append(
            index
        )

    return dict(
        groups
    )


# ======================================================================
# TRACK VALIDATION
# ======================================================================

def has_duplicate_image(
    observations: Sequence[Observation],
) -> bool:

    images = []

    for obs in observations:

        images.extend(
            [
                obs.image_a,
                obs.image_b,
            ]
        )

    return len(images) != len(
        set(images)
    )


def track_image_set(
    observations: Sequence[Observation],
) -> List[str]:

    images = set()

    for obs in observations:

        images.add(
            obs.image_a
        )

        images.add(
            obs.image_b
        )

    return sorted(
        images
    )


def track_centroid(
    observations: Sequence[Observation],
) -> np.ndarray:

    points = np.asarray(
        [
            obs.xyz
            for obs in observations
        ],
        dtype=np.float64,
    )

    return np.mean(
        points,
        axis=0,
    )


def track_bbox(
    observations: Sequence[Observation],
) -> Tuple[
    np.ndarray,
    np.ndarray,
]:

    points = np.asarray(
        [
            obs.xyz
            for obs in observations
        ],
        dtype=np.float64,
    )

    return (
        np.min(
            points,
            axis=0,
        ),
        np.max(
            points,
            axis=0,
        ),
    )


# ======================================================================
# TRACK QUALITY
# ======================================================================

def calculate_track_quality(
    observations: Sequence[Observation],
) -> Dict[str, Any]:

    if not observations:

        return {
            "score": 0.0,
            "geometry_consistency": 0.0,
            "image_diversity": 0.0,
            "observation_support": 0.0,
        }

    centroid = track_centroid(
        observations
    )

    distances = [
        euclidean_distance(
            obs.xyz,
            centroid,
        )
        for obs in observations
    ]

    mean_distance = (
        float(
            statistics.mean(
                distances
            )
        )
        if distances
        else 0.0
    )

    geometry_consistency = max(
        0.0,
        1.0
        -
        mean_distance
        /
        MAX_3D_DISTANCE,
    )

    images = track_image_set(
        observations
    )

    image_diversity = min(
        1.0,
        len(images)
        /
        5.0,
    )

    observation_support = min(
        1.0,
        len(observations)
        /
        5.0,
    )

    score = (
        0.50 * geometry_consistency
        +
        0.30 * image_diversity
        +
        0.20 * observation_support
    )

    return {
        "score": float(
            np.clip(
                score,
                0.0,
                1.0,
            )
        ),
        "geometry_consistency": float(
            np.clip(
                geometry_consistency,
                0.0,
                1.0,
            )
        ),
        "image_diversity": float(
            np.clip(
                image_diversity,
                0.0,
                1.0,
            )
        ),
        "observation_support": float(
            np.clip(
                observation_support,
                0.0,
                1.0,
            )
        ),
        "mean_centroid_distance": mean_distance,
    }


# ======================================================================
# TRACK SERIALIZATION
# ======================================================================

def build_track_record(
    track_id: str,
    observations: Sequence[Observation],
) -> Dict[str, Any]:

    centroid = track_centroid(
        observations
    )

    bbox_min, bbox_max = track_bbox(
        observations
    )

    images = track_image_set(
        observations
    )

    landmark_ids = sorted(
        {
            obs.landmark_id
            for obs in observations
        }
    )

    mean_confidence = (
        float(
            statistics.mean(
                [
                    obs.confidence
                    for obs in observations
                ]
            )
        )
        if observations
        else 0.0
    )

    quality = calculate_track_quality(
        observations
    )

    serialized_observations = []

    for obs in observations:

        serialized_observations.append(
            {
                "observation_id":
                    obs.observation_id,

                "landmark_id":
                    obs.landmark_id,

                "component_id":
                    obs.component_id,

                "xyz":
                    obs.xyz.tolist(),

                "image_a":
                    obs.image_a,

                "image_b":
                    obs.image_b,

                "pixel_a":
                    obs.pixel_a.tolist(),

                "pixel_b":
                    obs.pixel_b.tolist(),

                "confidence":
                    float(
                        np.clip(
                            obs.confidence,
                            0.0,
                            1.0,
                        )
                    ),
            }
        )

    return {
        "track_id":
            track_id,

        "component_id":
            observations[0].component_id
            if observations
            else "UNKNOWN",

        "landmark_ids":
            landmark_ids,

        "observations":
            serialized_observations,

        "centroid":
            centroid.tolist(),

        "bbox_min":
            bbox_min.tolist(),

        "bbox_max":
            bbox_max.tolist(),

        "observation_count":
            len(observations),

        "landmark_count":
            len(landmark_ids),

        "image_count":
            len(images),

        "images":
            images,

        "mean_confidence":
            mean_confidence,

        "quality":
            quality,

        "coordinate_system":
            "RELATIVE_MONOCULAR_SFM",

        "absolute_position":
            False,

        "absolute_scale":
            False,
    }


# ======================================================================
# TRACK CONSTRUCTION
# ======================================================================

def build_tracks(
    observations: Sequence[Observation],
    uf: UnionFind,
    max_track_size: int = MAX_TRACK_SIZE,
) -> Tuple[
    List[Dict[str, Any]],
    Dict[str, Any],
]:

    groups = connected_components(
        uf,
        len(observations),
    )

    tracks = []

    rejected_large_components = 0

    for root, indices in groups.items():

        group_observations = [
            observations[index]
            for index in indices
        ]

        if len(
            group_observations
        ) > max_track_size:

            rejected_large_components += 1

            # Instead of silently merging an enormous graph,
            # keep each observation as an independent fallback
            # track.
            for index in indices:

                single = [
                    observations[index]
                ]

                track_id = (
                    f"TRACK_{len(tracks) + 1:07d}"
                )

                tracks.append(
                    build_track_record(
                        track_id,
                        single,
                    )
                )

            continue

        track_id = (
            f"TRACK_{len(tracks) + 1:07d}"
        )

        tracks.append(
            build_track_record(
                track_id,
                group_observations,
            )
        )

    diagnostics = {
        "connected_components":
            len(groups),

        "tracks_created":
            len(tracks),

        "rejected_large_components":
            rejected_large_components,
    }

    return tracks, diagnostics


# ======================================================================
# TRACK STATISTICS
# ======================================================================

def track_statistics(
    tracks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    if not tracks:

        return {
            "minimum_observations": 0,
            "maximum_observations": 0,
            "mean_observations": 0.0,
            "tracks_with_2plus_observations": 0,
            "tracks_with_3plus_observations": 0,
            "tracks_with_5plus_observations": 0,
            "tracks_spanning_2plus_images": 0,
            "tracks_spanning_3plus_images": 0,
            "tracks_spanning_5plus_images": 0,
        }

    observation_sizes = [
        safe_int(
            track.get(
                "observation_count",
                0,
            )
        )
        for track in tracks
    ]

    image_sizes = [
        safe_int(
            track.get(
                "image_count",
                0,
            )
        )
        for track in tracks
    ]

    return {
        "minimum_observations":
            min(observation_sizes),

        "maximum_observations":
            max(observation_sizes),

        "mean_observations":
            float(
                statistics.mean(
                    observation_sizes
                )
            ),

        "tracks_with_2plus_observations":
            sum(
                size >= 2
                for size in observation_sizes
            ),

        "tracks_with_3plus_observations":
            sum(
                size >= 3
                for size in observation_sizes
            ),

        "tracks_with_5plus_observations":
            sum(
                size >= 5
                for size in observation_sizes
            ),

        "tracks_spanning_2plus_images":
            sum(
                size >= 2
                for size in image_sizes
            ),

        "tracks_spanning_3plus_images":
            sum(
                size >= 3
                for size in image_sizes
            ),

        "tracks_spanning_5plus_images":
            sum(
                size >= 5
                for size in image_sizes
            ),
    }


def size_distribution(
    tracks: Sequence[Dict[str, Any]],
) -> Dict[str, int]:

    distribution = Counter()

    for track in tracks:

        size = safe_int(
            track.get(
                "observation_count",
                0,
            )
        )

        distribution[
            str(size)
        ] += 1

    return dict(
        sorted(
            distribution.items(),
            key=lambda item: int(
                item[0]
            ),
        )
    )


# ======================================================================
# COMPONENT STATISTICS
# ======================================================================

def component_statistics(
    tracks: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    grouped: Dict[
        str,
        List[Dict[str, Any]],
    ] = defaultdict(list)

    for track in tracks:

        grouped[
            str(
                track.get(
                    "component_id",
                    "UNKNOWN",
                )
            )
        ].append(
            track
        )

    records = []

    for component_id in sorted(
        grouped
    ):

        component_tracks = grouped[
            component_id
        ]

        image_set = set()

        for track in component_tracks:

            image_set.update(
                track.get(
                    "images",
                    [],
                )
            )

        records.append(
            {
                "component_id":
                    component_id,

                "track_count":
                    len(component_tracks),

                "multi_observation_tracks":
                    sum(
                        track.get(
                            "observation_count",
                            0,
                        )
                        >= 2
                        for track
                        in component_tracks
                    ),

                "multi_image_tracks":
                    sum(
                        track.get(
                            "image_count",
                            0,
                        )
                        >= 2
                        for track
                        in component_tracks
                    ),

                "strong_tracks":
                    sum(
                        track.get(
                            "image_count",
                            0,
                        )
                        >= STRONG_TRACK_MIN_IMAGES
                        for track
                        in component_tracks
                    ),

                "images":
                    len(image_set),
            }
        )

    return records


# ======================================================================
# QUALITY SUMMARY
# ======================================================================

def quality_summary(
    tracks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    if not tracks:

        return {
            "mean_quality": 0.0,
            "strong_tracks": 0,
            "medium_tracks": 0,
            "weak_tracks": 0,
        }

    scores = [
        safe_float(
            track.get(
                "quality",
                {}
            ).get(
                "score",
                0.0,
            )
        )
        for track in tracks
    ]

    strong = sum(
        score >= 0.75
        for score in scores
    )

    medium = sum(
        0.40 <= score < 0.75
        for score in scores
    )

    weak = sum(
        score < 0.40
        for score in scores
    )

    return {
        "mean_quality":
            float(
                statistics.mean(
                    scores
                )
            ),

        "strong_tracks":
            strong,

        "medium_tracks":
            medium,

        "weak_tracks":
            weak,
    }


# ======================================================================
# TESTS
# ======================================================================

def synthetic_observation(
    observation_id: str,
    landmark_id: str,
    component_id: str,
    xyz: Sequence[float],
    image_a: str,
    image_b: str,
    pixel_a: Sequence[float],
    pixel_b: Sequence[float],
) -> Observation:

    return Observation(
        observation_id=observation_id,
        landmark_id=landmark_id,
        component_id=component_id,
        xyz=np.asarray(
            xyz,
            dtype=np.float64,
        ),
        image_a=image_a,
        image_b=image_b,
        pixel_a=np.asarray(
            pixel_a,
            dtype=np.float64,
        ),
        pixel_b=np.asarray(
            pixel_b,
            dtype=np.float64,
        ),
        confidence=0.8,
    )


def run_tests() -> None:

    print(
        "Running landmark track tests..."
    )

    # ------------------------------------------------------------
    # UnionFind test
    # ------------------------------------------------------------

    uf = UnionFind(3)

    assert uf.find(0) == 0
    assert uf.find(1) == 1

    assert uf.union(
        0,
        1,
    )

    assert (
        uf.find(0)
        ==
        uf.find(1)
    )

    assert not uf.union(
        0,
        1,
    )

    # ------------------------------------------------------------
    # Positive geometric compatibility
    # ------------------------------------------------------------

    landmark_a = synthetic_observation(
        observation_id="A",
        landmark_id="L1",
        component_id="C1",
        xyz=[
            1.0,
            2.0,
            3.0,
        ],
        image_a="image_01.jpg",
        image_b="image_02.jpg",
        pixel_a=[
            100.0,
            100.0,
        ],
        pixel_b=[
            200.0,
            200.0,
        ],
    )

    landmark_b = synthetic_observation(
        observation_id="B",
        landmark_id="L2",
        component_id="C1",
        xyz=[
            1.03,
            2.02,
            3.01,
        ],
        image_a="image_02.jpg",
        image_b="image_03.jpg",
        pixel_a=[
            202.0,
            201.0,
        ],
        pixel_b=[
            300.0,
            300.0,
        ],
    )

    compatibility = landmarks_compatible(
        landmark_a,
        landmark_b,
    )

    assert compatibility.compatible

    assert compatibility.distance_3d < MAX_3D_DISTANCE

    assert compatibility.shared_images == 1

    # ------------------------------------------------------------
    # Negative 3D test
    # ------------------------------------------------------------

    landmark_far = synthetic_observation(
        observation_id="C",
        landmark_id="L3",
        component_id="C1",
        xyz=[
            10.0,
            10.0,
            10.0,
        ],
        image_a="image_02.jpg",
        image_b="image_03.jpg",
        pixel_a=[
            202.0,
            201.0,
        ],
        pixel_b=[
            300.0,
            300.0,
        ],
    )

    far_result = landmarks_compatible(
        landmark_a,
        landmark_far,
    )

    assert not far_result.compatible

    # ------------------------------------------------------------
    # Negative pixel test
    # ------------------------------------------------------------

    landmark_pixel_far = synthetic_observation(
        observation_id="D",
        landmark_id="L4",
        component_id="C1",
        xyz=[
            1.01,
            2.01,
            3.01,
        ],
        image_a="image_02.jpg",
        image_b="image_04.jpg",
        pixel_a=[
            1000.0,
            1000.0,
        ],
        pixel_b=[
            400.0,
            400.0,
        ],
    )

    pixel_result = landmarks_compatible(
        landmark_a,
        landmark_pixel_far,
    )

    assert not pixel_result.compatible

    # ------------------------------------------------------------
    # Different component test
    # ------------------------------------------------------------

    different_component = synthetic_observation(
        observation_id="E",
        landmark_id="L5",
        component_id="C99",
        xyz=[
            1.01,
            2.01,
            3.01,
        ],
        image_a="image_02.jpg",
        image_b="image_03.jpg",
        pixel_a=[
            202.0,
            201.0,
        ],
        pixel_b=[
            300.0,
            300.0,
        ],
    )

    component_result = landmarks_compatible(
        landmark_a,
        different_component,
    )

    assert not component_result.compatible

    # ------------------------------------------------------------
    # Track graph test
    # ------------------------------------------------------------

    synthetic = [
        landmark_a,
        landmark_b,
    ]

    graph, diagnostics = build_track_graph(
        synthetic
    )

    assert isinstance(
        diagnostics,
        dict,
    )

    assert (
        diagnostics[
            "compatible_pairs"
        ]
        >= 1
    )

    assert (
        graph.find(0)
        ==
        graph.find(1)
    )

    # ------------------------------------------------------------
    # Track construction test
    # ------------------------------------------------------------

    tracks, build_diagnostics = build_tracks(
        synthetic,
        graph,
    )

    assert len(tracks) == 1

    assert (
        tracks[0][
            "observation_count"
        ]
        == 2
    )

    assert (
        tracks[0][
            "image_count"
        ]
        == 3
    )

    assert (
        len(
            tracks[0][
                "landmark_ids"
            ]
        )
        == 2
    )

    # ------------------------------------------------------------
    # Quality test
    # ------------------------------------------------------------

    quality = calculate_track_quality(
        synthetic
    )

    assert 0.0 <= quality[
        "score"
    ] <= 1.0

    # ------------------------------------------------------------
    # Duplicate test
    # ------------------------------------------------------------

    duplicate = synthetic_observation(
        observation_id="DUP",
        landmark_id="L1_DUP",
        component_id="C1",
        xyz=[
            1.0,
            2.0,
            3.0,
        ],
        image_a="image_01.jpg",
        image_b="image_02.jpg",
        pixel_a=[
            100.0,
            100.0,
        ],
        pixel_b=[
            200.0,
            200.0,
        ],
    )

    unique, duplicate_stats = (
        remove_duplicate_observations(
            [
                landmark_a,
                duplicate,
            ]
        )
    )

    assert len(unique) == 1

    assert (
        duplicate_stats[
            "duplicates_removed"
        ]
        == 1
    )

    print(
        "✓ Landmark track tests passed"
    )


# ======================================================================
# REPORT
# ======================================================================

def print_report(
    result: Dict[str, Any],
) -> None:

    summary = result.get(
        "summary",
        {},
    )

    stats = result.get(
        "track_statistics",
        {},
    )

    quality = result.get(
        "quality_summary",
        {},
    )

    graph = result.get(
        "graph_diagnostics",
        {},
    )

    print()
    print("=" * 70)
    print(
        "NIRMAN LANDMARK TRACK CONSTRUCTION"
    )
    print("=" * 70)

    print()
    print("VERSION")
    print(
        f"  {result.get('nirman_version')}"
    )

    print()
    print("INPUT")
    print(
        "  SfM landmarks:",
        summary.get(
            "sfm_landmarks",
            0,
        ),
    )

    print(
        "  Accepted observations:",
        summary.get(
            "accepted_observations",
            0,
        ),
    )

    print(
        "  Duplicate observations removed:",
        summary.get(
            "duplicate_observations_removed",
            0,
        ),
    )

    print()
    print("GRAPH")

    print(
        "  Candidate pairs:",
        graph.get(
            "candidate_pairs",
            0,
        ),
    )

    print(
        "  Compatible pairs:",
        graph.get(
            "compatible_pairs",
            0,
        ),
    )

    print(
        "  Union operations:",
        graph.get(
            "union_operations",
            0,
        ),
    )

    print()
    print("TRACKS")

    print(
        "  Persistent tracks:",
        summary.get(
            "persistent_tracks",
            0,
        ),
    )

    print(
        "  Multi-observation tracks:",
        stats.get(
            "tracks_with_2plus_observations",
            0,
        ),
    )

    print(
        "  3+ observation tracks:",
        stats.get(
            "tracks_with_3plus_observations",
            0,
        ),
    )

    print(
        "  5+ observation tracks:",
        stats.get(
            "tracks_with_5plus_observations",
            0,
        ),
    )

    print(
        "  Tracks spanning 2+ images:",
        stats.get(
            "tracks_spanning_2plus_images",
            0,
        ),
    )

    print(
        "  Tracks spanning 3+ images:",
        stats.get(
            "tracks_spanning_3plus_images",
            0,
        ),
    )

    print(
        "  Tracks spanning 5+ images:",
        stats.get(
            "tracks_spanning_5plus_images",
            0,
        ),
    )

    print(
        "  Mean observations/track:",
        f"{stats.get('mean_observations', 0.0):.3f}",
    )

    print(
        "  Maximum observations/track:",
        stats.get(
            "maximum_observations",
            0,
        ),
    )

    print()
    print("QUALITY")

    print(
        "  Mean quality:",
        f"{quality.get('mean_quality', 0.0):.3f}",
    )

    print(
        "  Strong tracks:",
        quality.get(
            "strong_tracks",
            0,
        ),
    )

    print(
        "  Medium tracks:",
        quality.get(
            "medium_tracks",
            0,
        ),
    )

    print(
        "  Weak tracks:",
        quality.get(
            "weak_tracks",
            0,
        ),
    )

    print()
    print("SPATIAL STATUS")

    print(
        "  Image geometry: AVAILABLE"
    )

    print(
        "  Relative camera pose: AVAILABLE"
    )

    print(
        "  Relative 3D structure: AVAILABLE"
    )

    print(
        "  Persistent landmark tracks: AVAILABLE"
    )

    print(
        "  GPS coordinates: UNAVAILABLE"
    )

    print(
        "  Absolute camera pose: UNAVAILABLE"
    )

    print(
        "  Absolute scale: UNAVAILABLE"
    )

    print(
        "  BIM image registration: UNAVAILABLE"
    )

    print(
        "  True BIM spatial matches: 0"
    )

    print(
        "  Coordinate system:",
        "RELATIVE_MONOCULAR_SFM",
    )

    print()
    print("IMPORTANT INTERPRETATION")

    print(
        "  • Tracks are constructed from SfM pair-landmark "
        "observations."
    )

    print(
        "  • Geometric compatibility is evaluated in the "
        "relative SfM coordinate frame."
    )

    print(
        "  • Shared-image observations additionally require "
        "pixel consistency."
    )

    print(
        "  • Tracks do NOT provide GPS."
    )

    print(
        "  • Tracks do NOT provide absolute metric scale."
    )

    print(
        "  • Tracks do NOT establish BIM ↔ image registration."
    )

    print(
        "  • No BIM object is marked installed by this module."
    )

    print()
    print("NEXT STAGE")

    print(
        "  BIM_SFM_COORDINATE_REGISTRATION"
    )

    print()
    print("OUTPUT")

    print(
        f"  {OUTPUT_PATH}"
    )

    print("=" * 70)


# ======================================================================
# MAIN PIPELINE
# ======================================================================

def run() -> Dict[str, Any]:

    print("=" * 70)
    print(
        "NIRMAN LANDMARK TRACK CONSTRUCTION ENGINE"
    )
    print("=" * 70)

    run_tests()

    print()
    print(
        "Loading SfM reconstruction..."
    )

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"SfM reconstruction not found:\n"
            f"{INPUT_PATH}"
        )

    with INPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as handle:

        sfm = json.load(
            handle
        )

    print(
        "✓ SfM reconstruction loaded"
    )

    components = sfm.get(
        "components",
        [],
    )

    sfm_landmarks = 0

    for component in components:

        if not isinstance(
            component,
            dict,
        ):
            continue

        landmarks = component.get(
            "landmarks",
            [],
        )

        if isinstance(
            landmarks,
            list,
        ):

            sfm_landmarks += len(
                landmarks
            )

    print()
    print(
        "Extracting SfM landmark observations..."
    )

    observations, extraction_stats = (
        extract_observations(
            sfm
        )
    )

    print(
        "✓ Landmarks extracted:",
        len(observations),
    )

    print()
    print(
        "Removing duplicate pair observations..."
    )

    observations, duplicate_stats = (
        remove_duplicate_observations(
            observations
        )
    )

    print(
        "✓ Unique observations:",
        len(observations),
    )

    print(
        "✓ Duplicates removed:",
        duplicate_stats.get(
            "duplicates_removed",
            0,
        ),
    )

    print()
    print(
        "Building landmark connectivity graph..."
    )

    uf, graph_diagnostics = (
        build_track_graph(
            observations
        )
    )

    print(
        "✓ Connectivity graph built"
    )

    print()
    print(
        "Building persistent tracks..."
    )

    tracks, track_diagnostics = (
        build_tracks(
            observations,
            uf,
        )
    )

    print(
        "✓ Tracks constructed:",
        len(tracks),
    )

    print()
    print(
        "Validating tracks..."
    )

    validation = validate_tracks(
        tracks
    )

    if not validation[
        "valid"
    ]:

        raise RuntimeError(
            "Track validation failed: "
            + "; ".join(
                validation[
                    "errors"
                ]
            )
        )

    print(
        "✓ Validation passed"
    )

    statistics_result = track_statistics(
        tracks
    )

    size_distribution_result = (
        size_distribution(
            tracks
        )
    )

    component_statistics_result = (
        component_statistics(
            tracks
        )
    )

    quality_result = quality_summary(
        tracks
    )

    summary = {
        "sfm_landmarks":
            sfm_landmarks,

        "accepted_observations":
            len(observations),

        "persistent_tracks":
            len(tracks),

        "duplicate_observations_removed":
            duplicate_stats.get(
                "duplicates_removed",
                0,
            ),

        "multi_observation_tracks":
            statistics_result[
                "tracks_with_2plus_observations"
            ],

        "multi_image_tracks":
            statistics_result[
                "tracks_spanning_2plus_images"
            ],

        "strong_multi_view_tracks":
            statistics_result[
                "tracks_spanning_3plus_images"
            ],
    }

    result = {
        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "purpose":
            (
                "Construction of persistent image-aware "
                "multi-view landmark tracks from relative "
                "monocular SfM."
            ),

        "project_root":
            str(PROJECT_ROOT),

        "inputs": {
            "sfm_reconstruction":
                str(INPUT_PATH),

            "coordinate_system":
                "RELATIVE_MONOCULAR_SFM",
        },

        "configuration": {
            "max_3d_distance":
                MAX_3D_DISTANCE,

            "max_pixel_distance":
                MAX_PIXEL_DISTANCE,

            "max_track_size":
                MAX_TRACK_SIZE,

            "strong_track_min_images":
                STRONG_TRACK_MIN_IMAGES,
        },

        "summary":
            summary,

        "track_statistics":
            statistics_result,

        "track_size_distribution":
            size_distribution_result,

        "quality_summary":
            quality_result,

        "graph_diagnostics":
            graph_diagnostics,

        "track_build_diagnostics":
            track_diagnostics,

        "extraction_diagnostics":
            dict(
                extraction_stats
            ),

        "duplicate_diagnostics":
            duplicate_stats,

        "validation":
            validation,

        "component_summary":
            component_statistics_result,

        "tracks":
            tracks,

        "spatial_status": {
            "image_geometry":
                True,

            "relative_camera_pose":
                True,

            "relative_3d_structure":
                True,

            "persistent_landmark_tracks":
                True,

            "gps_coordinates":
                False,

            "absolute_camera_pose":
                False,

            "absolute_scale":
                False,

            "bim_image_registration":
                False,

            "true_bim_spatial_matches":
                0,

            "coordinate_system":
                "RELATIVE_MONOCULAR_SFM",
        },

        "limitations": [
            (
                "SfM reconstruction is monocular and "
                "relative."
            ),
            (
                "Absolute metric scale is unavailable."
            ),
            (
                "GPS coordinates are unavailable."
            ),
            (
                "BIM and SfM coordinate frames are not "
                "registered."
            ),
            (
                "Track construction does not prove BIM "
                "installation."
            ),
            (
                "BIM ↔ image coordinate transformation "
                "is still required."
            ),
        ],

        "next_stage": {
            "name":
                "BIM_SFM_COORDINATE_REGISTRATION",

            "required_inputs": [
                "IFC world-coordinate geometry",
                "relative SfM cameras",
                "persistent SfM landmark tracks",
            ],

            "goal":
                (
                    "Estimate a robust transformation between "
                    "the relative SfM coordinate frame and the "
                    "BIM world-coordinate frame."
                ),
        },
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            result,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        "✓ Output written"
    )

    print_report(
        result
    )

    return result


# ======================================================================
# VALIDATION
# ======================================================================

def validate_tracks(
    tracks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    errors = []

    checked = 0

    for track in tracks:

        checked += 1

        if not track.get(
            "track_id"
        ):

            errors.append(
                "Track missing track_id."
            )

            continue

        observations = track.get(
            "observations",
            [],
        )

        if not isinstance(
            observations,
            list,
        ):

            errors.append(
                f"{track.get('track_id')}: "
                "observations is not a list."
            )

            continue

        if not observations:

            errors.append(
                f"{track.get('track_id')}: "
                "empty track."
            )

            continue

        images = set()

        for observation in observations:

            image_a = observation.get(
                "image_a"
            )

            image_b = observation.get(
                "image_b"
            )

            if not image_a or not image_b:

                errors.append(
                    f"{track.get('track_id')}: "
                    "observation missing images."
                )

                continue

            images.add(
                image_a
            )

            images.add(
                image_b
            )

            xyz = as_vector(
                observation.get(
                    "xyz"
                ),
                3,
            )

            if xyz is None:

                errors.append(
                    f"{track.get('track_id')}: "
                    "invalid XYZ."
                )

        reported_image_count = safe_int(
            track.get(
                "image_count",
                0,
            )
        )

        if reported_image_count != len(
            images
        ):

            errors.append(
                f"{track.get('track_id')}: "
                "image_count mismatch."
            )

    return {
        "valid":
            len(errors) == 0,

        "tracks_checked":
            checked,

        "errors":
            errors[:100],

        "error_count":
            len(errors),
    }


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run()