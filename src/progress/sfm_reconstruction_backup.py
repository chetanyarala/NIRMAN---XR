"""
NIRMAN STRUCTURE-FROM-MOTION RECONSTRUCTION ENGINE

Purpose
-------
Build a relative image-space reconstruction from the geometrically verified
image pairs produced by feature_matching.py.

Important:
    This does NOT claim absolute GPS coordinates.
    This does NOT claim BIM-to-image registration.
    The reconstruction is scale-ambiguous until it is aligned to a known
    coordinate system.

Pipeline
--------
feature_matching.json
        |
        v
verified image pairs
        |
        v
SIFT re-matching
        |
        v
fundamental matrix
        |
        v
essential matrix
        |
        v
relative camera pose
        |
        v
triangulation
        |
        v
relative 3D reconstruction
        |
        v
sfm_reconstruction.json
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# ================================================================
# PATHS
# ================================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
    )
)

IMAGE_ROOT = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "construction",
    "ConRebSeg-main",
    "image_with_captions",
    "UAVdata",
)

FEATURE_MATCHING_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "progress",
    "feature_matching.json",
)

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "progress",
    "sfm_reconstruction.json",
)


# ================================================================
# CONFIGURATION
# ================================================================

MAX_FEATURES = 1800

LOWE_RATIO = 0.75

MIN_GOOD_MATCHES = 30

MIN_FUNDAMENTAL_INLIERS = 20

MIN_INLIER_RATIO = 0.25

RANSAC_THRESHOLD = 1.5

MIN_POSE_INLIERS = 15

MIN_TRIANGULATED_POINTS = 10

MAX_TRIANGULATED_POINTS_PER_PAIR = 500

MAX_IMAGES_PER_COMPONENT = 350

MIN_CAMERA_BASELINE = 1e-5

# Camera intrinsic approximation.
#
# The UAV images do not contain EXIF camera calibration in the current
# dataset, so we estimate a reasonable pinhole matrix from image dimensions.
#
# This is suitable for RELATIVE reconstruction only.
FOCAL_LENGTH_FACTOR = 1.20


# ================================================================
# DATA STRUCTURES
# ================================================================

@dataclass
class PairGeometry:
    image_a: str
    image_b: str

    good_matches: int
    stored_inliers: int

    keypoints_a: int
    keypoints_b: int

    points_a: np.ndarray
    points_b: np.ndarray

    fundamental_matrix: Optional[np.ndarray]

    essential_matrix: Optional[np.ndarray]

    rotation: Optional[np.ndarray]

    translation: Optional[np.ndarray]

    pose_inliers: int

    triangulated_points: int

    # Actual triangulated 3D points.
    # Shape: (3, N)
    points_3d: np.ndarray

    # Pixel observations corresponding to points_3d.
    # Shape: (N, 2)
    observations_a: np.ndarray
    observations_b: np.ndarray

    confidence: float


# ================================================================
# BASIC HELPERS
# ================================================================

def now_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def image_path(filename: str) -> str:
    return os.path.join(
        IMAGE_ROOT,
        filename,
    )


def normalize_image_name(value: Any) -> Optional[str]:
    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    return os.path.basename(text)


# ================================================================
# IMAGE DISCOVERY
# ================================================================

def discover_images() -> List[str]:
    if not os.path.isdir(IMAGE_ROOT):
        raise FileNotFoundError(
            f"Image directory does not exist:\n{IMAGE_ROOT}"
        )

    files = []

    for name in os.listdir(IMAGE_ROOT):

        lower = name.lower()

        if not lower.endswith(
            (".jpg", ".jpeg", ".png", ".JPG".lower())
        ):
            continue

        files.append(name)

    def numeric_key(name: str):
        stem = os.path.splitext(name)[0]

        try:
            return (0, int(stem))
        except Exception:
            return (1, stem)

    files.sort(key=numeric_key)

    return files


# ================================================================
# LOAD FEATURE MATCHING
# ================================================================

def load_feature_matching() -> Dict[str, Any]:

    if not os.path.isfile(
        FEATURE_MATCHING_PATH
    ):
        raise FileNotFoundError(
            "feature_matching.json not found:\n"
            + FEATURE_MATCHING_PATH
        )

    with open(
        FEATURE_MATCHING_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(
            "feature_matching.json root must be a JSON object."
        )

    return data


# ================================================================
# VERIFIED PAIRS
# ================================================================

def get_verified_pairs(
    data: Dict[str, Any]
) -> List[Dict[str, Any]]:

    pairs = data.get(
        "verified_pairs",
        []
    )

    if not isinstance(
        pairs,
        list,
    ):
        raise ValueError(
            "'verified_pairs' must be a list."
        )

    valid = []

    for pair in pairs:

        if not isinstance(
            pair,
            dict,
        ):
            continue

        image_a = normalize_image_name(
            pair.get("image_a")
        )

        image_b = normalize_image_name(
            pair.get("image_b")
        )

        if not image_a or not image_b:
            continue

        if image_a == image_b:
            continue

        if not pair.get(
            "geometry_available",
            False,
        ):
            continue

        good_matches = safe_int(
            pair.get(
                "good_matches",
                0,
            )
        )

        inliers = safe_int(
            pair.get(
                "inliers",
                pair.get(
                    "fundamental_inliers",
                    0,
                ),
            )
        )

        ratio = safe_float(
            pair.get(
                "inlier_ratio",
                0.0,
            )
        )

        if good_matches < MIN_GOOD_MATCHES:
            continue

        if inliers < MIN_FUNDAMENTAL_INLIERS:
            continue

        if ratio < MIN_INLIER_RATIO:
            continue

        record = dict(pair)

        record["image_a"] = image_a
        record["image_b"] = image_b

        valid.append(record)

    return valid


# ================================================================
# GRAPH
# ================================================================

def build_image_graph(
    pairs: List[Dict[str, Any]]
) -> Dict[str, List[Tuple[str, Dict[str, Any]]]]:

    graph = defaultdict(list)

    for pair in pairs:

        a = pair["image_a"]
        b = pair["image_b"]

        graph[a].append(
            (b, pair)
        )

        graph[b].append(
            (a, pair)
        )

    return dict(graph)


def connected_components(
    graph: Dict[str, List[Tuple[str, Dict[str, Any]]]]
) -> List[List[str]]:

    visited = set()

    components = []

    for start in sorted(graph.keys()):

        if start in visited:
            continue

        queue = deque([start])

        visited.add(start)

        component = []

        while queue:

            node = queue.popleft()

            component.append(node)

            for neighbour, _ in graph.get(
                node,
                [],
            ):

                if neighbour in visited:
                    continue

                visited.add(
                    neighbour
                )

                queue.append(
                    neighbour
                )

        components.append(
            sorted(component)
        )

    components.sort(
        key=len,
        reverse=True,
    )

    return components


# ================================================================
# SIFT
# ================================================================

def create_sift():

    return cv2.SIFT_create(
        nfeatures=MAX_FEATURES
    )


def load_gray(
    filename: str
) -> Optional[np.ndarray]:

    path = image_path(
        filename
    )

    if not os.path.isfile(path):
        return None

    image = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE,
    )

    return image


def extract_features(
    filename: str,
    sift,
) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:

    image = load_gray(
        filename
    )

    if image is None:
        return [], None

    keypoints, descriptors = sift.detectAndCompute(
        image,
        None,
    )

    if descriptors is None:
        return keypoints, None

    return keypoints, descriptors


# ================================================================
# MATCHING
# ================================================================

def match_descriptors(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
) -> List[cv2.DMatch]:

    if descriptors_a is None:
        return []

    if descriptors_b is None:
        return []

    if len(descriptors_a) == 0:
        return []

    if len(descriptors_b) == 0:
        return []

    matcher = cv2.BFMatcher(
        cv2.NORM_L2,
        crossCheck=False,
    )

    knn = matcher.knnMatch(
        descriptors_a,
        descriptors_b,
        k=2,
    )

    good = []

    for item in knn:

        if len(item) < 2:
            continue

        first, second = item

        if first.distance < LOWE_RATIO * second.distance:

            good.append(first)

    return good


def matched_points(
    keypoints_a,
    keypoints_b,
    matches,
) -> Tuple[np.ndarray, np.ndarray]:

    points_a = np.float32(
        [
            keypoints_a[m.queryIdx].pt
            for m in matches
        ]
    )

    points_b = np.float32(
        [
            keypoints_b[m.trainIdx].pt
            for m in matches
        ]
    )

    return points_a, points_b


# ================================================================
# CAMERA MATRIX
# ================================================================

def camera_matrix(
    width: int,
    height: int,
) -> np.ndarray:

    focal = max(
        width,
        height,
    ) * FOCAL_LENGTH_FACTOR

    cx = width / 2.0
    cy = height / 2.0

    return np.array(
        [
            [focal, 0.0, cx],
            [0.0, focal, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


# ================================================================
# FUNDAMENTAL / ESSENTIAL / POSE
# ================================================================

def recover_pair_geometry(
    image_a: str,
    image_b: str,
    keypoints_a,
    descriptors_a,
    keypoints_b,
    descriptors_b,
    stored_pair: Dict[str, Any],
) -> Optional[PairGeometry]:

    matches = match_descriptors(
        descriptors_a,
        descriptors_b,
    )

    if len(matches) < MIN_GOOD_MATCHES:
        return None

    points_a, points_b = matched_points(
        keypoints_a,
        keypoints_b,
        matches,
    )

    fundamental, mask = cv2.findFundamentalMat(
        points_a,
        points_b,
        cv2.FM_RANSAC,
        RANSAC_THRESHOLD,
        0.999,
    )

    if fundamental is None:
        return None

    if mask is None:
        return None

    mask = mask.ravel().astype(bool)

    if mask.sum() < MIN_FUNDAMENTAL_INLIERS:
        return None

    points_a_in = points_a[mask]
    points_b_in = points_b[mask]

    image = load_gray(
        image_a
    )

    if image is None:
        return None

    height, width = image.shape[:2]

    K = camera_matrix(
        width,
        height,
    )

    # Essential matrix from fundamental matrix.
    essential = (
        K.T
        @ fundamental
        @ K
    )

    # Enforce rank-2 numerical structure.
    try:

        U, S, Vt = np.linalg.svd(
            essential
        )

        S[2] = 0.0

        essential = (
            U
            @ np.diag(S)
            @ Vt
        )

    except np.linalg.LinAlgError:
        return None

    try:

        pose_inliers, rotation, translation, pose_mask = cv2.recoverPose(
            essential,
            points_a_in,
            points_b_in,
            K,
        )

    except cv2.error:
        return None

    if pose_mask is None:
        return None

    pose_mask = pose_mask.ravel().astype(bool)

    pose_count = int(
        pose_mask.sum()
    )

    if pose_count < MIN_POSE_INLIERS:
        return None

    # OpenCV may return translation as (3, 1).
    # Normalize it explicitly to a true 3-vector.
    translation = np.asarray(
        translation,
        dtype=np.float64,
    ).reshape(3)

    translation_norm = float(
        np.linalg.norm(
            translation
        )
    )

    if not math.isfinite(
        translation_norm
    ):
        return None

    if translation_norm < MIN_CAMERA_BASELINE:
        return None

    # Normalize translation because monocular SfM has arbitrary scale.
    translation = (
        translation
        / translation_norm
    )

    # Projection matrices.
    P1 = K @ np.hstack(
        [
            np.eye(
                3,
                dtype=np.float64,
            ),
            np.zeros(
                (3, 1),
                dtype=np.float64,
            ),
        ]
    )

    P2 = K @ np.hstack(
        [
            rotation,
            translation,
        ]
    )

    try:

        homogeneous = cv2.triangulatePoints(
            P1,
            P2,
            points_a_in.T,
            points_b_in.T,
        )

    except cv2.error:
        return None

    if homogeneous.shape[1] == 0:
        return None

    W = homogeneous[3]

    valid_w = np.abs(W) > 1e-8

    if not np.any(valid_w):
        return None

    points_3d = (
        homogeneous[:3, valid_w]
        / W[valid_w]
    )

    finite = np.all(
        np.isfinite(points_3d),
        axis=0,
    )

    points_3d = points_3d[
        :,
        finite,
    ]

    if points_3d.shape[1] < MIN_TRIANGULATED_POINTS:
        return None

    # ============================================================
    # CHEIRALITY CHECK
    # ============================================================

    z1 = points_3d[2]

    points_camera2 = (
        rotation @ points_3d
        + translation.reshape(3, 1)
    )

    z2 = points_camera2[2]

    positive_depth = (
        (z1 > 0)
        & (z2 > 0)
        & np.all(
            np.isfinite(points_3d),
            axis=0,
        )
    )

    triangulated_count = int(
        positive_depth.sum()
    )

    if triangulated_count < MIN_TRIANGULATED_POINTS:
        return None

    # Keep only geometrically valid points.
    points_3d = points_3d[
        :,
        positive_depth,
    ]

    points_a_in = points_a_in[
        positive_depth
    ]

    points_b_in = points_b_in[
        positive_depth
    ]

    if points_3d.shape[1] < MIN_TRIANGULATED_POINTS:
        return None

    stored_inliers = safe_int(
        stored_pair.get(
            "inliers",
            stored_pair.get(
                "fundamental_inliers",
                0,
            ),
        )
    )

    stored_good = safe_int(
        stored_pair.get(
            "good_matches",
            0,
        )
    )

    observed_ratio = (
        float(pose_count)
        / max(
            len(matches),
            1,
        )
    )

    stored_ratio = safe_float(
        stored_pair.get(
            "inlier_ratio",
            0.0,
        )
    )

    confidence = (
        0.35 * min(
            observed_ratio,
            1.0,
        )
        +
        0.25 * min(
            stored_ratio,
            1.0,
        )
        +
        0.20 * min(
            pose_count / 200.0,
            1.0,
        )
        +
        0.20 * min(
            triangulated_count / 200.0,
            1.0,
        )
    )

    return PairGeometry(
        image_a=image_a,
        image_b=image_b,
        good_matches=len(matches),
        stored_inliers=stored_inliers,
        keypoints_a=len(keypoints_a),
        keypoints_b=len(keypoints_b),
        points_a=points_a_in,
        points_b=points_b_in,
        fundamental_matrix=fundamental,
        essential_matrix=essential,
        rotation=rotation,
        translation=translation,
        pose_inliers=pose_count,
        triangulated_points=min(
            triangulated_count,
            MAX_TRIANGULATED_POINTS_PER_PAIR,
        ),

        points_3d=points_3d[
            :,
            :MAX_TRIANGULATED_POINTS_PER_PAIR,
        ],

        observations_a=points_a_in[
            :MAX_TRIANGULATED_POINTS_PER_PAIR
        ],

        observations_b=points_b_in[
            :MAX_TRIANGULATED_POINTS_PER_PAIR
        ],

        confidence=float(
            np.clip(
                confidence,
                0.0,
                1.0,
            )
        ),
    )


# ================================================================
# CAMERA GRAPH / POSES
# ================================================================

def choose_component_edges(
    component: List[str],
    pair_lookup: Dict[
        Tuple[str, str],
        PairGeometry,
    ],
) -> List[PairGeometry]:

    selected = []

    component_set = set(
        component
    )

    candidates = []

    for (a, b), geometry in pair_lookup.items():

        if a not in component_set:
            continue

        if b not in component_set:
            continue

        candidates.append(
            geometry
        )

    # Strongest geometry first.
    candidates.sort(
        key=lambda x: (
            x.confidence,
            x.pose_inliers,
            x.triangulated_points,
        ),
        reverse=True,
    )

    # Maximum spanning-tree style selection.
    parent = {
        node: node
        for node in component
    }

    rank = {
        node: 0
        for node in component
    }

    def find(x):

        while parent[x] != x:

            parent[x] = parent[
                parent[x]
            ]

            x = parent[x]

        return x

    def union(a, b):

        ra = find(a)
        rb = find(b)

        if ra == rb:
            return False

        if rank[ra] < rank[rb]:

            parent[ra] = rb

        elif rank[ra] > rank[rb]:

            parent[rb] = ra

        else:

            parent[rb] = ra
            rank[ra] += 1

        return True

    for geometry in candidates:

        if union(
            geometry.image_a,
            geometry.image_b,
        ):

            selected.append(
                geometry
            )

        if len(selected) >= len(component) - 1:
            break

    return selected


def reconstruct_component(
    component: List[str],
    edges: List[PairGeometry],
) -> Dict[str, Any]:

    if not component:
        return {
            "image_count": 0,
            "camera_count": 0,
            "edge_count": 0,
            "cameras": {},
            "edges": [],
            "status": "EMPTY",
        }

    # Choose root with highest graph degree.
    degree = Counter()

    for edge in edges:

        degree[
            edge.image_a
        ] += 1

        degree[
            edge.image_b
        ] += 1

    root = max(
        component,
        key=lambda x: degree[x],
    )

    adjacency = defaultdict(list)

    for edge in edges:

        adjacency[
            edge.image_a
        ].append(
            edge
        )

        adjacency[
            edge.image_b
        ].append(
            edge
        )

    # Pose convention:
    #
    # X_camera = R X_world + t
    #
    # Root camera:
    # R = I
    # t = 0
    poses = {
        root: {
            "rotation": np.eye(
                3,
                dtype=np.float64,
            ),
            "translation": np.zeros(
                3,
                dtype=np.float64,
            ),
        }
    }

    queue = deque([root])

    used_edges = set()

    while queue:

        current = queue.popleft()

        current_R = poses[
            current
        ]["rotation"]

        current_t = poses[
            current
        ]["translation"]

        for edge in adjacency[
            current
        ]:

            edge_key = (
                edge.image_a,
                edge.image_b,
            )

            reverse_key = (
                edge.image_b,
                edge.image_a,
            )

            if (
                edge_key in used_edges
                or reverse_key in used_edges
            ):
                continue

            if current == edge.image_a:

                neighbour = edge.image_b

                R_rel = edge.rotation
                t_rel = edge.translation

            else:

                neighbour = edge.image_a

                R_rel = edge.rotation.T

                t_rel = -(
                    edge.rotation.T
                    @ edge.translation
                )

            if neighbour in poses:
                continue

            # Composition:
            #
            # X_b = R_rel X_a + t_rel
            #
            # X_a = R_a X_w + t_a
            #
            # therefore:
            #
            # X_b = R_rel R_a X_w
            #       + R_rel t_a + t_rel

            R_new = (
                R_rel
                @ current_R
            )

            t_new = (
                R_rel
                @ current_t
                + t_rel
            )

            poses[
                neighbour
            ] = {
                "rotation": R_new,
                "translation": t_new,
            }

            used_edges.add(
                edge_key
            )

            queue.append(
                neighbour
            )

    camera_records = {}

    for image_name in component:

        if image_name not in poses:
            continue

        pose = poses[
            image_name
        ]

        R = np.asarray(
            pose[
                "rotation"
            ],
            dtype=np.float64,
        ).reshape(3, 3)

        t = np.asarray(
            pose[
                "translation"
            ],
            dtype=np.float64,
        ).reshape(3)

        camera_center = -(
            R.T @ t
        ).reshape(3)

        camera_records[
            image_name
        ] = {
            "image": image_name,
            "rotation": R.tolist(),
            "translation": t.tolist(),
            "camera_center": camera_center.tolist(),
            "coordinate_system": "RELATIVE_MONOCULAR_SFM",
            "absolute_scale": False,
            "absolute_position": False,
        }

    # ============================================================
    # PERSISTENT RELATIVE 3D LANDMARKS
    # ============================================================

    landmarks = []
    landmark_id = 0

    for edge in edges:

        if edge.points_3d is None:
            continue

        if edge.points_3d.size == 0:
            continue

        if edge.image_a not in poses:
            continue

        pose_a = poses[
            edge.image_a
        ]

        R_a = np.asarray(
            pose_a["rotation"],
            dtype=np.float64,
        ).reshape(3, 3)

        t_a = np.asarray(
            pose_a["translation"],
            dtype=np.float64,
        ).reshape(3)

        points = np.asarray(
            edge.points_3d,
            dtype=np.float64,
        )

        if points.ndim != 2:
            continue

        if points.shape[0] != 3:
            continue

        # Pair triangulation is expressed in camera-A coordinates:
        #
        # X_camera = R X_world + t
        #
        # Therefore:
        #
        # X_world = R^T (X_camera - t)

        points_world = (
            R_a.T
            @ (
                points
                - t_a.reshape(3, 1)
            )
        )

        count = min(
            points_world.shape[1],
            len(edge.observations_a),
            len(edge.observations_b),
            MAX_TRIANGULATED_POINTS_PER_PAIR,
        )

        for index in range(count):

            xyz = points_world[
                :,
                index
            ]

            if not np.all(
                np.isfinite(xyz)
            ):
                continue

            landmark_id += 1

            landmarks.append(
                {
                    "landmark_id":
                        f"L{landmark_id:07d}",

                    "xyz":
                        xyz.tolist(),

                    "source_image_a":
                        edge.image_a,

                    "source_image_b":
                        edge.image_b,

                    "pixel_a":
                        np.asarray(
                            edge.observations_a[index],
                            dtype=np.float64,
                        ).tolist(),

                    "pixel_b":
                        np.asarray(
                            edge.observations_b[index],
                            dtype=np.float64,
                        ).tolist(),

                    "confidence":
                        float(
                            np.clip(
                                edge.confidence,
                                0.0,
                                1.0,
                            )
                        ),

                    "coordinate_system":
                        "RELATIVE_MONOCULAR_SFM",

                    "absolute_position":
                        False,

                    "absolute_scale":
                        False,
                }
            )

    edge_records = []

    for edge in edges:

        edge_records.append(
            {
                "image_a": edge.image_a,
                "image_b": edge.image_b,
                "good_matches": edge.good_matches,
                "stored_inliers": edge.stored_inliers,
                "pose_inliers": edge.pose_inliers,
                "triangulated_points": edge.triangulated_points,
                "confidence": edge.confidence,
            }
        )

    return {
        "image_count": len(component),
        "camera_count": len(camera_records),
        "edge_count": len(edge_records),

        "landmark_count":
            len(landmarks),

        "landmarks":
            landmarks,

        "root_image": root,
        "cameras": camera_records,
        "edges": edge_records,
        "status": (
            "RECONSTRUCTED"
            if len(camera_records) >= 2
            else "INSUFFICIENT_CAMERA_POSES"
        ),
    }


# ================================================================
# TESTS
# ================================================================

def run_tests():

    print(
        "Running SfM reconstruction tests..."
    )

    # Camera matrix.
    K = camera_matrix(
        960,
        540,
    )

    assert K.shape == (
        3,
        3,
    )

    assert K[2, 2] == 1.0

    # Graph.
    graph = build_image_graph(
        [
            {
                "image_a": "1.jpg",
                "image_b": "2.jpg",
            },
            {
                "image_a": "2.jpg",
                "image_b": "3.jpg",
            },
        ]
    )

    components = connected_components(
        graph
    )

    assert len(components) == 1

    assert len(
        components[0]
    ) == 3

    # Pair normalization.
    pairs = get_verified_pairs(
        {
            "verified_pairs": [
                {
                    "image_a": "1.jpg",
                    "image_b": "2.jpg",
                    "good_matches": 100,
                    "inliers": 80,
                    "inlier_ratio": 0.80,
                    "geometry_available": True,
                }
            ]
        }
    )

    assert len(pairs) == 1

    assert pairs[0][
        "image_a"
    ] == "1.jpg"

    print(
        "✓ SfM reconstruction tests passed"
    )


# ================================================================
# PROCESS ONE PAIR
# ================================================================

def process_pair(
    pair: Dict[str, Any],
    sift,
    feature_cache,
) -> Optional[PairGeometry]:

    image_a = pair[
        "image_a"
    ]

    image_b = pair[
        "image_b"
    ]

    if image_a not in feature_cache:

        feature_cache[
            image_a
        ] = extract_features(
            image_a,
            sift,
        )

    if image_b not in feature_cache:

        feature_cache[
            image_b
        ] = extract_features(
            image_b,
            sift,
        )

    keypoints_a, descriptors_a = feature_cache[
        image_a
    ]

    keypoints_b, descriptors_b = feature_cache[
        image_b
    ]

    return recover_pair_geometry(
        image_a,
        image_b,
        keypoints_a,
        descriptors_a,
        keypoints_b,
        descriptors_b,
        pair,
    )


# ================================================================
# MAIN RECONSTRUCTION
# ================================================================

def reconstruct(
    data: Dict[str, Any]
) -> Dict[str, Any]:

    verified_pairs = get_verified_pairs(
        data
    )

    graph = build_image_graph(
        verified_pairs
    )

    components = connected_components(
        graph
    )

    # Prevent a pathological component from creating excessive memory
    # requirements. The current dataset's largest component is 334 images,
    # which is within this limit.
    components = [
        component[
            :MAX_IMAGES_PER_COMPONENT
        ]
        for component in components
    ]

    sift = create_sift()

    feature_cache = {}

    pair_geometries = []

    pair_failures = []

    total = len(
        verified_pairs
    )

    print()
    print(
        "Reconstructing verified image pairs..."
    )

    for index, pair in enumerate(
        verified_pairs,
        1,
    ):

        try:

            geometry = process_pair(
                pair,
                sift,
                feature_cache,
            )

            if geometry is None:

                pair_failures.append(
                    {
                        "image_a": pair[
                            "image_a"
                        ],
                        "image_b": pair[
                            "image_b"
                        ],
                        "reason": "POSE_OR_TRIANGULATION_FAILED",
                    }
                )

            else:

                pair_geometries.append(
                    geometry
                )

        except Exception as exc:

            pair_failures.append(
                {
                    "image_a": pair[
                        "image_a"
                    ],
                    "image_b": pair[
                        "image_b"
                    ],
                    "reason": (
                        type(exc).__name__
                        + ": "
                        + str(exc)
                    ),
                }
            )

        if (
            index <= 5
            or index % 250 == 0
            or index == total
        ):

            print(
                f"  Processed: "
                f"{index}/{total}"
            )

    pair_lookup = {}

    for geometry in pair_geometries:

        pair_lookup[
            (
                geometry.image_a,
                geometry.image_b,
            )
        ] = geometry

    reconstructed_components = []

    print()
    print(
        "Building relative camera reconstructions..."
    )

    for index, component in enumerate(
        components,
        1,
    ):

        usable_edges = choose_component_edges(
            component,
            pair_lookup,
        )

        reconstruction = reconstruct_component(
            component,
            usable_edges,
        )

        reconstruction[
            "component_id"
        ] = (
            f"GEOMETRY_COMPONENT_{index:04d}"
        )

        reconstructed_components.append(
            reconstruction
        )

    reconstructed_camera_count = sum(
        component[
            "camera_count"
        ]
        for component in reconstructed_components
    )

    successful_edges = sum(
        component[
            "edge_count"
        ]
        for component in reconstructed_components
    )

    triangulated_total = sum(
        edge[
            "triangulated_points"
        ]
        for component in reconstructed_components
        for edge in component[
            "edges"
        ]
    )

    persistent_landmark_total = sum(
        component.get(
            "landmark_count",
            0,
        )
        for component in reconstructed_components
    )

    pose_success_rate = (
        successful_edges
        / max(
            len(verified_pairs),
            1,
        )
    )

    result = {

        "nirman_version":
            "NIRMAN-SFM-1.1",

        "generated_at":
            now_iso(),

        "purpose":
            (
                "Relative monocular structure-from-motion "
                "reconstruction from geometrically verified "
                "UAV image pairs."
            ),

        "project_root":
            PROJECT_ROOT,

        "inputs": {
            "feature_matching":
                FEATURE_MATCHING_PATH,

            "image_root":
                IMAGE_ROOT,
        },

        "configuration": {

            "max_features":
                MAX_FEATURES,

            "lowe_ratio":
                LOWE_RATIO,

            "ransac_threshold":
                RANSAC_THRESHOLD,

            "min_good_matches":
                MIN_GOOD_MATCHES,

            "min_fundamental_inliers":
                MIN_FUNDAMENTAL_INLIERS,

            "min_inlier_ratio":
                MIN_INLIER_RATIO,

            "min_pose_inliers":
                MIN_POSE_INLIERS,

            "focal_length_factor":
                FOCAL_LENGTH_FACTOR,
        },

        "image_summary": {

            "images_discovered":
                len(
                    discover_images()
                ),

            "images_with_features":
                len(
                    feature_cache
                ),

            "feature_dimension":
                128,

            "feature_type":
                "SIFT",
        },

        "input_geometry": {

            "verified_pairs":
                len(
                    verified_pairs
                ),

            "candidate_components":
                len(
                    components
                ),
        },

        "reconstruction_summary": {

            "pair_pose_success":
                successful_edges,

            "pair_pose_attempted":
                len(
                    verified_pairs
                ),

            "pair_pose_success_rate":
                pose_success_rate,

            "reconstructed_cameras":
                reconstructed_camera_count,

            "triangulated_point_observations":
                triangulated_total,

            "persistent_3d_landmarks":
                persistent_landmark_total,

            "reconstructed_components":
                len(
                    reconstructed_components
                ),
        },

        "components":
            reconstructed_components,

        "failed_pairs":
            pair_failures[
                :1000
            ],

        "spatial_status": {

            "image_to_image_geometry":
                "AVAILABLE",

            "relative_camera_pose":
                (
                    "AVAILABLE"
                    if reconstructed_camera_count > 1
                    else "UNAVAILABLE"
                ),

            "relative_3d_structure":
                (
                    "AVAILABLE"
                    if triangulated_total > 0
                    else "UNAVAILABLE"
                ),

            "persistent_3d_landmarks":
                (
                    "AVAILABLE"
                    if persistent_landmark_total > 0
                    else "UNAVAILABLE"
                ),

            "gps_coordinates":
                "UNAVAILABLE",

            "absolute_camera_pose":
                "UNAVAILABLE",

            "absolute_scale":
                "UNAVAILABLE",

            "bim_to_image_geometry":
                "UNAVAILABLE",

            "true_bim_spatial_matches":
                0,
        },

        "limitations": [

            (
                "The UAV images do not contain camera GPS/pose "
                "metadata in the current dataset."
            ),

            (
                "Camera intrinsics are approximated because "
                "calibration data is unavailable."
            ),

            (
                "Monocular SfM has arbitrary global scale."
            ),

            (
                "Relative camera reconstruction does not "
                "automatically establish BIM coordinates."
            ),

            (
                "No BIM object is marked spatially matched "
                "by this module."
            ),

            (
                "The reconstruction is relative to each connected "
                "image component."
            ),
        ],

        "next_stage": {

            "required_for_bim_registration":
                [
                    "BIM geometric extraction",
                    "camera model alignment",
                    "3D coordinate registration",
                    "scale estimation",
                    "coordinate-frame alignment",
                ],

            "recommended_method":
                (
                    "Register reconstructed 3D structure "
                    "to BIM geometry using identifiable "
                    "architectural control features."
                ),
        },

    }

    return result


# ================================================================
# VALIDATION
# ================================================================

def validate_result(
    result: Dict[str, Any]
):

    assert isinstance(
        result,
        dict,
    )

    assert "components" in result

    assert "spatial_status" in result

    summary = result[
        "reconstruction_summary"
    ]

    assert (
        summary[
            "reconstructed_components"
        ]
        >= 0
    )

    assert (
        summary[
            "reconstructed_cameras"
        ]
        >= 0
    )

    assert (
        summary[
            "triangulated_point_observations"
        ]
        >= 0
    )

    assert (
        summary[
            "persistent_3d_landmarks"
        ]
        >= 0
    )

    for component in result[
        "components"
    ]:

        assert (
            component.get(
                "landmark_count",
                0,
            )
            >= 0
        )

        for landmark in component.get(
            "landmarks",
            [],
        )[:100]:

            assert "landmark_id" in landmark
            assert "xyz" in landmark
            assert len(
                landmark["xyz"]
            ) == 3

    spatial = result[
        "spatial_status"
    ]

    assert spatial[
        "gps_coordinates"
    ] == "UNAVAILABLE"

    assert spatial[
        "bim_to_image_geometry"
    ] == "UNAVAILABLE"


# ================================================================
# REPORT
# ================================================================

def print_report(
    result: Dict[str, Any]
):

    summary = result[
        "reconstruction_summary"
    ]

    image_summary = result[
        "image_summary"
    ]

    spatial = result[
        "spatial_status"
    ]

    print()
    print(
        "=" * 70
    )
    print(
        "NIRMAN STRUCTURE-FROM-MOTION RECONSTRUCTION"
    )
    print(
        "=" * 70
    )

    print()
    print(
        "FEATURE EXTRACTION"
    )

    print(
        f"  Images discovered:       "
        f"{image_summary['images_discovered']:,}"
    )

    print(
        f"  Images with features:    "
        f"{image_summary['images_with_features']:,}"
    )

    print(
        f"  Feature type:            "
        f"{image_summary['feature_type']}"
    )

    print()
    print(
        "INPUT GEOMETRY"
    )

    print(
        f"  Verified pairs:          "
        f"{result['input_geometry']['verified_pairs']:,}"
    )

    print(
        f"  Components:              "
        f"{result['input_geometry']['candidate_components']:,}"
    )

    print()
    print(
        "POSE RECONSTRUCTION"
    )

    print(
        f"  Pose-successful pairs:   "
        f"{summary['pair_pose_success']:,}"
    )

    print(
        f"  Pair pose success rate:  "
        f"{summary['pair_pose_success_rate'] * 100:.2f}%"
    )

    print(
        f"  Reconstructed cameras:   "
        f"{summary['reconstructed_cameras']:,}"
    )

    print(
        f"  Triangulated observations:"
        f" {summary['triangulated_point_observations']:,}"
    )

    print(
        f"  Persistent 3D landmarks:"
        f" {summary['persistent_3d_landmarks']:,}"
    )

    print(
        f"  Reconstructed components: "
        f"{summary['reconstructed_components']:,}"
    )

    print()
    print(
        "COMPONENTS"
    )

    for component in result[
        "components"
    ][:15]:

        print(
            f"  "
            f"{component['component_id']:<30}"
            f" images={component['image_count']:<5}"
            f" cameras={component['camera_count']:<5}"
            f" edges={component['edge_count']:<5}"
            f" status={component['status']}"
        )

    print()
    print(
        "SPATIAL STATUS"
    )

    print(
        f"  Image ↔ image geometry: "
        f"{spatial['image_to_image_geometry']}"
    )

    print(
        f"  Relative camera pose:    "
        f"{spatial['relative_camera_pose']}"
    )

    print(
        f"  Relative 3D structure:   "
        f"{spatial['relative_3d_structure']}"
    )

    print(
        f"  GPS coordinates:         "
        f"{spatial['gps_coordinates']}"
    )

    print(
        f"  Absolute camera pose:    "
        f"{spatial['absolute_camera_pose']}"
    )

    print(
        f"  Absolute scale:          "
        f"{spatial['absolute_scale']}"
    )

    print(
        f"  BIM ↔ image geometry:    "
        f"{spatial['bim_to_image_geometry']}"
    )

    print(
        f"  True BIM spatial matches:"
        f" {spatial['true_bim_spatial_matches']}"
    )

    print()
    print(
        "IMPORTANT INTERPRETATION"
    )

    print(
        "  • This is a relative monocular SfM reconstruction."
    )

    print(
        "  • Camera positions are reconstructed only up to"
        " an arbitrary scale and coordinate frame."
    )

    print(
        "  • Approximate camera intrinsics are used because"
        " calibration metadata is unavailable."
    )

    print(
        "  • Relative 3D structure does not provide GPS."
    )

    print(
        "  • Relative camera geometry does NOT automatically"
        " register the reconstruction to the BIM."
    )

    print(
        "  • No BIM object is claimed to have a true spatial"
        " image match at this stage."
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


# ================================================================
# ENTRY POINT
# ================================================================

def run():

    print(
        "=" * 70
    )

    print(
        "NIRMAN STRUCTURE-FROM-MOTION ENGINE"
    )

    print(
        "=" * 70
    )

    run_tests()

    print()
    print(
        "Loading feature matching..."
    )

    data = load_feature_matching()

    print(
        "✓ Feature matching loaded"
    )

    verified_pairs = get_verified_pairs(
        data
    )

    print(
        f"✓ Verified pairs available: "
        f"{len(verified_pairs):,}"
    )

    images = discover_images()

    print(
        f"✓ UAV images discovered: "
        f"{len(images):,}"
    )

    print()
    print(
        "Building relative reconstruction..."
    )

    result = reconstruct(
        data
    )

    print()
    print(
        "Validating..."
    )

    validate_result(
        result
    )

    print(
        "✓ Validation passed"
    )

    os.makedirs(
        os.path.dirname(
            OUTPUT_PATH
        ),
        exist_ok=True,
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        "✓ Output written"
    )

    print_report(
        result
    )


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":
    run()
