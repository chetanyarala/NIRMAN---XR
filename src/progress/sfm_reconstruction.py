"""
NIRMAN STRUCTURE-FROM-MOTION RECONSTRUCTION ENGINE
===================================================

NIRMAN-SFM-1.1

Purpose
-------
Build a relative monocular Structure-from-Motion reconstruction from
geometrically verified UAV image pairs.

Pipeline
--------
feature_matching.json
        |
        v
verified image pairs
        |
        v
SIFT feature extraction
        |
        v
Fundamental matrix
        |
        v
Essential matrix
        |
        v
Relative camera pose
        |
        v
Triangulation
        |
        v
Relative 3D landmarks
        |
        v
Camera graph reconstruction
        |
        v
sfm_reconstruction.json

IMPORTANT
---------
This module provides RELATIVE monocular SfM.

It does NOT claim:
    - GPS coordinates
    - absolute camera position
    - absolute scale
    - BIM-to-image registration

It DOES provide:
    - image-to-image geometric relationships
    - relative camera rotations
    - relative camera centers
    - triangulated 3D landmarks
    - pixel observations
    - reprojection quality
    - component-level reconstruction

Coordinate convention
---------------------
For every camera:

    X_camera = R @ X_world + t

Camera center:

    C = -R.T @ t

The root camera of each connected component is:

    R = I
    t = [0, 0, 0]
    C = [0, 0, 0]

The coordinate system is therefore:

    RELATIVE_MONOCULAR_SFM

The resulting reconstruction must later be aligned to BIM/GIS using
a similarity transformation / controlled registration step.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# ================================================================
# VERSION
# ================================================================

NIRMAN_VERSION = "NIRMAN-SFM-1.1"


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

RANSAC_CONFIDENCE = 0.999

MIN_POSE_INLIERS = 15

MIN_TRIANGULATED_POINTS = 10

MAX_TRIANGULATED_POINTS_PER_PAIR = 500

MAX_IMAGES_PER_COMPONENT = 350

MIN_CAMERA_BASELINE = 1e-5

MAX_REPROJECTION_ERROR = 8.0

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

    points_3d: np.ndarray

    observations_a: np.ndarray
    observations_b: np.ndarray

    reprojection_error_a: float
    reprojection_error_b: float
    reprojection_error_mean: float

    confidence: float


# ================================================================
# BASIC HELPERS
# ================================================================

def now_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        result = float(value)

        if not math.isfinite(result):
            return default

        return result

    except Exception:
        return default


def safe_int(
    value: Any,
    default: int = 0,
) -> int:
    try:
        return int(value)
    except Exception:
        return default


def image_path(
    filename: str,
) -> str:
    return os.path.join(
        IMAGE_ROOT,
        filename,
    )


def normalize_image_name(
    value: Any,
) -> Optional[str]:

    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    return os.path.basename(text)


def finite_vector(
    value: np.ndarray,
    size: int,
) -> bool:

    arr = np.asarray(
        value,
        dtype=np.float64,
    )

    return (
        arr.size == size
        and np.all(np.isfinite(arr))
    )


def rotation_is_valid(
    rotation: np.ndarray,
) -> bool:

    R = np.asarray(
        rotation,
        dtype=np.float64,
    )

    if R.shape != (3, 3):
        return False

    if not np.all(np.isfinite(R)):
        return False

    determinant = np.linalg.det(R)

    return abs(
        determinant - 1.0
    ) < 0.05


# ================================================================
# IMAGE DISCOVERY
# ================================================================

def discover_images() -> List[str]:

    if not os.path.isdir(IMAGE_ROOT):
        raise FileNotFoundError(
            f"Image directory does not exist:\n{IMAGE_ROOT}"
        )

    files = []

    for name in os.listdir(
        IMAGE_ROOT
    ):

        lower = name.lower()

        if not lower.endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        files.append(name)

    def numeric_key(
        name: str,
    ):

        stem = os.path.splitext(
            name
        )[0]

        try:
            return (
                0,
                int(stem),
            )

        except Exception:
            return (
                1,
                stem,
            )

    files.sort(
        key=numeric_key
    )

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

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            "feature_matching.json root must be an object."
        )

    return data


# ================================================================
# VERIFIED PAIRS
# ================================================================

def get_verified_pairs(
    data: Dict[str, Any],
) -> List[Dict[str, Any]]:

    pairs = data.get(
        "verified_pairs",
        [],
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

        valid.append(
            record
        )

    return valid


# ================================================================
# IMAGE GRAPH
# ================================================================

def build_image_graph(
    pairs: List[Dict[str, Any]],
) -> Dict[
    str,
    List[
        Tuple[
            str,
            Dict[str, Any],
        ]
    ],
]:

    graph = defaultdict(list)

    for pair in pairs:

        a = pair["image_a"]
        b = pair["image_b"]

        graph[a].append(
            (
                b,
                pair,
            )
        )

        graph[b].append(
            (
                a,
                pair,
            )
        )

    return dict(graph)


def connected_components(
    graph: Dict[
        str,
        List[
            Tuple[
                str,
                Dict[str, Any],
            ]
        ],
    ],
) -> List[List[str]]:

    visited = set()

    components = []

    for start in sorted(
        graph.keys()
    ):

        if start in visited:
            continue

        queue = deque(
            [start]
        )

        visited.add(
            start
        )

        component = []

        while queue:

            node = queue.popleft()

            component.append(
                node
            )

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
    filename: str,
) -> Optional[np.ndarray]:

    path = image_path(
        filename
    )

    if not os.path.isfile(path):
        return None

    return cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE,
    )


def extract_features(
    filename: str,
    sift,
) -> Tuple[
    List[cv2.KeyPoint],
    Optional[np.ndarray],
]:

    image = load_gray(
        filename
    )

    if image is None:
        return (
            [],
            None,
        )

    keypoints, descriptors = (
        sift.detectAndCompute(
            image,
            None,
        )
    )

    return (
        keypoints,
        descriptors,
    )


# ================================================================
# FEATURE MATCHING
# ================================================================

def match_descriptors(
    descriptors_a: Optional[np.ndarray],
    descriptors_b: Optional[np.ndarray],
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

        if first.distance < (
            LOWE_RATIO * second.distance
        ):
            good.append(
                first
            )

    return good


def matched_points(
    keypoints_a,
    keypoints_b,
    matches,
) -> Tuple[
    np.ndarray,
    np.ndarray,
]:

    points_a = np.float64(
        [
            keypoints_a[
                match.queryIdx
            ].pt
            for match in matches
        ]
    )

    points_b = np.float64(
        [
            keypoints_b[
                match.trainIdx
            ].pt
            for match in matches
        ]
    )

    return (
        points_a,
        points_b,
    )


# ================================================================
# CAMERA MATRIX
# ================================================================

def camera_matrix(
    width: int,
    height: int,
) -> np.ndarray:

    focal = (
        max(
            width,
            height,
        )
        * FOCAL_LENGTH_FACTOR
    )

    cx = width / 2.0
    cy = height / 2.0

    return np.array(
        [
            [
                focal,
                0.0,
                cx,
            ],
            [
                0.0,
                focal,
                cy,
            ],
            [
                0.0,
                0.0,
                1.0,
            ],
        ],
        dtype=np.float64,
    )


# ================================================================
# PROJECTION / REPROJECTION
# ================================================================

def project_points(
    points_3d: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> Tuple[
    np.ndarray,
    np.ndarray,
]:

    points = np.asarray(
        points_3d,
        dtype=np.float64,
    )

    if points.ndim != 2:
        return (
            np.empty((0, 2)),
            np.empty((0,), dtype=bool),
        )

    if points.shape[1] != 3:
        return (
            np.empty((0, 2)),
            np.empty((0,), dtype=bool),
        )

    camera_points = (
        R @ points.T
        + t.reshape(3, 1)
    )

    depth = camera_points[2]

    valid = (
        np.isfinite(depth)
        & (depth > 1e-8)
    )

    projected = np.zeros(
        (len(points), 2),
        dtype=np.float64,
    )

    if np.any(valid):

        normalized = (
            camera_points[
                :2,
                valid,
            ]
            /
            depth[
                valid
            ]
        )

        pixels = (
            K[:2, :2]
            @ normalized
        )

        pixels += K[
            :2,
            2:3
        ]

        projected[
            valid
        ] = pixels.T

    return (
        projected,
        valid,
    )


def reprojection_error(
    points_3d: np.ndarray,
    observed: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> float:

    projected, valid = project_points(
        points_3d,
        K,
        R,
        t,
    )

    observed = np.asarray(
        observed,
        dtype=np.float64,
    )

    count = min(
        len(projected),
        len(observed),
    )

    if count == 0:
        return float("inf")

    valid = valid[
        :count
    ]

    if not np.any(valid):
        return float("inf")

    errors = np.linalg.norm(
        projected[
            :count
        ][valid]
        -
        observed[
            :count
        ][valid],
        axis=1,
    )

    if len(errors) == 0:
        return float("inf")

    return float(
        np.mean(errors)
    )


# ================================================================
# PAIR GEOMETRY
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

    fundamental, fundamental_mask = (
        cv2.findFundamentalMat(
            points_a,
            points_b,
            cv2.FM_RANSAC,
            RANSAC_THRESHOLD,
            RANSAC_CONFIDENCE,
        )
    )

    if fundamental is None:
        return None

    if fundamental_mask is None:
        return None

    fundamental_mask = (
        fundamental_mask
        .ravel()
        .astype(bool)
    )

    fundamental_count = int(
        fundamental_mask.sum()
    )

    if (
        fundamental_count
        < MIN_FUNDAMENTAL_INLIERS
    ):
        return None

    points_a_f = (
        points_a[
            fundamental_mask
        ]
    )

    points_b_f = (
        points_b[
            fundamental_mask
        ]
    )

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

    essential = (
        K.T
        @ fundamental
        @ K
    )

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

        pose_count, rotation, translation, pose_mask = (
            cv2.recoverPose(
                essential,
                points_a_f,
                points_b_f,
                K,
            )
        )

    except cv2.error:
        return None

    if pose_mask is None:
        return None

    pose_mask = (
        pose_mask
        .ravel()
        .astype(bool)
    )

    pose_count = int(
        pose_mask.sum()
    )

    if pose_count < MIN_POSE_INLIERS:
        return None

    if not rotation_is_valid(
        rotation
    ):
        return None

    translation = np.asarray(
        translation,
        dtype=np.float64,
    ).reshape(3)

    translation_norm = float(
        np.linalg.norm(
            translation
        )
    )

    if (
        not math.isfinite(
            translation_norm
        )
        or
        translation_norm
        < MIN_CAMERA_BASELINE
    ):
        return None

    translation = (
        translation
        /
        translation_norm
    )

    # Keep only the correspondences accepted by recoverPose.
    points_a_pose = (
        points_a_f[
            pose_mask
        ]
    )

    points_b_pose = (
        points_b_f[
            pose_mask
        ]
    )

    if len(points_a_pose) < MIN_TRIANGULATED_POINTS:
        return None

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
            translation.reshape(
                3,
                1,
            ),
        ]
    )

    try:

        homogeneous = cv2.triangulatePoints(
            P1,
            P2,
            points_a_pose.T,
            points_b_pose.T,
        )

    except cv2.error:
        return None

    if (
        homogeneous is None
        or
        homogeneous.shape[1] == 0
    ):
        return None

    W = homogeneous[3]

    valid_w = (
        np.abs(W)
        > 1e-8
    )

    if not np.any(valid_w):
        return None

    points_3d = (
        homogeneous[
            :3,
            valid_w,
        ]
        /
        W[
            valid_w
        ]
    )

    finite = np.all(
        np.isfinite(
            points_3d
        ),
        axis=0,
    )

    points_3d = (
        points_3d[
            :,
            finite,
        ]
    )

    observations_a = (
        points_a_pose[
            finite
        ]
    )

    observations_b = (
        points_b_pose[
            finite
        ]
    )

    if points_3d.shape[1] == 0:
        return None

    # Positive depth in camera A.
    z1 = points_3d[2]

    points_camera_b = (
        rotation
        @ points_3d
        +
        translation.reshape(
            3,
            1,
        )
    )

    z2 = points_camera_b[2]

    positive_depth = (
        (z1 > 0)
        &
        (z2 > 0)
    )

    if not np.any(
        positive_depth
    ):
        return None

    points_3d = (
        points_3d[
            :,
            positive_depth,
        ]
    )

    observations_a = (
        observations_a[
            positive_depth
        ]
    )

    observations_b = (
        observations_b[
            positive_depth
        ]
    )

    triangulated_count = (
        points_3d.shape[1]
    )

    if (
        triangulated_count
        < MIN_TRIANGULATED_POINTS
    ):
        return None

    # Limit storage without breaking observation alignment.
    keep = min(
        triangulated_count,
        MAX_TRIANGULATED_POINTS_PER_PAIR,
    )

    points_3d = (
        points_3d[
            :,
            :keep,
        ]
    )

    observations_a = (
        observations_a[
            :keep
        ]
    )

    observations_b = (
        observations_b[
            :keep
        ]
    )

    points_3d_nx3 = (
        points_3d.T
    )

    reproj_a = reprojection_error(
        points_3d_nx3,
        observations_a,
        K,
        np.eye(
            3,
            dtype=np.float64,
        ),
        np.zeros(
            3,
            dtype=np.float64,
        ),
    )

    reproj_b = reprojection_error(
        points_3d_nx3,
        observations_b,
        K,
        rotation,
        translation,
    )

    reproj_mean = float(
        np.mean(
            [
                reproj_a,
                reproj_b,
            ]
        )
    )

    stored_inliers = safe_int(
        stored_pair.get(
            "inliers",
            stored_pair.get(
                "fundamental_inliers",
                0,
            ),
        )
    )

    stored_ratio = safe_float(
        stored_pair.get(
            "inlier_ratio",
            0.0,
        )
    )

    observed_ratio = (
        pose_count
        /
        max(
            len(matches),
            1,
        )
    )

    reprojection_quality = (
        1.0
        if not math.isfinite(
            reproj_mean
        )
        else
        math.exp(
            -reproj_mean
            /
            4.0
        )
    )

    confidence = (
        0.25
        *
        min(
            observed_ratio,
            1.0,
        )
        +
        0.20
        *
        min(
            stored_ratio,
            1.0,
        )
        +
        0.20
        *
        min(
            pose_count / 200.0,
            1.0,
        )
        +
        0.20
        *
        min(
            keep / 200.0,
            1.0,
        )
        +
        0.15
        *
        reprojection_quality
    )

    return PairGeometry(
        image_a=image_a,
        image_b=image_b,
        good_matches=len(matches),
        stored_inliers=stored_inliers,
        keypoints_a=len(keypoints_a),
        keypoints_b=len(keypoints_b),
        points_a=points_a_pose,
        points_b=points_b_pose,
        fundamental_matrix=np.asarray(
            fundamental,
            dtype=np.float64,
        ),
        essential_matrix=np.asarray(
            essential,
            dtype=np.float64,
        ),
        rotation=np.asarray(
            rotation,
            dtype=np.float64,
        ).reshape(3, 3),
        translation=np.asarray(
            translation,
            dtype=np.float64,
        ).reshape(3),
        pose_inliers=pose_count,
        triangulated_points=keep,
        points_3d=np.asarray(
            points_3d,
            dtype=np.float64,
        ),
        observations_a=np.asarray(
            observations_a,
            dtype=np.float64,
        ),
        observations_b=np.asarray(
            observations_b,
            dtype=np.float64,
        ),
        reprojection_error_a=float(
            reproj_a
        ),
        reprojection_error_b=float(
            reproj_b
        ),
        reprojection_error_mean=float(
            reproj_mean
        ),
        confidence=float(
            np.clip(
                confidence,
                0.0,
                1.0,
            )
        ),
    )


# ================================================================
# COMPONENT EDGE SELECTION
# ================================================================

def choose_component_edges(
    component: List[str],
    pair_lookup: Dict[
        Tuple[str, str],
        PairGeometry,
    ],
) -> List[PairGeometry]:

    component_set = set(
        component
    )

    candidates = []

    for (
        a,
        b,
    ), geometry in pair_lookup.items():

        if a not in component_set:
            continue

        if b not in component_set:
            continue

        candidates.append(
            geometry
        )

    candidates.sort(
        key=lambda x: (
            x.confidence,
            x.pose_inliers,
            x.triangulated_points,
            -x.reprojection_error_mean
            if math.isfinite(
                x.reprojection_error_mean
            )
            else -999999.0,
        ),
        reverse=True,
    )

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

    def union(
        a,
        b,
    ):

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

    selected = []

    for geometry in candidates:

        if union(
            geometry.image_a,
            geometry.image_b,
        ):

            selected.append(
                geometry
            )

        if len(selected) >= (
            len(component) - 1
        ):
            break

    return selected


# ================================================================
# RELATIVE POSE RECONSTRUCTION
# ================================================================

def reconstruct_component(
    component: List[str],
    edges: List[PairGeometry],
) -> Dict[str, Any]:

    if not component:

        return {
            "image_count": 0,
            "camera_count": 0,
            "edge_count": 0,
            "landmark_count": 0,
            "cameras": {},
            "edges": [],
            "landmarks": [],
            "status": "EMPTY",
        }

    degree = Counter()

    adjacency = defaultdict(list)

    for edge in edges:

        degree[
            edge.image_a
        ] += 1

        degree[
            edge.image_b
        ] += 1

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

    root = max(
        component,
        key=lambda image: degree[
            image
        ],
    )

    # ------------------------------------------------------------
    # Root pose
    # ------------------------------------------------------------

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

    queue = deque(
        [root]
    )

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

            edge_key = tuple(
                sorted(
                    [
                        edge.image_a,
                        edge.image_b,
                    ]
                )
            )

            if edge_key in used_edges:
                continue

            if current == edge.image_a:

                neighbour = edge.image_b

                R_rel = np.asarray(
                    edge.rotation,
                    dtype=np.float64,
                ).reshape(
                    3,
                    3,
                )

                t_rel = np.asarray(
                    edge.translation,
                    dtype=np.float64,
                ).reshape(3)

            else:

                neighbour = edge.image_a

                R_rel = np.asarray(
                    edge.rotation,
                    dtype=np.float64,
                ).reshape(
                    3,
                    3,
                ).T

                t_rel = -(
                    R_rel
                    @
                    np.asarray(
                        edge.translation,
                        dtype=np.float64,
                    ).reshape(3)
                )

            if neighbour in poses:
                continue

            R_new = (
                R_rel
                @ current_R
            )

            t_new = (
                R_rel
                @ current_t
                +
                t_rel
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

    # ------------------------------------------------------------
    # Camera records
    # ------------------------------------------------------------

    camera_records = {}

    for image_name in component:

        if image_name not in poses:
            continue

        R = np.asarray(
            poses[
                image_name
            ]["rotation"],
            dtype=np.float64,
        ).reshape(
            3,
            3,
        )

        t = np.asarray(
            poses[
                image_name
            ]["translation"],
            dtype=np.float64,
        ).reshape(3)

        camera_center = -(
            R.T @ t
        ).reshape(3)

        camera_records[
            image_name
        ] = {
            "image": image_name,

            # Explicitly force JSON-friendly 3x3 matrix.
            "rotation": R.tolist(),

            # IMPORTANT:
            # translation MUST be [x, y, z].
            "translation": t.tolist(),

            # IMPORTANT:
            # camera_center MUST be [x, y, z].
            "camera_center":
                camera_center.tolist(),

            "camera_center_dimension":
                3,

            "coordinate_system":
                "RELATIVE_MONOCULAR_SFM",

            "absolute_scale":
                False,

            "absolute_position":
                False,
        }

    # ------------------------------------------------------------
    # Persistent landmarks
    # ------------------------------------------------------------

    landmarks = []

    landmark_id = 0

    for edge in edges:

        if edge.points_3d is None:
            continue

        points = np.asarray(
            edge.points_3d,
            dtype=np.float64,
        )

        if points.ndim != 2:
            continue

        if points.shape[0] != 3:
            continue

        if points.shape[1] == 0:
            continue

        if edge.image_a not in poses:
            continue

        pose_a = poses[
            edge.image_a
        ]

        R_a = np.asarray(
            pose_a["rotation"],
            dtype=np.float64,
        ).reshape(
            3,
            3,
        )

        t_a = np.asarray(
            pose_a["translation"],
            dtype=np.float64,
        ).reshape(3)

        # Pair triangulation is in camera-A coordinates.
        #
        # X_camera = R X_world + t
        #
        # Therefore:
        #
        # X_world = R.T @ (X_camera - t)

        points_world = (
            R_a.T
            @
            (
                points
                -
                t_a.reshape(
                    3,
                    1,
                )
            )
        )

        count = min(
            points_world.shape[1],
            len(edge.observations_a),
            len(edge.observations_b),
            MAX_TRIANGULATED_POINTS_PER_PAIR,
        )

        for index in range(
            count
        ):

            xyz = np.asarray(
                points_world[
                    :,
                    index,
                ],
                dtype=np.float64,
            ).reshape(3)

            if not np.all(
                np.isfinite(xyz)
            ):
                continue

            landmark_id += 1

            pixel_a = np.asarray(
                edge.observations_a[
                    index
                ],
                dtype=np.float64,
            ).reshape(2)

            pixel_b = np.asarray(
                edge.observations_b[
                    index
                ],
                dtype=np.float64,
            ).reshape(2)

            landmarks.append(
                {
                    "landmark_id":
                        f"L{landmark_id:07d}",

                    "xyz":
                        xyz.tolist(),

                    "dimension":
                        3,

                    "source_image_a":
                        edge.image_a,

                    "source_image_b":
                        edge.image_b,

                    "pixel_a":
                        pixel_a.tolist(),

                    "pixel_b":
                        pixel_b.tolist(),

                    "pair_confidence":
                        float(
                            edge.confidence
                        ),

                    "reprojection_error":
                        float(
                            edge.reprojection_error_mean
                        ),

                    "coordinate_system":
                        "RELATIVE_MONOCULAR_SFM",

                    "absolute_position":
                        False,

                    "absolute_scale":
                        False,
                }
            )

    # ------------------------------------------------------------
    # Edge records
    # ------------------------------------------------------------

    edge_records = []

    for edge in edges:

        R = (
            np.asarray(
                edge.rotation,
                dtype=np.float64,
            ).reshape(
                3,
                3,
            )
            if edge.rotation is not None
            else None
        )

        t = (
            np.asarray(
                edge.translation,
                dtype=np.float64,
            ).reshape(3)
            if edge.translation is not None
            else None
        )

        edge_records.append(
            {
                "image_a":
                    edge.image_a,

                "image_b":
                    edge.image_b,

                "good_matches":
                    edge.good_matches,

                "stored_inliers":
                    edge.stored_inliers,

                "pose_inliers":
                    edge.pose_inliers,

                "triangulated_points":
                    edge.triangulated_points,

                "rotation":
                    R.tolist()
                    if R is not None
                    else None,

                "translation":
                    t.tolist()
                    if t is not None
                    else None,

                "reprojection_error_a":
                    float(
                        edge.reprojection_error_a
                    ),

                "reprojection_error_b":
                    float(
                        edge.reprojection_error_b
                    ),

                "reprojection_error_mean":
                    float(
                        edge.reprojection_error_mean
                    ),

                "confidence":
                    float(
                        edge.confidence
                    ),

                "geometry_available":
                    True,
            }
        )

    return {
        "image_count":
            len(component),

        "camera_count":
            len(camera_records),

        "edge_count":
            len(edge_records),

        "landmark_count":
            len(landmarks),

        "root_image":
            root,

        "cameras":
            camera_records,

        "edges":
            edge_records,

        "landmarks":
            landmarks,

        "coordinate_system":
            "RELATIVE_MONOCULAR_SFM",

        "absolute_scale":
            False,

        "absolute_position":
            False,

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

    # ------------------------------------------------------------
    # Camera matrix
    # ------------------------------------------------------------

    K = camera_matrix(
        960,
        540,
    )

    assert K.shape == (
        3,
        3,
    )

    assert K[2, 2] == 1.0

    # ------------------------------------------------------------
    # Graph
    # ------------------------------------------------------------

    graph = build_image_graph(
        [
            {
                "image_a":
                    "1.jpg",
                "image_b":
                    "2.jpg",
            },
            {
                "image_a":
                    "2.jpg",
                "image_b":
                    "3.jpg",
            },
        ]
    )

    components = connected_components(
        graph
    )

    assert len(
        components
    ) == 1

    assert len(
        components[0]
    ) == 3

    # ------------------------------------------------------------
    # Pair normalization
    # ------------------------------------------------------------

    pairs = get_verified_pairs(
        {
            "verified_pairs":
                [
                    {
                        "image_a":
                            "1.jpg",

                        "image_b":
                            "2.jpg",

                        "good_matches":
                            100,

                        "inliers":
                            80,

                        "inlier_ratio":
                            0.80,

                        "geometry_available":
                            True,
                    }
                ]
        }
    )

    assert len(
        pairs
    ) == 1

    assert pairs[0][
        "image_a"
    ] == "1.jpg"

    # ------------------------------------------------------------
    # Camera vector shape test
    # ------------------------------------------------------------

    R = np.eye(
        3,
        dtype=np.float64,
    )

    t = np.array(
        [
            1.0,
            2.0,
            3.0,
        ],
        dtype=np.float64,
    )

    C = -(
        R.T @ t
    )

    assert C.shape == (
        3,
    )

    assert t.tolist() == [
        1.0,
        2.0,
        3.0,
    ]

    # ------------------------------------------------------------
    # Projection test
    # ------------------------------------------------------------

    points = np.array(
        [
            [
                0.0,
                0.0,
                5.0,
            ],
            [
                1.0,
                0.0,
                5.0,
            ],
        ],
        dtype=np.float64,
    )

    projected, valid = project_points(
        points,
        K,
        np.eye(
            3,
            dtype=np.float64,
        ),
        np.zeros(
            3,
            dtype=np.float64,
        ),
    )

    assert projected.shape == (
        2,
        2,
    )

    assert valid.shape == (
        2,
    )

    assert np.all(valid)

    # ------------------------------------------------------------
    # Empty reconstruction
    # ------------------------------------------------------------

    empty = reconstruct_component(
        [],
        [],
    )

    assert empty[
        "status"
    ] == "EMPTY"

    print(
        "✓ SfM reconstruction tests passed"
    )


# ================================================================
# PROCESS ONE PAIR
# ================================================================

def process_pair(
    pair: Dict[str, Any],
    sift,
    feature_cache: Dict[
        str,
        Tuple[
            List[cv2.KeyPoint],
            Optional[np.ndarray],
        ],
    ],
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

    keypoints_a, descriptors_a = (
        feature_cache[
            image_a
        ]
    )

    keypoints_b, descriptors_b = (
        feature_cache[
            image_b
        ]
    )

    if descriptors_a is None:
        return None

    if descriptors_b is None:
        return None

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
    data: Dict[str, Any],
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

    # Keep the largest usable portion of each component.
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
                        "image_a":
                            pair["image_a"],

                        "image_b":
                            pair["image_b"],

                        "reason":
                            "POSE_OR_TRIANGULATION_FAILED",
                    }
                )

            else:

                pair_geometries.append(
                    geometry
                )

        except Exception as exc:

            pair_failures.append(
                {
                    "image_a":
                        pair["image_a"],

                    "image_b":
                        pair["image_b"],

                    "reason":
                        (
                            type(exc).__name__
                            +
                            ": "
                            +
                            str(exc)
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

        key = tuple(
            sorted(
                [
                    geometry.image_a,
                    geometry.image_b,
                ]
            )
        )

        pair_lookup[
            key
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
        component[
            "landmark_count"
        ]
        for component in reconstructed_components
    )

    pair_pose_success_rate = (
        len(pair_geometries)
        /
        max(
            len(verified_pairs),
            1,
        )
    )

    reconstructed_landmark_count = (
        triangulated_total
    )

    # ------------------------------------------------------------
    # Component quality
    # ------------------------------------------------------------

    component_statistics = []

    for component in reconstructed_components:

        component_landmarks = component.get(
            "landmarks",
            [],
        )

        errors = [
            safe_float(
                landmark.get(
                    "reprojection_error",
                    float("inf"),
                ),
                float("inf"),
            )
            for landmark in component_landmarks
        ]

        finite_errors = [
            error
            for error in errors
            if math.isfinite(error)
        ]

        component_statistics.append(
            {
                "component_id":
                    component[
                        "component_id"
                    ],

                "images":
                    component[
                        "image_count"
                    ],

                "cameras":
                    component[
                        "camera_count"
                    ],

                "edges":
                    component[
                        "edge_count"
                    ],

                "landmarks":
                    component[
                        "landmark_count"
                    ],

                "mean_reprojection_error":
                    (
                        float(
                            np.mean(
                                finite_errors
                            )
                        )
                        if finite_errors
                        else None
                    ),
            }
        )

    # ------------------------------------------------------------
    # Result
    # ------------------------------------------------------------

    result = {

        "nirman_version":
            NIRMAN_VERSION,

        "generated_at":
            now_iso(),

        "purpose":
            (
                "Relative monocular structure-from-motion "
                "reconstruction with persistent 3D landmarks "
                "from geometrically verified UAV image pairs."
            ),

        "project_root":
            PROJECT_ROOT,

        "inputs":
            {
                "feature_matching":
                    FEATURE_MATCHING_PATH,

                "image_root":
                    IMAGE_ROOT,
            },

        "configuration":
            {
                "max_features":
                    MAX_FEATURES,

                "lowe_ratio":
                    LOWE_RATIO,

                "ransac_threshold":
                    RANSAC_THRESHOLD,

                "ransac_confidence":
                    RANSAC_CONFIDENCE,

                "min_good_matches":
                    MIN_GOOD_MATCHES,

                "min_fundamental_inliers":
                    MIN_FUNDAMENTAL_INLIERS,

                "min_inlier_ratio":
                    MIN_INLIER_RATIO,

                "min_pose_inliers":
                    MIN_POSE_INLIERS,

                "min_triangulated_points":
                    MIN_TRIANGULATED_POINTS,

                "max_triangulated_points_per_pair":
                    MAX_TRIANGULATED_POINTS_PER_PAIR,

                "focal_length_factor":
                    FOCAL_LENGTH_FACTOR,

                "max_reprojection_error":
                    MAX_REPROJECTION_ERROR,
            },

        "image_summary":
            {
                "images_discovered":
                    len(
                        discover_images()
                    ),

                "images_with_features":
                    len(
                        [
                            name
                            for name in feature_cache
                            if feature_cache[
                                name
                            ][1] is not None
                        ]
                    ),

                "feature_dimension":
                    128,

                "feature_type":
                    "SIFT",
            },

        "input_geometry":
            {
                "verified_pairs":
                    len(
                        verified_pairs
                    ),

                "candidate_components":
                    len(
                        components
                    ),
            },

        "reconstruction_summary":
            {
                "pair_pose_success":
                    len(
                        pair_geometries
                    ),

                "pair_pose_attempted":
                    len(
                        verified_pairs
                    ),

                "pair_pose_success_rate":
                    float(
                        pair_pose_success_rate
                    ),

                "reconstructed_cameras":
                    reconstructed_camera_count,

                "triangulated_landmarks":
                    reconstructed_landmark_count,

                "triangulated_point_observations":
                    reconstructed_landmark_count,

                "reconstructed_components":
                    len(
                        reconstructed_components
                    ),
            },

        "components":
            reconstructed_components,

        "component_statistics":
            component_statistics,

        "failed_pairs":
            pair_failures[
                :1000
            ],

        "spatial_status":
            {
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
                        if reconstructed_landmark_count > 0
                        else "UNAVAILABLE"
                    ),

                "persistent_3d_landmarks":
                    (
                        "AVAILABLE"
                        if reconstructed_landmark_count > 0
                        else "UNAVAILABLE"
                    ),

                "camera_centers":
                    (
                        "AVAILABLE"
                        if reconstructed_camera_count > 0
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

                "coordinate_system":
                    "RELATIVE_MONOCULAR_SFM",
            },

        "landmark_statistics":
            {
                "landmarks":
                    reconstructed_landmark_count,

                "coordinate_dimension":
                    3,

                "coordinate_system":
                    "RELATIVE_MONOCULAR_SFM",

                "absolute_position":
                    False,

                "absolute_scale":
                    False,
            },

        "limitations":
            [
                (
                    "The UAV images do not contain camera GPS "
                    "or pose metadata in the current dataset."
                ),

                (
                    "Camera intrinsics are approximated because "
                    "calibration metadata is unavailable."
                ),

                (
                    "Monocular SfM has arbitrary global scale."
                ),

                (
                    "Each connected image component has its own "
                    "relative coordinate frame."
                ),

                (
                    "The current implementation builds a robust "
                    "relative camera graph but does not perform "
                    "global bundle adjustment."
                ),

                (
                    "Relative SfM does not automatically establish "
                    "BIM coordinates."
                ),

                (
                    "No BIM object is marked as spatially matched "
                    "by this module."
                ),
            ],

        "next_stage":
            {
                "required_for_bim_registration":
                    [
                        "BIM geometric extraction",

                        "camera model alignment",

                        "3D coordinate registration",

                        "scale estimation",

                        "coordinate-frame alignment",

                        "landmark-to-BIM correspondence",
                    ],

                "recommended_method":
                    (
                        "Use identifiable architectural control "
                        "features or stable BIM landmarks to solve "
                        "a 3D similarity transformation between "
                        "relative SfM coordinates and IFC world coordinates."
                    ),
            },
    }

    return result


# ================================================================
# VALIDATION
# ================================================================

def validate_result(
    result: Dict[str, Any],
):

    assert isinstance(
        result,
        dict,
    )

    assert (
        result[
            "nirman_version"
        ]
        == NIRMAN_VERSION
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
            "triangulated_landmarks"
        ]
        >= 0
    )

    spatial = result[
        "spatial_status"
    ]

    assert spatial[
        "gps_coordinates"
    ] == "UNAVAILABLE"

    assert spatial[
        "absolute_camera_pose"
    ] == "UNAVAILABLE"

    assert spatial[
        "absolute_scale"
    ] == "UNAVAILABLE"

    assert spatial[
        "bim_to_image_geometry"
    ] == "UNAVAILABLE"

    # ------------------------------------------------------------
    # Validate camera vector shapes.
    # ------------------------------------------------------------

    for component in result[
        "components"
    ]:

        for image_name, camera in component[
            "cameras"
        ].items():

            translation = np.asarray(
                camera[
                    "translation"
                ],
                dtype=np.float64,
            )

            center = np.asarray(
                camera[
                    "camera_center"
                ],
                dtype=np.float64,
            )

            rotation = np.asarray(
                camera[
                    "rotation"
                ],
                dtype=np.float64,
            )

            assert translation.shape == (
                3,
            )

            assert center.shape == (
                3,
            )

            assert rotation.shape == (
                3,
                3,
            )

            assert np.all(
                np.isfinite(
                    translation
                )
            )

            assert np.all(
                np.isfinite(
                    center
                )
            )

            assert np.all(
                np.isfinite(
                    rotation
                )
            )

        # --------------------------------------------------------
        # Validate landmarks.
        # --------------------------------------------------------

        for landmark in component[
            "landmarks"
        ]:

            xyz = np.asarray(
                landmark[
                    "xyz"
                ],
                dtype=np.float64,
            )

            assert xyz.shape == (
                3,
            )

            assert np.all(
                np.isfinite(xyz)
            )

            assert landmark[
                "coordinate_system"
            ] == "RELATIVE_MONOCULAR_SFM"


# ================================================================
# REPORT
# ================================================================

def print_report(
    result: Dict[str, Any],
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

    landmark_statistics = result[
        "landmark_statistics"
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
        "VERSION"
    )

    print(
        f"  {result['nirman_version']}"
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
        f"  3D landmarks:            "
        f"{summary['triangulated_landmarks']:,}"
    )

    print(
        f"  Reconstructed components: "
        f"{summary['reconstructed_components']:,}"
    )

    print()

    print(
        "3D STRUCTURE"
    )

    print(
        f"  Persistent landmarks:    "
        f"{landmark_statistics['landmarks']:,}"
    )

    print(
        f"  Coordinate dimension:    "
        f"{landmark_statistics['coordinate_dimension']}"
    )

    print(
        f"  Coordinate system:       "
        f"{landmark_statistics['coordinate_system']}"
    )

    print(
        f"  Absolute position:       "
        f"{landmark_statistics['absolute_position']}"
    )

    print(
        f"  Absolute scale:          "
        f"{landmark_statistics['absolute_scale']}"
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
            f" landmarks={component['landmark_count']:<7}"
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
        f"  Persistent 3D landmarks:"
        f" {spatial['persistent_3d_landmarks']}"
    )

    print(
        f"  Camera centers:          "
        f"{spatial['camera_centers']}"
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
        "  • Camera positions are represented as true"
        " [x, y, z] vectors."
    )

    print(
        "  • Triangulated landmarks are persisted in the"
        " output JSON."
    )

    print(
        "  • Landmark coordinates are relative and scale"
        " ambiguous."
    )

    print(
        "  • Relative 3D structure does not provide GPS."
    )

    print(
        "  • Camera geometry does NOT automatically register"
        " the reconstruction to BIM."
    )

    print(
        "  • BIM registration is the next major stage."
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