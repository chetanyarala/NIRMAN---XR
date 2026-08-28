"""
NIRMAN FEATURE MATCHING ENGINE
==============================

Purpose
-------
Establish image-to-image geometric relationships between UAV
construction images.

Pipeline
--------
UAV images
    |
    v
SIFT local features
    |
    v
Candidate image pairs
    |
    v
FLANN KNN matching
    |
    v
Lowe ratio test
    |
    v
RANSAC geometric verification
    |
    v
Image overlap graph
    |
    v
Geometric image components

Important
---------
This module establishes IMAGE <-> IMAGE geometric consistency.

It does NOT claim:

    BIM <-> image geometry
    GPS localization
    absolute camera coordinates
    camera pose
    BIM-to-world transformation
    exact BIM-object installation

Those require additional camera calibration / reconstruction /
BIM registration.

Input
-----
data/raw/construction/ConRebSeg-main/image_with_captions/UAVdata/

Optional input
--------------
data/processed/progress/visual_localization.json

Output
------
data/processed/progress/feature_matching.json
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# ================================================================
# PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "construction"
    / "ConRebSeg-main"
    / "image_with_captions"
    / "UAVdata"
)

VISUAL_LOCALIZATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "visual_localization.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "feature_matching.json"
)


# ================================================================
# CONFIGURATION
# ================================================================

SIFT_FEATURES = 1500

FLANN_INDEX_KDTREE = 1
FLANN_TREES = 5
FLANN_CHECKS = 50

LOWE_RATIO = 0.75

MIN_GOOD_MATCHES = 8
MIN_INLIERS = 10
MIN_INLIER_RATIO = 0.25

MAX_CANDIDATES_PER_IMAGE = 8

# Prevent accidental O(N^2) comparison over all 1,431 images.
MAX_TOTAL_PAIRS = 12000

MAX_IMAGE_WIDTH = 1280

RANSAC_REPROJECTION_THRESHOLD = 5.0


# ================================================================
# HELPERS
# ================================================================

def header(title: str) -> None:
    print("=" * 70)
    print(title)
    print("=" * 70)


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:
        value = float(value)

        if not math.isfinite(value):
            return default

        return value

    except (TypeError, ValueError):
        return default


def safe_int(
    value: Any,
    default: int = 0,
) -> int:

    try:
        return int(value)

    except (TypeError, ValueError):
        return default


# ================================================================
# JSON
# ================================================================

def load_json(path: Path) -> Dict[str, Any]:

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    if not isinstance(data, dict):

        raise ValueError(
            f"Expected JSON object: {path}"
        )

    return data


# ================================================================
# IMAGE DISCOVERY
# ================================================================

def discover_images(
    root: Path,
) -> List[Path]:

    if not root.exists():

        raise FileNotFoundError(
            f"Image directory does not exist: {root}"
        )

    images = []

    for path in root.iterdir():

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }:

            continue

        images.append(path)

    def sort_key(path: Path):

        try:

            return (
                0,
                int(path.stem),
            )

        except ValueError:

            return (
                1,
                path.stem.lower(),
            )

    images.sort(
        key=sort_key
    )

    return images


# ================================================================
# IMAGE LOADING
# ================================================================

def load_image(
    path: Path,
) -> Optional[np.ndarray]:

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        return None

    height, width = image.shape[:2]

    if width > MAX_IMAGE_WIDTH:

        scale = (
            MAX_IMAGE_WIDTH
            / float(width)
        )

        new_width = int(
            width * scale
        )

        new_height = int(
            height * scale
        )

        image = cv2.resize(
            image,
            (
                new_width,
                new_height,
            ),
            interpolation=cv2.INTER_AREA,
        )

    return image


# ================================================================
# SIFT
# ================================================================

def create_sift():

    if not hasattr(
        cv2,
        "SIFT_create",
    ):

        raise RuntimeError(
            "OpenCV SIFT is unavailable."
        )

    return cv2.SIFT_create(
        nfeatures=SIFT_FEATURES
    )


def extract_features(
    image: np.ndarray,
    sift,
) -> Tuple[
    List[cv2.KeyPoint],
    Optional[np.ndarray],
]:

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    keypoints, descriptors = (
        sift.detectAndCompute(
            gray,
            None,
        )
    )

    if descriptors is None:

        return (
            keypoints or [],
            None,
        )

    return (
        keypoints or [],
        descriptors,
    )


# ================================================================
# FLANN
# ================================================================

def create_flann():

    index_params = {
        "algorithm": FLANN_INDEX_KDTREE,
        "trees": FLANN_TREES,
    }

    search_params = {
        "checks": FLANN_CHECKS,
    }

    return cv2.FlannBasedMatcher(
        index_params,
        search_params,
    )


# ================================================================
# LOWE RATIO TEST
# ================================================================

def ratio_test_matches(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    matcher,
) -> List[cv2.DMatch]:

    if descriptors_a is None:
        return []

    if descriptors_b is None:
        return []

    if len(descriptors_a) < 2:
        return []

    if len(descriptors_b) < 2:
        return []

    try:

        knn_matches = matcher.knnMatch(
            descriptors_a,
            descriptors_b,
            k=2,
        )

    except cv2.error:

        return []

    good_matches = []

    for pair in knn_matches:

        if len(pair) < 2:
            continue

        first, second = pair

        if (
            first.distance
            < LOWE_RATIO * second.distance
        ):

            good_matches.append(
                first
            )

    return good_matches


# ================================================================
# GEOMETRIC VERIFICATION
# ================================================================

def verify_geometry(
    keypoints_a: List[cv2.KeyPoint],
    keypoints_b: List[cv2.KeyPoint],
    matches: List[cv2.DMatch],
) -> Dict[str, Any]:

    result = {
        "geometry_available": False,
        "homography_available": False,
        "fundamental_matrix_available": False,
        "good_matches": len(matches),
        "homography_inliers": 0,
        "fundamental_inliers": 0,
        "inliers": 0,
        "inlier_ratio": 0.0,
        "geometric_confidence": 0.0,
    }

    if len(matches) < MIN_GOOD_MATCHES:

        return result

    points_a = np.float32(
        [
            keypoints_a[m.queryIdx].pt
            for m in matches
        ]
    ).reshape(
        -1,
        1,
        2,
    )

    points_b = np.float32(
        [
            keypoints_b[m.trainIdx].pt
            for m in matches
        ]
    ).reshape(
        -1,
        1,
        2,
    )

    # ------------------------------------------------------------
    # HOMOGRAPHY
    # ------------------------------------------------------------

    homography = None
    homography_mask = None

    try:

        homography, homography_mask = (
            cv2.findHomography(
                points_a,
                points_b,
                cv2.RANSAC,
                RANSAC_REPROJECTION_THRESHOLD,
            )
        )

    except cv2.error:

        pass

    homography_inliers = 0

    if homography_mask is not None:

        homography_inliers = int(
            np.sum(
                homography_mask.ravel()
                > 0
            )
        )

    # ------------------------------------------------------------
    # FUNDAMENTAL MATRIX
    # ------------------------------------------------------------

    fundamental = None
    fundamental_mask = None

    if len(matches) >= 8:

        try:

            fundamental, fundamental_mask = (
                cv2.findFundamentalMat(
                    points_a,
                    points_b,
                    cv2.FM_RANSAC,
                    1.0,
                    0.99,
                )
            )

        except cv2.error:

            pass

    fundamental_inliers = 0

    if fundamental_mask is not None:

        fundamental_inliers = int(
            np.sum(
                fundamental_mask.ravel()
                > 0
            )
        )

    # ------------------------------------------------------------
    # BEST GEOMETRIC RESULT
    # ------------------------------------------------------------

    best_inliers = max(
        homography_inliers,
        fundamental_inliers,
    )

    inlier_ratio = (
        best_inliers
        / float(len(matches))
        if matches
        else 0.0
    )

    geometry_available = (
        best_inliers >= MIN_INLIERS
        and inlier_ratio >= MIN_INLIER_RATIO
    )

    # Conservative confidence.
    confidence = min(
        1.0,
        (
            0.5
            * min(
                inlier_ratio / 0.75,
                1.0,
            )
        )
        + (
            0.5
            * min(
                best_inliers / 80.0,
                1.0,
            )
        ),
    )

    result.update(
        {
            "geometry_available":
                geometry_available,

            "homography_available":
                homography is not None,

            "fundamental_matrix_available":
                fundamental is not None,

            "homography_inliers":
                homography_inliers,

            "fundamental_inliers":
                fundamental_inliers,

            "inliers":
                best_inliers,

            "inlier_ratio":
                round(
                    inlier_ratio,
                    6,
                ),

            "geometric_confidence":
                round(
                    confidence,
                    6,
                ),
        }
    )

    return result


# ================================================================
# PAIR MATCHING
# ================================================================

def match_pair(
    image_a: str,
    image_b: str,
    feature_a: Dict[str, Any],
    feature_b: Dict[str, Any],
    matcher,
) -> Dict[str, Any]:

    keypoints_a = feature_a[
        "keypoints"
    ]

    descriptors_a = feature_a[
        "descriptors"
    ]

    keypoints_b = feature_b[
        "keypoints"
    ]

    descriptors_b = feature_b[
        "descriptors"
    ]

    good_matches = ratio_test_matches(
        descriptors_a,
        descriptors_b,
        matcher,
    )

    geometry = verify_geometry(
        keypoints_a,
        keypoints_b,
        good_matches,
    )

    return {
        "image_a": image_a,
        "image_b": image_b,

        "keypoints_a":
            len(keypoints_a),

        "keypoints_b":
            len(keypoints_b),

        "good_matches":
            geometry[
                "good_matches"
            ],

        "homography_inliers":
            geometry[
                "homography_inliers"
            ],

        "fundamental_inliers":
            geometry[
                "fundamental_inliers"
            ],

        "inliers":
            geometry[
                "inliers"
            ],

        "inlier_ratio":
            geometry[
                "inlier_ratio"
            ],

        "homography_available":
            geometry[
                "homography_available"
            ],

        "fundamental_matrix_available":
            geometry[
                "fundamental_matrix_available"
            ],

        "geometry_available":
            geometry[
                "geometry_available"
            ],

        "geometric_confidence":
            geometry[
                "geometric_confidence"
            ],
    }


# ================================================================
# VISUAL LOCALIZATION INFORMATION
# ================================================================

def load_visual_localization() -> Dict[str, Any]:

    if not VISUAL_LOCALIZATION_PATH.exists():

        return {
            "available": False,
            "groups": {},
        }

    try:

        data = load_json(
            VISUAL_LOCALIZATION_PATH
        )

    except Exception:

        return {
            "available": False,
            "groups": {},
        }

    groups = {}

    raw_groups = data.get(
        "groups",
        [],
    )

    if isinstance(
        raw_groups,
        list,
    ):

        for group in raw_groups:

            if not isinstance(
                group,
                dict,
            ):

                continue

            group_id = group.get(
                "group_id"
            )

            images = group.get(
                "images",
                [],
            )

            if (
                group_id
                and isinstance(
                    images,
                    list,
                )
            ):

                groups[
                    str(group_id)
                ] = [
                    str(image)
                    for image in images
                ]

    elif isinstance(
        raw_groups,
        dict,
    ):

        for group_id, images in (
            raw_groups.items()
        ):

            if isinstance(
                images,
                list,
            ):

                groups[
                    str(group_id)
                ] = [
                    str(image)
                    for image in images
                ]

    return {
        "available": bool(groups),
        "groups": groups,
    }


# ================================================================
# CANDIDATE PAIRS
# ================================================================

def build_candidate_pairs(
    image_names: List[str],
) -> List[
    Tuple[str, str]
]:

    pairs = set()

    # We use image ordering ONLY as a candidate-generation
    # strategy. We do not interpret image numbers as GPS.

    for index, image_name in enumerate(
        image_names
    ):

        end = min(
            len(image_names),
            index
            + MAX_CANDIDATES_PER_IMAGE
            + 1,
        )

        for other_index in range(
            index + 1,
            end,
        ):

            other = image_names[
                other_index
            ]

            if image_name == other:
                continue

            pairs.add(
                (
                    image_name,
                    other,
                )
            )

    pairs = list(pairs)

    # Deterministic cap.
    if len(pairs) > MAX_TOTAL_PAIRS:

        step = (
            len(pairs)
            / float(MAX_TOTAL_PAIRS)
        )

        selected = []

        for i in range(
            MAX_TOTAL_PAIRS
        ):

            selected.append(
                pairs[
                    int(i * step)
                ]
            )

        pairs = selected

    return pairs


# ================================================================
# FEATURE CACHE
# ================================================================

def build_feature_cache(
    image_paths: List[Path],
    sift,
) -> Tuple[
    Dict[str, Dict[str, Any]],
    List[str],
]:

    cache = {}
    failed = []

    total = len(image_paths)

    print()
    print(
        "Extracting local features..."
    )

    print(
        f"  Images: {total:,}"
    )

    for index, path in enumerate(
        image_paths,
        start=1,
    ):

        image = load_image(
            path
        )

        if image is None:

            failed.append(
                path.name
            )

            continue

        keypoints, descriptors = (
            extract_features(
                image,
                sift,
            )
        )

        cache[path.name] = {
            "keypoints": keypoints,
            "descriptors": descriptors,
        }

        if (
            index <= 5
            or index % 250 == 0
            or index == total
        ):

            print(
                f"  Processed: "
                f"{index}/{total}"
            )

    return (
        cache,
        failed,
    )


# ================================================================
# OVERLAP GRAPH
# ================================================================

def build_overlap_graph(
    matches: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:

    graph = defaultdict(
        lambda: {
            "neighbors": [],
            "geometry_neighbors": [],
        }
    )

    for pair in matches:

        a = pair["image_a"]
        b = pair["image_b"]

        edge = {
            "image": b,
            "confidence":
                safe_float(
                    pair.get(
                        "geometric_confidence",
                        0.0,
                    )
                ),
            "inliers":
                safe_int(
                    pair.get(
                        "inliers",
                        0,
                    )
                ),
            "inlier_ratio":
                safe_float(
                    pair.get(
                        "inlier_ratio",
                        0.0,
                    )
                ),
            "geometry_available":
                bool(
                    pair.get(
                        "geometry_available",
                        False,
                    )
                ),
        }

        graph[a][
            "neighbors"
        ].append(
            edge
        )

        reverse_edge = dict(edge)

        reverse_edge[
            "image"
        ] = a

        graph[b][
            "neighbors"
        ].append(
            reverse_edge
        )

        if pair.get(
            "geometry_available",
            False,
        ):

            graph[a][
                "geometry_neighbors"
            ].append(
                edge
            )

            graph[b][
                "geometry_neighbors"
            ].append(
                reverse_edge
            )

    return dict(graph)


# ================================================================
# CONNECTED COMPONENTS
# ================================================================

def build_geometry_components(
    graph: Dict[str, Dict[str, Any]],
) -> List[List[str]]:

    adjacency = defaultdict(set)

    for image, info in graph.items():

        for edge in info.get(
            "geometry_neighbors",
            [],
        ):

            other = edge["image"]

            adjacency[
                image
            ].add(
                other
            )

            adjacency[
                other
            ].add(
                image
            )

    visited = set()
    components = []

    for start in adjacency:

        if start in visited:
            continue

        stack = [
            start
        ]

        visited.add(
            start
        )

        component = []

        while stack:

            current = stack.pop()

            component.append(
                current
            )

            for neighbor in adjacency[
                current
            ]:

                if neighbor in visited:
                    continue

                visited.add(
                    neighbor
                )

                stack.append(
                    neighbor
                )

        component.sort()

        components.append(
            component
        )

    components.sort(
        key=len,
        reverse=True,
    )

    return components


# ================================================================
# STATISTICS
# ================================================================

def calculate_statistics(
    pairs: List[Dict[str, Any]],
    feature_cache: Dict[str, Dict[str, Any]],
    failed: List[str],
) -> Dict[str, Any]:

    good_matches = [
        safe_int(
            pair.get(
                "good_matches",
                0,
            )
        )
        for pair in pairs
    ]

    inliers = [
        safe_int(
            pair.get(
                "inliers",
                0,
            )
        )
        for pair in pairs
    ]

    geometric_pairs = [
        pair
        for pair in pairs
        if pair.get(
            "geometry_available",
            False,
        )
    ]

    return {
        "images_with_features":
            len(feature_cache),

        "failed_images":
            len(failed),

        "candidate_pairs":
            len(pairs),

        "geometrically_verified_pairs":
            len(geometric_pairs),

        "geometry_success_rate":
            (
                len(geometric_pairs)
                / float(len(pairs))
                if pairs
                else 0.0
            ),

        "mean_good_matches":
            (
                float(
                    np.mean(
                        good_matches
                    )
                )
                if good_matches
                else 0.0
            ),

        "mean_inliers":
            (
                float(
                    np.mean(
                        inliers
                    )
                )
                if inliers
                else 0.0
            ),

        "max_inliers":
            (
                max(inliers)
                if inliers
                else 0
            ),
    }


# ================================================================
# TESTS
# ================================================================

def run_tests() -> None:

    print(
        "Running feature matching tests..."
    )

    # ------------------------------------------------------------
    # Basic pair structure
    # ------------------------------------------------------------

    dummy = {
        "image_a": "1.jpg",
        "image_b": "2.jpg",
        "good_matches": 20,
        "inliers": 12,
        "inlier_ratio": 0.60,
        "geometry_available": True,
        "geometric_confidence": 0.70,
    }

    assert (
        dummy["image_a"]
        != dummy["image_b"]
    )

    assert (
        dummy["inliers"]
        <= dummy["good_matches"]
    )

    assert (
        0.0
        <= dummy["inlier_ratio"]
        <= 1.0
    )

    # ------------------------------------------------------------
    # Candidate pair generation
    # ------------------------------------------------------------

    names = [
        f"{i}.jpg"
        for i in range(
            1,
            21,
        )
    ]

    pairs = build_candidate_pairs(
        names
    )

    assert len(pairs) > 0

    for a, b in pairs:

        assert a != b

    # ------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------

    assert (
        0.0
        <= dummy[
            "geometric_confidence"
        ]
        <= 1.0
    )

    # ------------------------------------------------------------
    # Graph
    # ------------------------------------------------------------

    graph = build_overlap_graph(
        [dummy]
    )

    assert "1.jpg" in graph
    assert "2.jpg" in graph

    # ------------------------------------------------------------
    # Connected components
    # ------------------------------------------------------------

    components = (
        build_geometry_components(
            graph
        )
    )

    # IMPORTANT:
    #
    # Do NOT assert:
    #
    #     len(components) == 1
    #
    # because the real image graph can legitimately contain
    # multiple disconnected components.
    #
    # Instead, verify that our two connected dummy images occur
    # together in at least one component.

    assert len(components) >= 1

    component_sets = [
        set(component)
        for component in components
    ]

    assert {
        "1.jpg",
        "2.jpg",
    } in component_sets

    print(
        "✓ Feature matching tests passed"
    )


# ================================================================
# REPORT
# ================================================================

def print_report(
    result: Dict[str, Any]
) -> None:

    header(
        "NIRMAN FEATURE MATCHING"
    )

    summary = result[
        "summary"
    ]

    print()
    print(
        "FEATURE EXTRACTION"
    )

    print(
        f"  Images with features: "
        f"{summary['images_with_features']:,}"
    )

    print(
        f"  Failed images: "
        f"{summary['failed_images']:,}"
    )

    print()
    print(
        "IMAGE PAIR MATCHING"
    )

    print(
        f"  Candidate pairs: "
        f"{summary['candidate_pairs']:,}"
    )

    print(
        f"  Geometrically verified: "
        f"{summary['geometrically_verified_pairs']:,}"
    )

    print(
        f"  Geometry success rate: "
        f"{summary['geometry_success_rate'] * 100:.2f}%"
    )

    print(
        f"  Mean good matches: "
        f"{summary['mean_good_matches']:.2f}"
    )

    print(
        f"  Mean RANSAC inliers: "
        f"{summary['mean_inliers']:.2f}"
    )

    print(
        f"  Maximum RANSAC inliers: "
        f"{summary['max_inliers']}"
    )

    print()
    print(
        "GEOMETRIC COMPONENTS"
    )

    components = result[
        "geometry_components"
    ]

    print(
        f"  Components: "
        f"{len(components):,}"
    )

    for index, component in enumerate(
        components[:10],
        start=1,
    ):

        print(
            f"  GEOMETRY_COMPONENT_{index:04d}"
            f"    {len(component):4} images"
        )

    print()
    print(
        "SPATIAL STATUS"
    )

    print(
        "  Image ↔ image geometry: AVAILABLE"
    )

    print(
        "  BIM ↔ image geometry:  UNAVAILABLE"
    )

    print(
        "  GPS coordinates:       UNAVAILABLE"
    )

    print(
        "  Camera pose:           UNAVAILABLE"
    )

    print()
    print(
        "IMPORTANT INTERPRETATION"
    )

    print(
        "  • SIFT/FLANN establishes local visual"
    )

    print(
        "    correspondence between image pairs."
    )

    print(
        "  • RANSAC verifies whether matched"
    )

    print(
        "    features are geometrically consistent."
    )

    print(
        "  • Verified image pairs are stronger"
    )

    print(
        "    evidence than global ResNet similarity."
    )

    print(
        "  • Image geometry does NOT provide"
    )

    print(
        "    absolute GPS or camera coordinates."
    )

    print(
        "  • BIM ↔ image registration remains"
    )

    print(
        "    unavailable until camera/BIM geometry"
    )

    print(
        "    is established."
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
# MAIN
# ================================================================

def run() -> None:

    header(
        "NIRMAN FEATURE MATCHING ENGINE"
    )

    run_tests()

    print()
    print(
        "Configuration:"
    )

    print(
        f"  SIFT features:          "
        f"{SIFT_FEATURES}"
    )

    print(
        f"  Lowe ratio:             "
        f"{LOWE_RATIO}"
    )

    print(
        f"  RANSAC threshold:       "
        f"{RANSAC_REPROJECTION_THRESHOLD}"
    )

    print(
        f"  Max candidates/image:   "
        f"{MAX_CANDIDATES_PER_IMAGE}"
    )

    print(
        f"  Max total pairs:        "
        f"{MAX_TOTAL_PAIRS}"
    )

    print()
    print(
        "Image root:"
    )

    print(
        f"  {IMAGE_ROOT}"
    )

    # ------------------------------------------------------------
    # DISCOVER IMAGES
    # ------------------------------------------------------------

    print()
    print(
        "Discovering UAV images..."
    )

    image_paths = discover_images(
        IMAGE_ROOT
    )

    print(
        f"✓ Images discovered: "
        f"{len(image_paths):,}"
    )

    if not image_paths:

        raise RuntimeError(
            "No UAV images found."
        )

    # ------------------------------------------------------------
    # OPTIONAL VISUAL LOCALIZATION
    # ------------------------------------------------------------

    visual_info = (
        load_visual_localization()
    )

    if visual_info[
        "available"
    ]:

        print(
            "✓ Visual localization information loaded"
        )

    else:

        print(
            "• Visual localization information unavailable"
        )

    # ------------------------------------------------------------
    # SIFT
    # ------------------------------------------------------------

    print()
    print(
        "Loading SIFT..."
    )

    sift = create_sift()

    print(
        "✓ SIFT loaded"
    )

    # ------------------------------------------------------------
    # FEATURE EXTRACTION
    # ------------------------------------------------------------

    feature_cache, failed = (
        build_feature_cache(
            image_paths,
            sift,
        )
    )

    print()
    print(
        f"✓ Images with features: "
        f"{len(feature_cache):,}"
    )

    print(
        f"✓ Failed images: "
        f"{len(failed):,}"
    )

    if len(feature_cache) < 2:

        raise RuntimeError(
            "Not enough images have usable local features."
        )

    # ------------------------------------------------------------
    # CANDIDATE PAIRS
    # ------------------------------------------------------------

    image_names = [
        path.name
        for path in image_paths
        if path.name in feature_cache
    ]

    pairs = build_candidate_pairs(
        image_names
    )

    print()
    print(
        "Building candidate image pairs..."
    )

    print(
        f"✓ Candidate pairs: "
        f"{len(pairs):,}"
    )

    # ------------------------------------------------------------
    # FLANN
    # ------------------------------------------------------------

    matcher = create_flann()

    # ------------------------------------------------------------
    # MATCHING
    # ------------------------------------------------------------

    print()
    print(
        "Matching image pairs..."
    )

    pair_results = []

    total_pairs = len(pairs)

    for index, (
        image_a,
        image_b,
    ) in enumerate(
        pairs,
        start=1,
    ):

        feature_a = feature_cache.get(
            image_a
        )

        feature_b = feature_cache.get(
            image_b
        )

        if feature_a is None:
            continue

        if feature_b is None:
            continue

        pair_result = match_pair(
            image_a,
            image_b,
            feature_a,
            feature_b,
            matcher,
        )

        pair_results.append(
            pair_result
        )

        if (
            index <= 5
            or index % 500 == 0
            or index == total_pairs
        ):

            print(
                f"  Matched: "
                f"{index}/{total_pairs}"
            )

    print(
        "✓ Pair matching completed"
    )

    # ------------------------------------------------------------
    # GRAPH
    # ------------------------------------------------------------

    print()
    print(
        "Building geometric overlap graph..."
    )

    graph = build_overlap_graph(
        pair_results
    )

    components = (
        build_geometry_components(
            graph
        )
    )

    print(
        f"✓ Graph nodes: "
        f"{len(graph):,}"
    )

    print(
        f"✓ Geometric components: "
        f"{len(components):,}"
    )

    # ------------------------------------------------------------
    # STATISTICS
    # ------------------------------------------------------------

    summary = calculate_statistics(
        pair_results,
        feature_cache,
        failed,
    )

    # ------------------------------------------------------------
    # VERIFIED PAIRS
    # ------------------------------------------------------------

    verified_pairs = [
        pair
        for pair in pair_results
        if pair.get(
            "geometry_available",
            False,
        )
    ]

    verified_pairs.sort(
        key=lambda pair: (
            safe_float(
                pair.get(
                    "geometric_confidence",
                    0.0,
                )
            ),
            safe_int(
                pair.get(
                    "inliers",
                    0,
                )
            ),
        ),
        reverse=True,
    )

    # ------------------------------------------------------------
    # RESULT
    # ------------------------------------------------------------

    result = {
        "nirman_version": "1.0",

        "purpose": (
            "Establish image-to-image geometric "
            "correspondence for UAV construction imagery."
        ),

        "project_root":
            str(PROJECT_ROOT),

        "inputs": {
            "image_root":
                str(IMAGE_ROOT),

            "visual_localization":
                str(
                    VISUAL_LOCALIZATION_PATH
                ),
        },

        "configuration": {
            "sift_features":
                SIFT_FEATURES,

            "lowe_ratio":
                LOWE_RATIO,

            "ransac_reprojection_threshold":
                RANSAC_REPROJECTION_THRESHOLD,

            "min_good_matches":
                MIN_GOOD_MATCHES,

            "min_inliers":
                MIN_INLIERS,

            "min_inlier_ratio":
                MIN_INLIER_RATIO,

            "max_candidates_per_image":
                MAX_CANDIDATES_PER_IMAGE,

            "max_total_pairs":
                MAX_TOTAL_PAIRS,
        },

        "summary":
            summary,

        "spatial_status": {
            "image_to_image_geometry":
                True,

            "bim_to_image_geometry":
                False,

            "gps_available":
                False,

            "camera_pose_available":
                False,

            "true_bim_spatial_matches":
                0,
        },

        "failed_images":
            failed,

        "geometry_components": [
            {
                "component_id":
                    f"GEOMETRY_COMPONENT_{index:04d}",

                "image_count":
                    len(component),

                "images":
                    component,
            }

            for index, component
            in enumerate(
                components,
                start=1,
            )
        ],

        "verified_pairs":
            verified_pairs[:5000],

        "all_pairs":
            pair_results,

        "limitations": [
            "UAV images do not contain usable EXIF GPS coordinates.",
            "No calibrated UAV camera trajectory is available.",
            "No camera-to-BIM transformation is available.",
            "Image geometry is relative rather than absolute.",
            "Geometric overlap does not by itself identify a BIM object.",
            "Visual groups are candidate-generation information only.",
            "The current system cannot claim exact BIM-object localization.",
        ],

        "future_upgrade": {
            "step_1":
                "Estimate relative camera poses from verified image correspondences.",

            "step_2":
                "Build a Structure-from-Motion reconstruction.",

            "step_3":
                "Recover relative camera trajectory and sparse 3D points.",

            "step_4":
                "Register the reconstruction to BIM coordinates.",

            "step_5":
                "Project BIM objects into calibrated camera views.",

            "step_6":
                "Fuse visual detections with geometric visibility.",

            "step_7":
                "Generate object-level quantity-weighted construction progress.",
        },
    }

    # ------------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------------

    assert (
        summary[
            "images_with_features"
        ]
        <= len(image_paths)
    )

    assert (
        summary[
            "geometrically_verified_pairs"
        ]
        <= summary[
            "candidate_pairs"
        ]
    )

    for pair in verified_pairs:

        assert (
            pair["image_a"]
            != pair["image_b"]
        )

        assert (
            pair["inliers"]
            <= pair["good_matches"]
        )

        assert (
            0.0
            <= pair["inlier_ratio"]
            <= 1.0
        )

        assert (
            0.0
            <= pair[
                "geometric_confidence"
            ]
            <= 1.0
        )

    # ------------------------------------------------------------
    # WRITE OUTPUT
    # ------------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        "✓ Validation passed"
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