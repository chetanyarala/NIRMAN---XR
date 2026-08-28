# ======================================================================
# NIRMAN BIM / SFM COORDINATE REGISTRATION ENGINE
# ======================================================================
#
# Purpose
# -------
# Registers relative monocular SfM coordinates into IFC/BIM world
# coordinates using explicitly human-verified BIM <-> SfM control
# points.
#
# Transform:
#
#     BIM = scale * R * SfM + translation
#
# where:
#     R            = 3D rotation matrix
#     scale        = monocular scale
#     translation  = world-coordinate translation
#
# IMPORTANT
# ---------
# This module NEVER creates BIM/SfM correspondences automatically.
# It only consumes explicitly verified control points.
#
# RANSAC is used to reject inconsistent verified control points.
#
# Registration does NOT prove that an object is installed.
#
# ======================================================================

from __future__ import annotations

import json
import math
import random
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

SFM_PATH = PROGRESS / "sfm_reconstruction.json"
IFC_PATH = PROGRESS / "ifc_geometry.json"

TRACK_PATH = PROGRESS / "landmark_tracks.json"
REFINE_PATH = PROGRESS / "track_refinement.json"
ML_PATH = PROGRESS / "visual_progress_ml.json"

CONTROL_PATH = (
    PROGRESS
    / "bim_sfm_control_points.json"
)

OUTPUT_PATH = (
    PROGRESS
    / "bim_sfm_registration.json"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

VERSION = "NIRMAN-REG-2.0"

# Minimum number needed to mathematically estimate a 3D similarity
# transform robustly.
MIN_CONTROL_POINTS = 3

# Minimum number of RANSAC inliers required before we can consider
# registration.
ROBUST_MIN_POINTS = 4

# Residual threshold in IFC/BIM coordinate units.
#
# IMPORTANT:
# Do NOT blindly increase this just to force REGISTERED.
#
# If the BIM model is metric, this represents approximately metres.
INLIER_THRESHOLD = 0.50

# Maximum acceptable RMSE among RANSAC INLIERS.
#
# This is deliberately separate from the all-point RMSE.
MAX_INLIER_RMSE = 0.50

# Maximum acceptable mean residual among RANSAC INLIERS.
MAX_INLIER_MEAN = 0.50

# Maximum acceptable residual for an individual inlier.
MAX_INLIER_MAX_RESIDUAL = 1.00

# Minimum acceptable fraction of all verified control points that
# survive RANSAC.
MIN_INLIER_RATIO = 0.75

# RANSAC settings.
RANSAC_ITERATIONS = 1000
RANSAC_SEED = 42

# Numerical tolerance.
EPS = 1e-12


# ======================================================================
# BASIC HELPERS
# ======================================================================

def now_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def load_json(
    path: Path,
) -> Optional[Dict[str, Any]]:

    if not path.exists():
        return None

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        if isinstance(data, dict):
            return data

    except Exception as exc:
        print(
            f"⚠ Failed to load JSON: {path}"
        )
        print(
            f"  Reason: {exc}"
        )

    return None


def write_json(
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
        value = float(value)

        if math.isfinite(value):
            return value

    except Exception:
        pass

    return default


def finite_vec(
    value: Any,
) -> Optional[np.ndarray]:

    if value is None:
        return None

    try:
        arr = np.asarray(
            value,
            dtype=float,
        ).reshape(-1)

    except Exception:
        return None

    if arr.size != 3:
        return None

    if not np.all(
        np.isfinite(arr)
    ):
        return None

    return arr


def clamp(
    value: float,
    low: float,
    high: float,
) -> float:

    return max(
        low,
        min(
            high,
            value,
        ),
    )


# ======================================================================
# CONTROL-POINT LOADING
# ======================================================================

def iter_control_records(
    data: Dict[str, Any],
) -> Iterable[Dict[str, Any]]:
    """
    Accept the canonical verifier output:

        verified_control_points

    and several legacy layouts.
    """

    # Canonical NIRMAN verifier output.
    canonical = data.get(
        "verified_control_points"
    )

    if isinstance(
        canonical,
        list,
    ):
        for item in canonical:
            if isinstance(
                item,
                dict,
            ):
                yield item

        return

    # Legacy layouts.
    for key in (
        "control_points",
        "correspondences",
        "verified_correspondences",
        "points",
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


def parse_control_point(
    item: Dict[str, Any],
    index: int,
) -> Optional[Dict[str, Any]]:

    # --------------------------------------------------------------
    # IMPORTANT:
    # Canonical verifier records must explicitly be VERIFIED.
    # --------------------------------------------------------------

    status = str(
        item.get(
            "verification_status",
            "VERIFIED",
        )
    ).upper()

    if status not in (
        "VERIFIED",
        "ACCEPTED",
    ):
        return None

    # --------------------------------------------------------------
    # SfM coordinate
    # --------------------------------------------------------------

    sfm_value = None

    for key in (
        "sfm_xyz",
        "sfm",
        "sfm_point",
        "source",
        "source_xyz",
        "relative",
        "relative_xyz",
    ):

        if key in item:
            sfm_value = item[key]
            break

    # If sfm is a dictionary.
    if isinstance(
        sfm_value,
        dict,
    ):

        for key in (
            "xyz",
            "point",
            "coordinates",
        ):

            if key in sfm_value:
                sfm_value = sfm_value[key]
                break

    # --------------------------------------------------------------
    # BIM coordinate
    # --------------------------------------------------------------

    bim_value = None

    for key in (
        "bim_xyz",
        "bim",
        "bim_point",
        "target",
        "target_xyz",
        "world",
        "world_xyz",
        "ifc",
        "ifc_xyz",
    ):

        if key in item:
            bim_value = item[key]
            break

    # If bim is a dictionary.
    if isinstance(
        bim_value,
        dict,
    ):

        for key in (
            "xyz",
            "point",
            "coordinates",
            "centroid",
        ):

            if key in bim_value:
                bim_value = bim_value[key]
                break

    sfm = finite_vec(
        sfm_value
    )

    bim = finite_vec(
        bim_value
    )

    if (
        sfm is None
        or bim is None
    ):
        return None

    return {
        "id": str(
            item.get(
                "control_point_id",
                item.get(
                    "id",
                    item.get(
                        "name",
                        f"CP{index + 1:04d}",
                    ),
                ),
            )
        ),

        "review_id": item.get(
            "review_id"
        ),

        "sfm_track_id": item.get(
            "sfm_track_id"
        ),

        "bim_global_id": item.get(
            "bim_global_id"
        ),

        "sfm": sfm,

        "bim": bim,

        "weight": max(
            0.0,
            scalar(
                item.get(
                    "weight",
                    1.0,
                ),
                1.0,
            ),
        ),

        "source":
            "EXPLICIT_VERIFIED_CONTROL_POINT",

        "verification_method":
            item.get(
                "verification_method",
                "HUMAN_VISUAL_VERIFICATION",
            ),

        "verification_notes":
            item.get(
                "verification_notes"
            ),

        "source_images":
            list(
                item.get(
                    "source_images",
                    [],
                )
                or []
            ),
    }


def load_control_points() -> Tuple[
    List[Dict[str, Any]],
    Dict[str, Any],
]:

    if not CONTROL_PATH.exists():

        return [], {
            "exists": False,
            "path": str(
                CONTROL_PATH
            ),
            "reason":
                "CONTROL_POINT_FILE_NOT_FOUND",
        }

    data = load_json(
        CONTROL_PATH
    )

    if data is None:

        return [], {
            "exists": False,
            "path": str(
                CONTROL_PATH
            ),
            "reason":
                "CONTROL_POINT_FILE_INVALID",
        }

    raw_records = list(
        iter_control_records(
            data
        )
    )

    controls = []

    for i, item in enumerate(
        raw_records
    ):

        point = parse_control_point(
            item,
            i,
        )

        if point is not None:
            controls.append(
                point
            )

    return controls, {
        "exists": True,
        "path": str(
            CONTROL_PATH
        ),
        "raw_records": len(
            raw_records
        ),
        "valid_records": len(
            controls
        ),
    }


# ======================================================================
# GEOMETRY VALIDATION
# ======================================================================

def centered_rank(
    points: np.ndarray,
) -> int:

    if (
        points.ndim != 2
        or points.shape[1] != 3
    ):
        return 0

    centered = (
        points
        - np.mean(
            points,
            axis=0,
            keepdims=True,
        )
    )

    try:

        return int(
            np.linalg.matrix_rank(
                centered,
                tol=1e-9,
            )
        )

    except Exception:
        return 0


def validate_control_geometry(
    controls: Sequence[
        Dict[str, Any]
    ],
) -> Dict[str, Any]:

    if not controls:

        return {
            "valid": False,
            "reason":
                "NO_CONTROL_POINTS",
            "sfm_rank": 0,
            "bim_rank": 0,
            "control_points": 0,
        }

    sfm = np.stack(
        [
            p["sfm"]
            for p in controls
        ],
        axis=0,
    )

    bim = np.stack(
        [
            p["bim"]
            for p in controls
        ],
        axis=0,
    )

    sfm_rank = centered_rank(
        sfm
    )

    bim_rank = centered_rank(
        bim
    )

    enough = (
        len(controls)
        >= MIN_CONTROL_POINTS
    )

    non_degenerate = (
        sfm_rank >= 2
        and bim_rank >= 2
    )

    return {
        "valid":
            bool(
                enough
                and non_degenerate
            ),

        "reason":
            (
                "OK"
                if (
                    enough
                    and non_degenerate
                )
                else
                "DEGENERATE_OR_INSUFFICIENT_GEOMETRY"
            ),

        "control_points":
            len(controls),

        "sfm_rank":
            sfm_rank,

        "bim_rank":
            bim_rank,

        "minimum_required":
            MIN_CONTROL_POINTS,
    }


# ======================================================================
# UMeyama 3D SIMILARITY TRANSFORM
# ======================================================================

def estimate_similarity(
    source: np.ndarray,
    target: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """
    Estimate:

        target ~= scale * R @ source + t

    using the Umeyama least-squares similarity transform.
    """

    if (
        source.ndim != 2
        or target.ndim != 2
        or source.shape != target.shape
        or source.shape[1] != 3
        or len(source) < 3
    ):
        return None

    if not (
        np.all(
            np.isfinite(source)
        )
        and np.all(
            np.isfinite(target)
        )
    ):
        return None

    source_mean = np.mean(
        source,
        axis=0,
    )

    target_mean = np.mean(
        target,
        axis=0,
    )

    source_centered = (
        source
        - source_mean
    )

    target_centered = (
        target
        - target_mean
    )

    variance = np.mean(
        np.sum(
            source_centered
            * source_centered,
            axis=1,
        )
    )

    if variance <= EPS:
        return None

    covariance = (
        target_centered.T
        @ source_centered
        / len(source)
    )

    try:

        U, S, Vt = np.linalg.svd(
            covariance
        )

    except np.linalg.LinAlgError:
        return None

    D = np.eye(3)

    if np.linalg.det(
        U @ Vt
    ) < 0:

        D[-1, -1] = -1.0

    R = (
        U
        @ D
        @ Vt
    )

    scale = (
        np.sum(
            S
            * np.diag(D)
        )
        / variance
    )

    if (
        not math.isfinite(
            float(scale)
        )
        or scale <= EPS
    ):
        return None

    translation = (
        target_mean
        - scale
        * (
            R
            @ source_mean
        )
    )

    if not (
        np.all(
            np.isfinite(R)
        )
        and np.all(
            np.isfinite(
                translation
            )
        )
    ):
        return None

    return {
        "scale":
            float(scale),

        "rotation":
            R.tolist(),

        "translation":
            translation.tolist(),
    }


def apply_transform(
    points: np.ndarray,
    transform: Dict[str, Any],
) -> np.ndarray:

    R = np.asarray(
        transform[
            "rotation"
        ],
        dtype=float,
    ).reshape(
        3,
        3,
    )

    t = np.asarray(
        transform[
            "translation"
        ],
        dtype=float,
    ).reshape(
        3
    )

    scale = float(
        transform[
            "scale"
        ]
    )

    return (
        scale
        * (
            points
            @ R.T
        )
        + t
    )


# ======================================================================
# TRANSFORM QUALITY
# ======================================================================

def residuals(
    controls: Sequence[
        Dict[str, Any]
    ],
    transform: Dict[str, Any],
) -> np.ndarray:

    if not controls:

        return np.empty(
            (0,),
            dtype=float,
        )

    source = np.stack(
        [
            p["sfm"]
            for p in controls
        ],
        axis=0,
    )

    target = np.stack(
        [
            p["bim"]
            for p in controls
        ],
        axis=0,
    )

    predicted = apply_transform(
        source,
        transform,
    )

    return np.linalg.norm(
        predicted
        - target,
        axis=1,
    )


def safe_rmse(
    errors: np.ndarray,
) -> Optional[float]:

    if errors.size == 0:
        return None

    return float(
        np.sqrt(
            np.mean(
                errors
                * errors
            )
        )
    )


def calculate_metrics(
    controls: Sequence[
        Dict[str, Any]
    ],
    transform: Optional[
        Dict[str, Any]
    ],
) -> Dict[str, Any]:

    if transform is None:

        return {
            "valid": False,
            "control_points":
                len(controls),
            "inliers": 0,
            "outliers":
                len(controls),
            "inlier_ratio": 0.0,

            "all_point_rmse": None,
            "all_point_mean":
                None,
            "all_point_median":
                None,
            "all_point_max":
                None,

            "inlier_rmse": None,
            "inlier_mean":
                None,
            "inlier_median":
                None,
            "inlier_max":
                None,

            "threshold":
                INLIER_THRESHOLD,

            "residuals": [],
            "inlier_mask": [],
        }

    errors = residuals(
        controls,
        transform,
    )

    if errors.size == 0:

        return {
            "valid": False,
            "control_points": 0,
            "inliers": 0,
            "outliers": 0,
            "inlier_ratio": 0.0,

            "all_point_rmse": None,
            "all_point_mean":
                None,
            "all_point_median":
                None,
            "all_point_max":
                None,

            "inlier_rmse": None,
            "inlier_mean":
                None,
            "inlier_median":
                None,
            "inlier_max":
                None,

            "threshold":
                INLIER_THRESHOLD,

            "residuals": [],
            "inlier_mask": [],
        }

    mask = (
        errors
        <= INLIER_THRESHOLD
    )

    inlier_errors = (
        errors[mask]
        if np.any(mask)
        else np.empty(
            (0,),
            dtype=float,
        )
    )

    return {
        "valid": True,

        "control_points":
            int(len(errors)),

        "inliers":
            int(np.sum(mask)),

        "outliers":
            int(np.sum(~mask)),

        "inlier_ratio":
            float(
                np.mean(mask)
            ),

        # ----------------------------------------------------------
        # ALL POINTS
        # ----------------------------------------------------------

        "all_point_rmse":
            safe_rmse(
                errors
            ),

        "all_point_mean":
            float(
                np.mean(errors)
            ),

        "all_point_median":
            float(
                np.median(errors)
            ),

        "all_point_max":
            float(
                np.max(errors)
            ),

        # ----------------------------------------------------------
        # INLIERS ONLY
        # ----------------------------------------------------------

        "inlier_rmse":
            safe_rmse(
                inlier_errors
            ),

        "inlier_mean":
            (
                float(
                    np.mean(
                        inlier_errors
                    )
                )
                if inlier_errors.size
                else None
            ),

        "inlier_median":
            (
                float(
                    np.median(
                        inlier_errors
                    )
                )
                if inlier_errors.size
                else None
            ),

        "inlier_max":
            (
                float(
                    np.max(
                        inlier_errors
                    )
                )
                if inlier_errors.size
                else None
            ),

        "threshold":
            INLIER_THRESHOLD,

        "residuals":
            [
                float(x)
                for x in errors
            ],

        "inlier_mask":
            [
                bool(x)
                for x in mask
            ],
    }


# ======================================================================
# RANSAC
# ======================================================================

def ransac_similarity(
    controls: Sequence[
        Dict[str, Any]
    ],
) -> Tuple[
    Optional[Dict[str, Any]],
    Dict[str, Any],
]:

    n = len(controls)

    if n < MIN_CONTROL_POINTS:

        return None, {
            "status":
                "INSUFFICIENT_CONTROL_POINTS",
            "iterations": 0,
            "best_inliers": 0,
            "best_rmse": None,
            "inlier_indices": [],
        }

    rng = random.Random(
        RANSAC_SEED
    )

    best_transform = None
    best_indices: List[int] = []
    best_inliers = 0
    best_rmse = float(
        "inf"
    )

    iterations = max(
        RANSAC_ITERATIONS,
        1,
    )

    all_indices = list(
        range(n)
    )

    # --------------------------------------------------------------
    # RANSAC
    # --------------------------------------------------------------

    for _ in range(
        iterations
    ):

        try:

            sample_indices = rng.sample(
                all_indices,
                MIN_CONTROL_POINTS,
            )

        except ValueError:
            break

        sample_controls = [
            controls[i]
            for i in sample_indices
        ]

        source = np.stack(
            [
                p["sfm"]
                for p in sample_controls
            ],
            axis=0,
        )

        target = np.stack(
            [
                p["bim"]
                for p in sample_controls
            ],
            axis=0,
        )

        transform = estimate_similarity(
            source,
            target,
        )

        if transform is None:
            continue

        errors = residuals(
            controls,
            transform,
        )

        mask = (
            errors
            <= INLIER_THRESHOLD
        )

        indices = [
            i
            for i, value in enumerate(
                mask
            )
            if value
        ]

        inlier_count = len(
            indices
        )

        if (
            inlier_count
            < MIN_CONTROL_POINTS
        ):
            continue

        inlier_controls = [
            controls[i]
            for i in indices
        ]

        source_in = np.stack(
            [
                p["sfm"]
                for p in inlier_controls
            ],
            axis=0,
        )

        target_in = np.stack(
            [
                p["bim"]
                for p in inlier_controls
            ],
            axis=0,
        )

        refined = estimate_similarity(
            source_in,
            target_in,
        )

        if refined is None:
            continue

        refined_errors = residuals(
            inlier_controls,
            refined,
        )

        rmse = safe_rmse(
            refined_errors
        )

        if rmse is None:
            continue

        # Prefer:
        # 1. More inliers
        # 2. Lower inlier RMSE
        if (
            inlier_count
            > best_inliers
            or (
                inlier_count
                == best_inliers
                and rmse
                < best_rmse
            )
        ):

            best_inliers = (
                inlier_count
            )

            best_rmse = rmse

            best_transform = (
                refined
            )

            best_indices = (
                indices
            )

    if best_transform is None:

        return None, {
            "status":
                "RANSAC_FAILED",
            "iterations":
                iterations,
            "best_inliers": 0,
            "best_rmse": None,
            "inlier_indices": [],
        }

    # --------------------------------------------------------------
    # Final refinement using all RANSAC inliers.
    # --------------------------------------------------------------

    inlier_controls = [
        controls[i]
        for i in best_indices
    ]

    source = np.stack(
        [
            p["sfm"]
            for p in inlier_controls
        ],
        axis=0,
    )

    target = np.stack(
        [
            p["bim"]
            for p in inlier_controls
        ],
        axis=0,
    )

    final_transform = (
        estimate_similarity(
            source,
            target,
        )
    )

    if final_transform is None:
        final_transform = (
            best_transform
        )

    final_inlier_errors = residuals(
        inlier_controls,
        final_transform,
    )

    final_inlier_rmse = (
        safe_rmse(
            final_inlier_errors
        )
    )

    return final_transform, {
        "status":
            "RANSAC_COMPLETE",

        "iterations":
            iterations,

        "best_inliers":
            best_inliers,

        "best_rmse":
            best_rmse,

        "final_inlier_rmse":
            final_inlier_rmse,

        "inlier_indices":
            best_indices,
    }


# ======================================================================
# CONTROL-POINT REPORT
# ======================================================================

def control_report(
    controls: Sequence[
        Dict[str, Any]
    ],
    transform: Optional[
        Dict[str, Any]
    ],
) -> List[Dict[str, Any]]:

    if not controls:
        return []

    if transform is None:

        return [
            {
                "index": i,
                "control_point_id":
                    p.get("id"),
                "sfm_track_id":
                    p.get(
                        "sfm_track_id"
                    ),
                "bim_global_id":
                    p.get(
                        "bim_global_id"
                    ),
                "residual":
                    None,
                "inlier":
                    False,
            }
            for i, p in enumerate(
                controls
            )
        ]

    errors = residuals(
        controls,
        transform,
    )

    report = []

    for i, (
        point,
        error,
    ) in enumerate(
        zip(
            controls,
            errors,
        )
    ):

        report.append(
            {
                "index":
                    i,

                "control_point_id":
                    point.get("id"),

                "review_id":
                    point.get(
                        "review_id"
                    ),

                "sfm_track_id":
                    point.get(
                        "sfm_track_id"
                    ),

                "bim_global_id":
                    point.get(
                        "bim_global_id"
                    ),

                "residual":
                    float(error),

                "inlier":
                    bool(
                        error
                        <= INLIER_THRESHOLD
                    ),

                "sfm_xyz":
                    [
                        float(x)
                        for x in point[
                            "sfm"
                        ]
                    ],

                "bim_xyz":
                    [
                        float(x)
                        for x in point[
                            "bim"
                        ]
                    ],
            }
        )

    return report


# ======================================================================
# LOAD SFM / IFC CONTEXT
# ======================================================================

def load_context_summary() -> Dict[str, Any]:

    sfm_data = load_json(
        SFM_PATH
    )

    ifc_data = load_json(
        IFC_PATH
    )

    sfm_cameras = 0
    bim_objects = 0

    # --------------------------------------------------------------
    # SfM camera count
    # --------------------------------------------------------------

    if isinstance(
        sfm_data,
        dict,
    ):

        cameras = sfm_data.get(
            "cameras",
            {},
        )

        if isinstance(
            cameras,
            dict,
        ):

            sfm_cameras = len(
                cameras
            )

        elif isinstance(
            cameras,
            list,
        ):

            sfm_cameras = len(
                cameras
            )

        else:

            # Some reconstructions store cameras under components.
            components = (
                sfm_data.get(
                    "components",
                    [],
                )
            )

            if isinstance(
                components,
                list,
            ):

                for component in (
                    components
                ):

                    if not isinstance(
                        component,
                        dict,
                    ):
                        continue

                    component_cameras = (
                        component.get(
                            "cameras",
                            {},
                        )
                    )

                    if isinstance(
                        component_cameras,
                        dict,
                    ):

                        sfm_cameras += len(
                            component_cameras
                        )

                    elif isinstance(
                        component_cameras,
                        list,
                    ):

                        sfm_cameras += len(
                            component_cameras
                        )

    # --------------------------------------------------------------
    # BIM object count
    # --------------------------------------------------------------

    if isinstance(
        ifc_data,
        dict,
    ):

        for key in (
            "objects",
            "ifc_objects",
            "elements",
            "entities",
        ):

            value = ifc_data.get(
                key
            )

            if isinstance(
                value,
                list,
            ):

                bim_objects = len(
                    value
                )

                break

    return {
        "sfm_cameras":
            int(sfm_cameras),

        "bim_objects":
            int(bim_objects),

        "sfm_available":
            bool(
                sfm_data is not None
            ),

        "ifc_available":
            bool(
                ifc_data is not None
            ),
    }


# ======================================================================
# REGISTRATION DECISION
# ======================================================================

def registration_decision(
    controls: Sequence[
        Dict[str, Any]
    ],
    transform: Optional[
        Dict[str, Any]
    ],
    metrics: Dict[str, Any],
) -> Tuple[
    str,
    Dict[str, Any],
]:

    if len(controls) < (
        ROBUST_MIN_POINTS
    ):

        return (
            "WAITING_FOR_VERIFIED_CORRESPONDENCES",
            {
                "reason":
                    "INSUFFICIENT_VERIFIED_CONTROL_POINTS",

                "verified_control_points":
                    len(controls),

                "required":
                    ROBUST_MIN_POINTS,
            },
        )

    if transform is None:

        return (
            "REGISTRATION_FAILED",
            {
                "reason":
                    "NO_VALID_SIMILARITY_TRANSFORM",
            },
        )

    inliers = int(
        metrics.get(
            "inliers",
            0,
        )
    )

    ratio = float(
        metrics.get(
            "inlier_ratio",
            0.0,
        )
    )

    inlier_rmse = metrics.get(
        "inlier_rmse"
    )

    inlier_mean = metrics.get(
        "inlier_mean"
    )

    inlier_max = metrics.get(
        "inlier_max"
    )

    # --------------------------------------------------------------
    # IMPORTANT:
    # Registration quality is evaluated using the RANSAC INLIERS.
    #
    # The all-point RMSE is still reported, but an identified
    # outlier must not destroy an otherwise valid robust fit.
    # --------------------------------------------------------------

    enough_inliers = (
        inliers
        >= ROBUST_MIN_POINTS
    )

    good_ratio = (
        ratio
        >= MIN_INLIER_RATIO
    )

    good_rmse = (
        inlier_rmse is not None
        and inlier_rmse
        <= MAX_INLIER_RMSE
    )

    good_mean = (
        inlier_mean is not None
        and inlier_mean
        <= MAX_INLIER_MEAN
    )

    good_max = (
        inlier_max is not None
        and inlier_max
        <= MAX_INLIER_MAX_RESIDUAL
    )

    registered = (
        enough_inliers
        and good_ratio
        and good_rmse
        and good_mean
        and good_max
    )

    if registered:

        return (
            "REGISTERED",
            {
                "reason":
                    "ROBUST_REGISTRATION_PASSED",

                "minimum_inliers":
                    ROBUST_MIN_POINTS,

                "minimum_inlier_ratio":
                    MIN_INLIER_RATIO,

                "max_inlier_rmse":
                    MAX_INLIER_RMSE,

                "max_inlier_mean":
                    MAX_INLIER_MEAN,

                "max_individual_inlier_residual":
                    MAX_INLIER_MAX_RESIDUAL,

                "checks":
                    {
                        "enough_inliers":
                            enough_inliers,

                        "inlier_ratio":
                            good_ratio,

                        "inlier_rmse":
                            good_rmse,

                        "inlier_mean":
                            good_mean,

                        "inlier_max":
                            good_max,
                    },
            },
        )

    return (
        "REGISTRATION_QUALITY_INSUFFICIENT",
        {
            "reason":
                "ROBUST_TRANSFORM_FOUND_BUT_RESIDUAL_QUALITY_FAILED",

            "checks":
                {
                    "enough_inliers":
                        enough_inliers,

                    "inlier_ratio":
                        good_ratio,

                    "inlier_rmse":
                        good_rmse,

                    "inlier_mean":
                        good_mean,

                    "inlier_max":
                        good_max,
                },

            "thresholds":
                {
                    "minimum_inliers":
                        ROBUST_MIN_POINTS,

                    "minimum_inlier_ratio":
                        MIN_INLIER_RATIO,

                    "max_inlier_rmse":
                        MAX_INLIER_RMSE,

                    "max_inlier_mean":
                        MAX_INLIER_MEAN,

                    "max_individual_inlier_residual":
                        MAX_INLIER_MAX_RESIDUAL,
                },
        },
    )


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running BIM/SfM registration tests..."
    )

    # --------------------------------------------------------------
    # Similarity transform test
    # --------------------------------------------------------------

    source = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    angle = (
        math.pi
        / 6.0
    )

    R_true = np.array(
        [
            [
                math.cos(angle),
                -math.sin(angle),
                0.0,
            ],
            [
                math.sin(angle),
                math.cos(angle),
                0.0,
            ],
            [
                0.0,
                0.0,
                1.0,
            ],
        ]
    )

    scale_true = 2.5

    translation_true = np.array(
        [
            3.0,
            -2.0,
            4.0,
        ]
    )

    target = (
        scale_true
        * (
            source
            @ R_true.T
        )
        + translation_true
    )

    estimated = estimate_similarity(
        source,
        target,
    )

    assert estimated is not None

    assert np.isclose(
        estimated["scale"],
        scale_true,
        atol=1e-8,
    )

    assert np.allclose(
        np.asarray(
            estimated[
                "rotation"
            ]
        ),
        R_true,
        atol=1e-8,
    )

    assert np.allclose(
        np.asarray(
            estimated[
                "translation"
            ]
        ),
        translation_true,
        atol=1e-8,
    )

    print(
        "✓ Similarity-transform test passed"
    )

    # --------------------------------------------------------------
    # Coordinate validation
    # --------------------------------------------------------------

    valid = finite_vec(
        [1, 2, 3]
    )

    invalid = finite_vec(
        [1, 2]
    )

    assert valid is not None
    assert invalid is None

    print(
        "✓ Coordinate validation test passed"
    )

    # --------------------------------------------------------------
    # Degenerate control test
    # --------------------------------------------------------------

    degenerate = [
        {
            "sfm":
                np.array(
                    [0.0, 0.0, 0.0]
                ),
            "bim":
                np.array(
                    [0.0, 0.0, 0.0]
                ),
        },
        {
            "sfm":
                np.array(
                    [1.0, 0.0, 0.0]
                ),
            "bim":
                np.array(
                    [1.0, 0.0, 0.0]
                ),
        },
        {
            "sfm":
                np.array(
                    [2.0, 0.0, 0.0]
                ),
            "bim":
                np.array(
                    [2.0, 0.0, 0.0]
                ),
        },
    ]

    geometry = validate_control_geometry(
        degenerate
    )

    assert not geometry[
        "valid"
    ]

    print(
        "✓ Degenerate-control test passed"
    )

    # --------------------------------------------------------------
    # Robust metric test
    # --------------------------------------------------------------

    clean_controls = []

    for i in range(4):

        point = np.array(
            [
                float(i),
                float(i % 2),
                float(i // 2),
            ]
        )

        clean_controls.append(
            {
                "sfm": point,
                "bim": (
                    2.0 * point
                    + np.array(
                        [
                            1.0,
                            2.0,
                            3.0,
                        ]
                    )
                ),
            }
        )

    clean_transform = estimate_similarity(
        np.stack(
            [
                p["sfm"]
                for p in clean_controls
            ]
        ),
        np.stack(
            [
                p["bim"]
                for p in clean_controls
            ]
        ),
    )

    assert clean_transform is not None

    metric = calculate_metrics(
        clean_controls,
        clean_transform,
    )

    assert metric[
        "inliers"
    ] == 4

    assert metric[
        "inlier_rmse"
    ] is not None

    assert metric[
        "inlier_rmse"
    ] < 1e-8

    print(
        "✓ Robust-metric test passed"
    )

    print(
        "✓ All BIM/SfM registration tests passed"
    )


# ======================================================================
# OUTPUT BUILDER
# ======================================================================

def build_output(
    context: Dict[str, Any],
    controls: Sequence[
        Dict[str, Any]
    ],
    transform: Optional[
        Dict[str, Any]
    ],
    metrics: Dict[str, Any],
    ransac_info: Dict[str, Any],
    status: str,
    decision_info: Dict[str, Any],
) -> Dict[str, Any]:

    report = control_report(
        controls,
        transform,
    )

    inlier_ids = [
        item[
            "control_point_id"
        ]
        for item in report
        if item["inlier"]
    ]

    outlier_ids = [
        item[
            "control_point_id"
        ]
        for item in report
        if not item["inlier"]
    ]

    rotation = None
    translation = None
    scale = None

    if transform is not None:

        rotation = transform[
            "rotation"
        ]

        translation = transform[
            "translation"
        ]

        scale = transform[
            "scale"
        ]

    spatial_status = {
        "relative_sfm_geometry":
            bool(
                context[
                    "sfm_available"
                ]
            ),

        "ifc_world_geometry":
            bool(
                context[
                    "ifc_available"
                ]
            ),

        "bim_sfm_registration":
            (
                "AVAILABLE"
                if status
                == "REGISTERED"
                else "UNAVAILABLE"
            ),

        "absolute_scale":
            (
                bool(
                    status
                    == "REGISTERED"
                )
            ),

        "gps_coordinates":
            False,

        "true_bim_spatial_matches":
            0,
    }

    important_interpretation = [
        (
            "A raw BIM/SfM distance is never "
            "treated as a verified correspondence."
        ),
        (
            "Registration requires explicit "
            "human-verified SfM ↔ BIM control points."
        ),
        (
            "A 3D similarity transform handles "
            "rotation, translation, and monocular scale."
        ),
        (
            "RANSAC is used to reject inconsistent "
            "verified control points."
        ),
        (
            "Registration quality is evaluated using "
            "the robust inlier set."
        ),
        (
            "All-point residuals remain visible so "
            "outliers are not hidden."
        ),
        (
            "Registration alone does not prove that "
            "a BIM object is installed."
        ),
    ]

    next_stage = (
        "APPLY_REGISTERED_BIM_SFM_TRANSFORM"
        if status
        == "REGISTERED"
        else
        "COLLECT_VERIFIED_BIM_SFM_CONTROL_POINTS"
    )

    return {
        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "purpose":
            (
                "Robust registration of relative "
                "monocular SfM geometry into "
                "IFC/BIM world coordinates using "
                "explicit human-verified control points."
            ),

        "inputs": {
            "sfm_reconstruction":
                str(
                    SFM_PATH
                ),

            "ifc_geometry":
                str(
                    IFC_PATH
                ),

            "control_points":
                str(
                    CONTROL_PATH
                ),

            "sfm_cameras":
                context[
                    "sfm_cameras"
                ],

            "bim_objects":
                context[
                    "bim_objects"
                ],

            "verified_control_points":
                len(controls),
        },

        "control_points": {
            "verified":
                len(controls),

            "minimum_for_robust_registration":
                ROBUST_MIN_POINTS,

            "inlier_count":
                metrics.get(
                    "inliers",
                    0,
                ),

            "outlier_count":
                metrics.get(
                    "outliers",
                    0,
                ),

            "inlier_ratio":
                metrics.get(
                    "inlier_ratio",
                    0.0,
                ),

            "inlier_ids":
                inlier_ids,

            "outlier_ids":
                outlier_ids,
        },

        "summary": {
            "status":
                status,

            "transform_type":
                (
                    "3D_SIMILARITY"
                    if transform
                    is not None
                    else
                    "NOT_ESTIMATED"
                ),

            "verified_correspondences":
                len(controls),

            "inliers":
                metrics.get(
                    "inliers",
                    0,
                ),

            "outliers":
                metrics.get(
                    "outliers",
                    0,
                ),

            "inlier_ratio":
                metrics.get(
                    "inlier_ratio",
                    0.0,
                ),
        },

        "registration": {
            "status":
                status,

            "transform_type":
                (
                    "3D_SIMILARITY"
                    if transform
                    is not None
                    else
                    "NOT_ESTIMATED"
                ),

            "scale":
                scale,

            "rotation":
                rotation,

            "translation":
                translation,

            "ransac":
                ransac_info,

            "decision":
                decision_info,
        },

        "quality": {
            # ------------------------------------------------------
            # IMPORTANT:
            # Both values are exposed.
            # ------------------------------------------------------

            "all_point_rmse":
                metrics.get(
                    "all_point_rmse"
                ),

            "all_point_mean_residual":
                metrics.get(
                    "all_point_mean"
                ),

            "all_point_median_residual":
                metrics.get(
                    "all_point_median"
                ),

            "all_point_max_residual":
                metrics.get(
                    "all_point_max"
                ),

            "inlier_rmse":
                metrics.get(
                    "inlier_rmse"
                ),

            "inlier_mean_residual":
                metrics.get(
                    "inlier_mean"
                ),

            "inlier_median_residual":
                metrics.get(
                    "inlier_median"
                ),

            "inlier_max_residual":
                metrics.get(
                    "inlier_max"
                ),

            "inlier_threshold":
                INLIER_THRESHOLD,

            "max_allowed_inlier_rmse":
                MAX_INLIER_RMSE,

            "max_allowed_inlier_mean":
                MAX_INLIER_MEAN,

            "max_allowed_inlier_residual":
                MAX_INLIER_MAX_RESIDUAL,

            "residuals":
                metrics.get(
                    "residuals",
                    [],
                ),

            "inlier_mask":
                metrics.get(
                    "inlier_mask",
                    [],
                ),

            "control_point_report":
                report,
        },

        "coordinate_systems": {
            "sfm":
                "RELATIVE_MONOCULAR_SFM",

            "bim":
                "IFC_WORLD_COORDINATES",

            "registered":
                (
                    "IFC_WORLD_COORDINATES"
                    if status
                    == "REGISTERED"
                    else
                    None
                ),
        },

        "spatial_status":
            spatial_status,

        "important_interpretation":
            important_interpretation,

        "next_stage":
            next_stage,
    }


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 70
    )

    print(
        "NIRMAN BIM / SFM COORDINATE REGISTRATION ENGINE"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------------
    # TESTS
    # --------------------------------------------------------------

    run_tests()

    print()

    # --------------------------------------------------------------
    # Context
    # --------------------------------------------------------------

    print(
        "Loading SfM reconstruction..."
    )

    context = load_context_summary()

    print(
        f"✓ SfM cameras loaded: "
        f"{context['sfm_cameras']}"
    )

    print()

    print(
        "Loading IFC geometry..."
    )

    print(
        f"✓ BIM objects loaded: "
        f"{context['bim_objects']}"
    )

    print()

    # --------------------------------------------------------------
    # Control points
    # --------------------------------------------------------------

    print(
        "Loading explicit BIM ↔ SfM control points..."
    )

    controls, control_info = (
        load_control_points()
    )

    print(
        f"✓ Valid control points: "
        f"{len(controls)}"
    )

    print()

    transform = None

    metrics = calculate_metrics(
        controls,
        None,
    )

    ransac_info = {
        "status":
            "NOT_RUN",
        "iterations": 0,
        "best_inliers": 0,
        "best_rmse": None,
        "inlier_indices": [],
    }

    # --------------------------------------------------------------
    # Registration
    # --------------------------------------------------------------

    if len(controls) < (
        ROBUST_MIN_POINTS
    ):

        print(
            "⚠ No sufficient explicit control points supplied"
        )

        status = (
            "WAITING_FOR_VERIFIED_CORRESPONDENCES"
        )

        decision_info = {
            "reason":
                "INSUFFICIENT_VERIFIED_CONTROL_POINTS",

            "verified_control_points":
                len(controls),

            "required":
                ROBUST_MIN_POINTS,
        }

    else:

        print(
            "Validating control-point geometry..."
        )

        geometry = (
            validate_control_geometry(
                controls
            )
        )

        if not geometry[
            "valid"
        ]:

            print(
                "⚠ Control geometry is degenerate"
            )

            status = (
                "REGISTRATION_FAILED"
            )

            decision_info = {
                "reason":
                    geometry[
                        "reason"
                    ]
            }

        else:

            print(
                "✓ Control geometry is non-degenerate"
            )

            print()

            print(
                "Estimating robust similarity transform..."
            )

            transform, ransac_info = (
                ransac_similarity(
                    controls
                )
            )

            if transform is None:

                print(
                    "✗ RANSAC failed"
                )

                status = (
                    "REGISTRATION_FAILED"
                )

                decision_info = {
                    "reason":
                        "RANSAC_FAILED"
                }

            else:

                print(
                    "✓ RANSAC transform estimated"
                )

                metrics = calculate_metrics(
                    controls,
                    transform,
                )

                (
                    status,
                    decision_info,
                ) = registration_decision(
                    controls,
                    transform,
                    metrics,
                )

    # --------------------------------------------------------------
    # Final output
    # --------------------------------------------------------------

    output = build_output(
        context=context,
        controls=controls,
        transform=transform,
        metrics=metrics,
        ransac_info=ransac_info,
        status=status,
        decision_info=decision_info,
    )

    write_json(
        OUTPUT_PATH,
        output,
    )

    print()

    print(
        "✓ Registration output written"
    )

    print()

    print(
        "=" * 70
    )

    print(
        "NIRMAN BIM / SFM COORDINATE REGISTRATION"
    )

    print(
        "=" * 70
    )

    print()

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
        f"  SfM cameras: "
        f"{context['sfm_cameras']}"
    )

    print(
        f"  BIM objects: "
        f"{context['bim_objects']}"
    )

    print(
        f"  Control points: "
        f"{len(controls)}"
    )

    print()

    print(
        "REGISTRATION"
    )

    print(
        f"  Status: "
        f"{status}"
    )

    print(
        f"  Transform type: "
        f"{'3D_SIMILARITY' if transform is not None else 'NOT_ESTIMATED'}"
    )

    print(
        f"  Verified correspondences: "
        f"{len(controls)}"
    )

    print(
        f"  Inliers: "
        f"{metrics.get('inliers', 0)}"
    )

    print(
        f"  Outliers: "
        f"{metrics.get('outliers', 0)}"
    )

    print(
        f"  Inlier ratio: "
        f"{metrics.get('inlier_ratio', 0.0):.3f}"
    )

    if transform is not None:

        print(
            f"  Scale: "
            f"{transform['scale']:.8f}"
        )

        print(
            "  Translation: "
            + str(
                [
                    round(
                        float(x),
                        6,
                    )
                    for x in transform[
                        "translation"
                    ]
                ]
            )
        )

    print()

    print(
        "QUALITY"
    )

    all_rmse = metrics.get(
        "all_point_rmse"
    )

    inlier_rmse = metrics.get(
        "inlier_rmse"
    )

    all_mean = metrics.get(
        "all_point_mean"
    )

    inlier_mean = metrics.get(
        "inlier_mean"
    )

    all_max = metrics.get(
        "all_point_max"
    )

    inlier_max = metrics.get(
        "inlier_max"
    )

    print(
        "  All-point RMSE: "
        + (
            f"{all_rmse:.6f}"
            if all_rmse is not None
            else "UNAVAILABLE"
        )
    )

    print(
        "  Inlier RMSE: "
        + (
            f"{inlier_rmse:.6f}"
            if inlier_rmse is not None
            else "UNAVAILABLE"
        )
    )

    print(
        "  All-point mean residual: "
        + (
            f"{all_mean:.6f}"
            if all_mean is not None
            else "UNAVAILABLE"
        )
    )

    print(
        "  Inlier mean residual: "
        + (
            f"{inlier_mean:.6f}"
            if inlier_mean is not None
            else "UNAVAILABLE"
        )
    )

    print(
        "  All-point maximum residual: "
        + (
            f"{all_max:.6f}"
            if all_max is not None
            else "UNAVAILABLE"
        )
    )

    print(
        "  Inlier maximum residual: "
        + (
            f"{inlier_max:.6f}"
            if inlier_max is not None
            else "UNAVAILABLE"
        )
    )

    print()

    print(
        "CONTROL POINT CLASSIFICATION"
    )

    report = output[
        "quality"
    ][
        "control_point_report"
    ]

    for item in report:

        classification = (
            "INLIER"
            if item["inlier"]
            else "OUTLIER"
        )

        residual = item[
            "residual"
        ]

        residual_text = (
            f"{residual:.6f}"
            if residual is not None
            else "UNAVAILABLE"
        )

        print(
            f"  {classification:7s} "
            f"{item['control_point_id']} "
            f"residual={residual_text}"
        )

    print()

    print(
        "SPATIAL STATUS"
    )

    print(
        f"  Relative SfM geometry: "
        f"{'AVAILABLE' if context['sfm_available'] else 'UNAVAILABLE'}"
    )

    print(
        f"  IFC world geometry: "
        f"{'AVAILABLE' if context['ifc_available'] else 'UNAVAILABLE'}"
    )

    print(
        f"  BIM ↔ SfM registration: "
        f"{output['spatial_status']['bim_sfm_registration']}"
    )

    print(
        f"  Absolute scale: "
        f"{'AVAILABLE' if status == 'REGISTERED' else 'UNAVAILABLE'}"
    )

    print(
        "  GPS coordinates: UNAVAILABLE"
    )

    print()

    print(
        "IMPORTANT INTERPRETATION"
    )

    print(
        "  • A raw BIM/SfM distance is never treated as a verified correspondence."
    )

    print(
        "  • Registration requires explicit human-verified SfM ↔ BIM control points."
    )

    print(
        "  • A similarity transform handles rotation, translation, and monocular scale."
    )

    print(
        "  • RANSAC is used to reject inconsistent verified control points."
    )

    print(
        "  • All-point and inlier residuals are reported separately."
    )

    print(
        "  • REGISTERED requires at least four good RANSAC inliers."
    )

    print(
        "  • Registration alone does not prove that a BIM object is installed."
    )

    print()

    print(
        "NEXT STAGE"
    )

    if status == "REGISTERED":

        print(
            "  APPLY_REGISTERED_BIM_SFM_TRANSFORM"
        )

    elif status == (
        "REGISTRATION_QUALITY_INSUFFICIENT"
    ):

        print(
            "  REVIEW_OUTLIER_CONTROL_POINTS"
        )

    else:

        print(
            "  COLLECT_VERIFIED_BIM_SFM_CONTROL_POINTS"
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

    return output


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run()