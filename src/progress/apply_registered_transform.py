"""
NIRMAN — APPLY REGISTERED BIM <-> SFM TRANSFORM

Purpose
-------
Apply the successfully estimated BIM <-> SfM 3D similarity transform
to the reconstructed SfM cameras and landmarks.

Inputs
------
data/processed/progress/sfm_reconstruction.json
data/processed/progress/bim_sfm_registration.json

Output
------
data/processed/progress/registered_sfm_reconstruction.json

Important
---------
The original SfM reconstruction is never modified.

For every reconstruction component:

    registered_xyz =
        scale * R @ sfm_xyz + translation

Camera centers and landmark coordinates are transformed.

Camera rotation matrices are preserved because the similarity transform
between coordinate frames is represented explicitly in the output.

The output retains original coordinates as well as registered coordinates
for traceability.
"""

from __future__ import annotations

import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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

SFM_PATH = (
    PROGRESS
    / "sfm_reconstruction.json"
)

REGISTRATION_PATH = (
    PROGRESS
    / "bim_sfm_registration.json"
)

OUTPUT_PATH = (
    PROGRESS
    / "registered_sfm_reconstruction.json"
)


VERSION = "NIRMAN-REGISTERED-SFM-1.0"

SOURCE_COORDINATE_SYSTEM = (
    "RELATIVE_MONOCULAR_SFM"
)

TARGET_COORDINATE_SYSTEM = (
    "IFC_WORLD_COORDINATES"
)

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
            f"ERROR loading {path}: {exc}"
        )

    return None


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


def finite_matrix3(
    value: Any,
) -> Optional[np.ndarray]:

    try:

        arr = np.asarray(
            value,
            dtype=float,
        )

    except Exception:
        return None

    if arr.shape != (3, 3):
        return None

    if not np.all(
        np.isfinite(arr)
    ):
        return None

    return arr


# ======================================================================
# REGISTRATION TRANSFORM
# ======================================================================

def load_registration_transform(
    data: Dict[str, Any],
) -> Optional[Dict[str, Any]]:

    registration = data.get(
        "registration",
        {},
    )

    if not isinstance(
        registration,
        dict,
    ):
        return None

    status = str(
        registration.get(
            "status",
            ""
        )
    ).upper()

    if status != "REGISTERED":

        print(
            "ERROR: Registration status is not REGISTERED."
        )

        print(
            f"Current status: {status or 'UNKNOWN'}"
        )

        return None

    transform = (
        registration.get(
            "transform"
        )
        or registration.get(
            "similarity_transform"
        )
        or {}
    )

    if not isinstance(
        transform,
        dict,
    ):
        transform = {}

    # --------------------------------------------------------------
    # Rotation
    # --------------------------------------------------------------

    rotation = (
        transform.get(
            "rotation"
        )
        or registration.get(
            "rotation"
        )
    )

    # --------------------------------------------------------------
    # Translation
    # --------------------------------------------------------------

    translation = (
        transform.get(
            "translation"
        )
        or registration.get(
            "translation"
        )
    )

    # --------------------------------------------------------------
    # Scale
    # --------------------------------------------------------------

    scale = (
        transform.get(
            "scale"
        )
    )

    if scale is None:
        scale = registration.get(
            "scale"
        )

    R = finite_matrix3(
        rotation
    )

    t = finite_vec(
        translation
    )

    try:
        s = float(scale)
    except Exception:
        s = float("nan")

    if R is None:

        print(
            "ERROR: Registration rotation missing."
        )

        return None

    if t is None:

        print(
            "ERROR: Registration translation missing."
        )

        return None

    if not math.isfinite(s):

        print(
            "ERROR: Registration scale missing."
        )

        return None

    if abs(s) <= EPS:

        print(
            "ERROR: Registration scale is zero."
        )

        return None

    return {
        "rotation": R,
        "translation": t,
        "scale": s,
    }


# ======================================================================
# TRANSFORM
# ======================================================================

def apply_transform(
    xyz: np.ndarray,
    transform: Dict[str, Any],
) -> np.ndarray:

    R = transform[
        "rotation"
    ]

    t = transform[
        "translation"
    ]

    scale = float(
        transform[
            "scale"
        ]
    )

    return (
        scale
        * (
            R
            @ xyz
        )
        + t
    )


def validate_rotation(
    R: np.ndarray,
) -> Dict[str, Any]:

    should_be_identity = (
        R.T @ R
    )

    orthogonality_error = float(
        np.linalg.norm(
            should_be_identity
            - np.eye(3)
        )
    )

    determinant = float(
        np.linalg.det(R)
    )

    return {
        "orthogonality_error":
            orthogonality_error,

        "determinant":
            determinant,

        "valid":
            bool(
                orthogonality_error
                < 1e-3
                and abs(
                    determinant - 1.0
                )
                < 1e-3
            ),
    }


# ======================================================================
# CAMERA TRANSFORMATION
# ======================================================================

def transform_camera(
    camera: Dict[str, Any],
    transform: Dict[str, Any],
) -> Dict[str, Any]:

    output = copy.deepcopy(
        camera
    )

    center = finite_vec(
        camera.get(
            "camera_center"
        )
    )

    if center is not None:

        registered = apply_transform(
            center,
            transform,
        )

        output[
            "original_camera_center"
        ] = center.tolist()

        output[
            "registered_camera_center"
        ] = registered.tolist()

        output[
            "camera_center"
        ] = registered.tolist()

        output[
            "camera_center_coordinate_system"
        ] = TARGET_COORDINATE_SYSTEM

    # --------------------------------------------------------------
    # Preserve original rotation.
    #
    # The original camera rotation is kept untouched for traceability.
    # --------------------------------------------------------------

    if "rotation" in camera:

        output[
            "original_rotation"
        ] = copy.deepcopy(
            camera[
                "rotation"
            ]
        )

        output[
            "rotation_coordinate_system"
        ] = (
            "PRESERVED_SFM_CAMERA_ORIENTATION"
        )

    output[
        "coordinate_system"
    ] = TARGET_COORDINATE_SYSTEM

    output[
        "absolute_scale"
    ] = True

    output[
        "absolute_position"
    ] = True

    return output


# ======================================================================
# LANDMARK TRANSFORMATION
# ======================================================================

def transform_landmark(
    landmark: Dict[str, Any],
    transform: Dict[str, Any],
) -> Dict[str, Any]:

    output = copy.deepcopy(
        landmark
    )

    xyz = finite_vec(
        landmark.get(
            "xyz"
        )
    )

    if xyz is None:

        return output

    registered = apply_transform(
        xyz,
        transform,
    )

    output[
        "original_xyz"
    ] = xyz.tolist()

    output[
        "registered_xyz"
    ] = registered.tolist()

    # Keep xyz as the active registered coordinate.
    output[
        "xyz"
    ] = registered.tolist()

    output[
        "coordinate_system"
    ] = TARGET_COORDINATE_SYSTEM

    output[
        "absolute_scale"
    ] = True

    output[
        "absolute_position"
    ] = True

    return output


# ======================================================================
# COMPONENT TRANSFORMATION
# ======================================================================

def transform_component(
    component: Dict[str, Any],
    transform: Dict[str, Any],
) -> Dict[str, Any]:

    output = copy.deepcopy(
        component
    )

    cameras = component.get(
        "cameras",
        {}
    )

    if isinstance(
        cameras,
        dict,
    ):

        registered_cameras = {}

        for image_name, camera in cameras.items():

            if not isinstance(
                camera,
                dict,
            ):
                registered_cameras[
                    image_name
                ] = copy.deepcopy(
                    camera
                )

                continue

            registered_cameras[
                image_name
            ] = transform_camera(
                camera,
                transform,
            )

        output[
            "cameras"
        ] = registered_cameras

    landmarks = component.get(
        "landmarks",
        []
    )

    if isinstance(
        landmarks,
        list,
    ):

        output[
            "landmarks"
        ] = [
            transform_landmark(
                landmark,
                transform,
            )
            if isinstance(
                landmark,
                dict,
            )
            else copy.deepcopy(
                landmark
            )
            for landmark in landmarks
        ]

    output[
        "original_coordinate_system"
    ] = component.get(
        "coordinate_system",
        SOURCE_COORDINATE_SYSTEM,
    )

    output[
        "coordinate_system"
    ] = TARGET_COORDINATE_SYSTEM

    output[
        "original_absolute_scale"
    ] = component.get(
        "absolute_scale",
        False,
    )

    output[
        "original_absolute_position"
    ] = component.get(
        "absolute_position",
        False,
    )

    output[
        "absolute_scale"
    ] = True

    output[
        "absolute_position"
    ] = True

    output[
        "registration_applied"
    ] = True

    return output


# ======================================================================
# GLOBAL STATISTICS
# ======================================================================

def reconstruction_statistics(
    components: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:

    component_count = 0
    camera_count = 0
    landmark_count = 0

    valid_camera_centers = 0
    valid_landmarks = 0

    for component in components:

        if not isinstance(
            component,
            dict,
        ):
            continue

        component_count += 1

        cameras = component.get(
            "cameras",
            {}
        )

        if isinstance(
            cameras,
            dict,
        ):

            camera_count += len(
                cameras
            )

            for camera in cameras.values():

                if not isinstance(
                    camera,
                    dict,
                ):
                    continue

                if (
                    finite_vec(
                        camera.get(
                            "camera_center"
                        )
                    )
                    is not None
                ):
                    valid_camera_centers += 1

        landmarks = component.get(
            "landmarks",
            []
        )

        if isinstance(
            landmarks,
            list,
        ):

            landmark_count += len(
                landmarks
            )

            for landmark in landmarks:

                if not isinstance(
                    landmark,
                    dict,
                ):
                    continue

                if (
                    finite_vec(
                        landmark.get(
                            "xyz"
                        )
                    )
                    is not None
                ):
                    valid_landmarks += 1

    return {
        "components":
            component_count,

        "cameras":
            camera_count,

        "landmarks":
            landmark_count,

        "valid_camera_centers":
            valid_camera_centers,

        "valid_landmarks":
            valid_landmarks,
    }


# ======================================================================
# TESTS
# ======================================================================

def run_tests() -> None:

    print(
        "Running registered-SfM transformation tests..."
    )

    transform = {
        "rotation":
            np.eye(3),

        "translation":
            np.array(
                [1.0, 2.0, 3.0]
            ),

        "scale":
            2.0,
    }

    # --------------------------------------------------------------
    # Transform test
    # --------------------------------------------------------------

    point = np.array(
        [1.0, 2.0, 3.0]
    )

    result = apply_transform(
        point,
        transform,
    )

    expected = np.array(
        [3.0, 6.0, 9.0]
    )

    assert np.allclose(
        result,
        expected,
    )

    print(
        "✓ Similarity-transform application test passed"
    )

    # --------------------------------------------------------------
    # Rotation test
    # --------------------------------------------------------------

    R = np.eye(3)

    validation = validate_rotation(
        R
    )

    assert validation[
        "valid"
    ]

    print(
        "✓ Rotation validation test passed"
    )

    # --------------------------------------------------------------
    # Camera test
    # --------------------------------------------------------------

    camera = {
        "image": "test.jpg",
        "camera_center": [
            1.0,
            2.0,
            3.0,
        ],
        "rotation": [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
    }

    camera_out = transform_camera(
        camera,
        transform,
    )

    assert (
        camera_out[
            "camera_center"
        ]
        == [
            3.0,
            6.0,
            9.0,
        ]
    )

    print(
        "✓ Camera transformation test passed"
    )

    # --------------------------------------------------------------
    # Landmark test
    # --------------------------------------------------------------

    landmark = {
        "landmark_id": "L1",
        "xyz": [
            1.0,
            2.0,
            3.0,
        ],
    }

    landmark_out = transform_landmark(
        landmark,
        transform,
    )

    assert (
        landmark_out[
            "xyz"
        ]
        == [
            3.0,
            6.0,
            9.0,
        ]
    )

    print(
        "✓ Landmark transformation test passed"
    )

    print(
        "✓ All registered-SfM transformation tests passed"
    )


# ======================================================================
# MAIN
# ======================================================================

def run() -> Dict[str, Any]:

    print(
        "=" * 78
    )

    print(
        "NIRMAN BIM / SFM REGISTERED GEOMETRY ENGINE"
    )

    print(
        "=" * 78
    )

    run_tests()

    # ==============================================================
    # LOAD RECONSTRUCTION
    # ==============================================================

    print()

    print(
        "Loading SfM reconstruction..."
    )

    sfm_data = load_json(
        SFM_PATH
    )

    if sfm_data is None:

        raise FileNotFoundError(
            f"Could not load {SFM_PATH}"
        )

    components = sfm_data.get(
        "components",
        []
    )

    if not isinstance(
        components,
        list,
    ):

        raise ValueError(
            "sfm_reconstruction.json "
            "does not contain a valid components list."
        )

    print(
        f"✓ SfM components loaded: "
        f"{len(components)}"
    )

    # ==============================================================
    # LOAD REGISTRATION
    # ==============================================================

    print()

    print(
        "Loading BIM ↔ SfM registration..."
    )

    registration_data = load_json(
        REGISTRATION_PATH
    )

    if registration_data is None:

        raise FileNotFoundError(
            f"Could not load {REGISTRATION_PATH}"
        )

    transform = load_registration_transform(
        registration_data
    )

    if transform is None:

        raise RuntimeError(
            "A valid REGISTERED similarity transform "
            "could not be loaded."
        )

    print(
        "✓ Registered transform loaded"
    )

    rotation = transform[
        "rotation"
    ]

    translation = transform[
        "translation"
    ]

    scale = transform[
        "scale"
    ]

    rotation_validation = validate_rotation(
        rotation
    )

    print(
        f"✓ Scale: {scale:.8f}"
    )

    print(
        "✓ Translation: "
        + str(
            [
                round(float(x), 8)
                for x in translation
            ]
        )
    )

    print(
        "✓ Rotation matrix validated: "
        + str(
            rotation_validation[
                "valid"
            ]
        )
    )

    # ==============================================================
    # TRANSFORM COMPONENTS
    # ==============================================================

    print()

    print(
        "Applying registered transform..."
    )

    registered_components = []

    for index, component in enumerate(
        components,
        start=1,
    ):

        if not isinstance(
            component,
            dict,
        ):

            registered_components.append(
                copy.deepcopy(
                    component
                )
            )

            continue

        registered = transform_component(
            component,
            transform,
        )

        registered_components.append(
            registered
        )

        if index <= 5:

            component_id = component.get(
                "component_id",
                f"COMPONENT_{index}",
            )

            camera_count = len(
                component.get(
                    "cameras",
                    {}
                )
            ) if isinstance(
                component.get(
                    "cameras",
                    {}
                ),
                dict,
            ) else 0

            landmark_count = len(
                component.get(
                    "landmarks",
                    []
                )
            ) if isinstance(
                component.get(
                    "landmarks",
                    []
                ),
                list,
            ) else 0

            print(
                f"  ✓ {component_id}: "
                f"{camera_count} cameras, "
                f"{landmark_count} landmarks"
            )

    print(
        f"✓ Transformed components: "
        f"{len(registered_components)}"
    )

    # ==============================================================
    # BUILD OUTPUT
    # ==============================================================

    original_stats = reconstruction_statistics(
        components
    )

    registered_stats = reconstruction_statistics(
        registered_components
    )

    output = copy.deepcopy(
        sfm_data
    )

    output[
        "nirman_version"
    ] = VERSION

    output[
        "generated_at"
    ] = now_iso()

    output[
        "purpose"
    ] = (
        "SfM reconstruction transformed "
        "from relative monocular coordinates "
        "into the registered BIM/IFC world coordinate frame."
    )

    output[
        "components"
    ] = registered_components

    output[
        "registration"
    ] = {
        "status": "APPLIED",

        "source":
            str(
                REGISTRATION_PATH
            ),

        "transform_type":
            "3D_SIMILARITY",

        "source_coordinate_system":
            SOURCE_COORDINATE_SYSTEM,

        "target_coordinate_system":
            TARGET_COORDINATE_SYSTEM,

        "scale":
            float(scale),

        "rotation":
            rotation.tolist(),

        "translation":
            translation.tolist(),

        "rotation_validation":
            rotation_validation,

        "control_points":
            registration_data.get(
                "control_points",
                registration_data.get(
                    "summary",
                    {}
                ).get(
                    "control_points"
                )
            ),

        "inliers":
            registration_data.get(
                "summary",
                {}
            ).get(
                "inliers"
            ),

        "inlier_rmse":
            registration_data.get(
                "summary",
                {}
            ).get(
                "inlier_rmse"
            ),
    }

    output[
        "original_reconstruction_statistics"
    ] = original_stats

    output[
        "registered_reconstruction_statistics"
    ] = registered_stats

    output[
        "spatial_status"
    ] = {
        "relative_sfm_geometry":
            True,

        "ifc_world_geometry":
            True,

        "bim_sfm_registration":
            True,

        "registered_sfm_geometry":
            True,

        "absolute_scale":
            True,

        "absolute_position":
            True,

        "gps_coordinates":
            False,
    }

    output[
        "coordinate_systems"
    ] = {
        "original":
            SOURCE_COORDINATE_SYSTEM,

        "registered":
            TARGET_COORDINATE_SYSTEM,

        "bim":
            "IFC_WORLD_COORDINATES",
    }

    output[
        "important_interpretation"
    ] = [
        (
            "Original SfM coordinates are preserved "
            "inside each camera and landmark record."
        ),
        (
            "Registered coordinates are expressed "
            "in the BIM/IFC world coordinate frame."
        ),
        (
            "The registered geometry is suitable "
            "for subsequent BIM ↔ reality spatial analysis."
        ),
        (
            "The similarity transform accounts for "
            "rotation, translation, and monocular scale."
        ),
        (
            "Registration does not by itself prove "
            "that a BIM element is physically installed."
        ),
        (
            "Construction-element detection and "
            "BIM ↔ reality correspondence remain "
            "the next ML stages."
        ),
    ]

    output[
        "next_stage"
    ] = {
        "name":
            "BIM_REALITY_SPATIAL_CORRESPONDENCE",

        "description":
            (
                "Compare registered SfM geometry "
                "and visual evidence against BIM "
                "elements before construction-progress "
                "classification."
            ),
    }

    # ==============================================================
    # SAVE
    # ==============================================================

    save_json(
        OUTPUT_PATH,
        output,
    )

    # ==============================================================
    # SUMMARY
    # ==============================================================

    print()

    print(
        "✓ Registered reconstruction written"
    )

    print()

    print(
        "=" * 78
    )

    print(
        "NIRMAN REGISTERED SFM SUMMARY"
    )

    print(
        "=" * 78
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
        f"  Components: "
        f"{original_stats['components']}"
    )

    print(
        f"  Cameras: "
        f"{original_stats['cameras']}"
    )

    print(
        f"  Landmarks: "
        f"{original_stats['landmarks']}"
    )

    print()

    print(
        "REGISTERED GEOMETRY"
    )

    print(
        f"  Components: "
        f"{registered_stats['components']}"
    )

    print(
        f"  Cameras: "
        f"{registered_stats['cameras']}"
    )

    print(
        f"  Landmarks: "
        f"{registered_stats['landmarks']}"
    )

    print()

    print(
        "TRANSFORM"
    )

    print(
        "  Type: 3D_SIMILARITY"
    )

    print(
        f"  Scale: {scale:.8f}"
    )

    print(
        "  Translation: "
        + str(
            [
                round(float(x), 8)
                for x in translation
            ]
        )
    )

    print()

    print(
        "COORDINATE SYSTEM"
    )

    print(
        f"  Source: "
        f"{SOURCE_COORDINATE_SYSTEM}"
    )

    print(
        f"  Target: "
        f"{TARGET_COORDINATE_SYSTEM}"
    )

    print()

    print(
        "SPATIAL STATUS"
    )

    print(
        "  ✓ BIM ↔ SfM registration: AVAILABLE"
    )

    print(
        "  ✓ Registered SfM geometry: AVAILABLE"
    )

    print(
        "  ✓ Absolute scale: AVAILABLE"
    )

    print(
        "  ✗ GPS coordinates: UNAVAILABLE"
    )

    print()

    print(
        "NEXT STAGE"
    )

    print(
        "  BIM_REALITY_SPATIAL_CORRESPONDENCE"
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

    return output


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run()