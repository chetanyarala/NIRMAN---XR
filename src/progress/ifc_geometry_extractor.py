"""
NIRMAN IFC GEOMETRY EXTRACTION ENGINE

Extracts real spatial geometry from the original IFC files referenced by
bim_progress_inventory_normalized.json.

The extractor preserves:
    - global_id
    - IFC class
    - storey
    - discipline
    - source IFC
    - object placement
    - transformed geometry
    - bounding box
    - centroid
    - dimensions

Important:
    This module extracts BIM geometry only.
    It does NOT claim BIM <-> image registration.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import ifcopenshell
import ifcopenshell.geom


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data/processed/progress/"
    / "bim_progress_inventory_normalized.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/processed/progress/"
    / "ifc_geometry.json"
)


# ================================================================
# SAFE HELPERS
# ================================================================

def safe_float(value: Any) -> Optional[float]:
    try:
        value = float(value)

        if not math.isfinite(value):
            return None

        return value

    except (TypeError, ValueError):
        return None


def vector3(value: Any) -> Optional[List[float]]:
    """
    Convert a 3-element numeric vector into JSON-safe floats.
    """

    try:
        values = list(value)

        if len(values) < 3:
            return None

        result = [
            safe_float(values[0]),
            safe_float(values[1]),
            safe_float(values[2]),
        ]

        if any(v is None for v in result):
            return None

        return result

    except Exception:
        return None


def matrix_to_list(matrix: Any) -> List[List[float]]:
    """
    Convert an IfcOpenShell transformation matrix to JSON.
    """

    result = []

    for row in range(4):

        current = []

        for col in range(4):

            try:
                value = safe_float(matrix[row][col])
            except Exception:
                value = None

            current.append(value)

        result.append(current)

    return result


def finite_matrix(matrix: List[List[float]]) -> bool:

    for row in matrix:

        for value in row:

            if value is None:
                return False

            if not math.isfinite(value):
                return False

    return True


def bbox_from_vertices(
    vertices: np.ndarray,
) -> Optional[Dict[str, Any]]:

    if vertices.size == 0:
        return None

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        return None

    if not np.isfinite(vertices).all():
        return None

    minimum = vertices.min(axis=0)
    maximum = vertices.max(axis=0)

    center = (minimum + maximum) / 2.0
    dimensions = maximum - minimum

    return {
        "min": minimum.astype(float).tolist(),
        "max": maximum.astype(float).tolist(),
        "center": center.astype(float).tolist(),
        "dimensions": dimensions.astype(float).tolist(),
    }


# ================================================================
# IFC FILE CACHE
# ================================================================

class IFCFileCache:

    def __init__(self):

        self.models: Dict[str, Any] = {}

    def get(self, path: str):

        path = str(Path(path).resolve())

        if path not in self.models:
            self.models[path] = ifcopenshell.open(path)

        return self.models[path]


# ================================================================
# GEOMETRY EXTRACTION
# ================================================================

def extract_product_geometry(
    model: Any,
    product: Any,
    settings: Any,
) -> Dict[str, Any]:

    result: Dict[str, Any] = {
        "geometry_available": False,
        "placement_available": False,
        "vertices": [],
        "faces": [],
        "bbox": None,
        "centroid": None,
        "dimensions": None,
        "vertex_count": 0,
        "face_count": 0,
        "error": None,
    }

    # ------------------------------------------------------------
    # Placement
    # ------------------------------------------------------------

    placement = getattr(
        product,
        "ObjectPlacement",
        None,
    )

    if placement is not None:

        result["placement_available"] = True

    # ------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------

    try:

        shape = ifcopenshell.geom.create_shape(
            settings,
            product,
        )

        geometry = shape.geometry

        raw_vertices = np.asarray(
            geometry.verts,
            dtype=np.float64,
        )

        if raw_vertices.size == 0:
            return result

        vertices = raw_vertices.reshape(-1, 3)

        raw_faces = np.asarray(
            geometry.faces,
            dtype=np.int64,
        )

        if raw_faces.size:
            faces = raw_faces.reshape(-1, 3)
        else:
            faces = np.empty(
                (0, 3),
                dtype=np.int64,
            )

        bbox = bbox_from_vertices(vertices)

        if bbox is None:
            return result

        centroid = bbox["center"]

        dimensions = bbox["dimensions"]

        result.update(
            {
                "geometry_available": True,
                "vertices": vertices.astype(float).tolist(),
                "faces": faces.astype(int).tolist(),
                "bbox": bbox,
                "centroid": centroid,
                "dimensions": dimensions,
                "vertex_count": int(len(vertices)),
                "face_count": int(len(faces)),
            }
        )

    except Exception as exc:

        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    return result


# ================================================================
# PRODUCT INDEX
# ================================================================

def build_product_index(model: Any) -> Dict[str, Any]:

    index = {}

    for product in model.by_type("IfcProduct"):

        global_id = getattr(
            product,
            "GlobalId",
            None,
        )

        if not global_id:
            continue

        index[global_id] = product

    return index


# ================================================================
# INVENTORY LOADING
# ================================================================

def load_inventory() -> List[Dict[str, Any]]:

    with INPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as handle:

        data = json.load(handle)

    objects = data.get("objects", [])

    if not isinstance(objects, list):

        raise ValueError(
            "Inventory does not contain an objects list."
        )

    return objects


# ================================================================
# SOURCE FILE RESOLUTION
# ================================================================

def resolve_source_file(
    record: Dict[str, Any],
) -> Optional[Path]:

    metadata = record.get(
        "metadata",
        {},
    )

    if not isinstance(metadata, dict):
        return None

    source_file = metadata.get(
        "source_file"
    )

    if not source_file:
        return None

    source = Path(source_file)

    if source.is_absolute():

        if source.exists():
            return source

        return None

    candidate = (
        PROJECT_ROOT / source
    )

    if candidate.exists():
        return candidate

    return None


# ================================================================
# OBJECT EXTRACTION
# ================================================================

def extract_objects(
    objects: List[Dict[str, Any]],
) -> Tuple[
    List[Dict[str, Any]],
    Dict[str, int],
]:

    cache = IFCFileCache()

    settings = ifcopenshell.geom.settings()

    # Keep geometry in the IFC/global coordinate system.
    settings.set(
        "use-world-coords",
        True,
    )

    records = []

    counters = Counter()

    for index, record in enumerate(objects, 1):

        global_id = record.get(
            "global_id"
        )

        source_file = resolve_source_file(
            record
        )

        output: Dict[str, Any] = {

            "global_id": global_id,

            "semantic_id":
                record.get("semantic_id"),

            "asset_id":
                record.get("asset_id"),

            "ifc_class":
                record.get("ifc_class"),

            "name":
                record.get("name"),

            "object_type":
                record.get("object_type"),

            "storey":
                record.get(
                    "normalized_storey"
                ),

            "original_storey":
                record.get(
                    "original_storey_name"
                ),

            "discipline":
                record.get(
                    "normalized_discipline"
                ),

            "storey_confidence":
                record.get(
                    "storey_confidence",
                    0.0,
                ),

            "source_ifc":
                str(source_file)
                if source_file
                else None,

            "geometry": {
                "geometry_available": False,
                "placement_available": False,
                "vertices": [],
                "faces": [],
                "bbox": None,
                "centroid": None,
                "dimensions": None,
                "vertex_count": 0,
                "face_count": 0,
                "error": None,
            },
        }

        # --------------------------------------------------------
        # Missing source IFC
        # --------------------------------------------------------

        if source_file is None:

            counters[
                "missing_source_file"
            ] += 1

            output["geometry"]["error"] = (
                "Source IFC file not found."
            )

            records.append(output)

            continue

        try:

            model = cache.get(
                str(source_file)
            )

            product_index = build_product_index(
                model
            )

            product = product_index.get(
                global_id
            )

            if product is None:

                counters[
                    "global_id_not_found"
                ] += 1

                output["geometry"]["error"] = (
                    "GlobalId not found in source IFC."
                )

                records.append(output)

                continue

            # ----------------------------------------------------
            # Verify class
            # ----------------------------------------------------

            actual_class = product.is_a()

            output[
                "source_ifc_class"
            ] = actual_class

            # ----------------------------------------------------
            # Extract geometry
            # ----------------------------------------------------

            geometry = extract_product_geometry(
                model,
                product,
                settings,
            )

            output[
                "geometry"
            ] = geometry

            if geometry[
                "geometry_available"
            ]:

                counters[
                    "geometry_available"
                ] += 1

            else:

                counters[
                    "geometry_unavailable"
                ] += 1

            if geometry[
                "placement_available"
            ]:

                counters[
                    "placement_available"
                ] += 1

        except Exception as exc:

            counters[
                "extraction_error"
            ] += 1

            output["geometry"]["error"] = (
                f"{type(exc).__name__}: {exc}"
            )

        records.append(output)

        if (
            index <= 5
            or index % 250 == 0
            or index == len(objects)
        ):

            print(
                f"  Processed: "
                f"{index}/{len(objects)}"
            )

    return records, dict(counters)


# ================================================================
# VALIDATION
# ================================================================

def validate(
    records: List[Dict[str, Any]],
) -> None:

    if not records:

        raise AssertionError(
            "No geometry records generated."
        )

    global_ids = [
        record.get("global_id")
        for record in records
    ]

    if len(global_ids) != len(set(global_ids)):

        raise AssertionError(
            "Duplicate global IDs found."
        )

    for record in records:

        geometry = record.get(
            "geometry",
            {},
        )

        if not isinstance(
            geometry,
            dict,
        ):

            raise AssertionError(
                "Invalid geometry record."
            )

        if geometry.get(
            "geometry_available"
        ):

            bbox = geometry.get(
                "bbox"
            )

            if not bbox:

                raise AssertionError(
                    "Geometry marked available "
                    "without bounding box."
                )

            dimensions = geometry.get(
                "dimensions"
            )

            if not dimensions:

                raise AssertionError(
                    "Geometry marked available "
                    "without dimensions."
                )

            if any(
                value < 0
                for value in dimensions
            ):

                raise AssertionError(
                    "Negative geometry dimension."
                )


# ================================================================
# REPORT
# ================================================================

def print_report(
    records: List[Dict[str, Any]],
    counters: Dict[str, int],
) -> None:

    geometry_count = sum(
        1
        for record in records
        if record.get(
            "geometry",
            {}
        ).get(
            "geometry_available",
            False,
        )
    )

    placement_count = sum(
        1
        for record in records
        if record.get(
            "geometry",
            {}
        ).get(
            "placement_available",
            False,
        )
    )

    print("=" * 70)
    print("NIRMAN IFC GEOMETRY EXTRACTION")
    print("=" * 70)

    print()
    print("OBJECTS")
    print(
        f"  Inventory objects:       "
        f"{len(records):,}"
    )

    print(
        f"  Geometry available:      "
        f"{geometry_count:,}"
    )

    print(
        f"  Placement available:     "
        f"{placement_count:,}"
    )

    if records:

        geometry_ratio = (
            geometry_count
            / len(records)
        )

        placement_ratio = (
            placement_count
            / len(records)
        )

        print(
            f"  Geometry coverage:       "
            f"{geometry_ratio * 100:.2f}%"
        )

        print(
            f"  Placement coverage:      "
            f"{placement_ratio * 100:.2f}%"
        )

    print()
    print("EXTRACTION STATUS")

    for key, value in sorted(
        counters.items()
    ):

        print(
            f"  {key:<28} "
            f"{value:,}"
        )

    print()
    print("SPATIAL CAPABILITY")

    print(
        "  BIM object coordinates:   "
        f"{'AVAILABLE' if geometry_count else 'UNAVAILABLE'}"
    )

    print(
        "  BIM object geometry:      "
        f"{'AVAILABLE' if geometry_count else 'UNAVAILABLE'}"
    )

    print(
        "  BIM ↔ image registration: "
        "NOT YET PERFORMED"
    )

    print()
    print("IMPORTANT INTERPRETATION")

    print(
        "  • IFC geometry is extracted from "
        "the original source IFC files."
    )

    print(
        "  • use-world-coords=True preserves "
        "the IFC transformed/world coordinate frame."
    )

    print(
        "  • Extracted BIM coordinates do NOT "
        "automatically match the SfM coordinate frame."
    )

    print(
        "  • A coordinate-frame transformation "
        "is still required before BIM ↔ image projection."
    )

    print(
        "  • No object is marked as installed "
        "by this module."
    )

    print()
    print("OUTPUT")
    print(
        f"  {OUTPUT_PATH}"
    )

    print("=" * 70)


# ================================================================
# TESTS
# ================================================================

def run_tests() -> None:

    print(
        "Running IFC geometry extractor tests..."
    )

    assert safe_float(
        1.25
    ) == 1.25

    assert safe_float(
        "2.5"
    ) == 2.5

    assert safe_float(
        "invalid"
    ) is None

    bbox = bbox_from_vertices(
        np.array(
            [
                [0, 0, 0],
                [2, 4, 6],
            ],
            dtype=np.float64,
        )
    )

    assert bbox is not None

    assert bbox[
        "min"
    ] == [0.0, 0.0, 0.0]

    assert bbox[
        "max"
    ] == [2.0, 4.0, 6.0]

    assert bbox[
        "dimensions"
    ] == [2.0, 4.0, 6.0]

    print(
        "✓ IFC geometry extractor tests passed"
    )


# ================================================================
# MAIN
# ================================================================

def run() -> None:

    print("=" * 70)
    print("NIRMAN IFC GEOMETRY EXTRACTION ENGINE")
    print("=" * 70)

    run_tests()

    print()
    print("Input:")
    print(
        f"  {INPUT_PATH}"
    )

    print()
    print("Loading BIM inventory...")

    objects = load_inventory()

    print(
        f"✓ Objects loaded: "
        f"{len(objects):,}"
    )

    print()
    print("Extracting IFC geometry...")

    records, counters = extract_objects(
        objects
    )

    print()
    print("Validating...")

    validate(records)

    print(
        "✓ Validation passed"
    )

    result = {

        "nirman_version":
            "1.0",

        "generated_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "purpose":
            "Extract real BIM object geometry and spatial coordinates from original IFC files.",

        "input":
            str(INPUT_PATH),

        "output":
            str(OUTPUT_PATH),

        "object_count":
            len(records),

        "summary": {
            "geometry_available":
                counters.get(
                    "geometry_available",
                    0,
                ),

            "placement_available":
                counters.get(
                    "placement_available",
                    0,
                ),

            "missing_source_file":
                counters.get(
                    "missing_source_file",
                    0,
                ),

            "global_id_not_found":
                counters.get(
                    "global_id_not_found",
                    0,
                ),

            "extraction_error":
                counters.get(
                    "extraction_error",
                    0,
                ),
        },

        "spatial_status": {

            "bim_object_geometry":
                counters.get(
                    "geometry_available",
                    0
                ) > 0,

            "bim_object_coordinates":
                counters.get(
                    "geometry_available",
                    0
                ) > 0,

            "bim_image_registration":
                False,

            "sfm_alignment":
                False,

            "absolute_registration":
                False,
        },

        "objects":
            records,

        "limitations": [

            "IFC geometry is available only where the referenced source IFC contains usable representations.",

            "BIM coordinates are expressed in the IFC/world coordinate frame.",

            "SfM reconstruction uses an independent relative coordinate frame.",

            "A similarity/rigid transformation is required to align SfM with BIM.",

            "No BIM object is classified as installed by this extractor.",
        ],

        "next_stage": {

            "module":
                "bim_sfm_registration.py",

            "purpose":
                "Estimate transformation between BIM coordinates and SfM reconstruction using shared visual/geometric evidence.",

        },

        "validation": {
            "passed": True,
            "object_count":
                len(records),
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
        records,
        counters,
    )


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":
    run()
