"""
NIRMAN-XR
BIM -> Construction Progress Intelligence Loader

Purpose
-------
Loads BIM/IFC semantic information from PostgreSQL and converts it into
a normalized planned-construction inventory that can be consumed by the
NIRMAN progress engine.

Current database discovered during development
-----------------------------------------------
bim_semantics  : semantic BIM objects
bim_properties : IFC properties
bim_quantities : IFC quantities
bim_materials  : IFC materials

The loader is deliberately schema-tolerant because IFC imports can differ
between projects.

Run
---
From project root:

    python src/progress/bim_progress_loader.py

or:

    python -m src.progress.bim_progress_loader
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import psycopg2
from psycopg2 import sql


# ============================================================================
# PROJECT PATH
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "progress"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# CONFIGURATION
# ============================================================================

DB_CONFIG = {
    "dbname": os.getenv("NIRMAN_DB_NAME", "nirman"),
    "user": os.getenv("NIRMAN_DB_USER", "reddyamar"),
    "host": os.getenv("NIRMAN_DB_HOST", "localhost"),
    "port": int(os.getenv("NIRMAN_DB_PORT", "5432")),
}

# These are the classes currently used by the NIRMAN semantic/tri-modal model.
ACTIVE_CLASSES = [
    "IfcAirTerminal",
    "IfcBuildingElementProxy",
    "IfcCableCarrierFitting",
    "IfcCableCarrierSegment",
    "IfcDuctFitting",
    "IfcDuctSegment",
    "IfcFlowController",
    "IfcFlowFitting",
    "IfcFlowSegment",
    "IfcFlowTerminal",
    "IfcFurnishingElement",
    "IfcFurniture",
    "IfcPipeFitting",
    "IfcSpaceHeater",
    "IfcValve",
]

EXCLUDED_CLASSES = {
    "IfcOutlet",
}


# ============================================================================
# TERMINAL HELPERS
# ============================================================================

def banner(title: str) -> None:
    print("=" * 70)
    print(title)
    print("=" * 70)


def section(title: str) -> None:
    print()
    print("-" * 70)
    print(title)
    print("-" * 70)


def clean(value: Any) -> Any:
    """
    Normalize database values.

    Empty strings become None.
    NaN becomes None.
    """
    if value is None:
        return None

    if isinstance(value, float) and math.isnan(value):
        return None

    if isinstance(value, str):
        value = value.strip()

        if value == "":
            return None

    return value


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ============================================================================
# DATABASE
# ============================================================================

def connect_database():
    print("Connecting to PostgreSQL...")

    conn = psycopg2.connect(**DB_CONFIG)

    print("✓ PostgreSQL connection established")

    return conn


def table_exists(
    conn,
    table_name: str,
    schema: str = "public",
) -> bool:

    with conn.cursor() as cur:

        cur.execute(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = %s
                  AND table_name = %s
            )
            """,
            (schema, table_name),
        )

        return bool(cur.fetchone()[0])


def get_columns(
    conn,
    table_name: str,
    schema: str = "public",
) -> List[str]:

    with conn.cursor() as cur:

        cur.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = %s
              AND table_name = %s
            ORDER BY ordinal_position
            """,
            (schema, table_name),
        )

        return [row[0] for row in cur.fetchall()]


def get_column_types(
    conn,
    table_name: str,
    schema: str = "public",
) -> Dict[str, str]:

    with conn.cursor() as cur:

        cur.execute(
            """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = %s
              AND table_name = %s
            ORDER BY ordinal_position
            """,
            (schema, table_name),
        )

        return {
            row[0]: row[1]
            for row in cur.fetchall()
        }


def print_table_schema(
    conn,
    table_name: str,
) -> None:

    if not table_exists(conn, table_name):
        print(f"  ⚠ Table does not exist: {table_name}")
        return

    columns = get_column_types(conn, table_name)

    print()
    print(f"{table_name} columns:")

    for name, dtype in columns.items():
        print(f"  • {name} ({dtype})")


# ============================================================================
# FIELD RESOLUTION
# ============================================================================

def resolve_column(
    columns: Iterable[str],
    candidates: Iterable[str],
) -> Optional[str]:

    column_set = set(columns)

    for candidate in candidates:

        if candidate in column_set:
            return candidate

    return None


def resolve_semantic_fields(
    conn,
) -> Dict[str, Optional[str]]:

    columns = get_columns(
        conn,
        "bim_semantics",
    )

    if not columns:

        raise RuntimeError(
            "bim_semantics table does not exist or contains no columns."
        )

    print()
    print("bim_semantics columns:")

    for column in columns:
        print(f"  • {column}")

    resolved = {
        "semantic_id": resolve_column(
            columns,
            [
                "semantic_id",
                "id",
            ],
        ),

        "asset_id": resolve_column(
            columns,
            [
                "asset_id",
                "ifc_asset_id",
            ],
        ),

        "global_id": resolve_column(
            columns,
            [
                "global_id",
                "ifc_global_id",
            ],
        ),

        "ifc_class": resolve_column(
            columns,
            [
                "ifc_class",
                "class",
                "entity_type",
            ],
        ),

        "object_name": resolve_column(
            columns,
            [
                "name",
                "object_name",
            ],
        ),

        "object_type": resolve_column(
            columns,
            [
                "object_type",
                "type",
            ],
        ),

        "schema": resolve_column(
            columns,
            [
                "schema",
                "ifc_schema",
            ],
        ),

        "building_name": resolve_column(
            columns,
            [
                "building_name",
                "building",
            ],
        ),

        "storey_name": resolve_column(
            columns,
            [
                "storey_name",
                "storey",
                "building_storey",
            ],
        ),

        "spatial_container_type": resolve_column(
            columns,
            [
                "spatial_container_type",
            ],
        ),

        "spatial_container_global_id": resolve_column(
            columns,
            [
                "spatial_container_global_id",
            ],
        ),

        "metadata": resolve_column(
            columns,
            [
                "metadata",
            ],
        ),
    }

    print()
    print("Resolved BIM fields:")

    for logical_name, column in resolved.items():

        if column:
            print(
                f"  {logical_name:<28} -> {column}"
            )

        else:
            print(
                f"  {logical_name:<28} -> NOT AVAILABLE"
            )

    required = [
        "semantic_id",
        "ifc_class",
    ]

    missing = [
        field
        for field in required
        if resolved[field] is None
    ]

    if missing:

        raise RuntimeError(
            "Required BIM fields are missing: "
            + ", ".join(missing)
        )

    return resolved


# ============================================================================
# DATABASE COUNTS
# ============================================================================

def count_rows(
    conn,
    table_name: str,
) -> int:

    if not table_exists(conn, table_name):
        return 0

    with conn.cursor() as cur:

        query = sql.SQL(
            "SELECT COUNT(*) FROM {}"
        ).format(
            sql.Identifier(table_name)
        )

        cur.execute(query)

        return int(cur.fetchone()[0])


def print_database_summary(
    conn,
) -> None:

    section("DATABASE SUMMARY")

    for table_name in [
        "bim_semantics",
        "bim_properties",
        "bim_quantities",
        "bim_materials",
    ]:

        if not table_exists(conn, table_name):

            print(
                f"{table_name:<20} NOT FOUND"
            )

            continue

        rows = count_rows(
            conn,
            table_name,
        )

        print(
            f"{table_name:<20} {rows:,} rows"
        )


# ============================================================================
# SEMANTIC OBJECT LOADING
# ============================================================================

def build_semantic_query(
    resolved: Dict[str, Optional[str]],
) -> Tuple[str, List[str]]:

    """
    Build the SELECT statement dynamically.

    IMPORTANT:
    Every logical field receives an alias even when the underlying
    database column does not exist.

    This prevents KeyError problems such as:

        index["semantic_id"]

    because semantic_id is always represented in the resulting row.
    """

    field_order = [
        "semantic_id",
        "asset_id",
        "global_id",
        "ifc_class",
        "object_name",
        "object_type",
        "schema",
        "building_name",
        "storey_name",
        "spatial_container_type",
        "spatial_container_global_id",
        "metadata",
    ]

    select_parts = []
    aliases = []

    for logical_name in field_order:

        column = resolved.get(
            logical_name
        )

        if column is None:

            select_parts.append(
                "NULL AS " + logical_name
            )

        else:

            # PostgreSQL identifiers are safely quoted.
            select_parts.append(
                '"' + column.replace('"', '""') + '" AS '
                + logical_name
            )

        aliases.append(
            logical_name
        )

    query = f"""
        SELECT
            {", ".join(select_parts)}
        FROM bim_semantics
        ORDER BY semantic_id
    """

    return query, aliases


def row_to_dict(
    row: Tuple[Any, ...],
    aliases: List[str],
) -> Dict[str, Any]:

    """
    Convert a database row into a stable dictionary.

    All aliases are inserted, including NULL fields.
    """

    result = {}

    for index, alias in enumerate(aliases):

        if index < len(row):

            result[alias] = clean(
                row[index]
            )

        else:

            result[alias] = None

    return result


def normalize_object(
    row: Dict[str, Any],
) -> Dict[str, Any]:

    semantic_id = row.get(
        "semantic_id"
    )

    if semantic_id is not None:

        try:
            semantic_id = int(
                semantic_id
            )
        except (
            TypeError,
            ValueError,
        ):
            semantic_id = None

    ifc_class = row.get(
        "ifc_class"
    )

    object_name = row.get(
        "object_name"
    )

    object_type = row.get(
        "object_type"
    )

    storey_name = row.get(
        "storey_name"
    )

    building_name = row.get(
        "building_name"
    )

    return {
        "semantic_id": semantic_id,

        "asset_id": row.get(
            "asset_id"
        ),

        "global_id": row.get(
            "global_id"
        ),

        "ifc_class": ifc_class,

        "name": object_name,

        "object_type": object_type,

        "schema": row.get(
            "schema"
        ),

        "building_name": building_name,

        "storey_name": storey_name,

        "spatial_container_type":
            row.get(
                "spatial_container_type"
            ),

        "spatial_container_global_id":
            row.get(
                "spatial_container_global_id"
            ),

        "metadata":
            row.get(
                "metadata"
            ),
    }


# ============================================================================
# BIM INVENTORY
# ============================================================================

def load_bim_inventory(
    conn,
) -> Dict[str, Any]:

    section(
        "LOADING BIM INVENTORY"
    )

    resolved = resolve_semantic_fields(
        conn
    )

    query, aliases = build_semantic_query(
        resolved
    )

    print()
    print(
        "Database semantic rows:",
        count_rows(
            conn,
            "bim_semantics",
        ),
    )

    objects: List[Dict[str, Any]] = []

    skipped = Counter()

    with conn.cursor() as cur:

        cur.execute(
            query
        )

        rows = cur.fetchall()

    for raw_row in rows:

        row = row_to_dict(
            raw_row,
            aliases,
        )

        obj = normalize_object(
            row
        )

        semantic_id = obj.get(
            "semantic_id"
        )

        if semantic_id is None:

            skipped[
                "missing_semantic_id"
            ] += 1

            continue

        ifc_class = obj.get(
            "ifc_class"
        )

        if not ifc_class:

            skipped[
                "missing_ifc_class"
            ] += 1

            continue

        if ifc_class in EXCLUDED_CLASSES:

            skipped[
                f"excluded_{ifc_class}"
            ] += 1

            continue

        if ifc_class not in ACTIVE_CLASSES:

            skipped[
                f"unsupported_{ifc_class}"
            ] += 1

            continue

        objects.append(
            obj
        )

    print()
    print(
        f"✓ Loaded active BIM objects: "
        f"{len(objects):,}"
    )

    if skipped:

        print()
        print("Skipped records:")

        for reason, count in skipped.most_common():

            print(
                f"  {reason:<35} {count:,}"
            )

    return {
        "objects": objects,
        "resolved_fields": resolved,
        "skipped": dict(skipped),
    }


# ============================================================================
# OBJECT INDEXES
# ============================================================================

def build_indexes(
    objects: List[Dict[str, Any]],
) -> Dict[str, Dict[Any, Any]]:

    """
    Build safe lookup indexes.

    Duplicate IDs are retained by using lists where necessary.
    """

    by_semantic_id = {}
    by_global_id = defaultdict(list)
    by_storey = defaultdict(list)
    by_class = defaultdict(list)

    for obj in objects:

        semantic_id = obj.get(
            "semantic_id"
        )

        if semantic_id is not None:

            by_semantic_id[
                semantic_id
            ] = obj

        global_id = obj.get(
            "global_id"
        )

        if global_id:

            by_global_id[
                global_id
            ].append(obj)

        storey = obj.get(
            "storey_name"
        )

        if storey:

            by_storey[
                storey
            ].append(obj)

        ifc_class = obj.get(
            "ifc_class"
        )

        if ifc_class:

            by_class[
                ifc_class
            ].append(obj)

    return {
        "by_semantic_id": by_semantic_id,
        "by_global_id": dict(
            by_global_id
        ),
        "by_storey": dict(
            by_storey
        ),
        "by_class": dict(
            by_class
        ),
    }


# ============================================================================
# STOREY NORMALIZATION
# ============================================================================

def normalize_storey_name(
    name: Optional[str],
) -> str:

    if not name:

        return "UNKNOWN"

    value = str(
        name
    ).strip()

    if not value:

        return "UNKNOWN"

    return value


def build_storey_inventory(
    objects: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    grouped = defaultdict(list)

    for obj in objects:

        storey = normalize_storey_name(
            obj.get(
                "storey_name"
            )
        )

        grouped[
            storey
        ].append(obj)

    inventory = []

    for storey, storey_objects in sorted(
        grouped.items(),
        key=lambda item: item[0],
    ):

        class_counts = Counter(
            obj.get(
                "ifc_class"
            )
            for obj in storey_objects
            if obj.get(
                "ifc_class"
            )
        )

        inventory.append(
            {
                "storey_name": storey,

                "planned_objects": len(
                    storey_objects
                ),

                "class_counts":
                    dict(
                        class_counts
                    ),
            }
        )

    return inventory


# ============================================================================
# DISCIPLINE MAPPING
# ============================================================================

DISCIPLINE_MAP = {
    "HVAC": {
        "IfcAirTerminal",
        "IfcDuctFitting",
        "IfcDuctSegment",
        "IfcSpaceHeater",
    },

    "Plumbing": {
        "IfcFlowController",
        "IfcFlowFitting",
        "IfcFlowSegment",
        "IfcFlowTerminal",
        "IfcPipeFitting",
        "IfcValve",
    },

    "Electrical": {
        "IfcCableCarrierFitting",
        "IfcCableCarrierSegment",
    },

    "Furniture": {
        "IfcFurniture",
        "IfcFurnishingElement",
    },

    "Architectural": {
        "IfcBuildingElementProxy",
    },
}


def get_discipline(
    ifc_class: Optional[str],
) -> str:

    if not ifc_class:

        return "Other"

    for discipline, classes in DISCIPLINE_MAP.items():

        if ifc_class in classes:

            return discipline

    return "Other"


def build_discipline_inventory(
    objects: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    grouped = defaultdict(list)

    for obj in objects:

        discipline = get_discipline(
            obj.get(
                "ifc_class"
            )
        )

        grouped[
            discipline
        ].append(obj)

    inventory = []

    for discipline, items in sorted(
        grouped.items()
    ):

        class_counts = Counter(
            obj.get(
                "ifc_class"
            )
            for obj in items
        )

        inventory.append(
            {
                "discipline": discipline,

                "planned_objects": len(
                    items
                ),

                "class_counts":
                    dict(
                        class_counts
                    ),
            }
        )

    return inventory


# ============================================================================
# PROPERTY INFORMATION
# ============================================================================

def detect_property_columns(
    conn,
) -> Dict[str, Optional[str]]:

    if not table_exists(
        conn,
        "bim_properties",
    ):

        return {}

    columns = get_columns(
        conn,
        "bim_properties",
    )

    return {
        "semantic_id": resolve_column(
            columns,
            [
                "semantic_id",
                "asset_id",
                "ifc_asset_id",
            ],
        ),

        "property_set": resolve_column(
            columns,
            [
                "property_set",
                "property_set_name",
                "pset_name",
            ],
        ),

        "property_name": resolve_column(
            columns,
            [
                "property_name",
                "name",
            ],
        ),

        "value": resolve_column(
            columns,
            [
                "property_value",
                "value",
                "string_value",
            ],
        ),

        "value_type": resolve_column(
            columns,
            [
                "value_type",
                "type",
                "data_type",
            ],
        ),
    }


def load_property_summary(
    conn,
    objects: List[Dict[str, Any]],
) -> Dict[int, List[Dict[str, Any]]]:

    """
    Load available IFC property information.

    This function is intentionally tolerant because property schemas
    can differ between IFC importers.
    """

    if not table_exists(
        conn,
        "bim_properties",
    ):

        print(
            "bim_properties not available."
        )

        return {}

    mapping = detect_property_columns(
        conn
    )

    semantic_column = mapping.get(
        "semantic_id"
    )

    if semantic_column is None:

        print(
            "⚠ bim_properties has no resolvable object ID."
        )

        return {}

    property_set_column = mapping.get(
        "property_set"
    )

    property_name_column = mapping.get(
        "property_name"
    )

    value_column = mapping.get(
        "value"
    )

    value_type_column = mapping.get(
        "value_type"
    )

    select_parts = [
        f'"{semantic_column}" AS semantic_id'
    ]

    aliases = [
        "semantic_id"
    ]

    optional = [
        (
            "property_set",
            property_set_column,
        ),

        (
            "property_name",
            property_name_column,
        ),

        (
            "value",
            value_column,
        ),

        (
            "value_type",
            value_type_column,
        ),
    ]

    for alias, column in optional:

        if column:

            select_parts.append(
                f'"{column}" AS {alias}'
            )

        else:

            select_parts.append(
                f"NULL AS {alias}"
            )

        aliases.append(
            alias
        )

    query = f"""
        SELECT
            {", ".join(select_parts)}
        FROM bim_properties
    """

    properties = defaultdict(list)

    with conn.cursor() as cur:

        cur.execute(
            query
        )

        for row in cur.fetchall():

            record = {}

            for i, alias in enumerate(
                aliases
            ):

                record[
                    alias
                ] = clean(
                    row[i]
                )

            semantic_id = record.get(
                "semantic_id"
            )

            try:

                semantic_id = int(
                    semantic_id
                )

            except (
                TypeError,
                ValueError,
            ):

                continue

            properties[
                semantic_id
            ].append(
                record
            )

    print(
        f"✓ Loaded properties for "
        f"{len(properties):,} BIM objects"
    )

    return dict(
        properties
    )


# ============================================================================
# QUANTITY INFORMATION
# ============================================================================

def detect_quantity_columns(
    conn,
) -> Dict[str, Optional[str]]:

    if not table_exists(
        conn,
        "bim_quantities",
    ):

        return {}

    columns = get_columns(
        conn,
        "bim_quantities",
    )

    return {
        "semantic_id": resolve_column(
            columns,
            [
                "semantic_id",
                "asset_id",
                "ifc_asset_id",
            ],
        ),

        "quantity_set": resolve_column(
            columns,
            [
                "quantity_set",
                "quantity_set_name",
            ],
        ),

        "quantity_name": resolve_column(
            columns,
            [
                "quantity_name",
                "name",
            ],
        ),

        "value": resolve_column(
            columns,
            [
                "value",
                "quantity_value",
            ],
        ),

        "unit": resolve_column(
            columns,
            [
                "unit",
            ],
        ),

        "quantity_type": resolve_column(
            columns,
            [
                "quantity_type",
                "type",
            ],
        ),
    }


def load_quantity_summary(
    conn,
) -> Dict[int, List[Dict[str, Any]]]:

    if not table_exists(
        conn,
        "bim_quantities",
    ):

        return {}

    mapping = detect_quantity_columns(
        conn
    )

    semantic_column = mapping.get(
        "semantic_id"
    )

    if semantic_column is None:

        print(
            "⚠ bim_quantities has no resolvable object ID."
        )

        return {}

    field_names = [
        "quantity_set",
        "quantity_name",
        "value",
        "unit",
        "quantity_type",
    ]

    select_parts = [
        f'"{semantic_column}" AS semantic_id'
    ]

    aliases = [
        "semantic_id"
    ]

    for field in field_names:

        column = mapping.get(
            field
        )

        if column:

            select_parts.append(
                f'"{column}" AS {field}'
            )

        else:

            select_parts.append(
                f"NULL AS {field}"
            )

        aliases.append(
            field
        )

    query = f"""
        SELECT
            {", ".join(select_parts)}
        FROM bim_quantities
    """

    quantities = defaultdict(list)

    with conn.cursor() as cur:

        cur.execute(
            query
        )

        for row in cur.fetchall():

            record = {}

            for i, alias in enumerate(
                aliases
            ):

                record[
                    alias
                ] = clean(
                    row[i]
                )

            try:

                semantic_id = int(
                    record[
                        "semantic_id"
                    ]
                )

            except (
                TypeError,
                ValueError,
            ):

                continue

            quantities[
                semantic_id
            ].append(
                record
            )

    print(
        f"✓ Loaded quantities for "
        f"{len(quantities):,} BIM objects"
    )

    return dict(
        quantities
    )


# ============================================================================
# ENRICH OBJECTS
# ============================================================================

def enrich_objects(
    objects: List[Dict[str, Any]],
    properties: Dict[int, List[Dict[str, Any]]],
    quantities: Dict[int, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:

    enriched = []

    for obj in objects:

        semantic_id = obj.get(
            "semantic_id"
        )

        obj = dict(
            obj
        )

        obj[
            "discipline"
        ] = get_discipline(
            obj.get(
                "ifc_class"
            )
        )

        obj[
            "properties"
        ] = properties.get(
            semantic_id,
            []
        )

        obj[
            "quantities"
        ] = quantities.get(
            semantic_id,
            []
        )

        enriched.append(
            obj
        )

    return enriched


# ============================================================================
# PROGRESS BASELINE
# ============================================================================

def calculate_planned_baseline(
    objects: List[Dict[str, Any]],
) -> Dict[str, Any]:

    """
    Creates the planned-state baseline.

    At this stage we DO NOT pretend that a BIM object is physically built.

    Therefore:

        planned_objects = BIM inventory

        observed_objects = 0

        progress = 0%

    Actual progress must later come from inspection evidence.
    """

    total = len(
        objects
    )

    storeys = build_storey_inventory(
        objects
    )

    disciplines = build_discipline_inventory(
        objects
    )

    class_counts = Counter(
        obj.get(
            "ifc_class"
        )
        for obj in objects
    )

    return {
        "planned_object_count": total,

        "observed_object_count": 0,

        "remaining_object_count": total,

        "baseline_progress_percent": 0.0,

        "class_counts":
            dict(
                class_counts
            ),

        "storeys":
            storeys,

        "disciplines":
            disciplines,
    }


# ============================================================================
# JSON SERIALIZATION
# ============================================================================

class NIRMANJSONEncoder(
    json.JSONEncoder
):

    def default(
        self,
        obj,
    ):

        if isinstance(
            obj,
            datetime,
        ):

            return obj.isoformat()

        return super().default(
            obj
        )


def save_json(
    data: Dict[str, Any],
    filename: str,
) -> Path:

    path = OUTPUT_DIR / filename

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            cls=NIRMANJSONEncoder,
        )

    return path


# ============================================================================
# PRINT INVENTORY
# ============================================================================

def print_inventory_report(
    objects: List[Dict[str, Any]],
    baseline: Dict[str, Any],
) -> None:

    section(
        "NIRMAN BIM PLANNED INVENTORY"
    )

    print(
        f"Planned BIM objects : "
        f"{len(objects):,}"
    )

    print(
        "Observed objects     : 0"
    )

    print(
        f"Remaining objects    : "
        f"{len(objects):,}"
    )

    print(
        "Baseline progress    : 0.00%"
    )

    print()
    print(
        "IFC CLASS DISTRIBUTION"
    )

    print(
        "-" * 55
    )

    for ifc_class, count in sorted(
        baseline[
            "class_counts"
        ].items()
    ):

        print(
            f"{ifc_class:<38} {count:>6}"
        )

    print()
    print(
        "STOREY DISTRIBUTION"
    )

    print(
        "-" * 55
    )

    for storey in baseline[
        "storeys"
    ]:

        print(
            f"{storey['storey_name']:<38} "
            f"{storey['planned_objects']:>6}"
        )

    print()
    print(
        "DISCIPLINE DISTRIBUTION"
    )

    print(
        "-" * 55
    )

    for discipline in baseline[
        "disciplines"
    ]:

        print(
            f"{discipline['discipline']:<38} "
            f"{discipline['planned_objects']:>6}"
        )


# ============================================================================
# VALIDATION
# ============================================================================

def validate_inventory(
    objects: List[Dict[str, Any]],
) -> Dict[str, Any]:

    errors = []
    warnings = []

    semantic_ids = []

    for obj in objects:

        semantic_id = obj.get(
            "semantic_id"
        )

        if semantic_id is None:

            errors.append(
                "Object without semantic_id"
            )

        else:

            semantic_ids.append(
                semantic_id
            )

        if not obj.get(
            "ifc_class"
        ):

            warnings.append(
                f"Object {semantic_id} has no IFC class"
            )

    duplicates = [
        sid
        for sid, count in Counter(
            semantic_ids
        ).items()
        if count > 1
    ]

    if duplicates:

        warnings.append(
            f"{len(duplicates)} duplicate semantic IDs"
        )

    return {
        "valid": len(errors) == 0,

        "errors": errors,

        "warnings": warnings,

        "object_count": len(
            objects
        ),

        "unique_semantic_ids":
            len(
                set(
                    semantic_ids
                )
            ),
    }


# ============================================================================
# MAIN
# ============================================================================

def main():

    banner(
        "NIRMAN BIM → PROGRESS DATABASE INTEGRATION"
    )

    print(
        f"Project root: {PROJECT_ROOT}"
    )

    conn = None

    try:

        # ------------------------------------------------------------
        # DATABASE
        # ------------------------------------------------------------

        conn = connect_database()

        print_database_summary(
            conn
        )

        # ------------------------------------------------------------
        # BIM INVENTORY
        # ------------------------------------------------------------

        result = load_bim_inventory(
            conn
        )

        objects = result[
            "objects"
        ]

        resolved_fields = result[
            "resolved_fields"
        ]

        skipped = result[
            "skipped"
        ]

        # ------------------------------------------------------------
        # INDEXES
        # ------------------------------------------------------------

        section(
            "BUILDING BIM INDEXES"
        )

        indexes = build_indexes(
            objects
        )

        print(
            f"✓ Semantic ID index: "
            f"{len(indexes['by_semantic_id']):,}"
        )

        print(
            f"✓ Global ID index: "
            f"{len(indexes['by_global_id']):,}"
        )

        print(
            f"✓ Storey index: "
            f"{len(indexes['by_storey']):,}"
        )

        print(
            f"✓ IFC class index: "
            f"{len(indexes['by_class']):,}"
        )

        # ------------------------------------------------------------
        # PROPERTIES
        # ------------------------------------------------------------

        section(
            "LOADING BIM PROPERTIES"
        )

        properties = load_property_summary(
            conn,
            objects,
        )

        # ------------------------------------------------------------
        # QUANTITIES
        # ------------------------------------------------------------

        section(
            "LOADING BIM QUANTITIES"
        )

        quantities = load_quantity_summary(
            conn
        )

        # ------------------------------------------------------------
        # ENRICH
        # ------------------------------------------------------------

        section(
            "ENRICHING BIM INVENTORY"
        )

        objects = enrich_objects(
            objects,
            properties,
            quantities,
        )

        print(
            f"✓ Enriched {len(objects):,} BIM objects"
        )

        # ------------------------------------------------------------
        # BASELINE
        # ------------------------------------------------------------

        section(
            "BUILDING PLANNED-STATE BASELINE"
        )

        baseline = calculate_planned_baseline(
            objects
        )

        print(
            f"Planned objects: "
            f"{baseline['planned_object_count']:,}"
        )

        print(
            f"Storeys: "
            f"{len(baseline['storeys']):,}"
        )

        print(
            f"Disciplines: "
            f"{len(baseline['disciplines']):,}"
        )

        # ------------------------------------------------------------
        # VALIDATION
        # ------------------------------------------------------------

        section(
            "VALIDATING BIM INVENTORY"
        )

        validation = validate_inventory(
            objects
        )

        if validation[
            "valid"
        ]:

            print(
                "✓ BIM inventory validation passed"
            )

        else:

            print(
                "✗ BIM inventory validation failed"
            )

            for error in validation[
                "errors"
            ][:20]:

                print(
                    f"  ERROR: {error}"
                )

        for warning in validation[
            "warnings"
        ][:20]:

            print(
                f"  WARNING: {warning}"
            )

        # ------------------------------------------------------------
        # REPORT
        # ------------------------------------------------------------

        print_inventory_report(
            objects,
            baseline,
        )

        # ------------------------------------------------------------
        # SAVE
        # ------------------------------------------------------------

        section(
            "SAVING NIRMAN PROGRESS INPUT"
        )

        output = {
            "nirman_version": "0.1",

            "generated_at":
                datetime.now().isoformat(),

            "project_root":
                str(PROJECT_ROOT),

            "active_classes":
                ACTIVE_CLASSES,

            "excluded_classes":
                sorted(
                    EXCLUDED_CLASSES
                ),

            "resolved_fields":
                resolved_fields,

            "database_summary": {
                "bim_semantics":
                    count_rows(
                        conn,
                        "bim_semantics",
                    ),

                "bim_properties":
                    count_rows(
                        conn,
                        "bim_properties",
                    ),

                "bim_quantities":
                    count_rows(
                        conn,
                        "bim_quantities",
                    ),

                "bim_materials":
                    count_rows(
                        conn,
                        "bim_materials",
                    ),
            },

            "inventory": objects,

            "indexes": {
                "semantic_ids":
                    len(
                        indexes[
                            "by_semantic_id"
                        ]
                    ),

                "global_ids":
                    len(
                        indexes[
                            "by_global_id"
                        ]
                    ),

                "storeys":
                    len(
                        indexes[
                            "by_storey"
                        ]
                    ),

                "ifc_classes":
                    len(
                        indexes[
                            "by_class"
                        ]
                    ),
            },

            "baseline":
                baseline,

            "validation":
                validation,

            "skipped":
                skipped,
        }

        output_path = save_json(
            output,
            "bim_progress_inventory.json",
        )

        print(
            f"✓ Saved:"
        )

        print(
            f"  {output_path}"
        )

        # ------------------------------------------------------------
        # FINAL
        # ------------------------------------------------------------

        print()
        print("=" * 70)
        print(
            "NIRMAN BIM → PROGRESS INTEGRATION COMPLETE"
        )
        print("=" * 70)

        print()
        print(
            f"Planned BIM objects : "
            f"{len(objects):,}"
        )

        print(
            f"Properties attached : "
            f"{sum(bool(obj['properties']) for obj in objects):,}"
        )

        print(
            f"Quantity records     : "
            f"{sum(bool(obj['quantities']) for obj in objects):,}"
        )

        print()
        print(
            "✓ BIM inventory is ready for the progress engine."
        )

        print()
        print(
            "IMPORTANT:"
        )

        print(
            "This file establishes the PLANNED state."
        )

        print(
            "Actual construction progress still requires"
        )

        print(
            "inspection/observation evidence."
        )

    except Exception as exc:

        print()
        print("=" * 70)
        print(
            "NIRMAN BIM LOADER ERROR"
        )
        print("=" * 70)

        print(
            f"{type(exc).__name__}: {exc}"
        )

        raise

    finally:

        if conn is not None:

            try:

                conn.close()

                print()
                print(
                    "✓ PostgreSQL connection closed"
                )

            except Exception:
                pass


if __name__ == "__main__":

    main()