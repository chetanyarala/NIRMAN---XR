#!/usr/bin/env python3

"""
NIRMAN BIM QUANTITY BASELINE ENGINE

Purpose
-------
Creates a reliable quantity baseline from the normalized BIM inventory.

Important:
    This module does NOT perform site progress estimation.

It creates the canonical BIM denominator that downstream modules use:

    BIM normalized inventory
            ↓
    BIM quantity baseline
            ↓
    spatial matching
            ↓
    completion estimation

The baseline intentionally preserves both:

    storey
    normalized_storey

and:

    discipline
    normalized_discipline

This prevents downstream compatibility problems.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# ================================================================
# PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "bim_progress_inventory_normalized.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "bim_quantity_baseline.json"
)


# ================================================================
# CONSTANTS
# ================================================================

VERSION = "2.0.0"

VALID_STOREYS = {
    "BASEMENT_00",
    "BASEMENT_01",
    "BASEMENT_02",
    "BASEMENT_03",
    "GROUND_FLOOR",
}

VALID_DISCIPLINES = {
    "ARCHITECTURAL",
    "ELECTRICAL",
    "FURNITURE",
    "HVAC",
    "PLUMBING",
}


# ================================================================
# BASIC HELPERS
# ================================================================

def safe_str(value: Any) -> Optional[str]:
    """
    Convert a value into a clean string.

    Empty strings and None become None.
    """

    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    return text


def normalize_text(value: Any) -> str:
    """
    Normalize text for matching.
    """

    text = safe_str(value)

    if text is None:
        return ""

    text = text.upper()

    text = (
        text
        .replace("Ä", "A")
        .replace("Ö", "O")
        .replace("Ü", "U")
        .replace("ß", "SS")
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ================================================================
# IFC CLASS
# ================================================================

def normalize_class(value: Any) -> Optional[str]:
    """
    Normalize IFC class names.

    Examples:

        IfcFurniture
        ifcfurniture
        IFCFURNITURE

    become:

        IfcFurniture
    """

    text = safe_str(value)

    if text is None:
        return None

    # Preserve standard IFC capitalization when possible.
    match = re.match(
        r"(?i)^ifc(.+)$",
        text,
    )

    if match:
        suffix = match.group(1)

        if suffix:
            return "Ifc" + suffix[0].upper() + suffix[1:]

    return text


# ================================================================
# DISCIPLINE NORMALIZATION
# ================================================================

DISCIPLINE_ALIASES = {
    "ARCHITECTURE": "ARCHITECTURAL",
    "ARCHITECT": "ARCHITECTURAL",
    "ARCHITECTURAL": "ARCHITECTURAL",
    "ARCH": "ARCHITECTURAL",

    "ELECTRIC": "ELECTRICAL",
    "ELECTRICAL": "ELECTRICAL",
    "ELEC": "ELECTRICAL",
    "ELEKTRO": "ELECTRICAL",

    "FURNITURE": "FURNITURE",
    "FURNITURE MODEL": "FURNITURE",
    "FURNISHING": "FURNITURE",

    "HVAC": "HVAC",
    "MECHANICAL": "HVAC",
    "MEP HVAC": "HVAC",

    "PLUMBING": "PLUMBING",
    "SANITARY": "PLUMBING",
    "SANITAER": "PLUMBING",
    "SANITÄR": "PLUMBING",
    "PIPE": "PLUMBING",
    "PIPING": "PLUMBING",
}


def normalize_discipline(value: Any) -> Optional[str]:
    """
    Convert discipline into NIRMAN canonical form.
    """

    text = normalize_text(value)

    if not text:
        return None

    if text in DISCIPLINE_ALIASES:
        return DISCIPLINE_ALIASES[text]

    # Conservative substring rules.
    if "PLUMB" in text or "SANIT" in text:
        return "PLUMBING"

    if "HVAC" in text:
        return "HVAC"

    if "MECHANICAL" in text:
        return "HVAC"

    if "ELECT" in text or "ELEKTRO" in text:
        return "ELECTRICAL"

    if "FURNIT" in text or "FURNISH" in text:
        return "FURNITURE"

    if "ARCH" in text:
        return "ARCHITECTURAL"

    return None


# ================================================================
# STOREY NORMALIZATION
# ================================================================

def normalize_storey(value: Any) -> Optional[str]:
    """
    Normalize BIM storey labels.

    This function is deliberately conservative.

    Examples:

        E00                    → GROUND_FLOOR
        E01                    → FLOOR_01
        E02                    → FLOOR_02
        E03                    → FLOOR_03
        E-1                    → BASEMENT_01
        E-2                    → BASEMENT_02
        B01                    → BASEMENT_01
        1. OG                  → FLOOR_01
        Ebene 1 Sanitär        → FLOOR_01
        Level 3                → FLOOR_03
        THIRD FLOOR            → FLOOR_03
    """

    text = safe_str(value)

    if text is None:
        return None

    original = text
    t = normalize_text(text)

    if not t:
        return None

    # ------------------------------------------------------------
    # Already normalized values
    # ------------------------------------------------------------

    if t == "GROUND_FLOOR":
        return "GROUND_FLOOR"

    if re.fullmatch(r"FLOOR_\d{2}", t):
        return t

    if re.fullmatch(r"BASEMENT_\d{2}", t):
        return t

    # ------------------------------------------------------------
    # Ground floor aliases
    # ------------------------------------------------------------

    ground_aliases = {
        "E00",
        "E0",
        "E-0",
        "E+0",
        "E00 OKFF",
        "E00 OKFB",
        "E00 UKRD",
        "00",
        "00 OKFF",
        "00 OKFB",
        "00 EG",
        "00 EG OKFF",
        "00 EG OKFB",
        "EG",
        "EG OKFF",
        "EG OKFB",
        "GROUND FLOOR",
        "GROUND",
        "GROUND_LEVEL",
        "GROUND FLOOR LEVEL",
        "PLANTA BAJA",
        "BEGANE GROND",
        "00. BEGANE GROND",
        "ERDGESCHOSS",
        "ERDGESCHOSS KOORDINIERT",
        "HG EG FBOK",
        "GN EG FBOK",
    }

    if t in ground_aliases:
        return "GROUND_FLOOR"

    # Embedded ground-floor identifiers.
    if re.search(r"\bE00\b", t):
        return "GROUND_FLOOR"

    if "EG" in t:
        # Only treat explicit German ground-floor notation as ground.
        if (
            "UG" not in t
            and "OG" not in t
            and "1ST" not in t
            and "2ND" not in t
        ):
            return "GROUND_FLOOR"

    # ------------------------------------------------------------
    # Basement: explicit B / negative E
    # ------------------------------------------------------------

    basement_patterns = [
        r"^B(\d{1,2})$",
        r"^B(\d{1,2})[\s_/-]",
        r"^BASEMENT[\s_-]*(\d{1,2})",
        r"^KELLER[\s_-]*(\d{1,2})",
        r"^E-(\d{1,2})$",
        r"^E-(\d{1,2})[\s_/-]",
    ]

    for pattern in basement_patterns:

        match = re.search(
            pattern,
            t,
        )

        if match:

            number = int(
                match.group(1)
            )

            if number == 0:
                return "BASEMENT_00"

            return f"BASEMENT_{number:02d}"

    # Embedded negative E levels.
    match = re.search(
        r"\bE-(\d{1,2})\b",
        t,
    )

    if match:

        number = int(
            match.group(1)
        )

        return f"BASEMENT_{number:02d}"

    # Explicit UG.
    if re.search(r"\bUG\b", t):

        # Try to identify the basement number.
        match = re.search(
            r"UG\s*(\d{1,2})",
            t,
        )

        if match:

            number = int(
                match.group(1)
            )

            return f"BASEMENT_{number:02d}"

        # Generic UG → Basement 01.
        return "BASEMENT_01"

    # ------------------------------------------------------------
    # E-level convention
    #
    # IMPORTANT:
    #
    # E01 = FLOOR_01
    # E02 = FLOOR_02
    #
    # We do NOT interpret E01 as a basement.
    # ------------------------------------------------------------

    match = re.search(
        r"\bE(\d{1,2})\b",
        t,
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    # ------------------------------------------------------------
    # Embedded Ebene number
    # ------------------------------------------------------------

    match = re.search(
        r"\bEBENE[\s_-]*(\d{1,2})\b",
        t,
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    # ------------------------------------------------------------
    # English level
    # ------------------------------------------------------------

    match = re.search(
        r"\bLEVEL[\s_-]*(\d{1,2})\b",
        t,
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    # ------------------------------------------------------------
    # Numeric floor
    # ------------------------------------------------------------

    match = re.fullmatch(
        r"(\d{1,2})",
        t,
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    # ------------------------------------------------------------
    # OG / German upper-floor convention
    # ------------------------------------------------------------

    match = re.search(
        r"\b(\d{1,2})\s*\.?\s*OG\b",
        t,
    )

    if match:

        number = int(
            match.group(1)
        )

        return f"FLOOR_{number:02d}"

    match = re.search(
        r"\bOG\s*(\d{1,2})\b",
        t,
    )

    if match:

        number = int(
            match.group(1)
        )

        return f"FLOOR_{number:02d}"

    # ------------------------------------------------------------
    # English ordinal floors
    # ------------------------------------------------------------

    ordinal_map = {
        "FIRST FLOOR": 1,
        "1ST FLOOR": 1,
        "SECOND FLOOR": 2,
        "2ND FLOOR": 2,
        "THIRD FLOOR": 3,
        "3RD FLOOR": 3,
        "FOURTH FLOOR": 4,
        "4TH FLOOR": 4,
        "FIFTH FLOOR": 5,
        "5TH FLOOR": 5,
        "SIXTH FLOOR": 6,
        "6TH FLOOR": 6,
        "SEVENTH FLOOR": 7,
        "7TH FLOOR": 7,
        "EIGHTH FLOOR": 8,
        "8TH FLOOR": 8,
        "NINTH FLOOR": 9,
        "9TH FLOOR": 9,
        "TENTH FLOOR": 10,
        "10TH FLOOR": 10,
    }

    if t in ordinal_map:

        return (
            f"FLOOR_{ordinal_map[t]:02d}"
        )

    # ------------------------------------------------------------
    # Dutch / French / multilingual common forms
    # ------------------------------------------------------------

    if "1E VERDIEPING" in t:
        return "FLOOR_01"

    if "2E VERDIEPING" in t:
        return "FLOOR_02"

    if "3E VERDIEPING" in t:
        return "FLOOR_03"

    if "4E VERDIEPING" in t:
        return "FLOOR_04"

    if "5E VERDIEPING" in t:
        return "FLOOR_05"

    if "2ND FLOOR" in t:
        return "FLOOR_02"

    if "3RD FLOOR" in t:
        return "FLOOR_03"

    if "4TH FLOOR" in t:
        return "FLOOR_04"

    if "5TH FLOOR" in t:
        return "FLOOR_05"

    # ------------------------------------------------------------
    # Coordinates / elevation embedded names
    # ------------------------------------------------------------

    # Examples:
    #
    # fE00_EG_FBOK_0.000
    # fEbene_02_OKFFB_+5,30
    # Ebene_03_OKFFB_+10,60

    match = re.search(
        r"EBENE[_\s-]*(\d{1,2})",
        t,
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    # fE00...
    if re.search(
        r"FE00",
        t,
    ):
        return "GROUND_FLOOR"

    # ------------------------------------------------------------
    # Generic upper floor
    # ------------------------------------------------------------

    if t == "OBERGESCHOSS":
        return None

    if t == "FIRST FLOOR":
        return "FLOOR_01"

    if t == "SECOND FLOOR":
        return "FLOOR_02"

    if t == "THIRD FLOOR":
        return "FLOOR_03"

    # ------------------------------------------------------------
    # Unknown / unresolved
    # ------------------------------------------------------------

    return None


# ================================================================
# STOREY CONFIDENCE
# ================================================================

def storey_confidence(
    original: Any,
    normalized: Optional[str],
) -> float:
    """
    Estimate confidence in storey normalization.
    """

    if not normalized:
        return 0.0

    text = safe_str(original)

    if not text:
        return 0.0

    t = normalize_text(text)

    # Exact canonical form.
    if t in {
        "GROUND_FLOOR",
        normalized,
    }:
        return 1.0

    # Strong explicit identifiers.
    if re.fullmatch(
        r"E\d{2}",
        t,
    ):
        return 0.98

    if re.fullmatch(
        r"B\d{1,2}",
        t,
    ):
        return 0.98

    if re.fullmatch(
        r"E-\d{1,2}",
        t,
    ):
        return 0.98

    if "EBENE" in t:
        return 0.96

    if "LEVEL" in t:
        return 0.96

    if "OG" in t:
        return 0.94

    if "FLOOR" in t:
        return 0.94

    if "EG" in t:
        return 0.92

    return 0.80


# ================================================================
# DISCIPLINE RESOLUTION
# ================================================================

def resolve_discipline(record: Dict[str, Any]) -> Optional[str]:

    candidates = [
        record.get("normalized_discipline"),
        record.get("discipline"),
    ]

    metadata = record.get("metadata")

    if isinstance(metadata, dict):

        candidates.extend(
            [
                metadata.get("discipline"),
                metadata.get("category"),
            ]
        )

    for candidate in candidates:

        normalized = normalize_discipline(
            candidate
        )

        if normalized:
            return normalized

    return None


# ================================================================
# STOREY RESOLUTION
# ================================================================

def resolve_storey(
    record: Dict[str, Any],
) -> Optional[str]:

    candidates = [
        record.get("normalized_storey"),
        record.get("storey_name"),
        record.get("original_storey_name"),
        record.get("storey"),
    ]

    # Search useful property values.
    properties = record.get(
        "properties"
    )

    if isinstance(properties, list):

        for prop in properties:

            if not isinstance(
                prop,
                dict,
            ):
                continue

            name = normalize_text(
                prop.get(
                    "property_name"
                )
            )

            value = prop.get(
                "value"
            )

            if (
                name in {
                    "EBENE",
                    "LEVEL",
                    "STOREY",
                    "STOREY NAME",
                    "REFERENZEBENE",
                    "BASISBAUTEIL",
                }
                and value
            ):
                candidates.append(
                    value
                )

    for candidate in candidates:

        normalized = normalize_storey(
            candidate
        )

        if normalized:
            return normalized

    return None


# ================================================================
# EXCLUSION
# ================================================================

def is_excluded(
    record: Dict[str, Any],
) -> bool:

    value = record.get(
        "excluded"
    )

    if value is True:
        return True

    status = normalize_text(
        record.get(
            "status"
        )
    )

    if status in {
        "EXCLUDED",
        "DELETED",
        "DELETE",
        "REMOVED",
    }:
        return True

    name = normalize_text(
        record.get(
            "storey_name"
        )
    )

    if (
        "WIRD GELÖSCHT" in name
        or "WIRD GELOESCHT" in name
    ):
        return True

    return False


# ================================================================
# OBJECT RECORDS
# ================================================================

def build_object_records(
    objects: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:

    records = []

    for source in objects:

        if not isinstance(
            source,
            dict,
        ):
            continue

        if is_excluded(source):
            continue

        original_storey = (
            source.get(
                "original_storey_name"
            )
            or source.get(
                "storey_name"
            )
        )

        normalized_storey = (
            resolve_storey(
                source
            )
        )

        normalized_discipline = (
            resolve_discipline(
                source
            )
        )

        ifc_class = normalize_class(
            source.get(
                "ifc_class"
            )
        )

        confidence = (
            source.get(
                "storey_confidence"
            )
        )

        try:
            confidence = float(
                confidence or 0.0
            )
        except (
            TypeError,
            ValueError,
        ):
            confidence = 0.0

        # If upstream already supplied confidence,
        # preserve it. Otherwise calculate one.
        if confidence <= 0.0:
            confidence = storey_confidence(
                original_storey,
                normalized_storey,
            )

        object_record = {

            # ----------------------------------------------------
            # Identity
            # ----------------------------------------------------

            "semantic_id":
                source.get(
                    "semantic_id"
                ),

            "asset_id":
                source.get(
                    "asset_id"
                ),

            "global_id":
                source.get(
                    "global_id"
                ),

            # ----------------------------------------------------
            # IFC
            # ----------------------------------------------------

            "ifc_class":
                ifc_class,

            "name":
                safe_str(
                    source.get(
                        "name"
                    )
                ),

            "object_type":
                safe_str(
                    source.get(
                        "object_type"
                    )
                ),

            # ----------------------------------------------------
            # Storey
            #
            # IMPORTANT:
            # Keep BOTH fields.
            # ----------------------------------------------------

            "storey":
                normalized_storey,

            "normalized_storey":
                normalized_storey,

            "storey_name":
                safe_str(
                    source.get(
                        "storey_name"
                    )
                ),

            "original_storey":
                safe_str(
                    original_storey
                ),

            "original_storey_name":
                safe_str(
                    original_storey
                ),

            "storey_confidence":
                round(
                    confidence,
                    4,
                ),

            "storey_mapping_method":
                safe_str(
                    source.get(
                        "storey_mapping_method"
                    )
                )
                or (
                    "resolved_from_source"
                    if normalized_storey
                    else "unresolved"
                ),

            # ----------------------------------------------------
            # Discipline
            #
            # IMPORTANT:
            # Keep BOTH fields.
            # ----------------------------------------------------

            "discipline":
                normalized_discipline,

            "normalized_discipline":
                normalized_discipline,

            # ----------------------------------------------------
            # Spatial information
            # ----------------------------------------------------

            "spatial_container_type":
                source.get(
                    "spatial_container_type"
                ),

            "spatial_container_global_id":
                source.get(
                    "spatial_container_global_id"
                ),

            # ----------------------------------------------------
            # Metadata
            # ----------------------------------------------------

            "schema":
                source.get(
                    "schema"
                ),

            "building_name":
                source.get(
                    "building_name"
                ),

            # ----------------------------------------------------
            # Quantity information
            # ----------------------------------------------------

            "quantities":
                source.get(
                    "quantities"
                )
                if isinstance(
                    source.get(
                        "quantities"
                    ),
                    list,
                )
                else [],

        }

        records.append(
            object_record
        )

    return records


# ================================================================
# QUANTITY EXTRACTION
# ================================================================

def quantity_from_object(
    record: Dict[str, Any],
) -> float:
    """
    Return object quantity.

    Default:
        1 object = 1 quantity

    If explicit numeric quantity exists,
    use it conservatively.
    """

    quantities = record.get(
        "quantities"
    )

    if isinstance(
        quantities,
        list,
    ):

        for quantity in quantities:

            if not isinstance(
                quantity,
                dict,
            ):
                continue

            for key in (
                "value",
                "quantity",
                "amount",
            ):

                value = quantity.get(
                    key
                )

                if isinstance(
                    value,
                    (int, float),
                ):
                    if value > 0:
                        return float(
                            value
                        )

    return 1.0


# ================================================================
# AGGREGATION
# ================================================================

def aggregate_records(
    records: List[Dict[str, Any]]
) -> Dict[str, Any]:

    storeys = Counter()
    disciplines = Counter()
    classes = Counter()

    storey_discipline = defaultdict(
        Counter
    )

    storey_class = defaultdict(
        Counter
    )

    discipline_class = defaultdict(
        Counter
    )

    storey_discipline_class = defaultdict(
        Counter
    )

    total_quantity = 0.0

    for record in records:

        storey = (
            record.get(
                "normalized_storey"
            )
            or "UNRESOLVED"
        )

        discipline = (
            record.get(
                "normalized_discipline"
            )
            or "OTHER"
        )

        ifc_class = (
            record.get(
                "ifc_class"
            )
            or "UNKNOWN"
        )

        quantity = quantity_from_object(
            record
        )

        storeys[storey] += 1
        disciplines[discipline] += 1
        classes[ifc_class] += 1

        storey_discipline[
            storey
        ][discipline] += 1

        storey_class[
            storey
        ][ifc_class] += 1

        discipline_class[
            discipline
        ][ifc_class] += 1

        storey_discipline_class[
            storey
        ][
            f"{discipline}|{ifc_class}"
        ] += 1

        total_quantity += quantity

    return {
        "storeys":
            dict(
                sorted(
                    storeys.items(),
                    key=lambda x: (
                        -x[1],
                        x[0],
                    ),
                )
            ),

        "disciplines":
            dict(
                sorted(
                    disciplines.items(),
                    key=lambda x: (
                        -x[1],
                        x[0],
                    ),
                )
            ),

        "ifc_classes":
            dict(
                sorted(
                    classes.items(),
                    key=lambda x: (
                        -x[1],
                        x[0],
                    ),
                )
            ),

        "storey_discipline":
            {
                k: dict(v)
                for k, v
                in storey_discipline.items()
            },

        "storey_class":
            {
                k: dict(v)
                for k, v
                in storey_class.items()
            },

        "discipline_class":
            {
                k: dict(v)
                for k, v
                in discipline_class.items()
            },

        "storey_discipline_class":
            {
                k: dict(v)
                for k, v
                in storey_discipline_class.items()
            },

        "total_quantity":
            round(
                total_quantity,
                4,
            ),
    }


# ================================================================
# VALIDATION
# ================================================================

def validate_baseline(
    result: Dict[str, Any]
) -> None:

    objects = result.get(
        "objects",
        []
    )

    summary = result.get(
        "summary",
        {}
    )

    assert isinstance(
        objects,
        list,
    )

    assert (
        summary.get(
            "usable_objects"
        )
        == len(objects)
    )

    for obj in objects:

        assert (
            "normalized_storey"
            in obj
        )

        assert (
            "normalized_discipline"
            in obj
        )

        assert (
            obj.get(
                "storey"
            )
            == obj.get(
                "normalized_storey"
            )
        )

        assert (
            obj.get(
                "discipline"
            )
            == obj.get(
                "normalized_discipline"
            )
        )


# ================================================================
# TESTS
# ================================================================

def run_tests() -> None:

    print(
        "Running baseline tests..."
    )

    tests = {

        "E00":
            "GROUND_FLOOR",

        "E01":
            "FLOOR_01",

        "E02":
            "FLOOR_02",

        "E03":
            "FLOOR_03",

        "E05":
            "FLOOR_05",

        "E-1":
            "BASEMENT_01",

        "E-2":
            "BASEMENT_02",

        "B01":
            "BASEMENT_01",

        "B02":
            "BASEMENT_02",

        "Ebene 1 Sanitär":
            "FLOOR_01",

        "Ebene 3":
            "FLOOR_03",

        "Level 6":
            "FLOOR_06",

        "3RD FLOOR":
            "FLOOR_03",

        "FIRST FLOOR":
            "FLOOR_01",

        "SECOND FLOOR":
            "FLOOR_02",

        "THIRD FLOOR":
            "FLOOR_03",

        "00. Begane grond":
            "GROUND_FLOOR",

        "fE00_EG_FBOK_0.000":
            "GROUND_FLOOR",

        "fEbene_02_OKFFB_+5,30":
            "FLOOR_02",

        "Ebene_03_OKFFB_+10,60":
            "FLOOR_03",

    }

    for value, expected in tests.items():

        actual = normalize_storey(
            value
        )

        assert (
            actual == expected
        ), (
            "Storey normalization failed: "
            f"{value!r} -> {actual!r}; "
            f"expected {expected!r}"
        )

    discipline_tests = {

        "Plumbing":
            "PLUMBING",

        "plumbing":
            "PLUMBING",

        "Furniture":
            "FURNITURE",

        "HVAC":
            "HVAC",

        "Electrical":
            "ELECTRICAL",

        "Architectural":
            "ARCHITECTURAL",
    }

    for value, expected in (
        discipline_tests.items()
    ):

        actual = normalize_discipline(
            value
        )

        assert (
            actual == expected
        ), (
            "Discipline normalization failed: "
            f"{value!r} -> {actual!r}; "
            f"expected {expected!r}"
        )

    sample = {

        "global_id":
            "TEST",

        "ifc_class":
            "IfcFurniture",

        "storey_name":
            "E01",

        "original_storey_name":
            "E01",

        "discipline":
            "Furniture",

        "normalized_storey":
            "FLOOR_01",

        "normalized_discipline":
            "FURNITURE",
    }

    records = build_object_records(
        [sample]
    )

    assert len(records) == 1

    assert (
        records[0][
            "storey"
        ]
        == "FLOOR_01"
    )

    assert (
        records[0][
            "normalized_storey"
        ]
        == "FLOOR_01"
    )

    assert (
        records[0][
            "discipline"
        ]
        == "FURNITURE"
    )

    assert (
        records[0][
            "normalized_discipline"
        ]
        == "FURNITURE"
    )

    print(
        "✓ BIM quantity baseline tests passed"
    )


# ================================================================
# REPORT
# ================================================================

def print_report(
    result: Dict[str, Any]
) -> None:

    summary = result[
        "summary"
    ]

    quality = result[
        "quality"
    ]

    print(
        "=" * 70
    )

    print(
        "NIRMAN BIM QUANTITY BASELINE"
    )

    print(
        "=" * 70
    )

    print()
    print(
        "OBJECT SUMMARY"
    )

    print(
        f"  Total BIM objects:      "
        f"{summary['total_objects']:,}"
    )

    print(
        f"  Usable objects:         "
        f"{summary['usable_objects']:,}"
    )

    print(
        f"  Excluded objects:       "
        f"{summary['excluded_objects']:,}"
    )

    print(
        f"  Unknown storey:         "
        f"{summary['unknown_storey_objects']:,}"
    )

    print(
        f"  Unresolved storey:      "
        f"{summary['unresolved_storey_objects']:,}"
    )

    print()
    print(
        "BASELINE QUALITY"
    )

    print(
        f"  Usable ratio:           "
        f"{quality['usable_ratio']:.2%}"
    )

    print(
        f"  Storey mapping:         "
        f"{quality['storey_mapping_ratio']:.2%}"
    )

    print(
        f"  Discipline mapping:     "
        f"{quality['discipline_mapping_ratio']:.2%}"
    )

    print()
    print(
        "STOREY BASELINE"
    )

    for key, value in result[
        "storeys"
    ].items():

        print(
            f"  {key:<28} "
            f"{value:,}"
        )

    print()
    print(
        "DISCIPLINE BASELINE"
    )

    for key, value in result[
        "disciplines"
    ].items():

        print(
            f"  {key:<20} "
            f"{value:,}"
        )

    print()
    print(
        "IFC CLASS BASELINE"
    )

    for key, value in result[
        "ifc_classes"
    ].items():

        print(
            f"  {key:<38} "
            f"{value:,}"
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

    print(
        "=" * 70
    )

    print(
        "NIRMAN BIM QUANTITY BASELINE ENGINE"
    )

    print(
        "=" * 70
    )

    run_tests()

    print()
    print(
        "Input:"
    )

    print(
        f"  {INPUT_PATH}"
    )

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Input file not found: "
            f"{INPUT_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(
        "Loading BIM inventory..."
    )

    with INPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(
            file
        )

    if isinstance(
        data,
        dict,
    ):

        objects = (
            data.get(
                "objects"
            )
            or data.get(
                "inventory"
            )
            or data.get(
                "records"
            )
            or []
        )

    elif isinstance(
        data,
        list,
    ):

        objects = data

    else:

        raise ValueError(
            "Unsupported BIM inventory format"
        )

    print(
        "✓ Inventory loaded"
    )

    print(
        f"  Objects loaded: "
        f"{len(objects):,}"
    )

    print()
    print(
        "Building BIM quantity baseline..."
    )

    usable_objects = []
    excluded_count = 0

    for record in objects:

        if not isinstance(
            record,
            dict,
        ):
            continue

        if is_excluded(record):

            excluded_count += 1

    usable_objects = build_object_records(
        objects
    )

    print(
        "✓ Baseline generated"
    )

    # ------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------

    aggregation = aggregate_records(
        usable_objects
    )

    storeys = aggregation[
        "storeys"
    ]

    disciplines = aggregation[
        "disciplines"
    ]

    classes = aggregation[
        "ifc_classes"
    ]

    # ------------------------------------------------------------
    # Storey metrics
    # ------------------------------------------------------------

    total_usable = len(
        usable_objects
    )

    unknown_storey = sum(
        1
        for obj in usable_objects
        if not obj.get(
            "normalized_storey"
        )
    )

    unresolved_storey = sum(
        1
        for obj in usable_objects
        if obj.get(
            "normalized_storey"
        ) == "UNRESOLVED"
    )

    mapped_storey = (
        total_usable
        - unknown_storey
        - unresolved_storey
    )

    mapped_discipline = sum(
        1
        for obj in usable_objects
        if obj.get(
            "normalized_discipline"
        )
    )

    # ------------------------------------------------------------
    # Quality
    # ------------------------------------------------------------

    usable_ratio = (
        total_usable
        / len(objects)
        if objects
        else 0.0
    )

    storey_mapping_ratio = (
        mapped_storey
        / total_usable
        if total_usable
        else 0.0
    )

    discipline_mapping_ratio = (
        mapped_discipline
        / total_usable
        if total_usable
        else 0.0
    )

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------

    summary = {

        "total_objects":
            len(objects),

        "usable_objects":
            total_usable,

        "excluded_objects":
            excluded_count,

        "unknown_storey_objects":
            unknown_storey,

        "unresolved_storey_objects":
            unresolved_storey,

        "total_quantity":
            aggregation[
                "total_quantity"
            ],
    }

    quality = {

        "usable_ratio":
            round(
                usable_ratio,
                6,
            ),

        "storey_mapping_ratio":
            round(
                storey_mapping_ratio,
                6,
            ),

        "discipline_mapping_ratio":
            round(
                discipline_mapping_ratio,
                6,
            ),

        "quantity_mode":
            "explicit_quantities_with_object_count_fallback",
    }

    # ------------------------------------------------------------
    # Final result
    # ------------------------------------------------------------

    result = {

        "nirman_version":
            VERSION,

        "generated_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "purpose":
            "Canonical BIM quantity baseline for construction progress estimation.",

        "source":
            str(INPUT_PATH),

        "summary":
            summary,

        "quality":
            quality,

        "storeys":
            storeys,

        "disciplines":
            disciplines,

        "ifc_classes":
            classes,

        "storey_discipline":
            aggregation[
                "storey_discipline"
            ],

        "storey_class":
            aggregation[
                "storey_class"
            ],

        "discipline_class":
            aggregation[
                "discipline_class"
            ],

        "storey_discipline_class":
            aggregation[
                "storey_discipline_class"
            ],

        "objects":
            usable_objects,
    }

    # ------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------

    print()
    print(
        "Validating baseline..."
    )

    validate_baseline(
        result
    )

    print(
        "✓ Validation passed"
    )

    # ------------------------------------------------------------
    # Write
    # ------------------------------------------------------------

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

