# ============================================================
# NIRMAN BIM STOREY NORMALIZER
# ============================================================
#
# Purpose:
#   Normalize inconsistent IFC/BIM storey names into a stable
#   NIRMAN construction-progress representation.
#
# Input:
#   data/processed/progress/bim_progress_inventory.json
#
# Output:
#   data/processed/progress/bim_progress_inventory_normalized.json
#
# Design principles:
#   1. Never silently guess ambiguous floors.
#   2. Preserve original storey names.
#   3. Record mapping method.
#   4. Record mapping confidence.
#   5. Support multilingual BIM naming.
#   6. Support MEP-specific level names.
#   7. Preserve unresolved objects for later spatial inference.
#
# ============================================================

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "bim_progress_inventory.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "bim_progress_inventory_normalized.json"
)


# ============================================================
# STOREY CONSTANTS
# ============================================================

GROUND_FLOOR = "GROUND_FLOOR"

UNKNOWN = "UNKNOWN"
UNRESOLVED = "UNRESOLVED"
EXCLUDED = "EXCLUDED"


# ============================================================
# NORMALIZATION
# ============================================================

def clean_text(value) -> str:
    """
    Convert arbitrary BIM text into a normalized comparison string.
    """

    if value is None:
        return ""

    value = str(value).strip()

    if not value:
        return ""

    value = unicodedata.normalize(
        "NFKC",
        value
    )

    value = value.replace(
        "\u00a0",
        " "
    )

    value = re.sub(
        r"\s+",
        " ",
        value
    )

    return value.strip()


def normalized_text(value) -> str:
    """
    Lowercase + remove accents + normalize separators.
    """

    value = clean_text(value)

    if not value:
        return ""

    value = unicodedata.normalize(
        "NFKD",
        value
    )

    value = "".join(
        ch
        for ch in value
        if not unicodedata.combining(ch)
    )

    value = value.lower()

    value = value.replace(
        "_",
        " "
    )

    value = re.sub(
        r"\s+",
        " ",
        value
    )

    return value.strip()


# ============================================================
# STOREY CONSTRUCTION
# ============================================================

def floor_name(number: int) -> str:
    return f"FLOOR_{number:02d}"


def basement_name(number: int) -> str:
    return f"BASEMENT_{number:02d}"


# ============================================================
# ORDINAL PARSING
# ============================================================

ENGLISH_ORDINALS = {
    "1st": 1,
    "first": 1,
    "1": 1,

    "2nd": 2,
    "second": 2,
    "2": 2,

    "3rd": 3,
    "third": 3,
    "3": 3,

    "4th": 4,
    "fourth": 4,
    "4": 4,

    "5th": 5,
    "fifth": 5,
    "5": 5,

    "6th": 6,
    "sixth": 6,
    "6": 6,

    "7th": 7,
    "seventh": 7,
    "7": 7,

    "8th": 8,
    "eighth": 8,
    "8": 8,

    "9th": 9,
    "ninth": 9,
    "9": 9,

    "10th": 10,
    "tenth": 10,
    "10": 10,

    "11th": 11,
    "eleventh": 11,
    "11": 11,

    "12th": 12,
    "twelfth": 12,
    "12": 12,

    "13th": 13,
    "thirteenth": 13,
    "13": 13,

    "14th": 14,
    "fourteenth": 14,
    "14": 14,
}


# ============================================================
# DIRECT LEVEL TOKENS
# ============================================================

GERMAN_LEVELS = {
    "ebene 0": GROUND_FLOOR,
    "erdgeschoss": GROUND_FLOOR,
    "eg": GROUND_FLOOR,
}

GROUND_ALIASES = {
    "ground floor",
    "groundfloor",
    "ground",
    "gf",
    "level 0",
    "level zero",
    "floor 0",
    "floor zero",
    "ebene 0",
    "erdgeschoss",
    "eg",
    "planta baja",
    "begane grond",
    "rez de chaussee",
}


# ============================================================
# BASEMENT ALIASES
# ============================================================

BASEMENT_ALIASES = {
    "basement",
    "basement level",
    "cellar",
    "keller",
    "ug",
    "untergeschoss",
    "untergeschoss 1",
    "kg",
}


# ============================================================
# EXCLUSION RULES
# ============================================================

EXCLUDED_PATTERNS = [
    "reference level",
    "referenz ebene",
    "reference plane",
    "datum",
]


# ============================================================
# DISCIPLINE NORMALIZATION
# ============================================================

DISCIPLINE_RULES = {

    "HVAC": [
        "hvac",
        "heating",
        "cooling",
        "ventilation",
        "air",
        "duct",
        "rlt",
        "fan",
        "ahu",
        "vav",
        "terminal",
    ],

    "PLUMBING": [
        "plumbing",
        "sanitary",
        "sanitaer",
        "sanitär",
        "pipe",
        "rohre",
        "rohr",
        "drain",
        "wasser",
        "water",
        "waste",
        "sewer",
        "toilet",
    ],

    "ELECTRICAL": [
        "electrical",
        "electric",
        "elektro",
        "cable",
        "power",
        "lighting",
        "light",
        "switch",
        "socket",
        "outlet",
    ],

    "ARCHITECTURAL": [
        "wall",
        "door",
        "window",
        "slab",
        "roof",
        "ceiling",
        "floor",
        "column",
        "beam",
        "stair",
        "railing",
        "architectural",
    ],

    "FURNITURE": [
        "furniture",
        "furnishing",
        "chair",
        "table",
        "desk",
        "cabinet",
    ],
}


# ============================================================
# STOREY RESULT
# ============================================================

def result(
    normalized_storey,
    confidence,
    method,
    original,
):
    return {
        "normalized_storey": normalized_storey,
        "storey_confidence": round(
            float(confidence),
            4
        ),
        "storey_mapping_method": method,
        "original_storey_name": original,
    }


# ============================================================
# FLOOR EXTRACTION
# ============================================================

def extract_explicit_floor(text: str):
    """
    Detect explicit floor indicators.

    Examples:

        E01
        E02
        E03
        E10

        Level 3
        Level 6

        Ebene 4

        FLOOR_05
        FLOOR 05

        3RD FLOOR

        01 OKFF
        02_OKRD
    """

    t = normalized_text(text)

    # --------------------------------------------------------
    # E01 / E02 / E03
    # --------------------------------------------------------

    match = re.search(
        r"\be[-_ ]?(\d{1,2})\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return GROUND_FLOOR, 0.99, "explicit_e_level"

        return (
            floor_name(number),
            0.99,
            "explicit_e_level"
        )

    # --------------------------------------------------------
    # FLOOR 01
    # --------------------------------------------------------

    match = re.search(
        r"\bfloor[_ ]?(\d{1,2})\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return GROUND_FLOOR, 0.98, "explicit_floor_number"

        return (
            floor_name(number),
            0.98,
            "explicit_floor_number"
        )

    # --------------------------------------------------------
    # LEVEL 01
    # --------------------------------------------------------

    match = re.search(
        r"\blevel[_ ]?(\d{1,2})\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return GROUND_FLOOR, 0.97, "explicit_level_number"

        return (
            floor_name(number),
            0.97,
            "explicit_level_number"
        )

    # --------------------------------------------------------
    # EBENE 01
    # --------------------------------------------------------

    match = re.search(
        r"\bebene[_ ]?(\d{1,2})\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return GROUND_FLOOR, 0.97, "german_ebene_number"

        return (
            floor_name(number),
            0.97,
            "german_ebene_number"
        )

    # --------------------------------------------------------
    # 01 OKFF / 02 OKRD / 01 UKFD
    # --------------------------------------------------------

    match = re.search(
        r"\b(\d{1,2})\s*(?:okff|okfb|okrd|ukrd|ukfd|okda|ukfd)\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return GROUND_FLOOR, 0.96, "numeric_bim_level"

        return (
            floor_name(number),
            0.96,
            "numeric_bim_level"
        )

    # --------------------------------------------------------
    # 1 OG / 2 OG / 1. OG
    # --------------------------------------------------------

    match = re.search(
        r"\b(\d{1,2})\.?\s*og\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        return (
            floor_name(number),
            0.97,
            "german_og_level"
        )

    # --------------------------------------------------------
    # 1ST FLOOR / 2ND FLOOR
    # --------------------------------------------------------

    match = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)\s+floor\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        return (
            floor_name(number),
            0.98,
            "english_ordinal_floor"
        )

    # --------------------------------------------------------
    # MEP 1st Flr / MEP 2nd Flr
    # --------------------------------------------------------

    match = re.search(
        r"\bmep\s+(\d{1,2})(?:st|nd|rd|th)\s+flr\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        return (
            floor_name(number),
            0.95,
            "mep_ordinal_floor"
        )

    # --------------------------------------------------------
    # MEP FIRST / SECOND FLOOR
    # --------------------------------------------------------

    match = re.search(
        r"\bmep\s+(first|second|third|fourth|fifth|sixth|seventh)\s+flr\b",
        t
    )

    if match:

        mapping = {
            "first": 1,
            "second": 2,
            "third": 3,
            "fourth": 4,
            "fifth": 5,
            "sixth": 6,
            "seventh": 7,
        }

        number = mapping[
            match.group(1)
        ]

        return (
            floor_name(number),
            0.95,
            "mep_word_floor"
        )

    return None


# ============================================================
# BASEMENT EXTRACTION
# ============================================================

def extract_basement(text: str):

    t = normalized_text(text)

    # --------------------------------------------------------
    # E-1 / E-2 / E-3
    # --------------------------------------------------------

    match = re.search(
        r"\be\s*-\s*(\d{1,2})\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        return (
            basement_name(number),
            0.99,
            "explicit_negative_e_level"
        )

    # --------------------------------------------------------
    # B01 / B02
    # --------------------------------------------------------

    match = re.search(
        r"\bb(\d{1,2})\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        return (
            basement_name(number),
            0.98,
            "explicit_b_level"
        )

    # --------------------------------------------------------
    # EBENE B1
    # --------------------------------------------------------

    match = re.search(
        r"\bebene[_ ]?b(\d{1,2})\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        return (
            basement_name(number),
            0.98,
            "german_basement_level"
        )

    # --------------------------------------------------------
    # fEbene_B1...
    # --------------------------------------------------------

    match = re.search(
        r"\bf?ebene[_ ]?b(\d{1,2})\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        return (
            basement_name(number),
            0.98,
            "embedded_basement_level"
        )

    # --------------------------------------------------------
    # BASEMENT LEVEL
    # --------------------------------------------------------

    if t in BASEMENT_ALIASES:

        return (
            basement_name(1),
            0.78,
            "generic_basement"
        )

    return None


# ============================================================
# GROUND FLOOR
# ============================================================

def detect_ground_floor(text: str):

    t = normalized_text(text)

    if t in GROUND_ALIASES:

        confidence = 0.96

        if t == "planta baja":
            confidence = 0.95

        return result(
            GROUND_FLOOR,
            confidence,
            "ground_floor_alias",
            text
        )

    # Exact EG

    if t == "eg":
        return result(
            GROUND_FLOOR,
            0.96,
            "german_ground_floor",
            text
        )

    # --------------------------------------------------------
    # E00
    # --------------------------------------------------------

    if re.search(
        r"\be0{2}\b",
        t
    ):

        return result(
            GROUND_FLOOR,
            0.98,
            "explicit_e00",
            text
        )

    # --------------------------------------------------------
    # Ebene 00
    # --------------------------------------------------------

    if re.search(
        r"\bebene\s*0+\b",
        t
    ):

        return result(
            GROUND_FLOOR,
            0.97,
            "ebene_zero",
            text
        )

    return None


# ============================================================
# SPECIAL BIM PATTERNS
# ============================================================

def detect_special_patterns(text: str):

    t = normalized_text(text)

    # --------------------------------------------------------
    # fEbene_00...
    # --------------------------------------------------------

    if re.search(
        r"\bf?ebene[_ ]?0{1,2}\b",
        t
    ):

        return result(
            GROUND_FLOOR,
            0.96,
            "embedded_ebene_zero",
            text
        )

    # --------------------------------------------------------
    # fEbene_02...
    # --------------------------------------------------------

    match = re.search(
        r"\bf?ebene[_ ]?(\d{1,2})\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:

            return result(
                GROUND_FLOOR,
                0.96,
                "embedded_ebene_zero",
                text
            )

        return result(
            floor_name(number),
            0.96,
            "embedded_ebene_number",
            text
        )

    # --------------------------------------------------------
    # OG 1 - UK FD
    # --------------------------------------------------------

    match = re.search(
        r"\bog\s*(\d{1,2})\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        return result(
            floor_name(number),
            0.96,
            "og_numeric",
            text
        )

    # --------------------------------------------------------
    # MEP 1st Flr
    # --------------------------------------------------------

    match = re.search(
        r"\bmep\s+(\d{1,2})(?:st|nd|rd|th)\s+flr\b",
        t
    )

    if match:

        number = int(
            match.group(1)
        )

        return result(
            floor_name(number),
            0.95,
            "mep_floor",
            text
        )

    # --------------------------------------------------------
    # KG
    # --------------------------------------------------------

    if t == "kg":

        return result(
            basement_name(1),
            0.75,
            "generic_german_basement",
            text
        )

    return None


# ============================================================
# STOREY NORMALIZATION
# ============================================================

def normalize_storey(value):

    original = clean_text(value)

    if not original:

        return result(
            UNKNOWN,
            0.0,
            "empty_storey",
            original
        )

    # --------------------------------------------------------
    # Exclusion
    # --------------------------------------------------------

    t = normalized_text(
        original
    )

    for pattern in EXCLUDED_PATTERNS:

        if pattern in t:

            return result(
                EXCLUDED,
                1.0,
                "excluded_pattern",
                original
            )

    # --------------------------------------------------------
    # Ground floor
    # --------------------------------------------------------

    detected = detect_ground_floor(
        original
    )

    if detected:
        return detected

    # --------------------------------------------------------
    # Special patterns
    # --------------------------------------------------------

    detected = detect_special_patterns(
        original
    )

    if detected:
        return detected

    # --------------------------------------------------------
    # Basement
    # --------------------------------------------------------

    detected = extract_basement(
        original
    )

    if detected:

        return result(
            detected[0],
            detected[1],
            detected[2],
            original
        )

    # --------------------------------------------------------
    # Explicit floor
    # --------------------------------------------------------

    detected = extract_explicit_floor(
        original
    )

    if detected:

        return result(
            detected[0],
            detected[1],
            detected[2],
            original
        )

    # --------------------------------------------------------
    # Ambiguous generic upper-floor names
    # --------------------------------------------------------

    if t in {
        "obergeschoss",
        "upper floor",
        "upper level",
    }:

        return result(
            UNRESOLVED,
            0.0,
            "ambiguous_upper_floor",
            original
        )

    # --------------------------------------------------------
    # Generic installation levels
    # --------------------------------------------------------

    if (
        "installationsebene" in t
        or "installation level" in t
    ):

        return result(
            UNRESOLVED,
            0.0,
            "special_installation_level",
            original
        )

    # --------------------------------------------------------
    # Generic MEP parapet
    # --------------------------------------------------------

    if "mep parapet" in t:

        return result(
            UNRESOLVED,
            0.0,
            "ambiguous_mep_parapet",
            original
        )

    # --------------------------------------------------------
    # Unknown
    # --------------------------------------------------------

    return result(
        UNRESOLVED,
        0.0,
        "unresolved",
        original
    )


# ============================================================
# DISCIPLINE NORMALIZATION
# ============================================================

def normalize_discipline(
    value,
    ifc_class=None,
    object_name=None,
    object_type=None,
):

    combined = " ".join(
        [
            clean_text(value),
            clean_text(ifc_class),
            clean_text(object_name),
            clean_text(object_type),
        ]
    )

    t = normalized_text(
        combined
    )

    scores = {}

    for discipline, keywords in DISCIPLINE_RULES.items():

        score = 0

        for keyword in keywords:

            if keyword in t:
                score += 1

        scores[discipline] = score

    if not scores:
        return "OTHER"

    best = max(
        scores,
        key=scores.get
    )

    if scores[best] == 0:
        return "OTHER"

    return best


# ============================================================
# OBJECT EXTRACTION
# ============================================================

def extract_objects(data):

    if isinstance(data, list):
        return data

    if not isinstance(data, dict):
        return []

    possible_keys = [
        "objects",
        "inventory",
        "items",
        "bim_objects",
        "records",
    ]

    for key in possible_keys:

        value = data.get(key)

        if isinstance(value, list):
            return value

    return []


# ============================================================
# NORMALIZE OBJECT
# ============================================================

def normalize_object(obj):

    if not isinstance(obj, dict):
        return None

    output = dict(obj)

    original_storey = (
        obj.get("storey_name")
        or obj.get("storey")
        or obj.get("level")
        or obj.get("building_storey")
        or ""
    )

    storey_result = normalize_storey(
        original_storey
    )

    output[
        "normalized_storey"
    ] = storey_result[
        "normalized_storey"
    ]

    output[
        "storey_confidence"
    ] = storey_result[
        "storey_confidence"
    ]

    output[
        "storey_mapping_method"
    ] = storey_result[
        "storey_mapping_method"
    ]

    output[
        "original_storey_name"
    ] = storey_result[
        "original_storey_name"
    ]

    output[
        "normalized_discipline"
    ] = normalize_discipline(
        obj.get("discipline"),
        obj.get("ifc_class"),
        obj.get("name")
        or obj.get("object_name"),
        obj.get("object_type"),
    )

    return output


# ============================================================
# VALIDATION
# ============================================================

def validate(objects):

    if not objects:
        raise RuntimeError(
            "No BIM objects found."
        )

    total = len(objects)

    if total == 0:
        raise RuntimeError(
            "BIM inventory is empty."
        )

    for obj in objects:

        if "normalized_storey" not in obj:
            raise RuntimeError(
                "Object missing normalized_storey."
            )

        if "storey_confidence" not in obj:
            raise RuntimeError(
                "Object missing storey_confidence."
            )

        confidence = obj[
            "storey_confidence"
        ]

        if not (
            0.0 <= confidence <= 1.0
        ):
            raise RuntimeError(
                "Invalid storey confidence."
            )


# ============================================================
# TESTS
# ============================================================

def run_tests():

    tests = {

        "E01": "FLOOR_01",
        "E02": "FLOOR_02",
        "E03": "FLOOR_03",

        "E-1": "BASEMENT_01",
        "E-2": "BASEMENT_02",
        "E-3 UKRD": "BASEMENT_03",

        "B01": "BASEMENT_01",
        "B01_OKFB": "BASEMENT_01",

        "E00_OKFB": "GROUND_FLOOR",
        "EG": "GROUND_FLOOR",
        "PLANTA BAJA": "GROUND_FLOOR",

        "Ebene 4": "FLOOR_04",
        "Level 6": "FLOOR_06",

        "3RD FLOOR": "FLOOR_03",
        "2ND FLOOR": "FLOOR_02",

        "1. OG": "FLOOR_01",
        "2. OG": "FLOOR_02",

        "OG 1 - UK FD": "FLOOR_01",

        "MEP 1st Flr Return": "FLOOR_01",
        "MEP 1st Flr Ceiling": "FLOOR_01",
        "MEP 1st Flr Supply": "FLOOR_01",
        "MEP 2nd Flr Return": "FLOOR_02",

        "fEbene_B1_OKFFB_-8,90": "BASEMENT_01",
        "fEbene_02_OKFFB_+5,30": "FLOOR_02",
        "fEbene_00_OKFFB_-5,30": "GROUND_FLOOR",

        "Ebene_03_OKFFB_+10,60": "FLOOR_03",

        "KG": "BASEMENT_01",

        "Obergeschoss": "UNRESOLVED",

        "Installationsebene UG": "UNRESOLVED",
        "MEP Parapet _1": "UNRESOLVED",
    }

    for source, expected in tests.items():

        actual = normalize_storey(
            source
        )[
            "normalized_storey"
        ]

        assert actual == expected, (
            f"FAILED: {source} "
            f"→ {actual}, "
            f"expected {expected}"
        )

    print(
        "✓ BIM naming convention tests passed"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "NIRMAN BIM STOREY NORMALIZATION"
    )

    print(
        "=" * 70
    )

    print()

    print(
        "Running BIM naming convention tests..."
    )

    run_tests()

    print()

    print(
        "Input:"
    )

    print(
        f"  {INPUT_FILE}"
    )

    print()

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}"
        )

    print(
        "Loading BIM inventory..."
    )

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    print(
        "✓ Inventory loaded"
    )

    objects = extract_objects(
        data
    )

    print()

    print(
        f"Objects loaded: {len(objects):,}"
    )

    print()

    print(
        "Normalizing storeys and disciplines..."
    )

    normalized_objects = []

    for obj in objects:

        normalized = normalize_object(
            obj
        )

        if normalized is not None:
            normalized_objects.append(
                normalized
            )

    print(
        "✓ Normalization completed"
    )

    print()

    print(
        "Validating normalized inventory..."
    )

    validate(
        normalized_objects
    )

    print(
        "✓ Validation passed"
    )

    # ========================================================
    # STATISTICS
    # ========================================================

    storey_counts = Counter()

    discipline_counts = Counter()

    method_counts = Counter()

    original_unresolved = Counter()

    confidence_values = []

    for obj in normalized_objects:

        storey = obj[
            "normalized_storey"
        ]

        discipline = obj[
            "normalized_discipline"
        ]

        method = obj[
            "storey_mapping_method"
        ]

        confidence = obj[
            "storey_confidence"
        ]

        storey_counts[
            storey
        ] += 1

        discipline_counts[
            discipline
        ] += 1

        method_counts[
            method
        ] += 1

        confidence_values.append(
            confidence
        )

        if storey in {
            UNKNOWN,
            UNRESOLVED,
        }:

            original = (
                obj.get(
                    "original_storey_name"
                )
                or "<EMPTY>"
            )

            original_unresolved[
                original
            ] += 1

    total = len(
        normalized_objects
    )

    usable = sum(
        count
        for storey, count
        in storey_counts.items()
        if storey
        not in {
            UNKNOWN,
            UNRESOLVED,
            EXCLUDED,
        }
    )

    excluded = storey_counts[
        EXCLUDED
    ]

    unknown = storey_counts[
        UNKNOWN
    ]

    unresolved = storey_counts[
        UNRESOLVED
    ]

    coverage = (
        usable / total * 100
        if total
        else 0
    )

    avg_confidence = (
        sum(confidence_values)
        / len(confidence_values)
        if confidence_values
        else 0
    )

    # ========================================================
    # OUTPUT DATA
    # ========================================================

    output = dict(data)

    output[
        "objects"
    ] = normalized_objects

    output[
        "normalization"
    ] = {

        "version": "2.0",

        "total_objects": total,

        "usable_objects": usable,

        "excluded_objects": excluded,

        "unknown_storeys": unknown,

        "unresolved_storeys": unresolved,

        "storey_mapping_coverage": round(
            coverage,
            4
        ),

        "average_storey_confidence": round(
            avg_confidence,
            4
        ),

        "storey_counts": dict(
            storey_counts
        ),

        "discipline_counts": dict(
            discipline_counts
        ),

        "mapping_methods": dict(
            method_counts
        ),

        "unresolved_names": dict(
            original_unresolved
        ),
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================
    # REPORT
    # ========================================================

    print()

    print(
        "=" * 70
    )

    print(
        "NIRMAN BIM NORMALIZATION COMPLETE"
    )

    print(
        "=" * 70
    )

    print()

    print(
        "OBJECT SUMMARY"
    )

    print(
        f"  Total objects:       {total:,}"
    )

    print(
        f"  Usable objects:      {usable:,}"
    )

    print(
        f"  Excluded objects:    {excluded:,}"
    )

    print(
        f"  Unknown storeys:     {unknown:,}"
    )

    print(
        f"  Unresolved storeys:  {unresolved:,}"
    )

    print()

    print(
        "STOREY MAPPING COVERAGE"
    )

    print(
        f"  {coverage:.2f}%"
    )

    print()

    print(
        "AVERAGE MAPPING CONFIDENCE"
    )

    print(
        f"  {avg_confidence:.4f}"
    )

    print()

    print(
        "NORMALIZED STOREYS"
    )

    for storey, count in sorted(
        storey_counts.items()
    ):

        print(
            f"  {storey:<25} {count:>6}"
        )

    print()

    print(
        "DISCIPLINES"
    )

    for discipline, count in sorted(
        discipline_counts.items()
    ):

        print(
            f"  {discipline:<20} {count:>6}"
        )

    print()

    print(
        "TOP UNRESOLVED / UNKNOWN STOREYS"
    )

    for name, count in (
        original_unresolved
        .most_common(30)
    ):

        print(
            f"  {name:<40} {count:>6}"
        )

    print()

    print(
        "MAPPING METHODS"
    )

    for method, count in sorted(
        method_counts.items(),
        key=lambda x: (
            -x[1],
            x[0]
        )
    ):

        print(
            f"  {method:<35} {count:>6}"
        )

    print()

    print(
        "OUTPUT:"
    )

    print(
        f"  {OUTPUT_FILE}"
    )

    print()

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()