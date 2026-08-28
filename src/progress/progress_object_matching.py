# ============================================================
# NIRMAN OBJECT-LEVEL PROGRESS MATCHING
# ============================================================
#
# Purpose:
#   Convert class-level site evidence into BIM-object-level
#   progress estimates.
#
# Important:
#   This version DOES NOT claim exact image-to-BIM spatial
#   correspondence. It uses:
#
#       IFC class
#       + discipline
#       + storey compatibility
#       + repeated evidence
#       + confidence
#
#   Exact object localization will be added in the next stage.
#
# Inputs:
#   data/processed/progress/
#       bim_progress_inventory_normalized.json
#       site_evidence.json
#
# Output:
#   data/processed/progress/progress_object_matching.json
#
# ============================================================

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROGRESS_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
)

BIM_FILE = (
    PROGRESS_DIR
    / "bim_progress_inventory_normalized.json"
)

SITE_FILE = (
    PROGRESS_DIR
    / "site_evidence.json"
)

OUTPUT_FILE = (
    PROGRESS_DIR
    / "progress_object_matching.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

# Strong evidence threshold.
CONFIRMED_THRESHOLD = 0.65

# Moderate evidence threshold.
MODERATE_THRESHOLD = 0.40

# Evidence below this is considered weak.
WEAK_THRESHOLD = 0.20

# Number of repeated observations after which evidence
# receives diminishing returns.
REPEAT_SATURATION = 5.0

# Maximum evidence contribution from repeated observations.
MAX_REPEAT_BONUS = 0.25


# ============================================================
# IFC CLASS → DISCIPLINE
# ============================================================

DISCIPLINE_MAP = {

    # HVAC
    "IfcAirTerminal": "HVAC",
    "IfcDuctFitting": "HVAC",
    "IfcDuctSegment": "HVAC",
    "IfcFlowController": "HVAC",
    "IfcFlowFitting": "HVAC",
    "IfcFlowSegment": "HVAC",
    "IfcFlowTerminal": "HVAC",
    "IfcSpaceHeater": "HVAC",

    # Plumbing
    "IfcPipeFitting": "PLUMBING",
    "IfcValve": "PLUMBING",

    # Electrical
    "IfcCableCarrierFitting": "ELECTRICAL",
    "IfcCableCarrierSegment": "ELECTRICAL",

    # Furniture
    "IfcFurniture": "FURNITURE",
    "IfcFurnishingElement": "FURNITURE",

    # Architectural / generic
    "IfcBuildingElementProxy": "OTHER",
}


# ============================================================
# HELPERS
# ============================================================

def safe_float(value: Any, default: float = 0.0) -> float:

    try:
        value = float(value)

        if not math.isfinite(value):
            return default

        return value

    except Exception:
        return default


def clamp(
    value: float,
    low: float = 0.0,
    high: float = 1.0,
) -> float:

    return max(
        low,
        min(
            high,
            value,
        ),
    )


def normalize_text(value: Any) -> str:

    if value is None:
        return ""

    text = str(value)

    text = text.strip().upper()

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text


def discipline_for_class(
    ifc_class: str,
) -> str:

    return DISCIPLINE_MAP.get(
        ifc_class,
        "OTHER",
    )


# ============================================================
# STOREY NORMALIZATION
# ============================================================

def normalize_storey(
    value: Any,
) -> str:

    text = normalize_text(value)

    if not text:
        return "UNKNOWN"

    # Already normalized.
    if re.fullmatch(
        r"(FLOOR|BASEMENT)_\d+",
        text,
    ):
        return text

    if text == "GROUND FLOOR":
        return "GROUND_FLOOR"

    if text in {
        "GROUND",
        "GF",
        "EG",
        "E00",
        "E00 OKFB",
        "E00_OKFB",
        "00",
        "00 EG",
        "00 OKFF",
        "00 OKFB",
    }:
        return "GROUND_FLOOR"

    # Basement.
    match = re.search(
        r"(?:BASEMENT|B|E-)\s*[-_ ]?(\d+)",
        text,
    )

    if match:
        number = int(
            match.group(1)
        )

        return (
            f"BASEMENT_{number:02d}"
        )

    # E01, E02, E03...
    match = re.search(
        r"\bE\s*[-_]?(\d{1,2})\b",
        text,
    )

    if match:
        number = int(
            match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    # FLOOR 01 / FLOOR_01.
    match = re.search(
        r"\bFLOOR[_ -]?(\d{1,2})\b",
        text,
    )

    if match:
        number = int(
            match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    # LEVEL 01 / LEVEL_01.
    match = re.search(
        r"\bLEVEL[_ -]?(\d{1,2})\b",
        text,
    )

    if match:
        number = int(
            match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    # ORDINAL English.
    ordinal_patterns = [
        (
            r"\bFIRST FLOOR\b",
            1,
        ),
        (
            r"\bSECOND FLOOR\b",
            2,
        ),
        (
            r"\bTHIRD FLOOR\b",
            3,
        ),
        (
            r"\bFOURTH FLOOR\b",
            4,
        ),
        (
            r"\bFIFTH FLOOR\b",
            5,
        ),
        (
            r"\bSIXTH FLOOR\b",
            6,
        ),
        (
            r"\bSEVENTH FLOOR\b",
            7,
        ),
        (
            r"\bEIGHTH FLOOR\b",
            8,
        ),
        (
            r"\bNINTH FLOOR\b",
            9,
        ),
        (
            r"\bTENTH FLOOR\b",
            10,
        ),
    ]

    for pattern, number in ordinal_patterns:

        if re.search(
            pattern,
            text,
        ):
            return (
                f"FLOOR_{number:02d}"
            )

    # Numeric floor names.
    match = re.search(
        r"\b(\d{1,2})\s*(?:ST|ND|RD|TH)?\s*(?:FLOOR|OG)\b",
        text,
    )

    if match:

        number = int(
            match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    return "UNKNOWN"


# ============================================================
# LOAD JSON
# ============================================================

def load_json(
    path: Path,
) -> Dict[str, Any]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


# ============================================================
# EXTRACT BIM OBJECTS
# ============================================================

def extract_bim_objects(
    data: Dict[str, Any],
) -> List[Dict[str, Any]]:

    candidates = []

    if isinstance(
        data.get("objects"),
        list,
    ):
        candidates = data["objects"]

    elif isinstance(
        data.get("inventory"),
        list,
    ):
        candidates = data["inventory"]

    else:

        raise RuntimeError(
            "Could not find BIM objects in "
            "objects[] or inventory[]."
        )

    objects = []

    for index, raw in enumerate(
        candidates
    ):

        if not isinstance(
            raw,
            dict,
        ):
            continue

        ifc_class = (
            raw.get("ifc_class")
            or raw.get("class")
            or raw.get("type")
            or ""
        )

        ifc_class = str(
            ifc_class
        ).strip()

        if not ifc_class:
            continue

        global_id = (
            raw.get("global_id")
            or raw.get("guid")
            or raw.get("id")
            or f"BIM_OBJECT_{index}"
        )

        storey = (
            raw.get("normalized_storey")
            or raw.get("storey")
            or raw.get("storey_name")
            or raw.get("level")
            or ""
        )

        normalized_storey = normalize_storey(
            storey
        )

        discipline = (
            raw.get("discipline")
            or discipline_for_class(
                ifc_class
            )
        )

        objects.append(
            {
                "object_index": index,
                "global_id": str(global_id),
                "ifc_class": ifc_class,
                "name": str(
                    raw.get("name")
                    or raw.get("object_name")
                    or ""
                ),
                "object_type": str(
                    raw.get("object_type")
                    or ""
                ),
                "storey": normalized_storey,
                "source_storey": str(
                    storey
                ),
                "discipline": str(
                    discipline
                ).upper(),
            }
        )

    return objects


# ============================================================
# EXTRACT SITE OBSERVATIONS
# ============================================================

def extract_site_observations(
    data: Dict[str, Any],
) -> List[Dict[str, Any]]:

    images = data.get(
        "images",
        [],
    )

    observations = []

    if not isinstance(
        images,
        list,
    ):
        return observations

    for image_index, image in enumerate(
        images
    ):

        if not isinstance(
            image,
            dict,
        ):
            continue

        image_name = (
            image.get("image")
            or image.get("image_path")
            or f"IMAGE_{image_index}"
        )

        predictions = image.get(
            "predictions",
            [],
        )

        if not isinstance(
            predictions,
            list,
        ):
            continue

        for prediction_index, prediction in enumerate(
            predictions
        ):

            if not isinstance(
                prediction,
                dict,
            ):
                continue

            ifc_class = (
                prediction.get("ifc_class")
                or prediction.get("class")
                or prediction.get("label")
                or ""
            )

            if not ifc_class:
                continue

            confidence = safe_float(
                prediction.get(
                    "confidence",
                    prediction.get(
                        "score",
                        0.0,
                    ),
                )
            )

            confidence = clamp(
                confidence
            )

            observations.append(
                {
                    "image_index": image_index,
                    "prediction_index": prediction_index,
                    "image": str(image_name),
                    "ifc_class": str(
                        ifc_class
                    ),
                    "confidence": confidence,
                }
            )

    return observations


# ============================================================
# AGGREGATE EVIDENCE
# ============================================================

def aggregate_class_evidence(
    observations: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:

    grouped = defaultdict(list)

    for observation in observations:

        grouped[
            observation["ifc_class"]
        ].append(
            observation
        )

    result = {}

    for ifc_class, items in grouped.items():

        confidences = [
            safe_float(
                item["confidence"]
            )
            for item in items
        ]

        confidences.sort(
            reverse=True
        )

        if not confidences:
            continue

        # Strongest observation.
        max_confidence = confidences[0]

        # Mean confidence.
        mean_confidence = (
            sum(confidences)
            / len(confidences)
        )

        # Top-K average prevents hundreds of
        # low-confidence predictions from dominating.
        top_k = confidences[
            :min(
                10,
                len(confidences),
            )
        ]

        top_k_mean = (
            sum(top_k)
            / len(top_k)
        )

        # Unique image count.
        unique_images = len(
            {
                item["image"]
                for item in items
            }
        )

        # Repeated evidence bonus with saturation.
        repeat_ratio = clamp(
            unique_images
            / REPEAT_SATURATION
        )

        repeat_bonus = (
            repeat_ratio
            * MAX_REPEAT_BONUS
        )

        # Base evidence.
        base_evidence = (
            0.50 * max_confidence
            + 0.30 * top_k_mean
            + 0.20 * mean_confidence
        )

        evidence_score = clamp(
            base_evidence
            + repeat_bonus
        )

        result[ifc_class] = {
            "ifc_class": ifc_class,
            "observation_count": len(
                items
            ),
            "unique_image_count": unique_images,
            "max_confidence": round(
                max_confidence,
                6,
            ),
            "mean_confidence": round(
                mean_confidence,
                6,
            ),
            "top_k_mean": round(
                top_k_mean,
                6,
            ),
            "repeat_bonus": round(
                repeat_bonus,
                6,
            ),
            "evidence_score": round(
                evidence_score,
                6,
            ),
        }

    return result


# ============================================================
# CLASS COMPLETION
# ============================================================

def calculate_class_completion(
    object_count: int,
    evidence: Optional[Dict[str, Any]],
) -> Tuple[float, float]:

    if object_count <= 0:
        return 0.0, 0.0

    if not evidence:
        return 0.0, 0.0

    score = safe_float(
        evidence.get(
            "evidence_score",
            0.0,
        )
    )

    max_confidence = safe_float(
        evidence.get(
            "max_confidence",
            0.0,
        )
    )

    unique_images = int(
        evidence.get(
            "unique_image_count",
            0,
        )
    )

    # Estimate fraction of BIM objects supported
    # by available visual evidence.
    #
    # This deliberately saturates. We do NOT assume
    # every image represents a different object.
    coverage = 1.0 - math.exp(
        -unique_images
        / max(
            object_count,
            1,
        )
    )

    # Visual strength.
    visual_strength = (
        0.65 * score
        + 0.35 * max_confidence
    )

    # Object-level estimate.
    completion = clamp(
        coverage
        * visual_strength
    )

    # Confidence reflects evidence quality,
    # not completion itself.
    confidence = clamp(
        0.50 * score
        + 0.30 * max_confidence
        + 0.20 * min(
            unique_images / 10.0,
            1.0,
        )
    )

    return completion, confidence


# ============================================================
# BUILD OBJECT RECORDS
# ============================================================

def build_object_records(
    bim_objects: List[Dict[str, Any]],
    class_evidence: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:

    # Count BIM objects per class.
    class_counts = Counter(
        obj["ifc_class"]
        for obj in bim_objects
    )

    # Maintain deterministic pseudo-assignment of evidence
    # across objects of the same IFC class.
    #
    # This is NOT exact spatial matching.
    # It produces a conservative object-level estimate.
    class_ranks = defaultdict(int)

    records = []

    for obj in bim_objects:

        ifc_class = obj[
            "ifc_class"
        ]

        evidence = class_evidence.get(
            ifc_class
        )

        class_rank = class_ranks[
            ifc_class
        ]

        class_ranks[
            ifc_class
        ] += 1

        object_count = class_counts[
            ifc_class
        ]

        completion, confidence = (
            calculate_class_completion(
                object_count,
                evidence,
            )
        )

        # Distribute class-level support gradually.
        #
        # Earlier objects receive slightly more support,
        # but this remains intentionally conservative.
        if object_count > 0:

            position = (
                class_rank
                / object_count
            )

            distribution_factor = clamp(
                1.0
                - 0.35 * position
            )

        else:

            distribution_factor = 0.0

        object_score = clamp(
            completion
            * distribution_factor
        )

        if object_score >= CONFIRMED_THRESHOLD:

            status = (
                "CONFIRMED_INSTALLED"
            )

        elif object_score >= MODERATE_THRESHOLD:

            status = (
                "MODERATE_EVIDENCE"
            )

        elif object_score >= WEAK_THRESHOLD:

            status = (
                "WEAK_EVIDENCE"
            )

        else:

            status = (
                "NO_SUFFICIENT_EVIDENCE"
            )

        records.append(
            {
                "global_id": obj[
                    "global_id"
                ],
                "ifc_class": ifc_class,
                "name": obj["name"],
                "object_type": obj[
                    "object_type"
                ],
                "storey": obj[
                    "storey"
                ],
                "source_storey": obj[
                    "source_storey"
                ],
                "discipline": obj[
                    "discipline"
                ],
                "class_rank": class_rank,
                "class_object_count": object_count,
                "evidence": {
                    "observation_count": (
                        evidence.get(
                            "observation_count",
                            0,
                        )
                        if evidence
                        else 0
                    ),
                    "unique_image_count": (
                        evidence.get(
                            "unique_image_count",
                            0,
                        )
                        if evidence
                        else 0
                    ),
                    "max_confidence": (
                        evidence.get(
                            "max_confidence",
                            0.0,
                        )
                        if evidence
                        else 0.0
                    ),
                    "class_evidence_score": (
                        evidence.get(
                            "evidence_score",
                            0.0,
                        )
                        if evidence
                        else 0.0
                    ),
                },
                "object_evidence_score": round(
                    object_score,
                    6,
                ),
                "object_confidence": round(
                    confidence,
                    6,
                ),
                "status": status,
                "matching_method": (
                    "class_level_conservative"
                ),
            }
        )

    return records


# ============================================================
# AGGREGATE PROGRESS
# ============================================================

def aggregate_dimension(
    objects: List[Dict[str, Any]],
    key: str,
) -> List[Dict[str, Any]]:

    grouped = defaultdict(list)

    for obj in objects:

        value = obj.get(
            key,
            "UNKNOWN",
        )

        if not value:
            value = "UNKNOWN"

        grouped[
            value
        ].append(
            obj
        )

    output = []

    for value, items in grouped.items():

        if not items:
            continue

        completion = (
            sum(
                item[
                    "object_evidence_score"
                ]
                for item in items
            )
            / len(items)
        )

        confidence = (
            sum(
                item[
                    "object_confidence"
                ]
                for item in items
            )
            / len(items)
        )

        confirmed = sum(
            item["status"]
            == "CONFIRMED_INSTALLED"
            for item in items
        )

        moderate = sum(
            item["status"]
            == "MODERATE_EVIDENCE"
            for item in items
        )

        weak = sum(
            item["status"]
            == "WEAK_EVIDENCE"
            for item in items
        )

        output.append(
            {
                "name": value,
                "object_count": len(
                    items
                ),
                "completion": round(
                    completion,
                    6,
                ),
                "confidence": round(
                    confidence,
                    6,
                ),
                "confirmed_objects": confirmed,
                "moderate_objects": moderate,
                "weak_objects": weak,
                "objects_without_sufficient_evidence": (
                    len(items)
                    - confirmed
                    - moderate
                    - weak
                ),
            }
        )

    output.sort(
        key=lambda x: x[
            "completion"
        ],
        reverse=True,
    )

    return output


# ============================================================
# CLASS PROGRESS
# ============================================================

def aggregate_classes(
    objects: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    return aggregate_dimension(
        objects,
        "ifc_class",
    )


# ============================================================
# PROJECT PROGRESS
# ============================================================

def calculate_project_progress(
    objects: List[Dict[str, Any]],
) -> Dict[str, Any]:

    if not objects:

        return {
            "completion": 0.0,
            "confidence": 0.0,
        }

    completion = (
        sum(
            obj[
                "object_evidence_score"
            ]
            for obj in objects
        )
        / len(objects)
    )

    confidence = (
        sum(
            obj[
                "object_confidence"
            ]
            for obj in objects
        )
        / len(objects)
    )

    confirmed = sum(
        obj["status"]
        == "CONFIRMED_INSTALLED"
        for obj in objects
    )

    moderate = sum(
        obj["status"]
        == "MODERATE_EVIDENCE"
        for obj in objects
    )

    weak = sum(
        obj["status"]
        == "WEAK_EVIDENCE"
        for obj in objects
    )

    return {
        "completion": round(
            completion,
            6,
        ),
        "confidence": round(
            confidence,
            6,
        ),
        "total_objects": len(
            objects
        ),
        "confirmed_objects": confirmed,
        "moderate_objects": moderate,
        "weak_objects": weak,
        "objects_without_sufficient_evidence": (
            len(objects)
            - confirmed
            - moderate
            - weak
        ),
    }


# ============================================================
# VALIDATION
# ============================================================

def validate_output(
    result: Dict[str, Any],
) -> None:

    required = [
        "project_progress",
        "objects",
        "classes",
        "storeys",
        "disciplines",
        "site_evidence",
    ]

    for key in required:

        if key not in result:

            raise RuntimeError(
                f"Missing output field: {key}"
            )

    objects = result[
        "objects"
    ]

    if not isinstance(
        objects,
        list,
    ):
        raise RuntimeError(
            "objects must be a list."
        )

    project = result[
        "project_progress"
    ]

    completion = safe_float(
        project.get(
            "completion",
            -1,
        ),
        -1,
    )

    confidence = safe_float(
        project.get(
            "confidence",
            -1,
        ),
        -1,
    )

    if not (
        0.0
        <= completion
        <= 1.0
    ):

        raise RuntimeError(
            "Project completion outside [0,1]."
        )

    if not (
        0.0
        <= confidence
        <= 1.0
    ):

        raise RuntimeError(
            "Project confidence outside [0,1]."
        )

    for obj in objects:

        score = safe_float(
            obj.get(
                "object_evidence_score",
                -1,
            ),
            -1,
        )

        if not (
            0.0
            <= score
            <= 1.0
        ):

            raise RuntimeError(
                "Invalid object evidence score."
            )


# ============================================================
# REPORT
# ============================================================

def print_report(
    result: Dict[str, Any],
) -> None:

    project = result[
        "project_progress"
    ]

    site = result[
        "site_evidence"
    ]

    print()
    print("=" * 70)
    print(
        "NIRMAN OBJECT-LEVEL PROGRESS MATCHING"
    )
    print("=" * 70)

    print()
    print("PROJECT PROGRESS")

    print(
        f"  Completion: "
        f"{project['completion'] * 100:.2f}%"
    )

    print(
        f"  Confidence: "
        f"{project['confidence']:.4f}"
    )

    print()
    print("OBJECT STATUS")

    print(
        f"  Total BIM objects: "
        f"{project['total_objects']}"
    )

    print(
        f"  Confirmed installed: "
        f"{project['confirmed_objects']}"
    )

    print(
        f"  Moderate evidence: "
        f"{project['moderate_objects']}"
    )

    print(
        f"  Weak evidence: "
        f"{project['weak_objects']}"
    )

    print(
        f"  No sufficient evidence: "
        f"{project['objects_without_sufficient_evidence']}"
    )

    print()
    print("SITE EVIDENCE")

    print(
        f"  Images: "
        f"{site['images']}"
    )

    print(
        f"  Observations: "
        f"{site['observations']}"
    )

    print()
    print("TOP STOREYS")

    for item in result[
        "storeys"
    ][:10]:

        print(
            f"  {item['name']:<25}"
            f"{item['completion'] * 100:6.2f}%"
            f"  confidence="
            f"{item['confidence']:.3f}"
        )

    print()
    print("DISCIPLINES")

    for item in result[
        "disciplines"
    ]:

        print(
            f"  {item['name']:<20}"
            f"{item['completion'] * 100:6.2f}%"
            f"  confidence="
            f"{item['confidence']:.3f}"
        )

    print()
    print("TOP IFC CLASSES")

    for item in result[
        "classes"
    ][:15]:

        print(
            f"  {item['name']:<35}"
            f"{item['completion'] * 100:6.2f}%"
        )

    print()
    print("IMPORTANT LIMITATION")

    print(
        "  Matching method:"
        " class-level conservative"
    )

    print(
        "  Exact image-to-BIM spatial"
        " correspondence is NOT claimed."
    )

    print()
    print("OUTPUT")

    print(
        f"  {OUTPUT_FILE}"
    )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def run() -> None:

    print(
        "=" * 70
    )

    print(
        "NIRMAN OBJECT-LEVEL PROGRESS MATCHING"
    )

    print(
        "=" * 70
    )

    print()
    print("Loading BIM inventory...")

    bim_data = load_json(
        BIM_FILE
    )

    bim_objects = extract_bim_objects(
        bim_data
    )

    print(
        f"✓ BIM objects loaded: "
        f"{len(bim_objects):,}"
    )

    print()
    print("Loading site evidence...")

    site_data = load_json(
        SITE_FILE
    )

    observations = extract_site_observations(
        site_data
    )

    print(
        f"✓ Site observations loaded: "
        f"{len(observations):,}"
    )

    print()
    print("Aggregating visual evidence...")

    class_evidence = aggregate_class_evidence(
        observations
    )

    print(
        f"✓ IFC classes with evidence: "
        f"{len(class_evidence)}"
    )

    print()
    print("Building BIM object evidence records...")

    objects = build_object_records(
        bim_objects,
        class_evidence,
    )

    print(
        f"✓ Object records created: "
        f"{len(objects):,}"
    )

    print()
    print("Calculating project progress...")

    project_progress = calculate_project_progress(
        objects
    )

    print(
        "✓ Project progress calculated"
    )

    classes = aggregate_classes(
        objects
    )

    storeys = aggregate_dimension(
        objects,
        "storey",
    )

    disciplines = aggregate_dimension(
        objects,
        "discipline",
    )

    result = {
        "nirman_version": "2.1.0",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "project_root": str(
            PROJECT_ROOT
        ),

        "method": {
            "name": (
                "class_level_conservative"
            ),
            "description": (
                "Converts class-level visual "
                "evidence into conservative "
                "BIM object-level progress "
                "estimates."
            ),
            "exact_spatial_matching": False,
            "confirmed_threshold": (
                CONFIRMED_THRESHOLD
            ),
            "moderate_threshold": (
                MODERATE_THRESHOLD
            ),
            "weak_threshold": (
                WEAK_THRESHOLD
            ),
        },

        "project_progress": (
            project_progress
        ),

        "site_evidence": {
            "images": int(
                site_data.get(
                    "image_count",
                    0,
                )
            ),
            "processed_images": int(
                site_data.get(
                    "processed_images",
                    0,
                )
            ),
            "failed_images": int(
                site_data.get(
                    "failed_images",
                    0,
                )
            ),
            "observations": len(
                observations
            ),
            "classes_with_evidence": len(
                class_evidence
            ),
        },

        "classes": classes,

        "storeys": storeys,

        "disciplines": disciplines,

        "class_evidence": class_evidence,

        "objects": objects,
    }

    print()
    print("Validating output...")

    validate_output(
        result
    )

    print(
        "✓ Validation passed"
    )

    PROGRESS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open(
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


if __name__ == "__main__":

    run()
