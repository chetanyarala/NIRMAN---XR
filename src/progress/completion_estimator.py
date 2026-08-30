#!/usr/bin/env python3

"""
NIRMAN COMPLETION ESTIMATOR
===========================

Evidence-weighted construction progress estimator.

Inputs
------
1. site_evidence.json
   Image-level IFC class predictions.

2. spatial_grounding.json
   BIM-object candidate grounding based on metadata + visual evidence.

3. bim_quantity_baseline.json
   BIM object quantities, storeys, disciplines and IFC classes.

Important
---------
This system does NOT claim exact BIM <-> image geometry.

Without registered camera geometry:
    class evidence != exact object installation

Therefore:
    - CONFIRMED_INSTALLED requires exact geometry + true spatial match.
    - Candidate grounding can strengthen evidence.
    - Class-level evidence is distributed conservatively across
      same-class BIM objects.
    - Unknown BIM storeys remain UNKNOWN.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


# ================================================================
# PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SITE_EVIDENCE_PATH = os.path.join(
    PROJECT_ROOT,
    "data/processed/progress/site_evidence.json",
)

GROUNDING_PATH = os.path.join(
    PROJECT_ROOT,
    "data/processed/progress/spatial_grounding.json",
)

BASELINE_PATH = os.path.join(
    PROJECT_ROOT,
    "data/processed/progress/bim_quantity_baseline.json",
)

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "data/processed/progress/completion_estimate.json",
)


# ================================================================
# CONSTANTS
# ================================================================

EPSILON = 1e-9

# Evidence weights.
#
# Class evidence is the strongest available visual signal.
# Grounding strengthens the class signal but does not become
# exact spatial correspondence.
#
# Repeat support reduces the effect of a single accidental
# classification.
CLASS_WEIGHT = 0.55
GROUNDING_WEIGHT = 0.25
REPEAT_WEIGHT = 0.10
AMBIGUITY_WEIGHT = 0.10

# Conservative non-geometric ceiling.
MAX_NON_GEOMETRIC_COMPLETION = 0.85

# Status thresholds.
CONFIRMED_THRESHOLD = 0.80
PROBABLE_THRESHOLD = 0.55
POSSIBLE_THRESHOLD = 0.25
WEAK_THRESHOLD = 0.08


# ================================================================
# GENERAL HELPERS
# ================================================================

def clamp(
    value: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    return max(
        minimum,
        min(
            maximum,
            float(value),
        ),
    )


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:
        if value is None:
            return default

        result = float(value)

        if not math.isfinite(result):
            return default

        return result

    except (
        TypeError,
        ValueError,
    ):
        return default


def safe_str(
    value: Any,
    default: str = "",
) -> str:

    if value is None:
        return default

    text = str(value).strip()

    return text if text else default


def normalize_text(
    value: Any,
) -> str:

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        safe_str(value).lower(),
    ).strip("_")


def normalize_class(
    value: Any,
) -> Optional[str]:

    text = safe_str(value)

    if not text:
        return None

    return text


# ================================================================
# STOREY NORMALIZATION
# ================================================================

def normalize_storey(
    value: Any,
) -> Optional[str]:

    """
    Normalize common BIM storey naming conventions.

    IMPORTANT:
    E00 -> GROUND_FLOOR
    E01 -> FLOOR_01
    E02 -> FLOOR_02

    E01 is NOT treated as BASEMENT_01.

    Basement mappings require explicit basement semantics.
    """

    if value is None:
        return None

    raw = safe_str(value)

    if not raw:
        return None

    text = raw.strip().upper()

    # ------------------------------------------------------------
    # Already normalized values
    # ------------------------------------------------------------

    if text == "GROUND_FLOOR":
        return "GROUND_FLOOR"

    if text.startswith("FLOOR_"):
        suffix = text.replace(
            "FLOOR_",
            "",
            1,
        )

        if suffix.isdigit():
            return f"FLOOR_{int(suffix):02d}"

    if text.startswith("BASEMENT_"):
        suffix = text.replace(
            "BASEMENT_",
            "",
            1,
        )

        if suffix.isdigit():
            return f"BASEMENT_{int(suffix):02d}"

    # ------------------------------------------------------------
    # Explicit ground-floor patterns
    # ------------------------------------------------------------

    ground_patterns = (
        "GROUND",
        "GROUND FLOOR",
        "GROUND_FLOOR",
        "GF",
        "E00",
        "EG",
        "LEVEL 0",
        "LEVEL_0",
        "0_LEVEL",
        "00_LEVEL",
    )

    if text in ground_patterns:
        return "GROUND_FLOOR"

    # ------------------------------------------------------------
    # Explicit basement patterns
    # ------------------------------------------------------------

    basement_match = re.search(
        r"(?:BASEMENT|B|UG|UNDERGROUND)[ _-]*0*(\d+)",
        text,
    )

    if basement_match:
        number = int(
            basement_match.group(1)
        )

        return f"BASEMENT_{number:02d}"

    # ------------------------------------------------------------
    # Explicit floor / level patterns
    # ------------------------------------------------------------

    floor_match = re.search(
        r"(?:FLOOR|LEVEL|STOREY|STORY)[ _-]*0*(\d+)",
        text,
    )

    if floor_match:

        number = int(
            floor_match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    # ------------------------------------------------------------
    # E00 / E01 / E02 style naming
    # ------------------------------------------------------------

    e_match = re.fullmatch(
        r"E(\d+)",
        text,
    )

    if e_match:

        number = int(
            e_match.group(1)
        )

        if number == 0:
            return "GROUND_FLOOR"

        return f"FLOOR_{number:02d}"

    # ------------------------------------------------------------
    # Numeric values
    # ------------------------------------------------------------

    numeric_match = re.fullmatch(
        r"-?\d+",
        text,
    )

    if numeric_match:

        number = int(text)

        if number == 0:
            return "GROUND_FLOOR"

        if number > 0:
            return f"FLOOR_{number:02d}"

        return f"BASEMENT_{abs(number):02d}"

    # ------------------------------------------------------------
    # Do NOT guess ambiguous strings.
    # ------------------------------------------------------------

    return None


# ================================================================
# DISCIPLINE NORMALIZATION
# ================================================================

def normalize_discipline(
    value: Any,
) -> Optional[str]:

    if value is None:
        return None

    text = safe_str(value).upper()

    if not text:
        return None

    aliases = {
        "MECHANICAL": "HVAC",
        "HVAC": "HVAC",
        "AIR": "HVAC",

        "PLUMBING": "PLUMBING",
        "PIPING": "PLUMBING",

        "ELECTRICAL": "ELECTRICAL",
        "ELECTRIC": "ELECTRICAL",

        "FURNITURE": "FURNITURE",

        "ARCHITECTURAL": "ARCHITECTURAL",
        "ARCHITECTURE": "ARCHITECTURAL",
    }

    return aliases.get(
        text,
        text,
    )


# ================================================================
# JSON LOADING
# ================================================================

def load_json(
    path: str,
) -> Dict[str, Any]:

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Required input not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    if not isinstance(
        data,
        dict,
    ):

        raise ValueError(
            f"Expected JSON object at {path}"
        )

    return data


# ================================================================
# SITE EVIDENCE
# ================================================================

def parse_site_evidence(
    data: Dict[str, Any],
) -> Dict[str, Any]:

    """
    Read the ACTUAL site_evidence.json structure:

        images[]
            predictions[]
                ifc_class
                confidence

        class_evidence{}
    """

    images = data.get(
        "images",
        [],
    )

    if not isinstance(
        images,
        list,
    ):
        images = []

    observations: List[Dict[str, Any]] = []

    class_confidences: Dict[
        str,
        List[float],
    ] = defaultdict(list)

    class_images: Dict[
        str,
        set,
    ] = defaultdict(set)

    for image_index, image in enumerate(images):

        if not isinstance(
            image,
            dict,
        ):
            continue

        image_name = safe_str(
            image.get(
                "image",
                f"image_{image_index}",
            )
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

        for rank, prediction in enumerate(
            predictions
        ):

            if not isinstance(
                prediction,
                dict,
            ):
                continue

            ifc_class = normalize_class(
                prediction.get(
                    "ifc_class"
                )
            )

            confidence = clamp(
                safe_float(
                    prediction.get(
                        "confidence"
                    )
                )
            )

            if not ifc_class:
                continue

            observations.append(
                {
                    "image": image_name,
                    "image_index": image_index,
                    "rank": rank,
                    "ifc_class": ifc_class,
                    "confidence": confidence,
                }
            )

            class_confidences[
                ifc_class
            ].append(
                confidence
            )

            class_images[
                ifc_class
            ].add(
                image_name
            )

    # ------------------------------------------------------------
    # Aggregate class evidence.
    #
    # We deliberately combine:
    #   max confidence
    #   mean confidence
    #   image repeat support
    #
    # Saturating image support avoids treating 1000 images
    # as 1000 independent proof events.
    # ------------------------------------------------------------

    class_evidence: Dict[
        str,
        Dict[str, Any],
    ] = {}

    for ifc_class, values in class_confidences.items():

        if not values:
            continue

        maximum = max(values)
        mean = sum(values) / len(values)

        image_count = len(
            class_images[
                ifc_class
            ]
        )

        # Saturating repeat support.
        repeat_support = clamp(
            1.0 - math.exp(
                -image_count / 40.0
            )
        )

        # Evidence score.
        evidence_score = clamp(
            0.60 * maximum
            + 0.25 * mean
            + 0.15 * repeat_support
        )

        # Ambiguity:
        # more candidate BIM objects of the same class means
        # weaker object-specific evidence later.
        class_evidence[
            ifc_class
        ] = {
            "images_with_evidence": image_count,
            "observation_count": len(values),
            "max_confidence": maximum,
            "mean_confidence": mean,
            "repeat_support": repeat_support,
            "evidence_score": evidence_score,
        }

    return {
        "image_count": safe_float(
            data.get(
                "image_count",
                len(images),
            )
        ),
        "processed_images": safe_float(
            data.get(
                "processed_images",
                len(images),
            )
        ),
        "failed_images": safe_float(
            data.get(
                "failed_images",
                0,
            )
        ),
        "images": images,
        "observations": observations,
        "class_evidence": class_evidence,
    }


# ================================================================
# GROUNDING EVIDENCE
# ================================================================

def parse_grounding(
    data: Dict[str, Any],
) -> Dict[str, Any]:

    objects = data.get(
        "objects",
        [],
    )

    if not isinstance(
        objects,
        list,
    ):
        objects = []

    by_id: Dict[
        str,
        Dict[str, Any],
    ] = {}

    for object_record in objects:

        if not isinstance(
            object_record,
            dict,
        ):
            continue

        object_id = safe_str(
            object_record.get(
                "global_id",
                object_record.get(
                    "object_id"
                ),
            )
        )

        if not object_id:
            continue

        by_id[
            object_id
        ] = object_record

    summary = data.get(
        "summary",
        {},
    )

    if not isinstance(
        summary,
        dict,
    ):
        summary = {}

    grounded_objects = 0

    for record in by_id.values():

        grounding = record.get(
            "grounding",
            {},
        )

        if not isinstance(
            grounding,
            dict,
        ):
            grounding = {}

        if grounding.get(
            "grounded",
            False,
        ):
            grounded_objects += 1

    exact_geometry_objects = 0
    true_spatial_matches = 0

    for record in by_id.values():

        grounding = record.get(
            "grounding",
            {},
        )

        if not isinstance(
            grounding,
            dict,
        ):
            grounding = {}

        if grounding.get(
            "exact_geometry_registered",
            False,
        ):
            exact_geometry_objects += 1

        if grounding.get(
            "true_spatial_match",
            False,
        ):
            true_spatial_matches += 1

    return {
        "objects": by_id,
        "grounded_objects": grounded_objects,
        "grounding_records": len(by_id),
        "coverage": (
            grounded_objects / len(by_id)
            if by_id
            else 0.0
        ),
        "exact_geometry_available": (
            exact_geometry_objects > 0
        ),
        "exact_geometry_objects": exact_geometry_objects,
        "true_spatial_matches": true_spatial_matches,
        "summary": summary,
    }


# ================================================================
# BIM BASELINE
# ================================================================

def parse_bim_baseline(
    data: Dict[str, Any],
) -> List[Dict[str, Any]]:

    objects = data.get(
        "objects",
        [],
    )

    if not isinstance(
        objects,
        list,
    ):
        objects = []

    records: List[
        Dict[str, Any]
    ] = []

    for raw in objects:

        if not isinstance(
            raw,
            dict,
        ):
            continue

        global_id = safe_str(
            raw.get(
                "global_id"
            )
        )

        if not global_id:
            continue

        ifc_class = normalize_class(
            raw.get(
                "ifc_class"
            )
        )

        if not ifc_class:
            continue

        storey = normalize_storey(
            raw.get(
                "storey",
                raw.get(
                    "normalized_storey"
                )
            )
        )

        discipline = normalize_discipline(
            raw.get(
                "discipline",
                raw.get(
                    "normalized_discipline"
                )
            )
        )

        quantity = safe_float(
            raw.get(
                "quantity",
                raw.get(
                    "total_quantity",
                    1.0,
                )
            ),
            1.0,
        )

        if quantity <= 0:
            quantity = 1.0

        records.append(
            {
                "global_id": global_id,
                "semantic_id": raw.get(
                    "semantic_id"
                ),
                "ifc_class": ifc_class,
                "name": safe_str(
                    raw.get(
                        "name"
                    )
                ),
                "storey": storey,
                "discipline": discipline,
                "quantity": quantity,
                "storey_confidence": clamp(
                    safe_float(
                        raw.get(
                            "storey_confidence"
                        )
                    )
                ),
                "original_storey": raw.get(
                    "original_storey"
                ),
            }
        )

    return records


# ================================================================
# GROUNDING SCORE
# ================================================================

def object_grounding_score(
    object_record: Dict[str, Any],
) -> Tuple[
    float,
    bool,
    bool,
]:

    grounding = object_record.get(
        "grounding",
        {},
    )

    if not isinstance(
        grounding,
        dict,
    ):
        grounding = {}

    grounded = bool(
        grounding.get(
            "grounded",
            False,
        )
    )

    exact_geometry = bool(
        grounding.get(
            "exact_geometry_registered",
            False,
        )
    )

    true_spatial = bool(
        grounding.get(
            "true_spatial_match",
            False,
        )
    )

    confidence = clamp(
        safe_float(
            grounding.get(
                "confidence"
            )
        )
    )

    return (
        confidence,
        exact_geometry,
        true_spatial,
    )


# ================================================================
# OBJECT EVIDENCE
# ================================================================

def estimate_object(
    bim_object: Dict[str, Any],
    site: Dict[str, Any],
    grounding: Dict[str, Any],
    class_candidate_counts: Counter,
) -> Dict[str, Any]:

    global_id = bim_object[
        "global_id"
    ]

    ifc_class = bim_object[
        "ifc_class"
    ]

    site_class = site[
        "class_evidence"
    ].get(
        ifc_class
    )

    if site_class is None:

        class_score = 0.0
        class_repeat = 0.0
        class_max = 0.0
        class_mean = 0.0

    else:

        class_score = clamp(
            safe_float(
                site_class.get(
                    "evidence_score"
                )
            )
        )

        class_repeat = clamp(
            safe_float(
                site_class.get(
                    "repeat_support"
                )
            )
        )

        class_max = clamp(
            safe_float(
                site_class.get(
                    "max_confidence"
                )
            )
        )

        class_mean = clamp(
            safe_float(
                site_class.get(
                    "mean_confidence"
                )
            )
        )

    grounding_record = grounding[
        "objects"
    ].get(
        global_id
    )

    grounding_score = 0.0
    exact_geometry = False
    true_spatial_match = False

    if grounding_record:

        (
            grounding_score,
            exact_geometry,
            true_spatial_match,
        ) = object_grounding_score(
            grounding_record
        )

    # ------------------------------------------------------------
    # Candidate ambiguity.
    #
    # If there are 556 FlowFittings in BIM, seeing FlowFitting
    # imagery cannot mean all 556 are installed.
    #
    # We therefore apply a candidate dilution factor.
    # ------------------------------------------------------------

    candidate_count = max(
        1,
        class_candidate_counts[
            ifc_class
        ],
    )

    ambiguity_factor = clamp(
        1.0 / math.sqrt(
            candidate_count
        )
    )

    # ------------------------------------------------------------
    # Class evidence gets diluted when many same-class BIM
    # objects exist.
    #
    # We do NOT set this to zero because the visual dataset
    # genuinely contains class evidence.
    # ------------------------------------------------------------

    object_class_signal = clamp(
        class_score
        * (
            0.25
            + 0.75 * ambiguity_factor
        )
    )

    # Grounding signal.
    #
    # Candidate grounding is useful but cannot become exact
    # installation proof.
    # ------------------------------------------------------------

    object_grounding_signal = clamp(
        grounding_score
    )

    # Semantic/storey information.
    #
    # Current site images do not contain explicit image storeys,
    # so this is deliberately neutral rather than invented.
    # ------------------------------------------------------------

    storey_signal = 0.0

    discipline_signal = 0.0

    # Repeat signal.
    repeat_signal = class_repeat

    # Ambiguity confidence.
    ambiguity_confidence = clamp(
        1.0 - ambiguity_factor
    )

    # ------------------------------------------------------------
    # Final evidence score.
    # ------------------------------------------------------------

    score = clamp(
        CLASS_WEIGHT
        * object_class_signal
        + GROUNDING_WEIGHT
        * object_grounding_signal
        + REPEAT_WEIGHT
        * repeat_signal
        + AMBIGUITY_WEIGHT
        * (
            1.0
            - ambiguity_confidence
        )
    )

    # Add a small visual-confidence correction.
    score *= (
        0.85
        + 0.15 * class_max
    )

    # Exact geometry is the ONLY path to confirmation.
    if exact_geometry and true_spatial_match:

        status = "CONFIRMED_INSTALLED"

        completion = max(
            score,
            0.90,
        )

    elif score >= PROBABLE_THRESHOLD:

        status = "PROBABLE_INSTALLED"

        completion = min(
            score,
            MAX_NON_GEOMETRIC_COMPLETION,
        )

    elif score >= POSSIBLE_THRESHOLD:

        status = "POSSIBLE"

        completion = score

    elif score >= WEAK_THRESHOLD:

        status = "WEAK"

        completion = score

    else:

        status = "NOT_DETECTED"

        completion = 0.0

    return {
        "object_id": global_id,
        "global_id": global_id,
        "ifc_class": ifc_class,
        "name": bim_object.get(
            "name"
        ),
        "storey": bim_object.get(
            "storey"
        ) or "UNKNOWN",
        "discipline": bim_object.get(
            "discipline"
        ) or "UNKNOWN",
        "quantity": bim_object[
            "quantity"
        ],
        "status": status,
        "completion": clamp(
            completion
        ),
        "confidence": clamp(
            0.35 * class_score
            + 0.40 * grounding_score
            + 0.15 * class_repeat
            + 0.10 * (
                1.0
                - ambiguity_confidence
            )
        ),
        "evidence": {
            "class_score": class_score,
            "class_max_confidence": class_max,
            "class_mean_confidence": class_mean,
            "repeat_support": class_repeat,
            "grounding_score": grounding_score,
            "candidate_count_same_ifc_class": candidate_count,
            "ambiguity_factor": ambiguity_factor,
            "storey_signal": storey_signal,
            "discipline_signal": discipline_signal,
        },
        "geometry": {
            "exact_geometry_registered": exact_geometry,
            "true_spatial_match": true_spatial_match,
        },
    }


# ================================================================
# AGGREGATION
# ================================================================

def aggregate_records(
    records: List[Dict[str, Any]],
    key_name: str,
) -> Dict[str, Dict[str, Any]]:

    groups: Dict[
        str,
        List[Dict[str, Any]]
    ] = defaultdict(list)

    for record in records:

        key = safe_str(
            record.get(
                key_name
            ),
            "UNKNOWN",
        )

        groups[
            key
        ].append(
            record
        )

    result: Dict[
        str,
        Dict[str, Any]
    ] = {}

    for key, group in groups.items():

        total_quantity = sum(
            safe_float(
                item.get(
                    "quantity",
                    1.0
                ),
                1.0,
            )
            for item in group
        )

        if total_quantity <= 0:
            total_quantity = float(
                len(group)
            )

        completed_equivalent = sum(
            safe_float(
                item.get(
                    "completion",
                    0.0
                )
            )
            * safe_float(
                item.get(
                    "quantity",
                    1.0
                ),
                1.0,
            )
            for item in group
        )

        completion = clamp(
            completed_equivalent
            / total_quantity
        )

        confidence = (
            sum(
                safe_float(
                    item.get(
                        "confidence"
                    )
                )
                for item in group
            )
            / len(group)
            if group
            else 0.0
        )

        status_counts = Counter(
            item.get(
                "status",
                "UNKNOWN",
            )
            for item in group
        )

        result[
            key
        ] = {
            "objects": len(group),
            "expected_quantity": total_quantity,
            "completed_equivalent": completed_equivalent,
            "completion": completion,
            "completion_percent": (
                completion * 100.0
            ),
            "confidence": clamp(
                confidence
            ),
            "status_counts": dict(
                status_counts
            ),
        }

    return result


# ================================================================
# PROJECT AGGREGATION
# ================================================================

def calculate_project_progress(
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:

    total_quantity = sum(
        safe_float(
            record.get(
                "quantity",
                1.0
            ),
            1.0,
        )
        for record in records
    )

    if total_quantity <= 0:
        total_quantity = float(
            len(records)
        )

    completed_equivalent = sum(
        safe_float(
            record.get(
                "completion",
                0.0
            )
        )
        * safe_float(
            record.get(
                "quantity",
                1.0
            ),
            1.0,
        )
        for record in records
    )

    completion = clamp(
        completed_equivalent
        / total_quantity
    )

    confidence = (
        sum(
            safe_float(
                record.get(
                    "confidence"
                )
            )
            for record in records
        )
        / len(records)
        if records
        else 0.0
    )

    status_counts = Counter(
        record.get(
            "status",
            "UNKNOWN",
        )
        for record in records
    )

    exact_geometry_objects = sum(
        1
        for record in records
        if record.get(
            "geometry",
            {}
        ).get(
            "exact_geometry_registered",
            False,
        )
    )

    true_spatial_matches = sum(
        1
        for record in records
        if record.get(
            "geometry",
            {}
        ).get(
            "true_spatial_match",
            False,
        )
    )

    return {
        "completion": completion,
        "completion_percent": (
            completion * 100.0
        ),
        "confidence": clamp(
            confidence
        ),
        "expected_quantity": total_quantity,
        "completed_equivalent": completed_equivalent,
        "object_count": len(records),
        "status_counts": dict(
            status_counts
        ),
        "exact_geometry_available": (
            exact_geometry_objects > 0
        ),
        "exact_geometry_objects": (
            exact_geometry_objects
        ),
        "true_spatial_matches": (
            true_spatial_matches
        ),
    }


# ================================================================
# VALIDATION
# ================================================================

def validate_result(
    result: Dict[str, Any],
) -> None:

    project = result[
        "project_progress"
    ]

    completion = safe_float(
        project.get(
            "completion"
        )
    )

    confidence = safe_float(
        project.get(
            "confidence"
        )
    )

    assert 0.0 <= completion <= 1.0

    assert 0.0 <= confidence <= 1.0

    objects = result[
        "objects"
    ]

    assert isinstance(
        objects,
        list,
    )

    assert (
        len(objects)
        == project[
            "object_count"
        ]
    )

    for record in objects:

        assert (
            0.0
            <= safe_float(
                record.get(
                    "completion"
                )
            )
            <= 1.0
        )

        assert (
            0.0
            <= safe_float(
                record.get(
                    "confidence"
                )
            )
            <= 1.0
        )

        geometry = record.get(
            "geometry",
            {},
        )

        if (
            record.get(
                "status"
            )
            == "CONFIRMED_INSTALLED"
        ):

            assert geometry.get(
                "exact_geometry_registered",
                False,
            )

            assert geometry.get(
                "true_spatial_match",
                False,
            )


# ================================================================
# TESTS
# ================================================================

def run_tests() -> None:

    print(
        "Running completion estimator tests..."
    )

    # Storey tests.
    storey_tests = {
        "E00": "GROUND_FLOOR",
        "E01": "FLOOR_01",
        "E02": "FLOOR_02",
        "FLOOR_01": "FLOOR_01",
        "LEVEL 3": "FLOOR_03",
        "GROUND FLOOR": "GROUND_FLOOR",
        "B01": "BASEMENT_01",
        "-1": "BASEMENT_01",
        "0": "GROUND_FLOOR",
        "2": "FLOOR_02",
    }

    for value, expected in storey_tests.items():

        actual = normalize_storey(
            value
        )

        assert actual == expected, (
            f"Storey normalization failed: "
            f"{value!r} -> {actual!r}; "
            f"expected {expected!r}"
        )

    # Discipline tests.
    assert (
        normalize_discipline(
            "Mechanical"
        )
        == "HVAC"
    )

    assert (
        normalize_discipline(
            "Plumbing"
        )
        == "PLUMBING"
    )

    # Site observation tests.
    fake_site = {
        "images": [
            {
                "image": "1.jpg",
                "predictions": [
                    {
                        "ifc_class": "IfcPipeFitting",
                        "confidence": 0.8,
                    }
                ],
            }
        ],
        "image_count": 1,
        "processed_images": 1,
        "failed_images": 0,
    }

    parsed = parse_site_evidence(
        fake_site
    )

    assert (
        len(
            parsed[
                "observations"
            ]
        )
        == 1
    )

    assert (
        "IfcPipeFitting"
        in parsed[
            "class_evidence"
        ]
    )

    # Exact geometry confirmation rule.
    fake_object = {
        "global_id": "TEST",
        "ifc_class": "IfcPipeFitting",
        "storey": "FLOOR_01",
        "discipline": "PLUMBING",
        "quantity": 1.0,
    }

    fake_site_data = {
        "class_evidence": {
            "IfcPipeFitting": {
                "evidence_score": 1.0,
                "repeat_support": 1.0,
                "max_confidence": 1.0,
                "mean_confidence": 1.0,
            }
        }
    }

    fake_grounding = {
        "objects": {
            "TEST": {
                "grounding": {
                    "grounded": True,
                    "confidence": 1.0,
                    "exact_geometry_registered": True,
                    "true_spatial_match": True,
                }
            }
        }
    }

    candidate_counts = Counter(
        {
            "IfcPipeFitting": 1
        }
    )

    test_record = estimate_object(
        fake_object,
        fake_site_data,
        fake_grounding,
        candidate_counts,
    )

    assert (
        test_record[
            "status"
        ]
        == "CONFIRMED_INSTALLED"
    )

    print(
        "✓ Completion estimator tests passed"
    )


# ================================================================
# REPORT
# ================================================================

def print_report(
    result: Dict[str, Any],
) -> None:

    project = result[
        "project_progress"
    ]

    site = result[
        "site_summary"
    ]

    grounding = result[
        "grounding_summary"
    ]

    print(
        "=" * 70
    )

    print(
        "NIRMAN COMPLETION ESTIMATOR"
    )

    print(
        "=" * 70
    )

    print()
    print(
        "PROJECT COMPLETION"
    )

    print(
        f"  Estimated completion: "
        f"{project['completion_percent']:.2f}%"
    )

    print(
        f"  Evidence confidence:  "
        f"{project['confidence']:.4f}"
    )

    print(
        f"  Expected quantity:    "
        f"{project['expected_quantity']:.2f}"
    )

    print(
        f"  Completed equivalent: "
        f"{project['completed_equivalent']:.2f}"
    )

    print()
    print(
        "OBJECT EVIDENCE STATES"
    )

    for status, count in sorted(
        project[
            "status_counts"
        ].items()
    ):

        print(
            f"  {status:<28}"
            f"{count:>6}"
        )

    print()
    print(
        "TOP STOREYS"
    )

    storeys = sorted(
        result[
            "storey_progress"
        ].items(),
        key=lambda item: item[1][
            "completion"
        ],
        reverse=True,
    )

    for storey, info in storeys[:10]:

        print(
            f"  {storey:<25}"
            f"{info['completion'] * 100:6.2f}% "
            f"confidence={info['confidence']:.3f} "
            f"objects={info['objects']}"
        )

    print()
    print(
        "DISCIPLINES"
    )

    disciplines = sorted(
        result[
            "discipline_progress"
        ].items(),
        key=lambda item: item[1][
            "completion"
        ],
        reverse=True,
    )

    for discipline, info in disciplines:

        print(
            f"  {discipline:<20}"
            f"{info['completion'] * 100:6.2f}% "
            f"confidence={info['confidence']:.3f} "
            f"objects={info['objects']}"
        )

    print()
    print(
        "TOP IFC CLASSES"
    )

    classes = sorted(
        result[
            "class_progress"
        ].items(),
        key=lambda item: item[1][
            "completion"
        ],
        reverse=True,
    )

    for ifc_class, info in classes[:15]:

        print(
            f"  {ifc_class:<32}"
            f"{info['completion'] * 100:6.2f}% "
            f"confidence={info['confidence']:.3f}"
        )

    print()
    print(
        "SITE EVIDENCE"
    )

    print(
        f"  Images: "
        f"{site['images']}"
    )

    print(
        f"  Processed: "
        f"{site['processed']}"
    )

    print(
        f"  Failed: "
        f"{site['failed']}"
    )

    print(
        f"  IFC classes with evidence: "
        f"{site['classes_with_evidence']}"
    )

    print(
        f"  Usable observations: "
        f"{site['usable_observations']}"
    )

    print()
    print(
        "GROUNDING"
    )

    print(
        f"  BIM objects: "
        f"{grounding['bim_objects']}"
    )

    print(
        f"  Grounding records: "
        f"{grounding['grounding_records']}"
    )

    print(
        f"  Grounded objects: "
        f"{grounding['grounded_objects']}"
    )

    print(
        f"  Grounding coverage: "
        f"{grounding['coverage_percent']:.2f}%"
    )

    print(
        f"  Exact BIM ↔ image geometry: "
        f"{'AVAILABLE' if grounding['exact_geometry_available'] else 'UNAVAILABLE'}"
    )

    print(
        f"  True spatial matches: "
        f"{grounding['true_spatial_matches']}"
    )

    print()
    print(
        "IMPORTANT INTERPRETATION"
    )

    print(
        "  • Completion is an evidence-weighted estimate, "
        "not a certified site measurement."
    )

    print(
        "  • Site evidence is derived from image-level "
        "IFC class predictions."
    )

    print(
        "  • A class prediction does NOT prove that every "
        "BIM object of that class is installed."
    )

    print(
        "  • Candidate grounding strengthens evidence but "
        "is not exact geometric registration."
    )

    print(
        "  • CONFIRMED_INSTALLED requires exact geometry "
        "and a true spatial match."
    )

    print(
        "  • Unknown BIM storeys remain UNKNOWN rather "
        "than being silently assigned."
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
        "NIRMAN COMPLETION ESTIMATOR"
    )

    print(
        "=" * 70
    )

    run_tests()

    print()
    print(
        "Inputs:"
    )

    print(
        f"  Site evidence: {SITE_EVIDENCE_PATH}"
    )

    print(
        f"  Grounding:     {GROUNDING_PATH}"
    )

    print(
        f"  Baseline:      {BASELINE_PATH}"
    )

    # ------------------------------------------------------------
    # Load inputs
    # ------------------------------------------------------------

    print()
    print(
        "Loading BIM quantity baseline..."
    )

    baseline_data = load_json(
        BASELINE_PATH
    )

    bim_objects = parse_bim_baseline(
        baseline_data
    )

    print(
        f"✓ BIM objects loaded: "
        f"{len(bim_objects):,}"
    )

    print()
    print(
        "Loading raw site evidence..."
    )

    site_data = load_json(
        SITE_EVIDENCE_PATH
    )

    site = parse_site_evidence(
        site_data
    )

    print(
        f"✓ Site images: "
        f"{int(site['image_count']):,}"
    )

    print(
        f"✓ Processed: "
        f"{int(site['processed_images']):,}"
    )

    print(
        f"✓ Failed: "
        f"{int(site['failed_images']):,}"
    )

    print()
    print(
        "Aggregating site/class evidence..."
    )

    print(
        f"✓ IFC classes with evidence: "
        f"{len(site['class_evidence'])}"
    )

    print(
        f"✓ Usable observations: "
        f"{len(site['observations']):,}"
    )

    print()
    print(
        "Loading spatial grounding..."
    )

    grounding_data = load_json(
        GROUNDING_PATH
    )

    grounding = parse_grounding(
        grounding_data
    )

    print(
        f"✓ Grounding records loaded: "
        f"{grounding['grounding_records']:,}"
    )

    print()
    print(
        "Estimating object completion..."
    )

    class_candidate_counts = Counter(
        object_record[
            "ifc_class"
        ]
        for object_record in bim_objects
    )

    object_records: List[
        Dict[str, Any]
    ] = []

    for bim_object in bim_objects:

        record = estimate_object(
            bim_object,
            site,
            grounding,
            class_candidate_counts,
        )

        object_records.append(
            record
        )

    print(
        f"✓ Object completion records: "
        f"{len(object_records):,}"
    )

    # ------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------

    project_progress = calculate_project_progress(
        object_records
    )

    storey_progress = aggregate_records(
        object_records,
        "storey",
    )

    discipline_progress = aggregate_records(
        object_records,
        "discipline",
    )

    class_progress = aggregate_records(
        object_records,
        "ifc_class",
    )

    # ------------------------------------------------------------
    # Grounding summary
    # ------------------------------------------------------------

    grounding_summary = {
        "bim_objects": len(bim_objects),
        "grounding_records": grounding[
            "grounding_records"
        ],
        "grounded_objects": grounding[
            "grounded_objects"
        ],
        "coverage": grounding[
            "coverage"
        ],
        "coverage_percent": (
            grounding[
                "coverage"
            ]
            * 100.0
        ),
        "exact_geometry_available": grounding[
            "exact_geometry_available"
        ],
        "exact_geometry_objects": grounding[
            "exact_geometry_objects"
        ],
        "true_spatial_matches": grounding[
            "true_spatial_matches"
        ],
    }

    # ------------------------------------------------------------
    # Site summary
    # ------------------------------------------------------------

    site_summary = {
        "images": int(
            site[
                "image_count"
            ]
        ),
        "processed": int(
            site[
                "processed_images"
            ]
        ),
        "failed": int(
            site[
                "failed_images"
            ]
        ),
        "classes_with_evidence": len(
            site[
                "class_evidence"
            ]
        ),
        "usable_observations": len(
            site[
                "observations"
            ]
        ),
    }

    # ------------------------------------------------------------
    # Final result
    # ------------------------------------------------------------

    result = {
        "version": "4.0.0",

        "generated_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "project_root":
            PROJECT_ROOT,

        "inputs": {
            "site_evidence":
                SITE_EVIDENCE_PATH,

            "grounding":
                GROUNDING_PATH,

            "bim_quantity_baseline":
                BASELINE_PATH,
        },

        "method": {
            "name":
                "Evidence-weighted BIM completion estimation",

            "class_weight":
                CLASS_WEIGHT,

            "grounding_weight":
                GROUNDING_WEIGHT,

            "repeat_weight":
                REPEAT_WEIGHT,

            "ambiguity_weight":
                AMBIGUITY_WEIGHT,

            "maximum_non_geometric_completion":
                MAX_NON_GEOMETRIC_COMPLETION,

            "exact_geometry_required_for_confirmation":
                True,

            "site_observation_source":
                "site_evidence.images[].predictions[]",

            "spatial_grounding_mode":
                "metadata_visual_candidate",
        },

        "bim_summary": {
            "objects":
                len(bim_objects),

            "source_summary":
                baseline_data.get(
                    "summary",
                    {},
                ),
        },

        "site_summary":
            site_summary,

        "grounding_summary":
            grounding_summary,

        "project_progress":
            project_progress,

        "storey_progress":
            storey_progress,

        "discipline_progress":
            discipline_progress,

        "class_progress":
            class_progress,

        "objects":
            object_records,

        "limitations": {
            "exact_geometry_available":
                grounding[
                    "exact_geometry_available"
                ],

            "true_spatial_matches":
                grounding[
                    "true_spatial_matches"
                ],

            "class_level_visual_evidence":
                True,

            "object_specific_visual_confirmation":
                False,

            "quantity_model":
                "BIM object quantity when available; otherwise object-count weighting",

            "unknown_storeys":
                "Retained as UNKNOWN",
        },
    }

    # ------------------------------------------------------------
    # Validate
    # ------------------------------------------------------------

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

    # ------------------------------------------------------------
    # Write
    # ------------------------------------------------------------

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

