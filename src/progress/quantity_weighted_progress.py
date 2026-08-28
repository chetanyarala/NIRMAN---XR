#!/usr/bin/env python3
"""
NIRMAN Quantity-Weighted Construction Progress Engine

Purpose
-------
Converts object-level visual evidence into a more defensible construction
progress estimate using the BIM quantity baseline.

Inputs
------
1. data/processed/progress/spatial_object_matching.json
2. data/processed/progress/bim_quantity_baseline.json

Outputs
-------
data/processed/progress/quantity_weighted_progress.json

Design
------
The spatial matcher remains the evidence generator. This engine does NOT
pretend that image geometry is registered to BIM geometry.

Each BIM object receives an evidence score from the spatial matcher and is
converted into a conservative progress contribution:

    NOT_DETECTED = 0.00
    WEAK         = 0.25
    PROBABLE     = 0.60
    CONFIRMED    = 1.00

The contribution is additionally modulated by visual confidence and repeated
evidence. The resulting object contributions are aggregated by IFC class,
storey, discipline, and finally project.

Important:
This is an ESTIMATED progress metric, not a legally certified site quantity.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPATIAL_INPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "spatial_object_matching.json"
)

BASELINE_INPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "bim_quantity_baseline.json"
)

OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "quantity_weighted_progress.json"
)

# Evidence state multipliers.
STATE_WEIGHT = {
    "NOT_DETECTED": 0.00,
    "WEAK": 0.25,
    "PARTIAL": 0.45,
    "PROBABLE": 0.60,
    "CONFIRMED": 1.00,
}

# Conservative confidence floors/caps used only when an object has no clean
# state field. They prevent a raw class prediction from automatically becoming
# a confirmed installed object.
DEFAULT_VISUAL_CONFIDENCE = 0.0

MIN_REPEAT_COUNT_FOR_CONFIRMATION = 2
CONFIRMATION_CONFIDENCE = 0.80

# Confidence should affect evidence, but not erase a strong state completely.
MIN_CONFIDENCE_FACTOR = 0.35


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return low
    return max(low, min(high, value))


def normalize_key(value: Any) -> str:
    text = clean_text(value).upper()
    text = re.sub(r"[^A-Z0-9]+", "_", text)
    return text.strip("_")


def first_number(*values: Any, default: float = 0.0) -> float:
    for value in values:
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return float(value)
        text = clean_text(value)
        if text:
            match = re.search(r"-?\d+(?:\.\d+)?", text)
            if match:
                try:
                    return float(match.group(0))
                except ValueError:
                    pass
    return default


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required input does not exist: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def get_object_list(data: dict, preferred_key: str = "objects") -> list:
    objects = data.get(preferred_key, [])
    if not isinstance(objects, list):
        raise ValueError(
            f"Expected '{preferred_key}' to be a list, got {type(objects).__name__}"
        )
    return objects


def get_object_id(obj: dict, fallback_index: int) -> str:
    for key in (
        "global_id",
        "object_id",
        "semantic_id",
        "asset_id",
        "id",
        "guid",
    ):
        value = obj.get(key)
        if value not in (None, ""):
            return str(value)
    return f"OBJECT_{fallback_index:06d}"


def get_class(obj: dict) -> str:
    for key in (
        "ifc_class",
        "class",
        "ifc_type",
        "type",
    ):
        value = obj.get(key)
        if value:
            return clean_text(value)
    return "UNKNOWN_CLASS"


def get_storey(obj: dict) -> str:
    for key in (
        "normalized_storey",
        "storey",
        "storey_name",
        "level",
        "level_name",
    ):
        value = obj.get(key)
        if value not in (None, ""):
            return clean_text(value)
    return "UNKNOWN"


def get_discipline(obj: dict) -> str:
    for key in (
        "normalized_discipline",
        "discipline",
    ):
        value = obj.get(key)
        if value not in (None, ""):
            return clean_text(value)
    return "OTHER"


def find_matching_baseline_object(
    object_id: str,
    spatial_object: dict,
    baseline_by_id: dict[str, dict],
    baseline_objects: list[dict],
) -> dict | None:
    if object_id in baseline_by_id:
        return baseline_by_id[object_id]

    # Some versions use semantic_id while the matcher uses global_id.
    for key in (
        "global_id",
        "object_id",
        "semantic_id",
        "asset_id",
        "id",
        "guid",
    ):
        value = spatial_object.get(key)
        if value not in (None, "") and str(value) in baseline_by_id:
            return baseline_by_id[str(value)]

    # Last-resort deterministic lookup by IFC class + name + storey.
    target = (
        normalize_key(get_class(spatial_object)),
        normalize_key(spatial_object.get("name")),
        normalize_key(get_storey(spatial_object)),
    )

    if target[1]:
        for candidate in baseline_objects:
            candidate_key = (
                normalize_key(get_class(candidate)),
                normalize_key(candidate.get("name")),
                normalize_key(get_storey(candidate)),
            )
            if target == candidate_key:
                return candidate

    return None


def extract_visual_confidence(obj: dict) -> float:
    keys = (
        "visual_confidence",
        "classification_confidence",
        "confidence",
        "evidence_confidence",
        "site_confidence",
    )

    values = []
    for key in keys:
        value = obj.get(key)
        if isinstance(value, (int, float)):
            values.append(clamp(value))

    evidence = obj.get("evidence")
    if isinstance(evidence, dict):
        for key in keys:
            value = evidence.get(key)
            if isinstance(value, (int, float)):
                values.append(clamp(value))

    if not values:
        return DEFAULT_VISUAL_CONFIDENCE

    return max(values)


def extract_repeat_count(obj: dict) -> int:
    for key in (
        "repeat_count",
        "evidence_count",
        "observation_count",
        "support_count",
        "matched_observations",
        "image_count",
    ):
        value = obj.get(key)
        if isinstance(value, (int, float)):
            return max(0, int(value))

    evidence = obj.get("evidence")
    if isinstance(evidence, dict):
        for key in (
            "repeat_count",
            "evidence_count",
            "observation_count",
            "support_count",
            "matched_observations",
        ):
            value = evidence.get(key)
            if isinstance(value, (int, float)):
                return max(0, int(value))

    return 0


def extract_state(obj: dict, visual_confidence: float, repeat_count: int) -> str:
    candidates = []

    for key in (
        "status",
        "state",
        "evidence_state",
        "object_status",
        "installation_status",
        "match_status",
    ):
        value = obj.get(key)
        if value:
            candidates.append(clean_text(value).upper())

    evidence = obj.get("evidence")
    if isinstance(evidence, dict):
        for key in (
            "status",
            "state",
            "evidence_state",
            "object_status",
            "installation_status",
            "match_status",
        ):
            value = evidence.get(key)
            if value:
                candidates.append(clean_text(value).upper())

    for candidate in candidates:
        normalized = candidate.replace("-", "_").replace(" ", "_")
        if normalized in STATE_WEIGHT:
            return normalized

        aliases = {
            "NOT_DETECTED": "NOT_DETECTED",
            "NOT_FOUND": "NOT_DETECTED",
            "NONE": "NOT_DETECTED",
            "WEAK_EVIDENCE": "WEAK",
            "WEAK_MATCH": "WEAK",
            "PARTIAL_EVIDENCE": "PARTIAL",
            "PARTIALLY_DETECTED": "PARTIAL",
            "LIKELY": "PROBABLE",
            "PROBABLE_MATCH": "PROBABLE",
            "CONFIRMED_MATCH": "CONFIRMED",
            "DETECTED": "PROBABLE",
            "MATCHED": "PROBABLE",
        }
        if normalized in aliases:
            return aliases[normalized]

    # Conservative fallback from the existing matcher outputs.
    # High confidence alone is not enough for CONFIRMED.
    if visual_confidence >= CONFIRMATION_CONFIDENCE and repeat_count >= MIN_REPEAT_COUNT_FOR_CONFIRMATION:
        return "CONFIRMED"

    if visual_confidence >= 0.55:
        return "PROBABLE"

    if visual_confidence >= 0.30:
        return "WEAK"

    return "NOT_DETECTED"


def confidence_factor(confidence: float) -> float:
    """
    Convert visual confidence to a conservative multiplier.

    Confidence=1.0 -> 1.0
    Confidence=0.0 -> 0.35

    This prevents low-confidence evidence from contributing zero while still
    strongly discounting weak predictions.
    """
    return MIN_CONFIDENCE_FACTOR + (
        (1.0 - MIN_CONFIDENCE_FACTOR) * clamp(confidence)
    )


def repeat_factor(repeat_count: int) -> float:
    """
    Repeated independent observations increase reliability, with diminishing
    returns.

    0/1 observation -> 0.75
    2 observations -> 0.90
    3+ observations -> approaches 1.0
    """
    if repeat_count <= 0:
        return 0.75
    if repeat_count == 1:
        return 0.82
    if repeat_count == 2:
        return 0.90
    return min(1.0, 0.90 + 0.03 * min(repeat_count - 2, 3))


def quantity_from_object(obj: dict) -> float:
    """
    Prefer explicit quantity information if present.

    The BIM baseline is object-based for this project, so an object defaults
    to quantity 1.0. If a clean positive quantity exists, use it as weight.
    """
    candidate_keys = (
        "quantity",
        "count",
        "expected_quantity",
        "baseline_quantity",
        "object_quantity",
    )

    for key in candidate_keys:
        value = obj.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)

    quantities = obj.get("quantities")
    if isinstance(quantities, list):
        numeric_values = []
        for item in quantities:
            if not isinstance(item, dict):
                continue
            for key in (
                "value",
                "quantity",
                "numeric_value",
                "amount",
                "length",
                "area",
                "volume",
            ):
                value = item.get(key)
                if isinstance(value, (int, float)) and value > 0:
                    numeric_values.append(float(value))
        if numeric_values:
            # Do not sum different physical dimensions. Use the largest clean
            # value only as a weight for that object.
            return max(numeric_values)

    return 1.0


def calculate_object_record(
    spatial_obj: dict,
    baseline_obj: dict | None,
    index: int,
) -> dict:
    merged = {}
    if baseline_obj:
        merged.update(baseline_obj)
    merged.update(spatial_obj)

    object_id = get_object_id(merged, index)
    ifc_class = get_class(merged)
    storey = get_storey(merged)
    discipline = get_discipline(merged)

    visual_confidence = extract_visual_confidence(merged)
    repeats = extract_repeat_count(merged)
    state = extract_state(merged, visual_confidence, repeats)

    state_weight = STATE_WEIGHT[state]
    conf_factor = confidence_factor(visual_confidence)
    rep_factor = repeat_factor(repeats)

    # A state is the primary evidence decision. Confidence and repetition
    # refine it rather than replacing it.
    evidence_fraction = clamp(
        state_weight * conf_factor * rep_factor
    )

    quantity = quantity_from_object(merged)
    weighted_expected = max(quantity, 0.0)
    weighted_completed = weighted_expected * evidence_fraction

    return {
        "object_id": object_id,
        "global_id": merged.get("global_id"),
        "ifc_class": ifc_class,
        "name": merged.get("name") or merged.get("object_name"),
        "storey": storey,
        "discipline": discipline,
        "quantity": round(weighted_expected, 6),
        "status": state,
        "state_weight": round(state_weight, 6),
        "visual_confidence": round(visual_confidence, 6),
        "repeat_count": repeats,
        "confidence_factor": round(conf_factor, 6),
        "repeat_factor": round(rep_factor, 6),
        "evidence_fraction": round(evidence_fraction, 6),
        "completed_equivalent_quantity": round(weighted_completed, 6),
        "true_spatial_match": bool(
            merged.get("true_spatial_match")
            or merged.get("exact_spatial_match")
        ),
    }


def aggregate(records: list[dict], field: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)

    for record in records:
        key = clean_text(record.get(field)) or "UNKNOWN"
        groups[key].append(record)

    result = {}

    for key, items in sorted(groups.items()):
        expected = sum(item["quantity"] for item in items)
        completed = sum(item["completed_equivalent_quantity"] for item in items)

        progress = (
            completed / expected
            if expected > 0
            else 0.0
        )

        confidences = [
            item["visual_confidence"]
            for item in items
            if item["visual_confidence"] > 0
        ]

        state_counts = defaultdict(int)
        for item in items:
            state_counts[item["status"]] += 1

        evidence_coverage = sum(
            1 for item in items if item["evidence_fraction"] > 0
        ) / len(items) if items else 0.0

        result[key] = {
            "object_count": len(items),
            "expected_quantity": round(expected, 6),
            "completed_equivalent_quantity": round(completed, 6),
            "completion": round(clamp(progress), 6),
            "completion_percent": round(clamp(progress) * 100.0, 2),
            "confidence": round(
                mean(confidences) if confidences else 0.0,
                6,
            ),
            "evidence_coverage": round(evidence_coverage, 6),
            "status_counts": dict(sorted(state_counts.items())),
        }

    return result


def weighted_project_progress(
    records: list[dict],
    baseline_summary: dict,
) -> dict:
    expected = sum(item["quantity"] for item in records)
    completed = sum(item["completed_equivalent_quantity"] for item in records)

    completion = (
        completed / expected
        if expected > 0
        else 0.0
    )

    confirmed = sum(
        item["quantity"]
        for item in records
        if item["status"] == "CONFIRMED"
    )

    probable = sum(
        item["quantity"]
        for item in records
        if item["status"] == "PROBABLE"
    )

    weak = sum(
        item["quantity"]
        for item in records
        if item["status"] in {"WEAK", "PARTIAL"}
    )

    not_detected = sum(
        item["quantity"]
        for item in records
        if item["status"] == "NOT_DETECTED"
    )

    confidences = [
        item["visual_confidence"]
        for item in records
        if item["visual_confidence"] > 0
    ]

    evidence_coverage = (
        sum(1 for item in records if item["evidence_fraction"] > 0)
        / len(records)
        if records
        else 0.0
    )

    mean_confidence = mean(confidences) if confidences else 0.0

    # Confidence combines visual confidence and coverage. This intentionally
    # does not claim geometric registration.
    confidence = clamp(
        0.60 * mean_confidence
        + 0.40 * evidence_coverage
    )

    return {
        "completion": round(clamp(completion), 6),
        "completion_percent": round(clamp(completion) * 100.0, 2),
        "confidence": round(confidence, 6),
        "expected_quantity": round(expected, 6),
        "completed_equivalent_quantity": round(completed, 6),
        "confirmed_quantity": round(confirmed, 6),
        "probable_quantity": round(probable, 6),
        "weak_quantity": round(weak, 6),
        "not_detected_quantity": round(not_detected, 6),
        "object_count": len(records),
        "evidence_coverage": round(evidence_coverage, 6),
        "mean_visual_confidence": round(mean_confidence, 6),
        "baseline_object_count": baseline_summary.get(
            "total_objects",
            len(records),
        ),
    }


def build_result(spatial: dict, baseline: dict) -> dict:
    spatial_objects = get_object_list(spatial)
    baseline_objects = get_object_list(baseline)

    baseline_by_id: dict[str, dict] = {}
    for i, obj in enumerate(baseline_objects):
        if not isinstance(obj, dict):
            continue
        baseline_by_id[get_object_id(obj, i)] = obj

    records = []

    for index, spatial_obj in enumerate(spatial_objects):
        if not isinstance(spatial_obj, dict):
            continue

        object_id = get_object_id(spatial_obj, index)
        baseline_obj = find_matching_baseline_object(
            object_id,
            spatial_obj,
            baseline_by_id,
            baseline_objects,
        )

        records.append(
            calculate_object_record(
                spatial_obj,
                baseline_obj,
                index,
            )
        )

    baseline_summary = baseline.get("summary", {})
    if not isinstance(baseline_summary, dict):
        baseline_summary = {}

    project = weighted_project_progress(records, baseline_summary)

    class_progress = aggregate(records, "ifc_class")
    storey_progress = aggregate(records, "storey")
    discipline_progress = aggregate(records, "discipline")

    status_counts = defaultdict(int)
    for record in records:
        status_counts[record["status"]] += 1

    matched_ids = sum(
        1 for record in records
        if record["true_spatial_match"]
    )

    result = {
        "nirman_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Quantity-weighted construction progress estimation from BIM "
            "baseline and site visual evidence."
        ),
        "methodology": {
            "state_weights": STATE_WEIGHT,
            "confidence_factor": (
                "0.35 + 0.65 * visual_confidence"
            ),
            "repeat_factor": (
                "diminishing-return multiplier based on repeated evidence"
            ),
            "quantity_rule": (
                "explicit positive object quantity when available; "
                "otherwise one BIM object equals one baseline unit"
            ),
            "spatial_registration": False,
        },
        "inputs": {
            "spatial_object_matching": str(SPATIAL_INPUT),
            "bim_quantity_baseline": str(BASELINE_INPUT),
        },
        "project_progress": project,
        "object_status": {
            "counts": dict(sorted(status_counts.items())),
            "quantities": {
                "CONFIRMED": round(
                    project["confirmed_quantity"], 6
                ),
                "PROBABLE": round(
                    project["probable_quantity"], 6
                ),
                "WEAK": round(
                    project["weak_quantity"], 6
                ),
                "NOT_DETECTED": round(
                    project["not_detected_quantity"], 6
                ),
            },
        },
        "class_progress": class_progress,
        "storey_progress": storey_progress,
        "discipline_progress": discipline_progress,
        "spatial_status": {
            "exact_bim_image_geometry": False,
            "true_spatial_matches": matched_ids,
            "limitation": (
                "Current estimate uses IFC class, visual confidence, "
                "storey/discipline metadata and available object evidence. "
                "It does not claim exact BIM-to-image geometric registration."
            ),
        },
        "objects": records,
        "validation": {
            "spatial_object_count": len(spatial_objects),
            "baseline_object_count": len(baseline_objects),
            "output_object_count": len(records),
            "object_count_difference": len(spatial_objects) - len(records),
            "all_progress_values_in_range": all(
                0.0 <= item["evidence_fraction"] <= 1.0
                for item in records
            ),
            "all_group_progress_in_range": all(
                0.0 <= group["completion"] <= 1.0
                for groups in (
                    class_progress,
                    storey_progress,
                    discipline_progress,
                )
                for group in groups.values()
            ),
            "passed": True,
        },
    }

    result["validation"]["passed"] = (
        result["validation"]["output_object_count"]
        == result["validation"]["spatial_object_count"]
        and result["validation"]["all_progress_values_in_range"]
        and result["validation"]["all_group_progress_in_range"]
    )

    return result


def run_tests() -> None:
    print("Running quantity-weighted progress tests...")

    assert clamp(-1.0) == 0.0
    assert clamp(2.0) == 1.0

    assert STATE_WEIGHT["NOT_DETECTED"] == 0.0
    assert STATE_WEIGHT["WEAK"] == 0.25
    assert STATE_WEIGHT["PROBABLE"] == 0.60
    assert STATE_WEIGHT["CONFIRMED"] == 1.0

    assert confidence_factor(0.0) == MIN_CONFIDENCE_FACTOR
    assert confidence_factor(1.0) == 1.0

    test = {
        "global_id": "TEST-001",
        "ifc_class": "IfcPipeFitting",
        "normalized_storey": "FLOOR_01",
        "normalized_discipline": "PLUMBING",
        "status": "CONFIRMED",
        "visual_confidence": 0.90,
        "repeat_count": 3,
    }

    record = calculate_object_record(test, None, 0)

    assert record["status"] == "CONFIRMED"
    assert record["quantity"] == 1.0
    assert 0.0 < record["evidence_fraction"] <= 1.0

    records = [
        record,
        calculate_object_record(
            {
                "global_id": "TEST-002",
                "ifc_class": "IfcPipeFitting",
                "normalized_storey": "FLOOR_01",
                "normalized_discipline": "PLUMBING",
                "status": "NOT_DETECTED",
                "visual_confidence": 0.10,
            },
            None,
            1,
        ),
    ]

    groups = aggregate(records, "ifc_class")
    assert "IfcPipeFitting" in groups
    assert 0.0 <= groups["IfcPipeFitting"]["completion"] <= 1.0

    result = build_result(
        {"objects": records},
        {"summary": {"total_objects": 2}, "objects": records},
    )

    assert result["validation"]["passed"]
    assert 0.0 <= result["project_progress"]["completion"] <= 1.0

    print("✓ Quantity-weighted progress tests passed")


def print_ranked(title: str, data: dict, limit: int = 10) -> None:
    print()
    print(title)

    ranked = sorted(
        data.items(),
        key=lambda item: item[1].get("completion", 0.0),
        reverse=True,
    )

    if not ranked:
        print("  No records")
        return

    for key, value in ranked[:limit]:
        print(
            f"  {key:<28} "
            f"{value['completion_percent']:>6.2f}% "
            f"confidence={value['confidence']:.3f} "
            f"objects={value['object_count']}"
        )


def print_report(result: dict) -> None:
    project = result["project_progress"]
    statuses = result["object_status"]["counts"]

    print("=" * 70)
    print("NIRMAN QUANTITY-WEIGHTED PROGRESS")
    print("=" * 70)

    print()
    print("PROJECT PROGRESS")
    print(
        f"  Estimated completion: {project['completion_percent']:.2f}%"
    )
    print(
        f"  Evidence confidence:  {project['confidence']:.4f}"
    )
    print(
        f"  Expected quantity:    {project['expected_quantity']:.2f}"
    )
    print(
        f"  Completed equivalent: {project['completed_equivalent_quantity']:.2f}"
    )

    print()
    print("OBJECT EVIDENCE STATES")
    for state in (
        "CONFIRMED",
        "PROBABLE",
        "WEAK",
        "PARTIAL",
        "NOT_DETECTED",
    ):
        print(
            f"  {state:<16} "
            f"{statuses.get(state, 0):>6}"
        )

    print_ranked(
        "TOP STOREYS",
        result["storey_progress"],
    )

    print_ranked(
        "DISCIPLINES",
        result["discipline_progress"],
        limit=10,
    )

    print_ranked(
        "TOP IFC CLASSES",
        result["class_progress"],
        limit=15,
    )

    spatial = result["spatial_status"]

    print()
    print("SPATIAL STATUS")
    print(
        "  Exact BIM ↔ image geometry: "
        + ("AVAILABLE" if spatial["exact_bim_image_geometry"] else "UNAVAILABLE")
    )
    print(
        f"  True spatial matches: {spatial['true_spatial_matches']}"
    )

    print()
    print("OUTPUT")
    print(f"  {OUTPUT}")
    print("=" * 70)


def run() -> None:
    print("=" * 70)
    print("NIRMAN QUANTITY-WEIGHTED PROGRESS ENGINE")
    print("=" * 70)

    run_tests()

    print()
    print("Inputs:")
    print(f"  Spatial evidence: {SPATIAL_INPUT}")
    print(f"  BIM baseline:     {BASELINE_INPUT}")

    spatial = load_json(SPATIAL_INPUT)
    baseline = load_json(BASELINE_INPUT)

    if not isinstance(spatial, dict):
        raise ValueError("Spatial input root must be a JSON object.")

    if not isinstance(baseline, dict):
        raise ValueError("Baseline input root must be a JSON object.")

    print()
    print("Loading spatial object evidence...")
    spatial_objects = get_object_list(spatial)
    print(f"✓ Spatial objects: {len(spatial_objects):,}")

    print()
    print("Loading BIM quantity baseline...")
    baseline_objects = get_object_list(baseline)
    print(f"✓ BIM baseline objects: {len(baseline_objects):,}")

    print()
    print("Calculating quantity-weighted object evidence...")
    result = build_result(spatial, baseline)
    print(
        f"✓ Object progress records: "
        f"{len(result['objects']):,}"
    )

    print()
    print("Validating result...")
    if not result["validation"]["passed"]:
        raise RuntimeError(
            "Quantity-weighted progress validation failed."
        )
    print("✓ Validation passed")

    write_json(OUTPUT, result)
    print("✓ Output written")

    print_report(result)


if __name__ == "__main__":
    run()
