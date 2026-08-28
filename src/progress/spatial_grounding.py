#!/usr/bin/env python3
"""
NIRMAN SPATIAL GROUNDING ENGINE
================================

Stage 1 spatial grounding for NIRMAN.

This module does NOT claim camera-to-BIM geometric registration. Instead it
grounds site visual evidence to BIM objects using the strongest information
currently available:

    IFC class
    + storey
    + discipline
    + semantic/name similarity
    + visual confidence
    + repeated observations

It is deliberately conservative and deterministic.

Inputs:
    data/processed/progress/spatial_object_matching.json
    data/processed/progress/site_evidence.json
    data/processed/progress/bim_progress_inventory_normalized.json

Output:
    data/processed/progress/spatial_grounding.json

Future upgrade:
    camera/GPS/photogrammetry/LiDAR registration can be plugged into the
    spatial_score without changing the output contract.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]

SPATIAL_MATCHING = (
    ROOT / "data" / "processed" / "progress"
    / "spatial_object_matching.json"
)

SITE_EVIDENCE = (
    ROOT / "data" / "processed" / "progress"
    / "site_evidence.json"
)

BIM_INVENTORY = (
    ROOT / "data" / "processed" / "progress"
    / "bim_progress_inventory_normalized.json"
)

OUTPUT = (
    ROOT / "data" / "processed" / "progress"
    / "spatial_grounding.json"
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def norm(value: Any) -> str:
    text = clean(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def objects_from(data: dict) -> list[dict]:
    value = data.get("objects", [])
    if not isinstance(value, list):
        return []
    return [x for x in value if isinstance(x, dict)]


def get_class(obj: dict) -> str:
    for key in ("ifc_class", "class", "ifc_type", "type"):
        if obj.get(key):
            return clean(obj[key])
    return "UNKNOWN_CLASS"


def get_storey(obj: dict) -> str:
    for key in (
        "normalized_storey",
        "storey",
        "storey_name",
        "level",
        "level_name",
    ):
        if obj.get(key) not in (None, ""):
            return clean(obj[key])
    return "UNKNOWN"


def get_discipline(obj: dict) -> str:
    for key in ("normalized_discipline", "discipline"):
        if obj.get(key) not in (None, ""):
            return clean(obj[key])
    return "OTHER"


def get_id(obj: dict, index: int = 0) -> str:
    for key in (
        "global_id",
        "object_id",
        "semantic_id",
        "asset_id",
        "id",
        "guid",
    ):
        if obj.get(key) not in (None, ""):
            return str(obj[key])
    return f"OBJECT_{index:06d}"


def get_name(obj: dict) -> str:
    for key in ("name", "object_name", "object_type", "type"):
        if obj.get(key):
            return clean(obj[key])
    return ""


# ---------------------------------------------------------------------------
# Token similarity
# ---------------------------------------------------------------------------

STOPWORDS = {
    "ifc", "object", "element", "the", "and", "of", "for",
    "level", "floor", "ebene", "og", "ukrd", "okfb", "okff",
}


def tokens(value: Any) -> set[str]:
    words = set(norm(value).split())
    return {x for x in words if x and x not in STOPWORDS}


def token_similarity(a: Any, b: Any) -> float:
    aa = tokens(a)
    bb = tokens(b)

    if not aa or not bb:
        return 0.0

    intersection = len(aa & bb)
    union = len(aa | bb)

    return intersection / union if union else 0.0


# ---------------------------------------------------------------------------
# Evidence extraction
# ---------------------------------------------------------------------------

def prediction_list(image_record: dict) -> list[dict]:
    predictions = image_record.get("predictions", [])
    if not isinstance(predictions, list):
        return []

    result = []
    for p in predictions:
        if not isinstance(p, dict):
            continue

        cls = clean(
            p.get("ifc_class")
            or p.get("class")
            or p.get("label")
        )

        if not cls:
            continue

        confidence = safe_float(
            p.get("confidence")
            or p.get("score")
            or p.get("probability"),
            0.0,
        )

        result.append({
            "ifc_class": cls,
            "confidence": clamp(confidence),
        })

    return result


def build_class_evidence(site: dict) -> dict[str, list[dict]]:
    """
    Convert site_evidence.images into observations grouped by IFC class.

    An observation retains the image identifier and available metadata so
    future spatial registration can be inserted without changing the schema.
    """
    grouped: dict[str, list[dict]] = defaultdict(list)

    images = site.get("images", [])
    if not isinstance(images, list):
        return grouped

    for index, image in enumerate(images):
        if not isinstance(image, dict):
            continue

        image_name = clean(
            image.get("image")
            or image.get("image_path")
            or f"IMAGE_{index:06d}"
        )

        image_path = clean(image.get("image_path"))
        top_class = clean(image.get("top_class"))
        image_confidence = clamp(
            safe_float(
                image.get("classification_confidence")
                or image.get("evidence_score"),
                0.0,
            )
        )

        for prediction in prediction_list(image):
            cls = prediction["ifc_class"]
            confidence = prediction["confidence"]

            grouped[cls].append({
                "image": image_name,
                "image_path": image_path,
                "ifc_class": cls,
                "confidence": confidence,
                "top_class": top_class,
                "image_confidence": image_confidence,
                "source_index": index,
            })

    return grouped


def observation_score(
    observation: dict,
    candidate: dict,
) -> tuple[float, dict]:
    """
    Stage-1 grounding score.

    Since images have no camera pose/GPS in the current dataset, the spatial
    component is explicitly 0.0. The score is therefore metadata/visual
    grounding, not geometric registration.
    """
    obs_class = norm(observation["ifc_class"])
    obj_class = norm(get_class(candidate))

    class_match = 1.0 if obs_class == obj_class else 0.0

    # The site evidence is already class-labelled. We do not allow fuzzy class
    # matching to produce a high score because IFC class identity is critical.
    if class_match == 0.0:
        return 0.0, {
            "class": 0.0,
            "storey": 0.0,
            "discipline": 0.0,
            "semantic": 0.0,
            "visual": 0.0,
            "spatial": 0.0,
        }

    storey_match = 0.0
    discipline_match = 0.0

    # Current image records generally do not contain storey/discipline.
    # If future evidence includes them, they automatically participate.
    obs_storey = observation.get("storey")
    obs_discipline = observation.get("discipline")

    if obs_storey:
        storey_match = (
            1.0
            if norm(obs_storey) == norm(get_storey(candidate))
            else 0.0
        )

    if obs_discipline:
        discipline_match = (
            1.0
            if norm(obs_discipline) == norm(get_discipline(candidate))
            else 0.0
        )

    semantic = token_similarity(
        observation.get("caption")
        or observation.get("image"),
        get_name(candidate),
    )

    visual = clamp(
        safe_float(
            observation.get("confidence"),
            0.0,
        )
    )

    spatial = 0.0

    # Metadata/visual score. The class is deliberately dominant.
    score = (
        0.55 * class_match
        + 0.15 * storey_match
        + 0.10 * discipline_match
        + 0.05 * semantic
        + 0.15 * visual
    )

    components = {
        "class": round(class_match, 6),
        "storey": round(storey_match, 6),
        "discipline": round(discipline_match, 6),
        "semantic": round(semantic, 6),
        "visual": round(visual, 6),
        "spatial": round(spatial, 6),
    }

    return clamp(score), components


# ---------------------------------------------------------------------------
# Candidate construction
# ---------------------------------------------------------------------------

def build_candidate_indexes(objects: list[dict]) -> dict:
    by_class: dict[str, list[dict]] = defaultdict(list)
    by_storey: dict[str, list[dict]] = defaultdict(list)
    by_discipline: dict[str, list[dict]] = defaultdict(list)

    for index, obj in enumerate(objects):
        record = dict(obj)
        record["_index"] = index
        record["_id"] = get_id(record, index)

        by_class[norm(get_class(record))].append(record)
        by_storey[norm(get_storey(record))].append(record)
        by_discipline[norm(get_discipline(record))].append(record)

    return {
        "by_class": by_class,
        "by_storey": by_storey,
        "by_discipline": by_discipline,
    }


def choose_candidate(
    observations: list[dict],
    candidates: list[dict],
) -> tuple[dict | None, float, dict]:
    """
    Choose the strongest BIM candidate for a class-level observation group.

    Repeated observations accumulate support. This does not manufacture exact
    image-to-object correspondence: multiple BIM objects of the same class
    remain ambiguous without geometry.
    """
    if not candidates:
        return None, 0.0, {}

    best = None

    for candidate in candidates:
        scores = []
        component_values = []

        for observation in observations:
            score, components = observation_score(
                observation,
                candidate,
            )
            if score > 0:
                scores.append(score)
                component_values.append(components)

        if not scores:
            continue

        # Strongest observation plus a small repeat bonus.
        strongest = max(scores)
        repeat_bonus = min(0.15, 0.03 * max(0, len(scores) - 1))

        final_score = clamp(
            strongest + repeat_bonus
        )

        if best is None or final_score > best[1]:
            best = (
                candidate,
                final_score,
                component_values[
                    scores.index(strongest)
                ],
            )

    if best is None:
        return None, 0.0, {}

    return best


# ---------------------------------------------------------------------------
# Grounding
# ---------------------------------------------------------------------------

def ground_objects(
    bim_objects: list[dict],
    site: dict,
) -> tuple[list[dict], dict]:
    evidence_by_class = build_class_evidence(site)
    indexes = build_candidate_indexes(bim_objects)

    records = []

    # Since current evidence is class-level, we distribute evidence across
    # candidate BIM objects conservatively rather than claiming every object is
    # individually observed.
    for index, obj in enumerate(bim_objects):
        object_id = get_id(obj, index)
        cls = get_class(obj)
        cls_key = norm(cls)

        observations = evidence_by_class.get(cls, [])

        if not observations:
            # Try normalized class key.
            for key, values in evidence_by_class.items():
                if norm(key) == cls_key:
                    observations = values
                    break

        candidate_pool = indexes["by_class"].get(cls_key, [])

        candidate_count = len(candidate_pool)

        # Class-level evidence cannot distinguish among many identical BIM
        # objects. Therefore divide the accumulated class evidence by candidate
        # count when no spatial registration exists.
        total_visual = sum(
            safe_float(x.get("confidence"), 0.0)
            for x in observations
        )

        max_visual = max(
            (
                safe_float(x.get("confidence"), 0.0)
                for x in observations
            ),
            default=0.0,
        )

        # Saturating evidence count. More images help confidence, but do not
        # linearly imply more installed BIM objects.
        repeat_support = (
            1.0 - math.exp(-0.20 * len(observations))
            if observations
            else 0.0
        )

        # Current class-level evidence strength.
        class_visual_strength = clamp(
            0.60 * max_visual
            + 0.40 * repeat_support
        )

        # Conservative ambiguity penalty.
        ambiguity_factor = (
            1.0 / math.sqrt(candidate_count)
            if candidate_count > 1
            else 1.0
        )

        # Storey cannot be inferred from the current site images unless it is
        # explicitly supplied. Keep it at zero rather than guessing.
        grounding_confidence = clamp(
            class_visual_strength
            * (0.65 + 0.35 * ambiguity_factor)
        )

        if not observations:
            status = "NOT_GROUNDED"
            grounded = False
        elif grounding_confidence >= 0.75 and candidate_count <= 5:
            status = "STRONG_CLASS_GROUNDING"
            grounded = True
        elif grounding_confidence >= 0.45:
            status = "CLASS_GROUNDING"
            grounded = True
        else:
            status = "WEAK_CLASS_GROUNDING"
            grounded = False

        representative = None
        if observations:
            representative = max(
                observations,
                key=lambda x: safe_float(x.get("confidence"), 0.0),
            )

        records.append({
            "object_id": object_id,
            "global_id": obj.get("global_id"),
            "ifc_class": cls,
            "name": get_name(obj),
            "storey": get_storey(obj),
            "discipline": get_discipline(obj),

            "grounding": {
                "mode": "metadata_visual_candidate",
                "grounded": grounded,
                "status": status,
                "confidence": round(grounding_confidence, 6),
                "candidate_count_same_ifc_class": candidate_count,
                "exact_geometry_registered": False,
                "true_spatial_match": False,
            },

            "evidence": {
                "image_count_for_class": len(observations),
                "maximum_visual_confidence": round(max_visual, 6),
                "aggregate_visual_confidence": round(
                    min(1.0, total_visual / 5.0),
                    6,
                ),
                "repeat_support": round(repeat_support, 6),
                "ambiguity_factor": round(ambiguity_factor, 6),
                "representative_image": (
                    representative.get("image")
                    if representative
                    else None
                ),
            },

            "score_components": {
                "ifc_class": 1.0 if observations else 0.0,
                "storey": 0.0,
                "discipline": 0.0,
                "semantic": 0.0,
                "visual": round(max_visual, 6),
                "spatial": 0.0,
            },

            "limitations": [
                "No camera-to-BIM geometric registration.",
                "Same-class BIM objects cannot be uniquely localized "
                "without spatial metadata.",
            ],
        })

    return records, evidence_by_class


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_records(records: list[dict], field: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)

    for record in records:
        key = clean(record.get(field)) or "UNKNOWN"
        groups[key].append(record)

    result = {}

    for key, items in sorted(groups.items()):
        confidence_values = [
            safe_float(x["grounding"]["confidence"])
            for x in items
        ]

        grounded = sum(
            1 for x in items
            if x["grounding"]["grounded"]
        )

        strong = sum(
            1 for x in items
            if x["grounding"]["status"]
            == "STRONG_CLASS_GROUNDING"
        )

        result[key] = {
            "object_count": len(items),
            "grounded_objects": grounded,
            "strongly_grounded_objects": strong,
            "grounding_coverage": round(
                grounded / len(items)
                if items else 0.0,
                6,
            ),
            "mean_confidence": round(
                sum(confidence_values) / len(confidence_values)
                if confidence_values else 0.0,
                6,
            ),
        }

    return result


def build_result(
    bim: dict,
    site: dict,
    matching: dict,
) -> dict:
    bim_objects = objects_from(bim)

    records, evidence_by_class = ground_objects(
        bim_objects,
        site,
    )

    status_counts = Counter(
        x["grounding"]["status"]
        for x in records
    )

    class_progress = aggregate_records(
        records,
        "ifc_class",
    )

    storey_progress = aggregate_records(
        records,
        "storey",
    )

    discipline_progress = aggregate_records(
        records,
        "discipline",
    )

    confidences = [
        x["grounding"]["confidence"]
        for x in records
        if x["grounding"]["confidence"] > 0
    ]

    grounded_count = sum(
        1 for x in records
        if x["grounding"]["grounded"]
    )

    exact_matches = sum(
        1 for x in records
        if x["grounding"]["true_spatial_match"]
    )

    mean_confidence = (
        sum(confidences) / len(confidences)
        if confidences
        else 0.0
    )

    result = {
        "nirman_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),

        "purpose": (
            "Stage-1 spatial grounding of construction-site visual "
            "evidence against BIM objects."
        ),

        "inputs": {
            "bim_inventory": str(BIM_INVENTORY),
            "site_evidence": str(SITE_EVIDENCE),
            "spatial_object_matching": str(SPATIAL_MATCHING),
        },

        "method": {
            "name": "metadata_visual_candidate_grounding",
            "ifc_class_weight": 0.55,
            "storey_weight": 0.15,
            "discipline_weight": 0.10,
            "semantic_weight": 0.05,
            "visual_weight": 0.15,
            "spatial_geometry_weight": 0.0,
            "exact_geometry_registration": False,
            "true_spatial_matching_claimed": False,
        },

        "summary": {
            "bim_objects": len(bim_objects),
            "site_images": len(
                site.get("images", [])
                if isinstance(site.get("images", []), list)
                else []
            ),
            "grounded_objects": grounded_count,
            "grounding_coverage": round(
                grounded_count / len(records)
                if records else 0.0,
                6,
            ),
            "mean_grounding_confidence": round(
                mean_confidence,
                6,
            ),
            "exact_spatial_matches": exact_matches,
            "ifc_classes_with_evidence": len(evidence_by_class),
        },

        "status_counts": dict(
            sorted(status_counts.items())
        ),

        "class_grounding": class_progress,
        "storey_grounding": storey_progress,
        "discipline_grounding": discipline_progress,

        "objects": records,

        "limitations": {
            "camera_pose_available": False,
            "gps_or_rtk_available": False,
            "photogrammetric_registration_available": False,
            "lidar_registration_available": False,
            "exact_bim_image_geometry": False,
            "statement": (
                "This version grounds visual evidence to BIM candidate "
                "objects using IFC class and available metadata. It does "
                "not claim exact image-to-BIM spatial correspondence."
            ),
        },

        "future_upgrade": {
            "stage_2": (
                "Add image-region/object detection and visual embeddings."
            ),
            "stage_3": (
                "Add camera pose/GPS/photogrammetry or LiDAR registration."
            ),
            "stage_4": (
                "Project BIM geometry into the registered camera view and "
                "perform true object-level correspondence."
            ),
        },

        "validation": {
            "output_object_count": len(records),
            "input_bim_object_count": len(bim_objects),
            "all_confidences_valid": all(
                0.0 <= x["grounding"]["confidence"] <= 1.0
                for x in records
            ),
            "exact_spatial_matches_zero_without_registration": (
                exact_matches == 0
            ),
            "passed": True,
        },
    }

    result["validation"]["passed"] = all([
        result["validation"]["output_object_count"]
        == result["validation"]["input_bim_object_count"],
        result["validation"]["all_confidences_valid"],
        result["validation"]["exact_spatial_matches_zero_without_registration"],
    ])

    # Preserve compatibility information from the previous matcher.
    result["upstream_project_progress"] = matching.get(
        "project_progress",
        {},
    )

    return result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def run_tests() -> None:
    print("Running spatial grounding tests...")

    assert norm("FLOOR-01") == "floor 01"
    assert norm("  IfcPipeFitting ") == "ifcpipefitting"

    assert token_similarity(
        "pipe fitting",
        "pipe fitting",
    ) == 1.0

    obj = {
        "global_id": "TEST-1",
        "ifc_class": "IfcPipeFitting",
        "normalized_storey": "FLOOR_01",
        "normalized_discipline": "PLUMBING",
        "name": "Pipe fitting",
    }

    site = {
        "images": [
            {
                "image": "1.jpg",
                "top_class": "IfcPipeFitting",
                "classification_confidence": 0.9,
                "predictions": [
                    {
                        "ifc_class": "IfcPipeFitting",
                        "confidence": 0.9,
                    }
                ],
            }
        ]
    }

    records, evidence = ground_objects(
        [obj],
        site,
    )

    assert len(records) == 1
    assert "IfcPipeFitting" in evidence
    assert records[0]["grounding"]["grounded"]
    assert not records[0]["grounding"]["true_spatial_match"]

    print("✓ Spatial grounding tests passed")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(result: dict) -> None:
    summary = result["summary"]

    print("=" * 70)
    print("NIRMAN SPATIAL GROUNDING")
    print("=" * 70)

    print()
    print("SUMMARY")
    print(
        f"  BIM objects:              {summary['bim_objects']:,}"
    )
    print(
        f"  Site images:              {summary['site_images']:,}"
    )
    print(
        f"  Grounded objects:         {summary['grounded_objects']:,}"
    )
    print(
        f"  Grounding coverage:       "
        f"{summary['grounding_coverage'] * 100:.2f}%"
    )
    print(
        f"  Mean grounding confidence:"
        f" {summary['mean_grounding_confidence']:.4f}"
    )
    print(
        f"  IFC classes with evidence: "
        f"{summary['ifc_classes_with_evidence']}"
    )

    print()
    print("GROUNDING STATES")

    for key, value in result["status_counts"].items():
        print(
            f"  {key:<28} {value:>6}"
        )

    print()
    print("TOP STOREYS")

    ranked_storeys = sorted(
        result["storey_grounding"].items(),
        key=lambda x: x[1]["mean_confidence"],
        reverse=True,
    )

    for key, value in ranked_storeys[:10]:
        print(
            f"  {key:<24} "
            f"{value['mean_confidence'] * 100:>6.2f}% "
            f"coverage={value['grounding_coverage'] * 100:>6.2f}%"
        )

    print()
    print("DISCIPLINES")

    ranked_disciplines = sorted(
        result["discipline_grounding"].items(),
        key=lambda x: x[1]["mean_confidence"],
        reverse=True,
    )

    for key, value in ranked_disciplines:
        print(
            f"  {key:<20} "
            f"{value['mean_confidence'] * 100:>6.2f}% "
            f"coverage={value['grounding_coverage'] * 100:>6.2f}%"
        )

    print()
    print("SPATIAL STATUS")
    print(
        "  Exact BIM ↔ image geometry: "
        + (
            "AVAILABLE"
            if result["limitations"]["exact_bim_image_geometry"]
            else "UNAVAILABLE"
        )
    )
    print(
        f"  True spatial matches: "
        f"{summary['exact_spatial_matches']}"
    )
    print(
        "  Current mode: "
        "IFC class + metadata + visual candidate grounding"
    )

    print()
    print("OUTPUT")
    print(f"  {OUTPUT}")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> None:
    print("=" * 70)
    print("NIRMAN SPATIAL GROUNDING ENGINE")
    print("=" * 70)

    run_tests()

    print()
    print("Inputs:")
    print(f"  BIM:     {BIM_INVENTORY}")
    print(f"  Site:    {SITE_EVIDENCE}")
    print(f"  Matcher: {SPATIAL_MATCHING}")

    print()
    print("Loading BIM inventory...")
    bim = load_json(BIM_INVENTORY)
    bim_objects = objects_from(bim)
    print(
        f"✓ BIM objects loaded: {len(bim_objects):,}"
    )

    print()
    print("Loading site evidence...")
    site = load_json(SITE_EVIDENCE)
    images = site.get("images", [])
    print(
        f"✓ Site images loaded: "
        f"{len(images) if isinstance(images, list) else 0:,}"
    )

    print()
    print("Loading previous spatial matcher...")
    matching = load_json(SPATIAL_MATCHING)
    print("✓ Previous matcher loaded")

    print()
    print("Building spatial grounding...")
    result = build_result(
        bim,
        site,
        matching,
    )

    print(
        f"✓ Grounding records created: "
        f"{len(result['objects']):,}"
    )

    print()
    print("Validating...")
    if not result["validation"]["passed"]:
        raise RuntimeError(
            "Spatial grounding validation failed."
        )
    print("✓ Validation passed")

    write_json(
        OUTPUT,
        result,
    )

    print("✓ Output written")
    print_report(result)


if __name__ == "__main__":
    run()
