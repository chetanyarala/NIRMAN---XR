"""NIRMAN spatial-aware BIM <-> site object matching."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRESS_DIR = PROJECT_ROOT / "data" / "processed" / "progress"

BIM_INPUT = PROGRESS_DIR / "bim_progress_inventory_normalized.json"
SITE_INPUT = PROGRESS_DIR / "site_evidence.json"
OUTPUT_FILE = PROGRESS_DIR / "spatial_object_matching.json"

VERSION = "2.0.0"

CONFIRMED_THRESHOLD = 0.72
PROBABLE_THRESHOLD = 0.52
PARTIAL_THRESHOLD = 0.32
WEAK_THRESHOLD = 0.15

MIN_VISUAL_CONFIDENCE = 0.05
MAX_PREDICTIONS_PER_IMAGE = 5

CLASS_WEIGHT = 0.45
VISUAL_WEIGHT = 0.20
DISCIPLINE_WEIGHT = 0.10
STOREY_WEIGHT = 0.15
SEMANTIC_WEIGHT = 0.10
REPETITION_WEIGHT = 0.30


# ============================================================
# HELPERS
# ============================================================

def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def normalize_text(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def weighted_average(values: Iterable[Tuple[float, float]]) -> float:
    numerator = 0.0
    denominator = 0.0
    for value, weight in values:
        weight = safe_float(weight)
        if weight <= 0:
            continue
        numerator += safe_float(value) * weight
        denominator += weight
    return numerator / denominator if denominator else 0.0


def tokenize(value: Any) -> set[str]:
    text = normalize_text(value)
    return set(text.split()) if text else set()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ============================================================
# STOREY NORMALIZATION
# ============================================================

def normalize_storey(value: Any) -> str:
    """Normalize common BIM storey names to NIRMAN canonical names."""

    raw = clean_text(value)
    if not raw:
        return "UNKNOWN"

    # IMPORTANT: detect negative E-levels BEFORE normalize_text(),
    # because normalize_text() removes the '-' and would turn E-1
    # into "e 1", incorrectly classifying a basement as FLOOR_01.
    negative_e = re.search(
        r"\be\s*-\s*(\d+)\b",
        raw.lower(),
    )
    if negative_e:
        return f"BASEMENT_{int(negative_e.group(1)):02d}"

    text = normalize_text(raw)

    # A drawing/sheet title such as "Floor Plan_1st Floor" is not
    # reliable object storey evidence. Do not infer a level from it.
    if "floor plan" in text or "floorplan" in text:
        return "UNKNOWN"

    # Already canonical.
    m = re.fullmatch(r"floor\s+(\d+)", text)
    if m:
        n = int(m.group(1))
        return "GROUND_FLOOR" if n == 0 else f"FLOOR_{n:02d}"

    m = re.fullmatch(r"basement\s+(\d+)", text)
    if m:
        return f"BASEMENT_{int(m.group(1)):02d}"

    # Ground floor.
    if text in {
        "ground", "ground floor", "ground level",
        "eg", "erdgeschoss", "planta baja",
    }:
        return "GROUND_FLOOR"

    if re.search(r"\be\s*0*0\b", text):
        return "GROUND_FLOOR"

    if re.search(r"\b0*0\b.*\b(?:eg|okff|okfb)\b", text):
        return "GROUND_FLOOR"

    # Basement.
    if text in {
        "basement", "basement level", "basement floor",
        "ug", "untergeschoss", "keller", "cellar",
    }:
        return "BASEMENT_01"

    m = re.search(r"\bb\s*[-_]?\s*(\d+)\b", text)
    if m:
        return f"BASEMENT_{int(m.group(1)):02d}"

    # E01, E02, ...
    m = re.search(r"\be\s*0*(\d+)\b", text)
    if m:
        n = int(m.group(1))
        return "GROUND_FLOOR" if n == 0 else f"FLOOR_{n:02d}"

    # 01 OKFF, 02 OG, etc.
    m = re.search(
        r"\b0*(\d{1,2})\b\s*(?:og|okff|okfb|ukrd|ukfd|okda)\b",
        text,
    )
    if m:
        n = int(m.group(1))
        return "GROUND_FLOOR" if n == 0 else f"FLOOR_{n:02d}"

    # English ordinal floor names.
    ordinals = {
        "first": 1, "second": 2, "third": 3, "fourth": 4,
        "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
        "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
        "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
        "twentieth": 20, "twenty fourth": 24,
    }
    for word, n in ordinals.items():
        if f"{word} floor" in text:
            return f"FLOOR_{n:02d}"

    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\s+floor\b", text)
    if m:
        return f"FLOOR_{int(m.group(1)):02d}"

    # Level N / Ebene N.
    m = re.search(r"\blevel\s+(\d+)\b", text)
    if m:
        n = int(m.group(1))
        return "GROUND_FLOOR" if n == 0 else f"FLOOR_{n:02d}"

    m = re.search(r"\bebene[_\s-]*(\d+)\b", text)
    if m:
        n = int(m.group(1))
        return "GROUND_FLOOR" if n == 0 else f"FLOOR_{n:02d}"

    # Do not guess from generic installation names.
    return "UNKNOWN"


# ============================================================
# DISCIPLINE
# ============================================================

DISCIPLINE_MAP = {
    "hvac": "HVAC", "heating": "HVAC", "ventilation": "HVAC",
    "air": "HVAC", "duct": "HVAC", "ductwork": "HVAC",
    "plumbing": "PLUMBING", "sanitary": "PLUMBING",
    "sanitaer": "PLUMBING", "pipe": "PLUMBING", "piping": "PLUMBING",
    "water": "PLUMBING",
    "electrical": "ELECTRICAL", "electric": "ELECTRICAL",
    "cable": "ELECTRICAL", "power": "ELECTRICAL",
    "furniture": "FURNITURE",
    "architectural": "ARCHITECTURAL", "architecture": "ARCHITECTURAL",
}


def normalize_discipline(value: Any) -> str:
    text = normalize_text(value)
    for key, result in DISCIPLINE_MAP.items():
        if key in text:
            return result
    return "OTHER"


def infer_discipline_from_ifc(ifc_class: Any) -> str:
    text = normalize_text(ifc_class)

    if any(x in text for x in (
        "duct", "airterminal", "flowterminal",
        "flowsegment", "flowcontroller", "spaceheater",
    )):
        return "HVAC"

    if any(x in text for x in ("pipe", "plumbing", "valve")):
        return "PLUMBING"

    if any(x in text for x in ("cable", "electrical")):
        return "ELECTRICAL"

    if any(x in text for x in ("furniture", "furnishing")):
        return "FURNITURE"

    if "building" in text:
        return "ARCHITECTURAL"

    return "OTHER"


# ============================================================
# INPUT EXTRACTION
# ============================================================

def extract_bim_objects(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        raise ValueError("BIM inventory must be a list or dictionary.")
    for key in ("objects", "inventory", "records"):
        if isinstance(data.get(key), list):
            return data[key]
    raise ValueError("No BIM object list found.")


def extract_site_images(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        raise ValueError("Site evidence must be a list or dictionary.")
    for key in ("images", "records"):
        if isinstance(data.get(key), list):
            return data[key]
    raise ValueError("No site image list found.")


def flatten(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{k} {v}" for k, v in value.items())
    if isinstance(value, list):
        return " ".join(flatten(x) for x in value)
    return clean_text(value)


# ============================================================
# SITE OBSERVATIONS
# ============================================================

def prediction_class(prediction: Dict[str, Any]) -> str:
    for key in ("ifc_class", "class", "label", "predicted_class"):
        if prediction.get(key):
            return clean_text(prediction[key])
    return ""


def prediction_confidence(prediction: Dict[str, Any]) -> float:
    for key in ("confidence", "score", "probability"):
        if key in prediction:
            return clamp(safe_float(prediction[key]))
    return 0.0


def image_name(record: Dict[str, Any]) -> str:
    for key in ("image", "image_name", "filename", "name", "image_path"):
        if record.get(key):
            return clean_text(record[key])
    return "UNKNOWN_IMAGE"


def image_metadata(record: Dict[str, Any]) -> Dict[str, Any]:
    storey = (
        record.get("normalized_storey")
        or record.get("storey")
        or record.get("storey_name")
    )
    discipline = (
        record.get("discipline")
        or record.get("normalized_discipline")
    )

    return {
        "storey": normalize_storey(storey) if storey else "UNKNOWN",
        "discipline": normalize_discipline(discipline) if discipline else "OTHER",
        "has_storey": bool(storey),
        "has_discipline": bool(discipline),
        "gps": record.get("gps"),
        "camera_pose": record.get("camera_pose"),
        "bim_coordinates": record.get("bim_coordinates"),
    }


def build_site_observations(images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    observations = []

    for image_index, image in enumerate(images):
        if not isinstance(image, dict):
            continue

        predictions = image.get("predictions")

        if not isinstance(predictions, list):
            top = clean_text(image.get("top_class"))
            predictions = [{
                "ifc_class": top,
                "confidence": image.get(
                    "classification_confidence",
                    image.get("evidence_score", 0.0),
                ),
            }] if top else []

        meta = image_metadata(image)

        for rank, prediction in enumerate(
            predictions[:MAX_PREDICTIONS_PER_IMAGE]
        ):
            if not isinstance(prediction, dict):
                continue

            cls = prediction_class(prediction)
            confidence = prediction_confidence(prediction)

            if not cls or confidence < MIN_VISUAL_CONFIDENCE:
                continue

            observations.append({
                "image_index": image_index,
                "image": image_name(image),
                "ifc_class": cls,
                "confidence": confidence,
                "rank": rank,
                **meta,
                "name": image.get("name"),
                "object_name": image.get("object_name"),
                "object_type": image.get("object_type"),
                "caption": image.get("caption"),
                "description": image.get("description"),
            })

    return observations


# ============================================================
# BIM NORMALIZATION
# ============================================================

def normalize_bim_object(
    obj: Dict[str, Any],
    index: int,
) -> Dict[str, Any]:

    ifc_class = clean_text(obj.get("ifc_class"))
    name = clean_text(obj.get("name") or obj.get("object_name"))
    object_type = clean_text(obj.get("object_type"))

    storey = clean_text(
        obj.get("normalized_storey") or obj.get("storey_name")
    )

    discipline = clean_text(
        obj.get("normalized_discipline") or obj.get("discipline")
    )

    if not discipline:
        discipline = infer_discipline_from_ifc(ifc_class)

    properties = obj.get("properties")
    quantities = obj.get("quantities")
    metadata = obj.get("metadata")

    if not isinstance(properties, list):
        properties = []
    if not isinstance(quantities, list):
        quantities = []

    searchable = " ".join([
        name,
        object_type,
        flatten(metadata),
        *(flatten(x) for x in properties),
        *(flatten(x) for x in quantities),
    ])

    return {
        "index": index,
        "semantic_id": obj.get("semantic_id"),
        "global_id": clean_text(obj.get("global_id")),
        "ifc_class": ifc_class,
        "name": name,
        "object_type": object_type,
        "normalized_storey": normalize_storey(storey),
        "discipline": normalize_discipline(discipline),
        "searchable_text": normalize_text(searchable),
        "raw": obj,
    }


# ============================================================
# MATCH COMPONENTS
# ============================================================

def class_similarity(bim: Dict[str, Any], obs: Dict[str, Any]) -> float:
    a = normalize_text(bim.get("ifc_class"))
    b = normalize_text(obs.get("ifc_class"))

    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    aliases = {
        frozenset(("ifcflowterminal", "ifcairterminal")),
        frozenset(("ifcflowsegment", "ifcductsegment")),
        frozenset(("ifcpipefitting", "ifcflowfitting")),
    }

    return 0.50 if frozenset((a, b)) in aliases else 0.0


def discipline_similarity(bim: Dict[str, Any], obs: Dict[str, Any]) -> float:
    if not obs.get("has_discipline"):
        return 0.0
    return float(
        normalize_discipline(bim.get("discipline"))
        == normalize_discipline(obs.get("discipline"))
    )


def storey_similarity(bim: Dict[str, Any], obs: Dict[str, Any]) -> float:
    if not obs.get("has_storey"):
        return 0.0

    a = normalize_storey(bim.get("normalized_storey"))
    b = normalize_storey(obs.get("storey"))

    if a == "UNKNOWN" or b == "UNKNOWN":
        return 0.0

    return float(a == b)


def semantic_similarity(bim: Dict[str, Any], obs: Dict[str, Any]) -> float:
    site_text = " ".join(
        clean_text(obs.get(k))
        for k in ("name", "object_name", "object_type", "caption", "description")
        if obs.get(k)
    )

    if not site_text:
        return 0.0

    a = tokenize(bim.get("searchable_text"))
    b = tokenize(site_text)

    if not a or not b:
        return 0.0

    return len(a & b) / len(a | b)


def spatial_similarity(
    bim: Dict[str, Any],
    obs: Dict[str, Any],
) -> Tuple[float, str]:
    """
    Do not fabricate spatial correspondence.

    A future registered GPS/camera-pose -> BIM transformation can
    replace this function with a geometric distance calculation.
    """

    if not obs.get("bim_coordinates"):
        return 0.0, "unavailable"

    return 0.0, "metadata_present_transform_required"


def calculate_match(
    bim: Dict[str, Any],
    obs: Dict[str, Any],
) -> Dict[str, Any]:

    cls = class_similarity(bim, obs)
    visual = clamp(safe_float(obs.get("confidence")))
    discipline = discipline_similarity(bim, obs)
    storey = storey_similarity(bim, obs)
    semantic = semantic_similarity(bim, obs)
    spatial, spatial_status = spatial_similarity(bim, obs)

    score = weighted_average([
        (cls, CLASS_WEIGHT),
        (visual, VISUAL_WEIGHT),
        (discipline, DISCIPLINE_WEIGHT),
        (storey, STOREY_WEIGHT),
        (semantic, SEMANTIC_WEIGHT),
    ])

    # Explicit conflicting metadata is negative evidence.
    if obs.get("has_storey"):
        a = normalize_storey(bim.get("normalized_storey"))
        b = normalize_storey(obs.get("storey"))
        if a != "UNKNOWN" and b != "UNKNOWN" and a != b:
            score *= 0.25

    if obs.get("has_discipline"):
        a = normalize_discipline(bim.get("discipline"))
        b = normalize_discipline(obs.get("discipline"))
        if a != "OTHER" and b != "OTHER" and a != b:
            score *= 0.60

    return {
        "score": round(clamp(score), 6),
        "class_similarity": round(cls, 6),
        "visual_confidence": round(visual, 6),
        "discipline_similarity": round(discipline, 6),
        "storey_similarity": round(storey, 6),
        "semantic_similarity": round(semantic, 6),
        "spatial_similarity": round(spatial, 6),
        "spatial_status": spatial_status,
    }


def evidence_status(score: float) -> str:
    score = clamp(score)
    if score >= CONFIRMED_THRESHOLD:
        return "CONFIRMED"
    if score >= PROBABLE_THRESHOLD:
        return "PROBABLE"
    if score >= PARTIAL_THRESHOLD:
        return "PARTIAL"
    if score >= WEAK_THRESHOLD:
        return "WEAK"
    return "NOT_DETECTED"


# ============================================================
# OBJECT EVIDENCE
# ============================================================

def aggregate_object_evidence(
    bim_objects: List[Dict[str, Any]],
    observations: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    by_class = defaultdict(list)

    for obs in observations:
        by_class[normalize_text(obs.get("ifc_class"))].append(obs)

    records = []

    for bim in bim_objects:
        candidates = by_class.get(
            normalize_text(bim.get("ifc_class")),
            [],
        )

        matches = []

        for obs in candidates:
            match = calculate_match(bim, obs)
            if match["score"] <= 0:
                continue

            matches.append({
                "image": obs.get("image"),
                "image_index": obs.get("image_index"),
                "rank": obs.get("rank"),
                **match,
            })

        matches.sort(
            key=lambda x: x["score"],
            reverse=True,
        )

        useful = [
            safe_float(x["score"])
            for x in matches
            if safe_float(x["score"]) >= WEAK_THRESHOLD
        ]

        if useful:
            best = max(useful)
            repetition = clamp(
                sum(1.0 - math.exp(-x) for x in useful) / 3.0
            )
            aggregate = best + (1.0 - best) * REPETITION_WEIGHT * repetition
        else:
            best = 0.0
            aggregate = 0.0

        status = evidence_status(aggregate)

        count = len(useful)
        confidence = weighted_average([
            (min(1.0, count / 3.0), 0.40),
            (best, 0.60),
        ])

        true_spatial = any(
            x["spatial_status"] not in {
                "unavailable",
                "metadata_present_transform_required",
            }
            for x in matches
        )

        records.append({
            "bim_index": bim["index"],
            "semantic_id": bim["semantic_id"],
            "global_id": bim["global_id"],
            "ifc_class": bim["ifc_class"],
            "name": bim["name"],
            "object_type": bim["object_type"],
            "normalized_storey": bim["normalized_storey"],
            "discipline": bim["discipline"],
            "best_match_score": round(best, 6),
            "aggregate_evidence_score": round(clamp(aggregate), 6),
            "confidence": round(clamp(confidence), 6),
            "status": status,
            "observation_count": len(matches),
            "useful_observation_count": count,
            "spatial_match_available": true_spatial,
            "top_observations": matches[:5],
        })

    return records


# ============================================================
# PROGRESS AGGREGATION
# ============================================================

STATE_PROGRESS = {
    "CONFIRMED": 1.00,
    "PROBABLE": 0.75,
    "PARTIAL": 0.45,
    "WEAK": 0.20,
    "NOT_DETECTED": 0.00,
}


def group_progress(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {
            "completion": 0.0,
            "confidence": 0.0,
            "object_count": 0,
        }

    completion = sum(
        STATE_PROGRESS.get(x.get("status"), 0.0)
        for x in records
    ) / len(records)

    confidence = sum(
        safe_float(x.get("confidence"))
        for x in records
    ) / len(records)

    return {
        "completion": round(clamp(completion), 6),
        "confidence": round(clamp(confidence), 6),
        "object_count": len(records),
    }


def aggregate_by_field(
    records: List[Dict[str, Any]],
    field: str,
) -> Dict[str, Dict[str, Any]]:

    groups = defaultdict(list)

    for record in records:
        key = clean_text(record.get(field)) or "UNKNOWN"
        groups[key].append(record)

    return {
        key: group_progress(value)
        for key, value in groups.items()
    }


def project_summary(
    records: List[Dict[str, Any]],
    observations: List[Dict[str, Any]],
) -> Dict[str, Any]:

    summary = group_progress(records)

    counts = defaultdict(int)
    for record in records:
        counts[record.get("status", "NOT_DETECTED")] += 1

    summary.update({
        "total_bim_objects": len(records),
        "confirmed": counts["CONFIRMED"],
        "probable": counts["PROBABLE"],
        "partial": counts["PARTIAL"],
        "weak": counts["WEAK"],
        "not_detected": counts["NOT_DETECTED"],
        "site_observations": len(observations),
        "objects_with_true_spatial_match": sum(
            1 for x in records if x.get("spatial_match_available")
        ),
    })

    return summary


# ============================================================
# VALIDATION
# ============================================================

def validate_result(result: Dict[str, Any]) -> None:
    required = {
        "version",
        "generated_at",
        "bim_summary",
        "site_summary",
        "project_progress",
        "storey_progress",
        "discipline_progress",
        "class_progress",
        "objects",
        "limitations",
    }

    missing = required - result.keys()
    if missing:
        raise ValueError(f"Missing output fields: {sorted(missing)}")

    project = result["project_progress"]

    for key in ("completion", "confidence"):
        value = safe_float(project.get(key))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Invalid project {key}: {value}")

    objects = result["objects"]
    if not isinstance(objects, list):
        raise ValueError("'objects' must be a list")

    indexes = set()

    for record in objects:
        index = record.get("bim_index")
        if index in indexes:
            raise ValueError(f"Duplicate BIM object index: {index}")
        indexes.add(index)

        for key in ("aggregate_evidence_score", "confidence"):
            value = safe_float(record.get(key))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Invalid object {key}: {value}")


# ============================================================
# TESTS
# ============================================================

def run_tests() -> None:
    print("Running spatial matching tests...")

    assert normalize_text("Ifc Pipe-Fitting") == "ifc pipe fitting"

    ground = [
        "Ground Floor", "EG", "E00", "E00 OKFB",
        "00 EG OKFB", "00 OKFF", "Erdgeschoss", "Planta Baja",
    ]
    for value in ground:
        assert normalize_storey(value) == "GROUND_FLOOR", value

    floors = {
        "E01": "FLOOR_01",
        "E01 OKFF": "FLOOR_01",
        "E02": "FLOOR_02",
        "E03_StG_RDOK_11.770": "FLOOR_03",
        "E12 UKRD": "FLOOR_12",
        "01 OKFF": "FLOOR_01",
        "02 OG": "FLOOR_02",
        "1 OG": "FLOOR_01",
        "FIRST FLOOR": "FLOOR_01",
        "2ND FLOOR": "FLOOR_02",
        "Level 3": "FLOOR_03",
        "Ebene_03_OKFFB_+10,60": "FLOOR_03",
    }
    for value, expected in floors.items():
        assert normalize_storey(value) == expected, (
            f"{value!r} -> {normalize_storey(value)!r}"
        )

    basements = {
        "E-1": "BASEMENT_01",
        "E-1 UKRD": "BASEMENT_01",
        "E-2": "BASEMENT_02",
        "E-2 UKRD": "BASEMENT_02",
        "B01": "BASEMENT_01",
        "B02": "BASEMENT_02",
        "Basement Level": "BASEMENT_01",
        "UG": "BASEMENT_01",
        "Keller": "BASEMENT_01",
    }
    for value, expected in basements.items():
        assert normalize_storey(value) == expected

    unknown = [
        "", None, "Floor Plan",
        "Floor Plan_1st Floor",
        "Installationsebene UG",
        "RLT-Anlage",
    ]
    for value in unknown:
        assert normalize_storey(value) == "UNKNOWN"

    bim = {
        "ifc_class": "IfcPipeFitting",
        "discipline": "PLUMBING",
        "normalized_storey": "FLOOR_01",
        "name": "Pipe fitting",
        "object_type": "Pipe fitting",
        "searchable_text": "pipe fitting",
    }

    obs = {
        "ifc_class": "IfcPipeFitting",
        "confidence": 0.80,
        "has_storey": False,
        "has_discipline": False,
        "storey": "UNKNOWN",
        "discipline": "OTHER",
    }

    match = calculate_match(bim, obs)
    assert match["class_similarity"] == 1.0
    assert match["score"] > 0.0

    obs["has_storey"] = True
    obs["storey"] = "FLOOR_01"
    same = calculate_match(bim, obs)
    assert same["storey_similarity"] == 1.0

    obs["storey"] = "FLOOR_05"
    mismatch = calculate_match(bim, obs)
    assert mismatch["score"] < same["score"]

    print("✓ Spatial matching tests passed")


# ============================================================
# BUILD RESULT
# ============================================================

def build_result(
    bim_data: Any,
    site_data: Any,
) -> Dict[str, Any]:

    raw_bim = extract_bim_objects(bim_data)
    raw_images = extract_site_images(site_data)

    print(f"✓ BIM objects loaded: {len(raw_bim):,}")
    print(f"✓ Site images loaded: {len(raw_images):,}")

    bim_objects = [
        normalize_bim_object(obj, index)
        for index, obj in enumerate(raw_bim)
        if isinstance(obj, dict)
    ]
    print(f"✓ BIM objects normalized: {len(bim_objects):,}")

    observations = build_site_observations(raw_images)
    print(f"✓ Site observations created: {len(observations):,}")

    evidence_classes = {
        normalize_text(x["ifc_class"])
        for x in observations
    }
    print(f"✓ IFC classes with evidence: {len(evidence_classes):,}")

    objects = aggregate_object_evidence(
        bim_objects,
        observations,
    )
    print(f"✓ Object records created: {len(objects):,}")

    project = project_summary(objects, observations)

    storey_progress = aggregate_by_field(
        objects, "normalized_storey"
    )
    discipline_progress = aggregate_by_field(
        objects, "discipline"
    )
    class_progress = aggregate_by_field(
        objects, "ifc_class"
    )

    storey_metadata = sum(
        1 for x in observations if x.get("has_storey")
    )
    discipline_metadata = sum(
        1 for x in observations if x.get("has_discipline")
    )
    coordinate_metadata = sum(
        1 for x in observations if x.get("bim_coordinates")
    )

    result = {
        "version": VERSION,
        "generated_at": now_iso(),
        "project_root": str(PROJECT_ROOT),

        "inputs": {
            "bim_inventory": str(BIM_INPUT),
            "site_evidence": str(SITE_INPUT),
        },

        "bim_summary": {
            "objects": len(bim_objects),
        },

        "site_summary": {
            "images": len(raw_images),
            "observations": len(observations),
            "images_with_storey_metadata": storey_metadata,
            "observations_with_discipline_metadata": discipline_metadata,
            "observations_with_bim_coordinates": coordinate_metadata,
        },

        "project_progress": {
            "completion": project["completion"],
            "completion_percent": round(project["completion"] * 100.0, 2),
            "confidence": project["confidence"],
            "total_bim_objects": project["total_bim_objects"],
            "confirmed": project["confirmed"],
            "probable": project["probable"],
            "partial": project["partial"],
            "weak": project["weak"],
            "not_detected": project["not_detected"],
        },

        "storey_progress": storey_progress,
        "discipline_progress": discipline_progress,
        "class_progress": class_progress,
        "objects": objects,

        "limitations": {
            "exact_image_to_bim_geometry": False,
            "reason": (
                "Current site evidence does not provide a verified "
                "camera-pose/GPS-to-BIM coordinate transformation."
            ),
            "current_matching_mode": (
                "IFC class + visual confidence + optional storey + "
                "optional discipline + optional semantic metadata"
            ),
            "true_spatial_objects": project[
                "objects_with_true_spatial_match"
            ],
            "future_upgrade": (
                "Add UAV GPS/camera pose and BIM coordinate registration "
                "for true geometric correspondence."
            ),
        },
    }

    validate_result(result)
    return result


# ============================================================
# REPORT
# ============================================================

def print_report(result: Dict[str, Any]) -> None:
    print()
    print("=" * 70)
    print("NIRMAN SPATIAL-AWARE OBJECT MATCHING")
    print("=" * 70)

    project = result["project_progress"]

    print()
    print("PROJECT PROGRESS")
    print(f"  Estimated completion: {project['completion_percent']:.2f}%")
    print(f"  Evidence confidence:  {project['confidence']:.4f}")

    print()
    print("OBJECT STATUS")
    print(f"  Total BIM objects:     {project['total_bim_objects']:,}")
    print(f"  Confirmed:             {project['confirmed']:,}")
    print(f"  Probable:              {project['probable']:,}")
    print(f"  Partial:               {project['partial']:,}")
    print(f"  Weak:                  {project['weak']:,}")
    print(f"  Not detected:          {project['not_detected']:,}")

    print()
    print("STOREYS")
    storeys = sorted(
        result["storey_progress"].items(),
        key=lambda x: x[1].get("completion", 0.0),
        reverse=True,
    )
    for name, stats in storeys[:10]:
        print(
            f"  {name:24s} "
            f"{stats.get('completion', 0.0) * 100:6.2f}% "
            f"confidence={stats.get('confidence', 0.0):.3f}"
        )

    print()
    print("DISCIPLINES")
    disciplines = sorted(
        result["discipline_progress"].items(),
        key=lambda x: x[1].get("completion", 0.0),
        reverse=True,
    )
    for name, stats in disciplines:
        print(
            f"  {name:20s} "
            f"{stats.get('completion', 0.0) * 100:6.2f}% "
            f"confidence={stats.get('confidence', 0.0):.3f}"
        )

    print()
    print("TOP IFC CLASSES")
    classes = sorted(
        result["class_progress"].items(),
        key=lambda x: x[1].get("completion", 0.0),
        reverse=True,
    )
    for name, stats in classes[:15]:
        print(
            f"  {name:36s} "
            f"{stats.get('completion', 0.0) * 100:6.2f}%"
        )

    limitations = result["limitations"]

    print()
    print("SPATIAL STATUS")
    print(
        "  Exact BIM ↔ image geometry: "
        f"{'AVAILABLE' if limitations['exact_image_to_bim_geometry'] else 'UNAVAILABLE'}"
    )
    print(f"  Current mode: {limitations['current_matching_mode']}")
    print(
        "  Objects with true spatial match: "
        f"{limitations['true_spatial_objects']:,}"
    )

    print()
    print("OUTPUT")
    print(f"  {OUTPUT_FILE}")
    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def run() -> None:
    print("=" * 70)
    print("NIRMAN SPATIAL-AWARE BIM ↔ SITE MATCHING")
    print("=" * 70)
    print()

    run_tests()

    print()
    print("BIM input:")
    print(f"  {BIM_INPUT}")

    print()
    print("Site evidence input:")
    print(f"  {SITE_INPUT}")

    print()
    print("Loading BIM inventory...")
    bim_data = load_json(BIM_INPUT)
    print("✓ Inventory loaded")

    print()
    print("Loading site evidence...")
    site_data = load_json(SITE_INPUT)
    print("✓ Site evidence loaded")

    print()
    print("Building spatial-aware matching...")
    result = build_result(bim_data, site_data)
    print("✓ Matching completed")

    print()
    print("Validating output...")
    validate_result(result)
    print("✓ Validation passed")

    write_json(OUTPUT_FILE, result)
    print("✓ Output written")

    print_report(result)


if __name__ == "__main__":
    run()
