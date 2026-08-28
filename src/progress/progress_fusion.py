"""
NIRMAN — BIM + Site Evidence Progress Fusion

Purpose
-------
Fuse:
    1. BIM inventory / normalized BIM inventory
    2. Site image classification evidence

into a construction progress estimate.

Important:
------------
Image classification does NOT directly mean "completed".

Instead:

    BIM baseline
        ↓
    Expected objects
        ↓
    Site visual evidence
        ↓
    Confidence-weighted detection
        ↓
    Class progress
        ↓
    Storey / discipline progress
        ↓
    Overall project progress

This implementation is intentionally conservative.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    "/Users/reddyamar/NIRMAN-XR"
)

BIM_INPUT = (
    PROJECT_ROOT
    / "data/processed/progress/"
    "bim_progress_inventory_normalized.json"
)

SITE_INPUT = (
    PROJECT_ROOT
    / "data/processed/progress/"
    "site_evidence.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/progress"
)

PROGRESS_OUTPUT = (
    OUTPUT_DIR
    / "progress_report.json"
)

EVIDENCE_OUTPUT = (
    OUTPUT_DIR
    / "progress_evidence.json"
)


VERSION = "2.0.0"


# ============================================================
# ACTIVE CLASSES
# ============================================================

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


# ============================================================
# DISCIPLINE MAPPING
# ============================================================

DISCIPLINE_MAP = {

    "IfcAirTerminal": "HVAC",

    "IfcDuctFitting": "HVAC",

    "IfcDuctSegment": "HVAC",

    "IfcFlowController": "HVAC",

    "IfcFlowFitting": "HVAC",

    "IfcFlowSegment": "HVAC",

    "IfcFlowTerminal": "HVAC",

    "IfcSpaceHeater": "HVAC",

    "IfcPipeFitting": "PLUMBING",

    "IfcValve": "PLUMBING",

    "IfcCableCarrierFitting": "ELECTRICAL",

    "IfcCableCarrierSegment": "ELECTRICAL",

    "IfcFurniture": "FURNITURE",

    "IfcFurnishingElement": "FURNITURE",

    "IfcBuildingElementProxy": "OTHER",
}


# ============================================================
# HELPERS
# ============================================================

def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:

        result = float(value)

        if not math.isfinite(result):
            return default

        return result

    except (
        TypeError,
        ValueError,
    ):

        return default


def clamp(
    value: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:

    return max(
        minimum,
        min(
            maximum,
            value,
        ),
    )


def normalize_text(
    value: Any,
) -> str:

    if value is None:
        return ""

    return str(value).strip()


def now_iso() -> str:

    return datetime.now(
        timezone.utc
    ).isoformat()


# ============================================================
# JSON
# ============================================================

def load_json(
    path: Path,
) -> Dict[str, Any]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file does not exist:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    if not isinstance(
        data,
        dict,
    ):

        raise RuntimeError(
            f"Expected JSON object in {path}"
        )

    return data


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


# ============================================================
# BIM NORMALIZATION
# ============================================================

def get_bim_objects(
    bim: Dict[str, Any],
) -> List[Dict[str, Any]]:

    candidates = []

    if isinstance(
        bim.get("objects"),
        list,
    ):

        candidates = bim["objects"]

    elif isinstance(
        bim.get("inventory"),
        list,
    ):

        candidates = bim["inventory"]

    else:

        raise RuntimeError(
            "BIM inventory contains neither "
            "'objects' nor 'inventory'."
        )

    normalized = []

    for index, obj in enumerate(
        candidates
    ):

        if not isinstance(
            obj,
            dict,
        ):
            continue

        item = dict(obj)

        if "ifc_class" not in item:

            item["ifc_class"] = (
                item.get("class")
                or item.get("type")
                or ""
            )

        if "storey_name" not in item:

            item["storey_name"] = (
                item.get("normalized_storey")
                or item.get("storey")
                or "UNRESOLVED"
            )

        if "discipline" not in item:

            cls = normalize_text(
                item.get("ifc_class")
            )

            item["discipline"] = (
                DISCIPLINE_MAP.get(
                    cls,
                    "OTHER",
                )
            )

        item["_bim_index"] = index

        normalized.append(
            item
        )

    return normalized


# ============================================================
# SITE EVIDENCE
# ============================================================

def load_site_observations(
    site: Dict[str, Any],
) -> List[Dict[str, Any]]:

    """
    Convert the actual site_evidence.json schema:

        images[]
            predictions[]
                ifc_class
                confidence

    into flat image/class observations.
    """

    images = site.get(
        "images",
        [],
    )

    if not isinstance(
        images,
        list,
    ):

        raise RuntimeError(
            "site_evidence.json has no valid "
            "'images' list."
        )

    observations = []

    for image_index, image in enumerate(
        images
    ):

        if not isinstance(
            image,
            dict,
        ):
            continue

        image_name = normalize_text(
            image.get("image")
        )

        image_path = normalize_text(
            image.get("image_path")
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

        seen_classes = set()

        for rank, prediction in enumerate(
            predictions
        ):

            if not isinstance(
                prediction,
                dict,
            ):
                continue

            ifc_class = normalize_text(
                prediction.get("ifc_class")
            )

            if not ifc_class:
                continue

            if ifc_class not in ACTIVE_CLASSES:
                continue

            confidence = clamp(
                safe_float(
                    prediction.get(
                        "confidence"
                    )
                )
            )

            # Avoid duplicate class entries
            # inside the same image.
            if ifc_class in seen_classes:
                continue

            seen_classes.add(
                ifc_class
            )

            observations.append(
                {
                    "image_index": image_index,
                    "image": image_name,
                    "image_path": image_path,
                    "ifc_class": ifc_class,
                    "confidence": confidence,
                    "rank": rank,
                    "top_class": normalize_text(
                        image.get(
                            "top_class"
                        )
                    ),
                    "classification_confidence":
                        clamp(
                            safe_float(
                                image.get(
                                    "classification_confidence"
                                )
                            )
                        ),
                    "evidence_score":
                        clamp(
                            safe_float(
                                image.get(
                                    "evidence_score"
                                )
                            )
                        ),
                }
            )

    return observations


# ============================================================
# IMAGE-LEVEL AGGREGATION
# ============================================================

def aggregate_class_evidence(
    observations: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:

    by_class = defaultdict(list)

    for obs in observations:

        by_class[
            obs["ifc_class"]
        ].append(
            obs
        )

    result = {}

    for ifc_class in ACTIVE_CLASSES:

        records = by_class.get(
            ifc_class,
            [],
        )

        confidences = [
            safe_float(
                x["confidence"]
            )
            for x in records
        ]

        if not confidences:

            result[ifc_class] = {
                "image_count": 0,
                "mean_confidence": 0.0,
                "max_confidence": 0.0,
                "evidence_strength": 0.0,
                "unique_images": 0,
            }

            continue

        # Strongest detections matter more than
        # simply counting every weak prediction.
        sorted_conf = sorted(
            confidences,
            reverse=True,
        )

        top_k = sorted_conf[
            : min(
                20,
                len(sorted_conf),
            )
        ]

        mean_top = (
            sum(top_k)
            / len(top_k)
        )

        max_conf = max(
            confidences
        )

        # Saturating evidence:
        #
        # 1 strong detection is useful,
        # but 100 detections should not create
        # 100x progress.
        #
        # This prevents the dataset from
        # artificially inflating progress.

        count_factor = (
            1.0
            - math.exp(
                -len(
                    records
                ) / 25.0
            )
        )

        evidence_strength = clamp(
            0.65 * max_conf
            + 0.35 * mean_top
        )

        evidence_strength *= (
            0.55
            + 0.45 * count_factor
        )

        result[ifc_class] = {
            "image_count": len(records),
            "mean_confidence": (
                sum(confidences)
                / len(confidences)
            ),
            "max_confidence": max_conf,
            "evidence_strength":
                clamp(
                    evidence_strength
                ),
            "unique_images": len(
                {
                    x["image_index"]
                    for x in records
                }
            ),
        }

    return result


# ============================================================
# BIM BASELINE
# ============================================================

def build_bim_baseline(
    objects: List[Dict[str, Any]],
) -> Dict[str, Any]:

    class_counts = Counter()
    storey_counts = Counter()
    discipline_counts = Counter()

    class_storey = defaultdict(
        Counter
    )

    class_discipline = defaultdict(
        Counter
    )

    usable = 0
    excluded = 0

    for obj in objects:

        ifc_class = normalize_text(
            obj.get("ifc_class")
        )

        if ifc_class not in ACTIVE_CLASSES:

            excluded += 1

            continue

        usable += 1

        storey = normalize_text(
            obj.get(
                "normalized_storey"
            )
            or obj.get(
                "storey_name"
            )
            or "UNRESOLVED"
        )

        discipline = normalize_text(
            obj.get(
                "discipline"
            )
            or DISCIPLINE_MAP.get(
                ifc_class,
                "OTHER",
            )
        )

        class_counts[
            ifc_class
        ] += 1

        storey_counts[
            storey
        ] += 1

        discipline_counts[
            discipline
        ] += 1

        class_storey[
            ifc_class
        ][storey] += 1

        class_discipline[
            ifc_class
        ][discipline] += 1

    return {
        "total_objects": len(objects),
        "usable_objects": usable,
        "excluded_objects": excluded,
        "class_counts": dict(
            class_counts
        ),
        "storey_counts": dict(
            storey_counts
        ),
        "discipline_counts": dict(
            discipline_counts
        ),
        "class_storey": {
            k: dict(v)
            for k, v in class_storey.items()
        },
        "class_discipline": {
            k: dict(v)
            for k, v in class_discipline.items()
        },
    }


# ============================================================
# CLASS PROGRESS
# ============================================================

def calculate_class_progress(
    baseline: Dict[str, Any],
    evidence: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:

    result = {}

    counts = baseline[
        "class_counts"
    ]

    for ifc_class in ACTIVE_CLASSES:

        expected = int(
            counts.get(
                ifc_class,
                0,
            )
        )

        ev = evidence.get(
            ifc_class,
            {},
        )

        image_count = int(
            ev.get(
                "image_count",
                0,
            )
        )

        evidence_strength = clamp(
            safe_float(
                ev.get(
                    "evidence_strength"
                )
            )
        )

        max_confidence = clamp(
            safe_float(
                ev.get(
                    "max_confidence"
                )
            )
        )

        if expected <= 0:

            completion = 0.0
            confidence = 0.0

        else:

            # Visual evidence is interpreted as
            # probability that elements of the
            # class are physically present.
            #
            # We deliberately cap this estimate
            # because an image classifier alone
            # cannot prove exact quantity.

            presence = evidence_strength

            quantity_factor = clamp(
                image_count / max(
                    expected,
                    1,
                )
            )

            quantity_factor = (
                1.0
                - math.exp(
                    -quantity_factor
                )
            )

            completion = clamp(
                0.70 * presence
                + 0.30 * quantity_factor
            )

            # Conservative confidence.
            confidence = clamp(
                0.55 * max_confidence
                + 0.45 * min(
                    image_count / 10.0,
                    1.0,
                )
            )

        result[ifc_class] = {
            "ifc_class": ifc_class,
            "expected_objects": expected,
            "evidence_images": image_count,
            "max_confidence":
                max_confidence,
            "evidence_strength":
                evidence_strength,
            "completion":
                completion,
            "completion_percent":
                completion * 100.0,
            "confidence":
                confidence,
            "discipline":
                DISCIPLINE_MAP.get(
                    ifc_class,
                    "OTHER",
                ),
        }

    return result


# ============================================================
# DISCIPLINE PROGRESS
# ============================================================

def calculate_discipline_progress(
    baseline: Dict[str, Any],
    class_progress: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:

    grouped = defaultdict(
        list
    )

    for ifc_class, result in class_progress.items():

        discipline = result[
            "discipline"
        ]

        grouped[
            discipline
        ].append(
            result
        )

    output = {}

    for discipline, records in grouped.items():

        total_expected = sum(
            r[
                "expected_objects"
            ]
            for r in records
        )

        if total_expected <= 0:

            completion = 0.0

        else:

            weighted_sum = sum(
                r[
                    "completion"
                ]
                * r[
                    "expected_objects"
                ]
                for r in records
            )

            completion = (
                weighted_sum
                / total_expected
            )

        confidence = (
            sum(
                r[
                    "confidence"
                ]
                for r in records
            )
            / len(records)
            if records
            else 0.0
        )

        output[discipline] = {
            "discipline": discipline,
            "expected_objects":
                total_expected,
            "completion":
                clamp(
                    completion
                ),
            "completion_percent":
                clamp(
                    completion
                ) * 100.0,
            "confidence":
                clamp(
                    confidence
                ),
            "classes": [
                r[
                    "ifc_class"
                ]
                for r in records
            ],
        }

    return output


# ============================================================
# STOREY PROGRESS
# ============================================================

def calculate_storey_progress(
    objects: List[Dict[str, Any]],
    class_progress: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:

    storey_class_counts = defaultdict(
        Counter
    )

    for obj in objects:

        ifc_class = normalize_text(
            obj.get("ifc_class")
        )

        if ifc_class not in ACTIVE_CLASSES:
            continue

        storey = normalize_text(
            obj.get(
                "normalized_storey"
            )
            or obj.get(
                "storey_name"
            )
            or "UNRESOLVED"
        )

        storey_class_counts[
            storey
        ][
            ifc_class
        ] += 1

    result = {}

    for storey, class_counts in storey_class_counts.items():

        expected = sum(
            class_counts.values()
        )

        if expected <= 0:
            continue

        weighted_completion = 0.0
        weighted_confidence = 0.0

        for ifc_class, count in class_counts.items():

            cp = class_progress.get(
                ifc_class
            )

            if cp is None:
                continue

            weighted_completion += (
                cp[
                    "completion"
                ]
                * count
            )

            weighted_confidence += (
                cp[
                    "confidence"
                ]
                * count
            )

        completion = (
            weighted_completion
            / expected
        )

        confidence = (
            weighted_confidence
            / expected
        )

        result[storey] = {
            "storey": storey,
            "expected_objects":
                expected,
            "completion":
                clamp(
                    completion
                ),
            "completion_percent":
                clamp(
                    completion
                ) * 100.0,
            "confidence":
                clamp(
                    confidence
                ),
            "class_count":
                len(
                    class_counts
                ),
        }

    return result


# ============================================================
# OVERALL PROJECT PROGRESS
# ============================================================

def calculate_project_progress(
    baseline: Dict[str, Any],
    class_progress: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:

    total_expected = 0
    weighted_completion = 0.0
    weighted_confidence = 0.0

    for result in class_progress.values():

        expected = int(
            result[
                "expected_objects"
            ]
        )

        if expected <= 0:
            continue

        total_expected += expected

        weighted_completion += (
            result[
                "completion"
            ]
            * expected
        )

        weighted_confidence += (
            result[
                "confidence"
            ]
            * expected
        )

    if total_expected <= 0:

        completion = 0.0
        confidence = 0.0

    else:

        completion = (
            weighted_completion
            / total_expected
        )

        confidence = (
            weighted_confidence
            / total_expected
        )

    return {
        "completion":
            clamp(
                completion
            ),
        "completion_percent":
            clamp(
                completion
            ) * 100.0,
        "confidence":
            clamp(
                confidence
            ),
        "expected_objects":
            total_expected,
    }


# ============================================================
# VALIDATION
# ============================================================

def validate_progress(
    project: Dict[str, Any],
    class_progress: Dict[str, Dict[str, Any]],
    discipline_progress: Dict[str, Dict[str, Any]],
    storey_progress: Dict[str, Dict[str, Any]],
) -> None:

    def check(
        value: Any,
        name: str,
    ) -> None:

        if isinstance(
            value,
            (int, float),
        ):

            if not math.isfinite(
                float(value)
            ):

                raise RuntimeError(
                    f"{name} is not finite."
                )

            if (
                value < 0.0
                or value > 1.0
            ):

                raise RuntimeError(
                    f"{name} outside [0,1]: "
                    f"{value}"
                )

    check(
        project[
            "completion"
        ],
        "project completion",
    )

    check(
        project[
            "confidence"
        ],
        "project confidence",
    )

    for result in class_progress.values():

        check(
            result[
                "completion"
            ],
            "class completion",
        )

        check(
            result[
                "confidence"
            ],
            "class confidence",
        )

    for result in discipline_progress.values():

        check(
            result[
                "completion"
            ],
            "discipline completion",
        )

    for result in storey_progress.values():

        check(
            result[
                "completion"
            ],
            "storey completion",
        )


# ============================================================
# MAIN FUSION
# ============================================================

def run_fusion() -> Tuple[
    Dict[str, Any],
    Dict[str, Any],
]:

    print("=" * 70)
    print(
        "NIRMAN BIM + SITE EVIDENCE PROGRESS FUSION"
    )
    print("=" * 70)

    print()
    print("Fusion version:")
    print(f"  {VERSION}")

    print()
    print("BIM input:")
    print(f"  {BIM_INPUT}")

    print()
    print("Site evidence input:")
    print(f"  {SITE_INPUT}")

    # --------------------------------------------------------
    # BIM
    # --------------------------------------------------------

    print()
    print("Loading normalized BIM inventory...")

    bim = load_json(
        BIM_INPUT
    )

    objects = get_bim_objects(
        bim
    )

    print(
        f"✓ BIM records loaded: {len(objects):,}"
    )

    # --------------------------------------------------------
    # SITE
    # --------------------------------------------------------

    print()
    print("Loading site evidence...")

    site = load_json(
        SITE_INPUT
    )

    image_count = int(
        site.get(
            "image_count",
            len(
                site.get(
                    "images",
                    [],
                )
            ),
        )
    )

    processed_images = int(
        site.get(
            "processed_images",
            0,
        )
    )

    failed_images = int(
        site.get(
            "failed_images",
            0,
        )
    )

    print(
        f"✓ Site images: {image_count:,}"
    )

    print(
        f"✓ Processed: {processed_images:,}"
    )

    print(
        f"✓ Failed: {failed_images:,}"
    )

    # --------------------------------------------------------
    # OBSERVATIONS
    # --------------------------------------------------------

    print()
    print(
        "Converting image predictions into "
        "image/class observations..."
    )

    observations = load_site_observations(
        site
    )

    unique_pairs = len(
        {
            (
                obs[
                    "image_index"
                ],
                obs[
                    "ifc_class"
                ],
            )
            for obs in observations
        }
    )

    print(
        f"✓ Unique image/class observations: "
        f"{unique_pairs:,}"
    )

    print(
        f"✓ Usable observations: "
        f"{len(observations):,}"
    )

    # --------------------------------------------------------
    # EVIDENCE
    # --------------------------------------------------------

    print()
    print(
        "Aggregating class evidence..."
    )

    class_evidence = (
        aggregate_class_evidence(
            observations
        )
    )

    print(
        f"✓ Classes evaluated: "
        f"{len(class_evidence)}"
    )

    # --------------------------------------------------------
    # BIM BASELINE
    # --------------------------------------------------------

    print()
    print(
        "Building BIM baseline indexes..."
    )

    baseline = build_bim_baseline(
        objects
    )

    print(
        "✓ BIM baseline indexes built"
    )

    # --------------------------------------------------------
    # CLASS PROGRESS
    # --------------------------------------------------------

    print()
    print(
        "Calculating IFC class progress..."
    )

    class_progress = (
        calculate_class_progress(
            baseline,
            class_evidence,
        )
    )

    print(
        "✓ Classes evaluated: "
        f"{len(class_progress)}"
    )

    # --------------------------------------------------------
    # DISCIPLINE
    # --------------------------------------------------------

    print()
    print(
        "Calculating discipline progress..."
    )

    discipline_progress = (
        calculate_discipline_progress(
            baseline,
            class_progress,
        )
    )

    print(
        f"✓ Disciplines evaluated: "
        f"{len(discipline_progress)}"
    )

    # --------------------------------------------------------
    # STOREYS
    # --------------------------------------------------------

    print()
    print(
        "Calculating storey progress..."
    )

    storey_progress = (
        calculate_storey_progress(
            objects,
            class_progress,
        )
    )

    print(
        f"✓ Storeys evaluated: "
        f"{len(storey_progress)}"
    )

    # --------------------------------------------------------
    # PROJECT
    # --------------------------------------------------------

    print()
    print(
        "Calculating project progress..."
    )

    project_progress = (
        calculate_project_progress(
            baseline,
            class_progress,
        )
    )

    print(
        "✓ Project progress calculated"
    )

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    print()
    print(
        "Validating fused progress..."
    )

    validate_progress(
        project_progress,
        class_progress,
        discipline_progress,
        storey_progress,
    )

    print(
        "✓ Validation passed"
    )

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    progress_report = {

        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "project_root":
            str(PROJECT_ROOT),

        "method":
            "BIM baseline + confidence-weighted "
            "site visual evidence",

        "project":
            project_progress,

        "bim_baseline":
            baseline,

        "site_evidence": {
            "image_count":
                image_count,
            "processed_images":
                processed_images,
            "failed_images":
                failed_images,
            "usable_observations":
                len(observations),
            "unique_image_class_observations":
                unique_pairs,
        },

        "classes":
            class_progress,

        "disciplines":
            discipline_progress,

        "storeys":
            storey_progress,
    }

    progress_evidence = {

        "nirman_version":
            VERSION,

        "generated_at":
            now_iso(),

        "observation_count":
            len(observations),

        "unique_image_class_observations":
            unique_pairs,

        "class_evidence":
            class_evidence,

        "observations":
            observations,
    }

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    print()
    print(
        "Writing progress report..."
    )

    save_json(
        PROGRESS_OUTPUT,
        progress_report,
    )

    save_json(
        EVIDENCE_OUTPUT,
        progress_evidence,
    )

    print(
        f"✓ {PROGRESS_OUTPUT}"
    )

    print(
        f"✓ {EVIDENCE_OUTPUT}"
    )

    return (
        progress_report,
        progress_evidence,
    )


# ============================================================
# DISPLAY
# ============================================================

def display_results(
    report: Dict[str, Any],
) -> None:

    project = report[
        "project"
    ]

    print()
    print("=" * 70)
    print(
        "NIRMAN PROGRESS FUSION COMPLETE"
    )
    print("=" * 70)

    print()
    print(
        "PROJECT PROGRESS"
    )

    print(
        f"  Completion: "
        f"{project['completion_percent']:.2f}%"
    )

    print(
        f"  Confidence: "
        f"{project['confidence']:.4f}"
    )

    print()
    print(
        "BIM BASELINE"
    )

    baseline = report[
        "bim_baseline"
    ]

    print(
        f"  Total objects: "
        f"{baseline['total_objects']:,}"
    )

    print(
        f"  Usable objects: "
        f"{baseline['usable_objects']:,}"
    )

    print(
        f"  Excluded objects: "
        f"{baseline['excluded_objects']:,}"
    )

    print()
    print(
        "SITE EVIDENCE"
    )

    site = report[
        "site_evidence"
    ]

    print(
        f"  Images: "
        f"{site['image_count']:,}"
    )

    print(
        f"  Processed: "
        f"{site['processed_images']:,}"
    )

    print(
        f"  Failed: "
        f"{site['failed_images']:,}"
    )

    print(
        f"  Usable observations: "
        f"{site['usable_observations']:,}"
    )

    # --------------------------------------------------------
    # STOREYS
    # --------------------------------------------------------

    print()
    print(
        "TOP STOREYS"
    )

    storeys = list(
        report[
            "storeys"
        ].values()
    )

    storeys.sort(
        key=lambda x: (
            x.get(
                "completion",
                0.0
            )
        ),
        reverse=True,
    )

    for item in storeys[:10]:

        print(
            f"  "
            f"{item['storey']:<25}"
            f"{item['completion_percent']:>7.2f}%"
        )

    # --------------------------------------------------------
    # DISCIPLINES
    # --------------------------------------------------------

    print()
    print(
        "DISCIPLINES"
    )

    disciplines = list(
        report[
            "disciplines"
        ].values()
    )

    disciplines.sort(
        key=lambda x: (
            x.get(
                "completion",
                0.0
            )
        ),
        reverse=True,
    )

    for item in disciplines:

        print(
            f"  "
            f"{item['discipline']:<20}"
            f"{item['completion_percent']:>7.2f}%"
            f"  confidence="
            f"{item['confidence']:.3f}"
        )

    # --------------------------------------------------------
    # CLASSES
    # --------------------------------------------------------

    print()
    print(
        "IFC CLASS PROGRESS"
    )

    classes = list(
        report[
            "classes"
        ].values()
    )

    classes.sort(
        key=lambda x: (
            x.get(
                "completion",
                0.0
            )
        ),
        reverse=True,
    )

    for item in classes:

        print(
            f"  "
            f"{item['ifc_class']:<35}"
            f"{item['completion_percent']:>7.2f}%"
        )

    print()
    print(
        "=" * 70
    )


# ============================================================
# TESTS
# ============================================================

def run_tests() -> None:

    print()
    print(
        "Running progress fusion tests..."
    )

    # Basic clamp
    assert clamp(
        -1
    ) == 0.0

    assert clamp(
        2
    ) == 1.0

    # Observation conversion
    fake_site = {

        "images": [

            {
                "image": "test.jpg",

                "image_path":
                    "test.jpg",

                "predictions": [

                    {
                        "ifc_class":
                            "IfcPipeFitting",

                        "confidence":
                            0.8,
                    },

                    {
                        "ifc_class":
                            "IfcValve",

                        "confidence":
                            0.2,
                    },

                ],

                "top_class":
                    "IfcPipeFitting",

                "classification_confidence":
                    0.8,

                "evidence_score":
                    0.8,
            }
        ]
    }

    observations = (
        load_site_observations(
            fake_site
        )
    )

    assert len(
        observations
    ) == 2

    assert (
        observations[0][
            "ifc_class"
        ]
        == "IfcPipeFitting"
    )

    evidence = (
        aggregate_class_evidence(
            observations
        )
    )

    assert (
        evidence[
            "IfcPipeFitting"
        ][
            "image_count"
        ]
        == 1
    )

    print(
        "✓ Progress fusion tests passed"
    )


# ============================================================
# ENTRY POINT
# ============================================================

def run() -> None:

    run_tests()

    report, _ = run_fusion()

    display_results(
        report
    )


if __name__ == "__main__":

    run()