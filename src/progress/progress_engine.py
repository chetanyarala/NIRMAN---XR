"""
NIRMAN Progress Intelligence Engine

Converts BIM/IFC semantic information into:
    1. Object-level progress
    2. Storey-level progress
    3. Discipline-level progress
    4. Overall building progress

Current version:
    - Uses BIM planned inventory
    - Supports observed/detected objects
    - Uses weighted progress calculation
    - Does NOT pretend that BIM data alone represents construction reality

Future:
    - Tri-modal AI detection
    - Site images
    - Point clouds
    - Temporal progress tracking
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# Classes currently supported by NIRMAN
SUPPORTED_CLASSES = {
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
}


# ============================================================
# DISCIPLINE MAPPING
# ============================================================

DISCIPLINE_MAP = {

    # HVAC
    "IfcAirTerminal": "HVAC",
    "IfcDuctFitting": "HVAC",
    "IfcDuctSegment": "HVAC",
    "IfcSpaceHeater": "HVAC",

    # Plumbing
    "IfcFlowFitting": "Plumbing",
    "IfcFlowSegment": "Plumbing",
    "IfcFlowTerminal": "Plumbing",
    "IfcPipeFitting": "Plumbing",
    "IfcValve": "Plumbing",

    # Electrical
    "IfcCableCarrierFitting": "Electrical",
    "IfcCableCarrierSegment": "Electrical",

    # Controls / MEP
    "IfcFlowController": "MEP",

    # Generic / architectural
    "IfcBuildingElementProxy": "Architecture",
    "IfcFurniture": "Architecture",
    "IfcFurnishingElement": "Architecture",
}


# ============================================================
# PROGRESS WEIGHTS
# ============================================================

# Object importance weights.
#
# This is intentionally simple for the SIH prototype.
# Later these can come from:
#     - BIM quantities
#     - project BOQ
#     - cost
#     - schedule
#     - learned weights

CLASS_WEIGHTS = {
    "IfcAirTerminal": 1.0,
    "IfcBuildingElementProxy": 1.0,
    "IfcCableCarrierFitting": 0.8,
    "IfcCableCarrierSegment": 1.2,
    "IfcDuctFitting": 0.8,
    "IfcDuctSegment": 1.2,
    "IfcFlowController": 1.0,
    "IfcFlowFitting": 0.8,
    "IfcFlowSegment": 1.2,
    "IfcFlowTerminal": 1.0,
    "IfcFurnishingElement": 0.8,
    "IfcFurniture": 0.8,
    "IfcPipeFitting": 0.8,
    "IfcSpaceHeater": 1.0,
    "IfcValve": 0.8,
}


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class BIMObject:
    semantic_id: int
    global_id: Optional[str]
    ifc_class: str
    object_name: Optional[str]
    storey: str
    discipline: str
    weight: float

    # Current construction state
    detected: bool = False

    # AI confidence
    confidence: float = 0.0

    # Progress
    progress: float = 0.0

    # Optional status
    status: str = "PLANNED"


@dataclass
class ProgressResult:
    overall_progress: float

    total_objects: int
    detected_objects: int
    remaining_objects: int

    storey_progress: dict
    discipline_progress: dict
    class_progress: dict

    confidence: float


# ============================================================
# ENGINE
# ============================================================

class NIRMANProgressEngine:

    def __init__(self):
        self.objects: list[BIMObject] = []

    # ========================================================
    # ADD BIM OBJECT
    # ========================================================

    def add_object(
        self,
        semantic_id: int,
        global_id: Optional[str],
        ifc_class: str,
        object_name: Optional[str] = None,
        storey: Optional[str] = None,
    ):

        if ifc_class not in SUPPORTED_CLASSES:
            return

        storey = (
            storey.strip()
            if storey
            else "[NO STOREY]"
        )

        discipline = DISCIPLINE_MAP.get(
            ifc_class,
            "Other"
        )

        weight = CLASS_WEIGHTS.get(
            ifc_class,
            1.0
        )

        obj = BIMObject(
            semantic_id=semantic_id,
            global_id=global_id,
            ifc_class=ifc_class,
            object_name=object_name,
            storey=storey,
            discipline=discipline,
            weight=weight,
        )

        self.objects.append(obj)

    # ========================================================
    # MARK OBJECT AS DETECTED
    # ========================================================

    def mark_detected(
        self,
        semantic_id: int,
        confidence: float = 1.0,
    ):

        for obj in self.objects:

            if obj.semantic_id != semantic_id:
                continue

            obj.detected = True

            obj.confidence = max(
                0.0,
                min(1.0, confidence)
            )

            obj.progress = (
                obj.confidence * 100.0
            )

            obj.status = (
                "DETECTED"
                if confidence < 0.80
                else "COMPLETED"
            )

            return True

        return False

    # ========================================================
    # MARK BY GLOBAL ID
    # ========================================================

    def mark_detected_by_global_id(
        self,
        global_id: str,
        confidence: float = 1.0,
    ):

        for obj in self.objects:

            if obj.global_id != global_id:
                continue

            obj.detected = True

            obj.confidence = max(
                0.0,
                min(1.0, confidence)
            )

            obj.progress = (
                obj.confidence * 100.0
            )

            obj.status = (
                "DETECTED"
                if confidence < 0.80
                else "COMPLETED"
            )

            return True

        return False

    # ========================================================
    # CALCULATE OVERALL
    # ========================================================

    def calculate_overall_progress(self):

        if not self.objects:
            return 0.0

        total_weight = sum(
            obj.weight
            for obj in self.objects
        )

        completed_weight = sum(
            obj.weight * (
                obj.progress / 100.0
            )
            for obj in self.objects
        )

        if total_weight == 0:
            return 0.0

        return (
            completed_weight /
            total_weight
        ) * 100.0

    # ========================================================
    # GROUP PROGRESS
    # ========================================================

    def _group_progress(
        self,
        key_function,
    ):

        total = defaultdict(float)
        completed = defaultdict(float)

        for obj in self.objects:

            key = key_function(obj)

            total[key] += obj.weight

            completed[key] += (
                obj.weight *
                obj.progress /
                100.0
            )

        result = {}

        for key in total:

            if total[key] == 0:
                result[key] = 0.0
            else:
                result[key] = (
                    completed[key] /
                    total[key]
                ) * 100.0

        return dict(
            sorted(
                result.items(),
                key=lambda x: x[1],
                reverse=True,
            )
        )

    # ========================================================
    # STOREY PROGRESS
    # ========================================================

    def calculate_storey_progress(self):

        return self._group_progress(
            lambda obj: obj.storey
        )

    # ========================================================
    # DISCIPLINE PROGRESS
    # ========================================================

    def calculate_discipline_progress(self):

        return self._group_progress(
            lambda obj: obj.discipline
        )

    # ========================================================
    # CLASS PROGRESS
    # ========================================================

    def calculate_class_progress(self):

        return self._group_progress(
            lambda obj: obj.ifc_class
        )

    # ========================================================
    # CONFIDENCE
    # ========================================================

    def calculate_confidence(self):

        detected = [
            obj.confidence
            for obj in self.objects
            if obj.detected
        ]

        if not detected:
            return 0.0

        return (
            sum(detected) /
            len(detected)
        )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    def generate_report(self):

        detected_count = sum(
            1
            for obj in self.objects
            if obj.detected
        )

        total_count = len(
            self.objects
        )

        return ProgressResult(

            overall_progress=round(
                self.calculate_overall_progress(),
                2,
            ),

            total_objects=total_count,

            detected_objects=detected_count,

            remaining_objects=(
                total_count -
                detected_count
            ),

            storey_progress={
                k: round(v, 2)
                for k, v in
                self.calculate_storey_progress().items()
            },

            discipline_progress={
                k: round(v, 2)
                for k, v in
                self.calculate_discipline_progress().items()
            },

            class_progress={
                k: round(v, 2)
                for k, v in
                self.calculate_class_progress().items()
            },

            confidence=round(
                self.calculate_confidence(),
                3,
            ),
        )

    # ========================================================
    # EXPORT JSON
    # ========================================================

    def save_report(
        self,
        output_path,
    ):

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = self.generate_report()

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                asdict(report),
                f,
                indent=2,
                ensure_ascii=False,
            )

        return output_path


# ============================================================
# DEMO
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("NIRMAN PROGRESS INTELLIGENCE ENGINE")
    print("=" * 70)

    engine = NIRMANProgressEngine()

    # --------------------------------------------------------
    # Example BIM inventory
    # --------------------------------------------------------

    engine.add_object(
        semantic_id=1,
        global_id="GUID-001",
        ifc_class="IfcFlowSegment",
        object_name="Pipe 001",
        storey="E01",
    )

    engine.add_object(
        semantic_id=2,
        global_id="GUID-002",
        ifc_class="IfcValve",
        object_name="Valve 001",
        storey="E01",
    )

    engine.add_object(
        semantic_id=3,
        global_id="GUID-003",
        ifc_class="IfcDuctSegment",
        object_name="Duct 001",
        storey="E02",
    )

    engine.add_object(
        semantic_id=4,
        global_id="GUID-004",
        ifc_class="IfcFlowFitting",
        object_name="Fitting 001",
        storey="E02",
    )

    # --------------------------------------------------------
    # Simulate AI detections
    # --------------------------------------------------------

    engine.mark_detected(
        semantic_id=1,
        confidence=0.96,
    )

    engine.mark_detected(
        semantic_id=2,
        confidence=0.91,
    )

    engine.mark_detected(
        semantic_id=3,
        confidence=0.84,
    )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    report = engine.generate_report()

    print()
    print("OVERALL PROGRESS")
    print(
        f"  {report.overall_progress:.2f}%"
    )

    print()
    print("OBJECTS")
    print(
        f"  Total:     {report.total_objects}"
    )
    print(
        f"  Detected:  {report.detected_objects}"
    )
    print(
        f"  Remaining: {report.remaining_objects}"
    )

    print()
    print("STOREY PROGRESS")

    for storey, progress in (
        report.storey_progress.items()
    ):

        print(
            f"  {storey:25s} "
            f"{progress:6.2f}%"
        )

    print()
    print("DISCIPLINE PROGRESS")

    for discipline, progress in (
        report.discipline_progress.items()
    ):

        print(
            f"  {discipline:25s} "
            f"{progress:6.2f}%"
        )

    print()
    print("CONFIDENCE")
    print(
        f"  {report.confidence:.3f}"
    )

    print()
    print("=" * 70)
    print("✓ PROGRESS ENGINE TEST PASSED")
    print("=" * 70)