"""Evidence-first project ingestion. Never infer completion from an arbitrary upload."""
from __future__ import annotations

import asyncio, csv, json, math, traceback
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEDULE_EXTENSIONS = {".json", ".csv", ".xlsx", ".xls"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

async def update_status(project_id: str, status: str, stage: str, progress: int, message: str) -> None:
    project_dir = PROJECT_ROOT / "data" / "projects" / project_id
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "pipeline_status.json").write_text(json.dumps({"project_id": project_id, "status": status, "stage": stage, "progress": progress, "message": message}, indent=2), encoding="utf-8")
    await asyncio.sleep(.05)

def _number(value: Any) -> Optional[float]:
    if value in (None, ""): return None
    try: return float(value)
    except (TypeError, ValueError): return None

def _first(row: Dict[str, Any], *keys: str) -> Any:
    normalized = {str(k).strip().lower(): v for k, v in row.items()}
    return next((normalized.get(k.lower()) for k in keys if normalized.get(k.lower()) not in (None, "")), None)

def _normalise_task(row: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    task_id = _first(row, "task_id", "task id", "id", "activity_id", "activity id")
    name = _first(row, "name", "task_name", "task name", "activity_name", "activity name")
    if not task_id and not name: return None
    actual = _number(_first(row, "actual_progress_percent", "actual progress percent", "actual_progress", "actual progress", "percent_complete", "% complete", "progress"))
    raw_weight = _number(_first(row, "weight", "quantity", "budget_weight", "budget weight"))
    validation_errors = []
    if actual is not None and (not math.isfinite(actual) or not 0 <= actual <= 100):
        validation_errors.append("actual progress must be a finite number between 0 and 100")
        actual = None
    if raw_weight is not None and (not math.isfinite(raw_weight) or raw_weight <= 0):
        validation_errors.append("weight must be a positive finite number")
    return {"task_id": str(task_id or f"TASK_{index + 1}"), "task_name": str(name or task_id), "discipline": str(_first(row, "discipline", "trade", "work_package", "work package") or "UNASSIGNED").upper(), "planned_start": _first(row, "planned_start", "planned start", "start_date", "start date"), "planned_end": _first(row, "planned_end", "planned end", "end_date", "end date", "finish_date", "finish date"), "actual_progress": actual, "weight": raw_weight if raw_weight is not None and math.isfinite(raw_weight) and raw_weight > 0 else (None if raw_weight is not None else 1), "validation_errors": validation_errors, "progress_source": "UPLOADED_SCHEDULE"}

def _read_schedule(path: Path) -> tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
    metadata: Dict[str, Any] = {}; errors: List[str] = []; rows: List[Dict[str, Any]] = []
    try:
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(payload, dict):
                metadata = {k: payload[k] for k in ("reference_date", "project_name") if payload.get(k)}
                rows = payload.get("tasks") or payload.get("schedule_tasks") or []
                if not isinstance(rows, list):
                    errors.append("Schedule tasks must be a JSON array.")
                    rows = []
                # Direct JSON discipline/observation records are reported
                # progress, not inferred progress.  Make them traceable
                # pseudo-tasks so they can feed the discipline overview while
                # still remaining ineligible for schedule deviation without
                # planned dates.
                for name, progress in payload.get("discipline_progress", {}).items():
                    if isinstance(progress, dict) and progress.get("completion_percent") is not None:
                        rows.append({"task_id": f"DIRECT_{name}", "task_name": f"Reported {name} progress", "discipline": name, "actual_progress_percent": progress["completion_percent"]})
                for index, observation in enumerate(payload.get("observations", [])):
                    if isinstance(observation, dict) and observation.get("discipline") and observation.get("observed_progress_percent") is not None:
                        rows.append({"task_id": f"OBSERVATION_{index + 1}", "task_name": f"Reported {observation['discipline']} observation", "discipline": observation["discipline"], "actual_progress_percent": observation["observed_progress_percent"]})
            elif isinstance(payload, list): rows = payload
        elif path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as file: rows = list(csv.DictReader(file))
        else:
            import pandas as pd
            rows = pd.read_excel(path).fillna("").to_dict(orient="records")
    except (OSError, ValueError, json.JSONDecodeError, ImportError) as exc: errors.append(f"Could not read schedule {path.name}: {exc}")
    tasks = [task for i, row in enumerate(rows) if isinstance(row, dict) and (task := _normalise_task(row, i))]
    for task in tasks:
        errors.extend(f"{task['task_id']}: {message}" for message in task["validation_errors"])
    return tasks, metadata, errors

def _expected(task: Dict[str, Any], ref: str) -> Optional[float]:
    try:
        start, end, current = date.fromisoformat(str(task["planned_start"])[:10]), date.fromisoformat(str(task["planned_end"])[:10]), date.fromisoformat(ref)
        if end <= start: return None
        return 0 if current <= start else 100 if current >= end else round((current-start).days * 100 / (end-start).days, 2)
    except (TypeError, ValueError): return None

def _ifc_discipline(name: str) -> str:
    name = name.lower()
    if any(x in name for x in ("pipe", "duct", "flow", "valve", "sanitary")): return "MEP"
    if any(x in name for x in ("beam", "column", "slab", "footing", "pile", "member")): return "STRUCTURAL"
    return "ARCHITECTURAL"

def _read_ifc(path: Path) -> tuple[Dict[str, Any], List[str]]:
    try:
        import ifcopenshell
        classes, disciplines = defaultdict(int), defaultdict(int)
        for entity in ifcopenshell.open(str(path)).by_type("IfcProduct"):
            if getattr(entity, "Representation", None):
                name = entity.is_a(); classes[name] += 1; disciplines[_ifc_discipline(name)] += 1
        return {"status": "PARSED", "file": path.name, "element_count": sum(classes.values()), "classes": dict(sorted(classes.items())), "disciplines": dict(sorted(disciplines.items()))}, []
    except ImportError: return {"status": "UNAVAILABLE", "file": path.name}, ["IFC parser is not installed in this environment."]
    except Exception as exc: return {"status": "FAILED", "file": path.name}, [f"Could not parse IFC {path.name}: {exc}"]

def _read_image(path: Path) -> tuple[Dict[str, Any], List[str]]:
    try:
        from PIL import Image
        with Image.open(path) as image: return {"file": path.name, "format": image.format, "width": image.width, "height": image.height, "status": "QUEUED_FOR_VISUAL_ANALYSIS"}, []
    except ImportError:
        # Images are still valid visual evidence when optional metadata support
        # is unavailable; no vision inference is attempted here.
        return {"file": path.name, "status": "QUEUED_FOR_VISUAL_ANALYSIS"}, ["Pillow is unavailable, so image dimensions were not extracted."]
    except Exception as exc: return {"file": path.name, "status": "FAILED"}, [f"Could not inspect image {path.name}: {exc}"]

def _save(project_dir: Path, reports: Dict[str, Dict[str, Any]]) -> None:
    for name, report in reports.items(): (project_dir / name).write_text(json.dumps(report, indent=2), encoding="utf-8")

def build_evidence_reports(project_id: str, project_dir: Path) -> None:
    upload_dir = PROJECT_ROOT / "data" / "raw" / "uploads" / project_id
    paths = sorted(p for p in upload_dir.iterdir() if p.is_file()); tasks: List[Dict[str, Any]] = []; metadata: Dict[str, Any] = {}; errors: List[str] = []; ifcs: List[Dict[str, Any]] = []; images: List[Dict[str, Any]] = []; unsupported: List[str] = []
    for path in paths:
        if path.suffix.lower() in SCHEDULE_EXTENSIONS:
            file_tasks, meta, err = _read_schedule(path); tasks += file_tasks; metadata = {**meta, **metadata}; errors += err
        elif path.suffix.lower() == ".ifc": report, err = _read_ifc(path); ifcs.append(report); errors += err
        elif path.suffix.lower() in IMAGE_EXTENSIONS: report, err = _read_image(path); images.append(report); errors += err
        else: unsupported.append(path.name)
    unique_tasks: List[Dict[str, Any]] = []
    seen_task_ids = set()
    for task in tasks:
        if task["task_id"] in seen_task_ids:
            errors.append(f"Duplicate task ID ignored: {task['task_id']}")
            continue
        seen_task_ids.add(task["task_id"])
        unique_tasks.append(task)
    tasks = unique_tasks
    reference_date = str(metadata.get("reference_date") or date.today().isoformat())[:10]
    try:
        date.fromisoformat(reference_date)
    except ValueError:
        errors.append(f"Invalid reference_date '{reference_date}'; using today's date.")
        reference_date = date.today().isoformat()
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        task["expected_progress"] = _expected(task, reference_date); task["schedule_deviation"] = round(task["actual_progress"] - task["expected_progress"], 2) if task["actual_progress"] is not None and task["expected_progress"] is not None else None
        task["status"] = "INSUFFICIENT_EVIDENCE" if task["schedule_deviation"] is None else "DELAYED" if task["schedule_deviation"] < -20 else "AT_RISK" if task["schedule_deviation"] < -5 else "AHEAD" if task["schedule_deviation"] > 5 else "ON_TRACK"; task["progress_confidence"] = .9 if task["actual_progress"] is not None else 0; groups[task["discipline"]].append(task)
    disciplines: Dict[str, Dict[str, Any]] = {}
    for name, values in groups.items():
        actual = [v for v in values if v["actual_progress"] is not None and v["weight"] is not None]
        if actual:
            weight = sum(v["weight"] for v in actual); disciplines[name] = {"completion_percent": round(sum(v["actual_progress"] * v["weight"] for v in actual) / weight, 2), "confidence": .9, "evidence_status": "REPORTED_BY_SCHEDULE", "object_count": len(actual)}
        else: disciplines[name] = {"completion_percent": None, "confidence": 0, "evidence_status": "INSUFFICIENT_EVIDENCE", "object_count": len(values)}
    for report in ifcs:
        for name, count in report.get("disciplines", {}).items(): disciplines.setdefault(name, {"completion_percent": None, "confidence": 0, "evidence_status": "BIM_BASELINE_ONLY", "object_count": count})
    actual_tasks = [t for t in tasks if t["actual_progress"] is not None and t["weight"] is not None]; weight = sum(t["weight"] for t in actual_tasks); progress = round(sum(t["actual_progress"] * t["weight"] for t in actual_tasks) / weight, 2) if weight else None
    deviations = [t for t in tasks if t["schedule_deviation"] is not None]; bottleneck = min(deviations, key=lambda t: t["schedule_deviation"], default=None)
    missing = ([] if ifcs else ["an IFC model for BIM baseline"]) + ([] if images else ["site images for visual evidence"]) + ([] if actual_tasks else ["actual-progress values in the schedule/progress file"]) + (["registered BIM-to-image vision inference before images can affect progress"] if ifcs and images else [])
    evidence = {"status": "READY_FOR_MULTIMODAL_INFERENCE" if ifcs and images and actual_tasks else "INSUFFICIENT_EVIDENCE", "ifc": ifcs, "images": images, "schedule_task_count": len(tasks), "tasks_with_actual_progress": len(actual_tasks), "missing_for_progress": missing, "errors": errors, "unsupported_files": unsupported}
    recommendation = f"Prioritize {bottleneck['task_name']} to address its {abs(bottleneck['schedule_deviation']):.1f}% schedule gap." if bottleneck else "No recovery recommendation can be made until dated planned and actual task progress are supplied."
    health = "INSUFFICIENT_EVIDENCE" if progress is None else "CRITICAL" if bottleneck and bottleneck["schedule_deviation"] < -20 else "AT_RISK" if bottleneck and bottleneck["schedule_deviation"] < -5 else "REPORTED_PROGRESS"
    dashboard = {"nirman_version": "NIRMAN-EVIDENCE-FIRST-2.0", "project": {"name": metadata.get("project_name", f"Project {project_id}")}, "reference_date": reference_date, "project_health": {"status": health, "completion_percent": progress, "confidence": .9 if progress is not None else 0, "evidence_coverage": len(actual_tasks)/len(tasks) if tasks else 0}, "project_progress": progress, "progress_confidence": .9 if progress is not None else 0, "evidence_coverage": len(actual_tasks)/len(tasks) if tasks else 0, "discipline_progress": disciplines, "primary_bottleneck": bottleneck, "evidence": evidence}
    recovery_tasks = [{**t, "priority": {"severity": "CRITICAL" if t["schedule_deviation"] < -20 else "HIGH" if t["schedule_deviation"] < -5 else "MONITOR"}} for t in sorted(deviations, key=lambda t: t["schedule_deviation"])]
    reports = {"nirman_dashboard_state.json": dashboard, "nirman_schedule_intelligence_report.json": {"reference_date": reference_date, "current_progress": progress, "project_progress": progress, "task_count": len(tasks), "tasks": tasks, "dependencies": [], "recommendations": [recommendation], "evidence_status": evidence["status"]}, "nirman_recovery_intelligence_report.json": {"reference_date": reference_date, "global_strategy": {"strategy": recommendation, "evidence_status": evidence["status"]}, "tasks": recovery_tasks}, "nirman_constrained_optimization_report.json": {"available_recovery_crews": None, "global_strategy": {"allocated_crews": None, "evidence_status": "INSUFFICIENT_EVIDENCE"}, "tasks": recovery_tasks}, "nirman_decision_report.json": {"reference_date": reference_date, "project_progress": progress, "recommended_scenario": {"description": recommendation}, "why_this_decision": ["Recommendations use uploaded task actual-progress and dated plan values only." if bottleneck else "Insufficient evidence: no calculated schedule deviation is available."], "recommended_actions": [recommendation], "evidence_status": evidence["status"]}}
    _save(project_dir, reports)
    manifest = {"project_id": project_id, "generated_at": datetime.now(timezone.utc).isoformat(), "file_count": len(paths), "files": [{"name": p.name, "extension": p.suffix.lower() or "unknown", "size_bytes": p.stat().st_size} for p in paths], "notice": "Progress is reported only from explicit actual-progress evidence; IFC and image files alone do not produce completion values.", "evidence": evidence}
    (project_dir / "upload_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

async def process_project_async(project_id: str) -> None:
    try:
        await update_status(project_id, "processing", "uploaded", 10, "Files received; classifying evidence")
        project_dir = PROJECT_ROOT / "data" / "projects" / project_id; project_dir.mkdir(parents=True, exist_ok=True)
        await update_status(project_id, "processing", "ingestion", 45, "Extracting schedule, BIM, and image evidence")
        build_evidence_reports(project_id, project_dir)
        await update_status(project_id, "completed", "completed", 100, "Evidence report generated; unavailable measures are marked explicitly")
    except Exception as exc:
        traceback.print_exc(); await update_status(project_id, "failed", "error", 0, f"Pipeline failed: {exc}")

def get_pipeline_status(project_id: str) -> Dict[str, Any]:
    status_path = PROJECT_ROOT / "data" / "projects" / project_id / "pipeline_status.json"
    return json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {"project_id": project_id, "status": "idle", "message": "No processing has started for this project"}
