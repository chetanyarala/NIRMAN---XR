from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, BackgroundTasks, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from src.pipeline.project_pipeline import process_project_async, get_pipeline_status, update_status


PROJECT_ROOT = Path(__file__).resolve().parents[2]

STATE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_dashboard_state.json"
)

DECISION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_decision_report.json"
)

SCHEDULE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_schedule_intelligence_report.json"
)

RECOVERY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_recovery_intelligence_report.json"
)

RESOURCE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_constrained_optimization_report.json"
)

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "progress"
    / "nirman_scenario_simulation_report.json"
)

PROJECT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
ALLOWED_EXTENSIONS = {".ifc", ".jpg", ".jpeg", ".png", ".json", ".csv", ".xlsx", ".xls"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024


def validate_project_id(project_id: str | None) -> str:
    if not project_id or not PROJECT_ID_PATTERN.fullmatch(project_id):
        raise HTTPException(status_code=400, detail="Project ID must contain 1-64 letters, numbers, underscores, or hyphens.")
    return project_id


def get_project_path(project_id: str | None, default_path: Path) -> Path:
    safe_id = validate_project_id(project_id)
    return PROJECT_ROOT / "data" / "projects" / safe_id / default_path.name


app = FastAPI(
    title="NIRMAN Construction Intelligence API",
    version="1.0.0",
    description=(
        "API layer for NIRMAN construction progress, "
        "schedule, recovery, resource optimization "
        "and explainable decision intelligence."
    ),
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Report not found: {path.name}",
        )
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid JSON in {path.name}: {exc}",
        )


def load_project_manifest(project_id: str | None) -> Dict[str, Any]:
    safe_id = validate_project_id(project_id)
    manifest_path = PROJECT_ROOT / "data" / "projects" / safe_id / "upload_manifest.json"
    if not manifest_path.exists():
        return {}
    with manifest_path.open("r", encoding="utf-8") as file:
        return json.load(file)


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "name": "NIRMAN",
        "service": "Construction Intelligence API",
        "version": "1.0.0",
        "status": "ONLINE",
    }


@app.get("/health")
def health() -> Dict[str, Any]:

    files = {
        "dashboard_state": STATE_PATH,
        "decision": DECISION_PATH,
        "schedule": SCHEDULE_PATH,
        "recovery": RECOVERY_PATH,
        "resource_optimization": RESOURCE_PATH,
        "scenario_simulation": SCENARIO_PATH,
    }

    status = {
        name: path.exists()
        for name, path in files.items()
    }

    return {
        "status": "HEALTHY"
        if all(status.values())
        else "PARTIAL",
        "reports": status,
    }


@app.get("/projects")
def list_projects() -> Dict[str, Any]:
    projects_dir = PROJECT_ROOT / "data" / "projects"
    if not projects_dir.exists():
        return {"projects": []}
    return {
        "projects": [
            {"id": p.name, "created_at": p.stat().st_mtime}
            for p in sorted(projects_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
            if p.is_dir()
        ]
    }


@app.get("/dashboard")
def dashboard(projectId: str = None) -> Dict[str, Any]:
    path = get_project_path(projectId, STATE_PATH)
    return load_json(path)


@app.get("/project")
def project(projectId: str = None) -> Dict[str, Any]:
    path = get_project_path(projectId, STATE_PATH)
    data = load_json(path)

    return {
        "project_health": data.get("project_health"),
        "project_progress": data.get("project_progress"),
        "progress_confidence": data.get("progress_confidence"),
        "evidence_coverage": data.get("evidence_coverage"),
        "reference_date": data.get("reference_date"),
        "upload_manifest": load_project_manifest(projectId),
    }


@app.get("/disciplines")
def disciplines(projectId: str = None) -> Dict[str, Any]:
    path = get_project_path(projectId, STATE_PATH)
    data = load_json(path)

    return {
        "disciplines": data.get(
            "discipline_progress",
            {}
        )
    }


@app.get("/schedule")
def schedule(projectId: str = None) -> Dict[str, Any]:
    path = get_project_path(projectId, SCHEDULE_PATH)
    data = load_json(path)

    return {
        "reference_date": data.get("reference_date"),
        "current_progress": data.get("current_progress"),
        "task_count": data.get("task_count"),
        "tasks": data.get("tasks", []),
        "dependencies": data.get(
            "dependencies",
            []
        ),
        "recommendations": data.get(
            "recommendations",
            []
        ),
    }


@app.get("/recovery")
def recovery(projectId: str = None) -> Dict[str, Any]:
    path = get_project_path(projectId, RECOVERY_PATH)
    data = load_json(path)

    return {
        "reference_date": data.get("reference_date"),
        "global_strategy": data.get(
            "global_strategy",
            {}
        ),
        "tasks": data.get(
            "tasks",
            []
        ),
    }


@app.get("/resources")
def resources(projectId: str = None) -> Dict[str, Any]:
    path = get_project_path(projectId, RESOURCE_PATH)
    data = load_json(path)

    return {
        "available_crews": data.get(
            "available_recovery_crews"
        ),
        "global_strategy": data.get(
            "global_strategy",
            {}
        ),
        "tasks": data.get(
            "tasks",
            []
        ),
    }


@app.get("/scenarios")
def scenarios(projectId: str = None) -> Dict[str, Any]:
    path = get_project_path(projectId, SCENARIO_PATH)
    data = load_json(path)

    return {
        "scenario_count": data.get(
            "scenario_count",
            len(data.get("scenarios", []))
        ),
        "recommended": data.get(
            "recommended_scenario"
        ),
        "scenarios": data.get(
            "scenarios",
            []
        ),
    }


@app.get("/decision")
def decision(projectId: str = None) -> Dict[str, Any]:
    path = get_project_path(projectId, DECISION_PATH)
    data = load_json(path)
    return data


@app.get("/bottleneck")
def bottleneck(projectId: str = None) -> Dict[str, Any]:
    path = get_project_path(projectId, STATE_PATH)
    data = load_json(path)

    return {
        "primary_bottleneck": data.get(
            "primary_bottleneck"
        )
    }


@app.post("/projects/{project_id}/upload")
async def upload_project_files(project_id: str, files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    safe_id = validate_project_id(project_id)
    upload_dir = PROJECT_ROOT / "data" / "raw" / "uploads" / safe_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []
    for file in files:
        filename = Path(file.filename or "").name
        if not filename or filename != file.filename:
            raise HTTPException(status_code=400, detail="Invalid upload filename.")
        if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=415, detail=f"Unsupported file type: {Path(filename).suffix or 'unknown'}")
        file_path = upload_dir / filename
        if file_path.exists():
            raise HTTPException(status_code=409, detail=f"A file named {filename} already exists in this project.")
        written = 0
        try:
            with file_path.open("xb") as buffer:
                while chunk := await file.read(1024 * 1024):
                    written += len(chunk)
                    if written > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail=f"{filename} exceeds the 100 MB upload limit.")
                    buffer.write(chunk)
        except Exception:
            file_path.unlink(missing_ok=True)
            raise
        finally:
            await file.close()
        saved_files.append(filename)

    return {"message": f"Successfully uploaded {len(saved_files)} files", "project_id": safe_id, "files": saved_files}


@app.post("/projects/{project_id}/process")
async def process_project(project_id: str, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    safe_id = validate_project_id(project_id)
    if get_pipeline_status(safe_id).get("status") == "processing":
        raise HTTPException(status_code=409, detail="This project is already processing.")
    upload_dir = PROJECT_ROOT / "data" / "raw" / "uploads" / safe_id
    if not upload_dir.exists() or not any(path.is_file() for path in upload_dir.iterdir()):
        raise HTTPException(status_code=400, detail="Upload at least one supported file before starting processing.")
    # Persist the queued state before returning so a second request cannot
    # enqueue the same project during the background-task scheduling window.
    await update_status(safe_id, "processing", "queued", 0, "Pipeline queued")
    background_tasks.add_task(process_project_async, safe_id)
    return {"message": "Pipeline processing started", "project_id": safe_id}


@app.get("/projects/{project_id}/status")
def project_status(project_id: str) -> Dict[str, Any]:
    return get_pipeline_status(validate_project_id(project_id))


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "src.api.nirman_api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
