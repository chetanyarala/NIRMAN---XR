from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware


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
    allow_origins=["*"],
    allow_credentials=True,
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


@app.get("/dashboard")
def dashboard() -> Dict[str, Any]:
    return load_json(STATE_PATH)


@app.get("/project")
def project() -> Dict[str, Any]:

    data = load_json(STATE_PATH)

    return {
        "project_health": data.get("project_health"),
        "project_progress": data.get("project_progress"),
        "progress_confidence": data.get("progress_confidence"),
        "evidence_coverage": data.get("evidence_coverage"),
        "reference_date": data.get("reference_date"),
    }


@app.get("/disciplines")
def disciplines() -> Dict[str, Any]:

    data = load_json(STATE_PATH)

    return {
        "disciplines": data.get(
            "discipline_progress",
            {}
        )
    }


@app.get("/schedule")
def schedule() -> Dict[str, Any]:

    data = load_json(SCHEDULE_PATH)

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
def recovery() -> Dict[str, Any]:

    data = load_json(RECOVERY_PATH)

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
def resources() -> Dict[str, Any]:

    data = load_json(RESOURCE_PATH)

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
def scenarios() -> Dict[str, Any]:

    data = load_json(SCENARIO_PATH)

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
def decision() -> Dict[str, Any]:

    data = load_json(DECISION_PATH)

    return data


@app.get("/bottleneck")
def bottleneck() -> Dict[str, Any]:

    data = load_json(STATE_PATH)

    return {
        "primary_bottleneck": data.get(
            "primary_bottleneck"
        )
    }


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "src.api.nirman_api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
