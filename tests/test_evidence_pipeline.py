import asyncio
import json

import pytest
import pandas as pd
from fastapi import HTTPException

from src.api.nirman_api import get_project_path, validate_project_id
from src.pipeline import project_pipeline as pipeline


def test_project_ids_reject_path_traversal():
    for value in ("../outside", "..\\outside", "project/name", "", None):
        with pytest.raises(HTTPException):
            validate_project_id(value)

    path = get_project_path("project_01", pipeline.PROJECT_ROOT / "report.json")
    assert path.parent.name == "project_01"


def test_status_is_scoped_to_each_project(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path)
    asyncio.run(pipeline.update_status("alpha", "processing", "ingestion", 45, "working"))
    asyncio.run(pipeline.update_status("beta", "completed", "completed", 100, "done"))

    assert pipeline.get_pipeline_status("alpha")["status"] == "processing"
    assert pipeline.get_pipeline_status("beta")["status"] == "completed"


def test_invalid_and_duplicate_schedule_values_are_not_aggregated(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path)
    project_id = "schedule_test"
    upload_dir = tmp_path / "data" / "raw" / "uploads" / project_id
    upload_dir.mkdir(parents=True)
    (upload_dir / "schedule.csv").write_text(
        "task_id,task_name,discipline,planned_start,planned_end,actual_progress_percent,weight\n"
        "A,Foundation,STRUCTURAL,2026-08-01,2026-08-21,50,2\n"
        "A,Duplicate,STRUCTURAL,2026-08-01,2026-08-21,80,1\n"
        "B,Bad weight,STRUCTURAL,2026-08-01,2026-08-21,90,-1\n",
        encoding="utf-8",
    )
    project_dir = tmp_path / "data" / "projects" / project_id
    project_dir.mkdir(parents=True)

    pipeline.build_evidence_reports(project_id, project_dir)
    dashboard = json.loads((project_dir / "nirman_dashboard_state.json").read_text(encoding="utf-8"))

    assert dashboard["project_progress"] == 50.0
    assert dashboard["evidence"]["schedule_task_count"] == 2
    assert any("Duplicate task ID" in error for error in dashboard["evidence"]["errors"])
    assert any("weight must be" in error for error in dashboard["evidence"]["errors"])


def test_json_tasks_must_be_an_array(tmp_path):
    schedule = tmp_path / "bad_schedule.json"
    schedule.write_text('{"tasks": {"A": {"name": "Foundation"}}}', encoding="utf-8")

    tasks, _, errors = pipeline._read_schedule(schedule)

    assert tasks == []
    assert errors == ["Schedule tasks must be a JSON array."]


def test_excel_schedule_is_ingested(tmp_path):
    schedule = tmp_path / "schedule.xlsx"
    pd.DataFrame([{
        "task_id": "XLSX-1", "task_name": "Concrete", "discipline": "STRUCTURAL",
        "planned_start": "2026-08-01", "planned_end": "2026-08-21",
        "actual_progress_percent": 50,
    }]).to_excel(schedule, index=False)

    tasks, _, errors = pipeline._read_schedule(schedule)

    assert errors == []
    assert tasks[0]["task_id"] == "XLSX-1"
    assert tasks[0]["actual_progress"] == 50


def test_main_entrypoint_starts_uvicorn(monkeypatch):
    import main

    called = {}
    monkeypatch.setattr(main.uvicorn, "run", lambda app, **kwargs: called.update(app=app, **kwargs))

    main.main()

    assert called["app"] is main.app
    assert called["host"] == "127.0.0.1"
    assert called["port"] == 8000
