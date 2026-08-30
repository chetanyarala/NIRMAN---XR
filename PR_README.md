# Pull Request Summary: Project Upload and Evidence Dashboard

## Comparison

This document describes the current uncommitted changes relative to `main` (`71fa2be`).

## Summary

This change adds an evidence-first workflow for creating a project, uploading its source files, processing those files in the background, and presenting the resulting project intelligence in a new React dashboard. It also makes several Python tools portable across machines by removing a developer-specific macOS path.

## What changed

### New project ingestion pipeline

- Added `src/pipeline/project_pipeline.py`, which processes files uploaded for an individual project.
- Supports IFC, JPG/JPEG/PNG, JSON, CSV, XLSX, and XLS schedule/progress inputs.
- Normalizes schedule task fields, validates progress and weights, ignores duplicate task IDs, and calculates expected progress and schedule deviation when dated plan and actual-progress evidence are present.
- Produces project-scoped dashboard, schedule, recovery, resource, and decision JSON reports under `data/projects/<project-id>/`.
- Keeps IFC and image evidence separate from progress values: it does not infer completion from those files alone, and explicitly reports missing evidence.
- Records per-project pipeline status so the UI can show processing progress.

### API and upload support

- Added project-aware API endpoints:
  - `GET /projects`
  - `POST /projects/{project_id}/upload`
  - `POST /projects/{project_id}/process`
  - `GET /projects/{project_id}/status`
- Updated existing dashboard, project, discipline, schedule, recovery, resource, scenario, decision, and bottleneck endpoints to accept `?projectId=<project-id>` and read that project’s generated reports.
- Validates project IDs to prevent path traversal, restricts file extensions, caps uploads at 100 MB per file, rejects duplicate filenames, and restricts CORS to the local Vite development origins.
- Adds uploaded-file manifest data to `GET /project`.

### New React frontend

- Added a Vite/React frontend in `frontend/`.
- Provides a project upload screen with supported-file selection, upload errors, processing-state polling, and retry handling.
- Provides a dashboard for project health, overall progress, confidence, bottlenecks, discipline progress, schedule variance, recovery priorities, and evidence-aware recommendations.
- Uses `recharts` for charts and `lucide-react` for interface icons.

### Runtime and portability fixes

- Updated `main.py` so `python main.py` launches Uvicorn directly on `127.0.0.1:8000`.
- Replaced hard-coded `/Users/reddyamar/NIRMAN-XR` paths in progress and training utilities with paths derived from the source location.
- Added Excel-reader dependencies: `openpyxl` and `xlrd`.
- Added safer number conversion in the recovery engine so null or invalid numeric values do not stop report generation.
- Fixed a malformed trailing statement in `observation_annotator_broken_4.0.py`, added a module-docstring opening quote in the multimodal feature module, and normalized end-of-file newline formatting in the database schema.

### Tests

- Added `tests/test_evidence_pipeline.py` covering project-ID path traversal rejection, project-scoped statuses, duplicate/invalid schedule values, JSON schedule validation, Excel ingestion, and the main entry point.

## Files added

- `frontend/` — React/Vite dashboard application and its assets.
- `src/pipeline/__init__.py`
- `src/pipeline/project_pipeline.py`
- `tests/test_evidence_pipeline.py`

## Files updated

- `src/api/nirman_api.py`
- `main.py`
- `requirements.txt`
- `src/progress/nirman_recovery_engine.py`
- `src/progress/bim_quantity_baseline.py`
- `src/progress/completion_estimator.py`
- `src/progress/ifc_geometry_extractor.py`
- `src/progress/multimodal_feature_fusion.py`
- `src/progress/observation_annotator.py`
- `src/progress/observation_annotator_broken_4.0.py`
- `src/progress/progress_fusion.py`
- `src/progress/visual_deep_feature_extraction.py`
- `src/progress/visual_localization.py`
- `src/ml/train_trimodal.py`
- `database/schema/002_tables.sql`

## How to verify

1. Install backend dependencies: `pip install -r requirements.txt`.
2. Start the API: `python main.py`.
3. In another terminal, start the frontend: `cd frontend` then `npm install` and `npm run dev`.
4. Open the Vite URL (normally `http://localhost:5173`), upload a schedule with planned dates and actual-progress values, and start the pipeline.
5. Run the automated checks: `python -m pytest tests/test_evidence_pipeline.py -q`.

## Verification performed

- Reviewed the working-tree diff against `main`.
- Ran `git diff --check`; it reported no whitespace errors.
- Attempted `python -m pytest tests/test_evidence_pipeline.py -q`, but the active Python environment does not have `pytest` installed (`No module named pytest`).

## Suggested pull-request title

`feat: add project upload pipeline and evidence-aware React dashboard`
