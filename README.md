# NIRMAN-XR: Construction Progress Monitoring with Multi-Modal AI

## Overview

**NIRMAN-XR** is an advanced construction progress monitoring system that combines multi-modal artificial intelligence with BIM (Building Information Modeling) data to automatically track and predict construction project status. It uses:

- **Point Cloud Analysis**: PointNet-based 3D scene understanding
- **Computer Vision**: Multi-view RGB image analysis with ResNet
- **BIM Semantics**: IFC/BIM data semantic encoding
- **Tri-Modal Fusion**: Gated fusion network combining all three modalities
- **Progress Inference**: ML-based construction progress estimation
- **Risk & Decision Analytics**: Predictive analytics for delays and resource optimization

The system integrates with PostgreSQL (with PostGIS and pgvector extensions) to store projects, inspections, BIM elements, observations, and embeddings for spatiotemporal analysis.

---

## Project Architecture

### Core Modules

```
src/
├── api/                      # FastAPI backend and REST endpoints
├── ml/                        # Machine learning models and training
│   ├── train_trimodal.py     # Main tri-modal fusion model
│   ├── train_semantic.py     # BIM semantic model
│   ├── train_multiview.py    # RGB multi-view model
│   ├── train_pointnet.py     # Point cloud model
│   ├── train_fusion.py       # Fusion architecture
│   └── evaluate_*.py         # Model evaluation scripts
├── data_ingestion/           # Data loading and validation
│   ├── ifc_semantic_importer.py   # BIM/IFC parser
│   ├── bim_asset_importer.py      # BIM asset management
│   └── dataset_scanner.py         # Dataset discovery
├── progress/                 # Construction progress inference
│   ├── construction_progress_inference.py
│   ├── nirman_progress_inference.py
│   ├── progress_fusion.py
│   ├── temporal_progress_dataset.py
│   └── nirman_schedule_engine.py
├── preprocessing/            # Data preprocessing pipelines
├── computer_vision/          # Vision-based tasks
├── digital_twin/             # Digital twin management
├── photogrammetry/           # Structure from Motion
├── prediction/               # Risk & outcome prediction
└── optimization/             # Resource optimization
```

### Database Schema

The project uses PostgreSQL with the following key tables:

#### Projects & BIM
- **projects**: Construction projects with location (PostGIS geography)
- **bim_elements**: BIM elements from IFC models with 3D geometry and properties
- **datasets**: Training and evaluation datasets across modalities

#### Inspections & Observations
- **inspections**: Site visit records (images, point clouds, GPS location)
- **observations**: Detected objects and instances from inspections
- **progress**: Tracked progress vs. planned progress for BIM elements

#### Analytics & ML
- **predictions**: ML model predictions (risks, delays, confidence)
- **embeddings**: Vector embeddings (768-D) for semantic search and similarity
- **dependencies**: Task dependencies and constraints

---

## Prerequisites

### System Requirements
- **macOS 11+** or **Linux** with Homebrew/apt
- **Python 3.9+**
- **PostgreSQL 13+** with PostGIS and pgvector extensions
- **Git**

### Install PostgreSQL & Extensions

#### macOS (using Homebrew)
```bash
# Install PostgreSQL
brew install postgresql

# Install PostGIS and pgvector extensions
brew install postgis
brew install pgvector

# Start PostgreSQL service
brew services start postgresql
```

#### Linux (Ubuntu/Debian)
```bash
sudo apt-get update
sudo apt-get install postgresql postgresql-contrib postgis postgresql-13-pgvector

# Start PostgreSQL
sudo systemctl start postgresql
```

---

## Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/chetan-yarala/NIRMAN-XR.git
cd NIRMAN-XR
```

### 2. Create Python Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate  # On macOS/Linux
# or
.\.venv\Scripts\activate  # On Windows
```

### 3. Install Dependencies
First, create a `requirements.txt` with all project dependencies:

```bash
pip install --upgrade pip
pip install fastapi uvicorn psycopg2-binary torch torchvision open3d numpy pandas scipy scikit-learn matplotlib pytorch-lightning tensorboard pyyaml ifcopenshell
```

Or use a full requirements.txt file:
```bash
# Create requirements.txt
cat > requirements.txt << 'EOF'
fastapi==0.104.1
uvicorn==0.24.0
psycopg2-binary==2.9.9
torch==2.0.0
torchvision==0.15.0
torch-geometric==2.3.1
open3d==0.17.0
numpy==1.24.3
pandas==2.0.3
scipy==1.11.2
scikit-learn==1.3.0
matplotlib==3.7.2
pytorch-lightning==2.0.6
tensorboard==2.14.0
pyyaml==6.0
ifcopenshell==0.20230605
Pillow==10.0.0
tqdm==4.66.1
EOF

pip install -r requirements.txt
```

### 4. Setup PostgreSQL Database

#### Create Database and User
```bash
# Connect to PostgreSQL
psql -U postgres

# In psql prompt:
CREATE USER nirman WITH PASSWORD 'your_secure_password';
CREATE DATABASE nirman OWNER nirman;
GRANT ALL PRIVILEGES ON DATABASE nirman TO nirman;
\q
```

#### Enable Extensions
```bash
# Connect to the database
psql -U nirman -d nirman -h localhost

# Enable required extensions:
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS vector;
\q
```

#### Initialize Database Schema
```bash
# Run migration scripts
psql -U nirman -d nirman -h localhost -f database/schema/001_extensions.sql
psql -U nirman -d nirman -h localhost -f database/schema/002_tables.sql
```

### 5. Configure Environment Variables

Create a `.env` file in the project root:

```bash
cat > .env << 'EOF'
# Database Configuration
DATABASE_URL=postgresql://nirman:your_secure_password@localhost:5432/nirman
DB_HOST=localhost
DB_PORT=5432
DB_NAME=nirman
DB_USER=nirman
DB_PASSWORD=your_secure_password

# API Configuration
API_HOST=127.0.0.1
API_PORT=8000
API_DEBUG=False

# Data Paths
DATA_ROOT=./data
MODELS_ROOT=./models

# ML Configuration
TORCH_HOME=./models
DEVICE=cpu  # or 'cuda' if GPU available
EOF
```

---

## Database Schema Overview

### Core Tables

#### `projects`
Stores construction projects with geospatial data.
```sql
CREATE TABLE projects (
    project_id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    description TEXT,
    location_name VARCHAR(255),
    location GEOGRAPHY(POINT, 4326),  -- PostGIS point
    planned_start DATE,
    planned_end DATE,
    status VARCHAR(50) DEFAULT 'planned',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### `bim_elements`
BIM elements from IFC models with 3D geometry.
```sql
CREATE TABLE bim_elements (
    element_id SERIAL PRIMARY KEY,
    project_id INTEGER REFERENCES projects(project_id) ON DELETE CASCADE,
    dataset_id INTEGER REFERENCES datasets(dataset_id),
    ifc_guid VARCHAR(255),
    element_type VARCHAR(100),
    element_name VARCHAR(255),
    geometry GEOMETRY(GEOMETRYZ, 4326),  -- 3D geometry
    properties JSONB,  -- IFC properties
    planned_start DATE,
    planned_end DATE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### `inspections`
Site inspection records (photos, point clouds, etc.).
```sql
CREATE TABLE inspections (
    inspection_id SERIAL PRIMARY KEY,
    project_id INTEGER REFERENCES projects(project_id) ON DELETE CASCADE,
    inspection_time TIMESTAMP NOT NULL,
    source VARCHAR(100),  -- 'uav', 'terrestrial', 'mobile'
    image_path TEXT,
    pointcloud_path TEXT,
    gps_location GEOGRAPHY(POINT, 4326),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### `observations`
Detected objects from inspections.
```sql
CREATE TABLE observations (
    observation_id SERIAL PRIMARY KEY,
    inspection_id INTEGER REFERENCES inspections(inspection_id) ON DELETE CASCADE,
    element_id INTEGER REFERENCES bim_elements(element_id) ON DELETE SET NULL,
    object_type VARCHAR(100),
    confidence DOUBLE PRECISION,
    bounding_box JSONB,
    segmentation_mask_path TEXT,
    observed_geometry GEOMETRY(GEOMETRYZ, 4326),
    model_name VARCHAR(255),
    model_version VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### `progress`
Construction progress tracking.
```sql
CREATE TABLE progress (
    progress_id SERIAL PRIMARY KEY,
    element_id INTEGER REFERENCES bim_elements(element_id) ON DELETE CASCADE,
    inspection_id INTEGER REFERENCES inspections(inspection_id) ON DELETE CASCADE,
    planned_progress DOUBLE PRECISION,
    observed_progress DOUBLE PRECISION,
    variance DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### `predictions`
ML predictions for risk and delays.
```sql
CREATE TABLE predictions (
    prediction_id SERIAL PRIMARY KEY,
    project_id INTEGER REFERENCES projects(project_id) ON DELETE CASCADE,
    inspection_id INTEGER REFERENCES inspections(inspection_id) ON DELETE CASCADE,
    risk_type VARCHAR(100),  -- 'schedule_risk', 'resource_risk'
    risk_score DOUBLE PRECISION,
    predicted_delay_days DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    explanation TEXT,
    model_name VARCHAR(255),
    model_version VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### `embeddings`
Vector embeddings (pgvector) for semantic search.
```sql
CREATE TABLE embeddings (
    embedding_id SERIAL PRIMARY KEY,
    dataset_id INTEGER REFERENCES datasets(dataset_id),
    project_id INTEGER REFERENCES projects(project_id),
    element_id INTEGER REFERENCES bim_elements(element_id),
    source_type VARCHAR(100),  -- 'pointcloud', 'image', 'semantic'
    source_path TEXT,
    embedding vector(768),  -- 768-D embedding
    model_name VARCHAR(255),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

---

## Running the Project

### 1. Start the FastAPI Backend
```bash
# Activate virtual environment
source .venv/bin/activate

# Start the API server
python -m src.api.nirman_api

# Or manually:
uvicorn src.api.nirman_api:app --host 127.0.0.1 --port 8000 --reload
```

The API will be available at `http://127.0.0.1:8000`

API Documentation:
- **Swagger UI**: http://127.0.0.1:8000/docs
- **ReDoc**: http://127.0.0.1:8000/redoc

### 2. Train ML Models

#### Train Tri-Modal Fusion Model (Main Model)
```bash
python -m src.ml.train_trimodal
```

#### Train Individual Modality Models
```bash
# Point Cloud (PointNet)
python -m src.ml.train_pointnet

# Multi-View RGB (ResNet)
python -m src.ml.train_multiview

# BIM Semantics
python -m src.ml.train_semantic

# Fusion Model
python -m src.ml.train_fusion
```

#### Evaluate Models
```bash
python -m src.ml.evaluate_trimodal
python -m src.ml.evaluate_pointnet
python -m src.ml.evaluate_multiview
python -m src.ml.evaluate_semantic
python -m src.ml.evaluate_fusion
```

### 3. Ingest BIM/IFC Data
```bash
python -m src.data_ingestion.ifc_semantic_importer
```

### 4. Run Construction Progress Inference
```bash
python -m src.progress.construction_progress_inference
python -m src.progress.nirman_progress_inference
python -m src.progress.nirman_schedule_engine
```

### 5. Test the API
```bash
# Health check
curl http://127.0.0.1:8000/health

# Get dashboard state
curl http://127.0.0.1:8000/dashboard

# Get predictions
curl http://127.0.0.1:8000/predictions
```

---

## Project Structure Details

### Data Directory
```
data/
├── raw/                    # Raw input data
│   ├── bim/               # BIM/IFC files
│   ├── construction/      # Construction site photos/videos
│   ├── gis/              # GIS data
│   ├── uav/              # UAV point clouds
│   └── synthetic/        # Synthetic training data
├── processed/            # Processed outputs
│   ├── ml/              # ML dataset splits
│   └── progress/        # Progress inference outputs
├── annotations/         # Data annotations
├── config/             # Configuration files
└── splits/            # Train/val/test splits
```

### Models Directory
```
models/
├── multiview_resnet_best.pt          # Best multi-view model
├── nirman_fusion_best.pt             # Best fusion model
├── nirman_trimodal_best.pt           # Best tri-modal model
├── pointnet_best.pt                  # Best PointNet model
├── semantic_best.pt                  # Best semantic model
├── *_history.json                    # Training histories
└── *_test_results.json              # Evaluation results
```

---

## Configuration

### Database Connection
Edit the `DB_CONFIG` in any data ingestion or ML training script:

```python
DB_CONFIG = {
    "dbname": "nirman",
    "user": "nirman",
    "password": "your_secure_password",
    "host": "localhost",
    "port": 5432,
}
```

### Model Hyperparameters
Modify parameters in individual training scripts:
- `train_trimodal.py`: Fusion architecture parameters
- `train_pointnet.py`: PointNet configurations
- `train_multiview.py`: ResNet and multi-view settings
- `train_semantic.py`: Semantic encoder parameters

---

## Troubleshooting

### PostgreSQL Connection Issues
```bash
# Check if PostgreSQL is running
brew services list  # macOS
# or
sudo systemctl status postgresql  # Linux

# Test connection
psql -U nirman -d nirman -h localhost -c "SELECT 1"

# Check extensions
psql -U nirman -d nirman -h localhost -c "SELECT * FROM pg_extension"
```

### Python Dependencies Issues
```bash
# Reinstall specific package
pip install --force-reinstall torch==2.0.0

# Check installed packages
pip list

# Create fresh environment
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### API Not Starting
```bash
# Check port availability
lsof -i :8000  # macOS/Linux

# Use different port
uvicorn src.api.nirman_api:app --port 8001

# Check logs for errors
python -m src.api.nirman_api 2>&1 | tee api.log
```

---

## Key Features

✅ **Multi-Modal AI**: Point clouds, RGB images, BIM semantics  
✅ **Tri-Modal Fusion**: Gated neural network fusion  
✅ **Real-Time Progress Tracking**: Automated construction progress estimation  
✅ **Predictive Analytics**: Risk and delay prediction  
✅ **BIM Integration**: Full IFC/BIM model support  
✅ **Geospatial Analysis**: PostGIS-based spatial queries  
✅ **Vector Embeddings**: Semantic similarity search (pgvector)  
✅ **REST API**: FastAPI backend with async support  
✅ **Production Models**: Pre-trained weights included  

---

## Development

### Adding New Features
1. Create feature branch: `git checkout -b feature/your-feature`
2. Implement changes with unit tests
3. Update database schema if needed (new migration in `database/schema/`)
4. Commit and push: `git push origin feature/your-feature`

### Running Tests
```bash
pytest tests/ -v
```

### Code Style
```bash
pip install black flake8
black src/
flake8 src/
```

---

## Performance Optimization

- **GPU Support**: Set `DEVICE=cuda` in `.env` for NVIDIA GPUs
- **Batch Processing**: Adjust batch sizes in training scripts for memory constraints
- **Database Indexing**: PostGIS spatial indexes are created on geometry columns
- **Vector Search**: pgvector indexes enable efficient similarity search

---

## License & Citation

This project is part of the NIRMAN (Construction Progress Monitoring) initiative.

If you use NIRMAN-XR in research, please cite:
```bibtex
@project{nirman_xr_2024,
  title={NIRMAN-XR: Construction Progress Monitoring with Multi-Modal AI},
  author={Yarala, Chetan and others},
  year={2024},
  url={https://github.com/chetan-yarala/NIRMAN-XR}
}
```

---

## Support & Contact

For issues, questions, or contributions:
- **GitHub Issues**: [GitHub Repository](https://github.com/chetan-yarala/NIRMAN-XR/issues)
- **Contact**: chetan-yarala@users.noreply.github.com

---

## Roadmap

- [ ] Web dashboard for progress visualization
- [ ] Mobile app for site inspections
- [ ] Real-time video processing
- [ ] Advanced schedule optimization
- [ ] Cost tracking integration
- [ ] AR/VR visualization
- [ ] Multi-project analytics

---

**Last Updated**: August 2024  
**Version**: 1.0.0  
**Status**: Active Development
