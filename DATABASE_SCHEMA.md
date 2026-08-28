# Database Schema Documentation

## Overview

NIRMAN-XR uses PostgreSQL with PostGIS and pgvector extensions to store:
- Construction projects and BIM/IFC elements
- Inspection data (photos, point clouds, GPS)
- Observations and detections
- Construction progress tracking
- ML predictions and vector embeddings

## Extensions

### PostGIS
Enables geographic data types and spatial operations:
- `GEOMETRY`: 2D/3D geometry with coordinate reference systems
- `GEOGRAPHY`: Geographic coordinates with automatic geodetic calculations
- Spatial indexing (GIST, BRIN)
- Spatial relationship queries (distance, intersection, containment)

### pgvector
Enables vector similarity search:
- `vector(n)`: Fixed-size vector type (768-D in our case)
- Similarity operations: L2 distance, cosine similarity, inner product
- Vector indexing (IVFFLAT, HNSW)
- Efficient k-nearest neighbor search

## Tables

### 1. datasets
Stores metadata about datasets (training data, test data, raw data).

```sql
CREATE TABLE datasets (
    dataset_id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    source VARCHAR(500),
    modality VARCHAR(100),          -- 'pointcloud', 'image', 'semantic', 'multimodal'
    task VARCHAR(255),               -- 'progress', 'segmentation', 'classification'
    license VARCHAR(255),
    local_path TEXT,                 -- Path to data files
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Modalities**:
- `pointcloud`: 3D LiDAR or UAV point cloud data
- `image`: RGB images from cameras or UAV
- `semantic`: IFC/BIM semantic data
- `multimodal`: Combination of multiple modalities

**Tasks**:
- `progress`: Construction progress tracking
- `segmentation`: Instance/semantic segmentation
- `classification`: Element classification
- `detection`: Object detection

### 2. projects
Represents construction projects with location and timeline.

```sql
CREATE TABLE projects (
    project_id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    description TEXT,
    location_name VARCHAR(255),
    location GEOGRAPHY(POINT, 4326),  -- WGS84 coordinates
    planned_start DATE,
    planned_end DATE,
    status VARCHAR(50),               -- 'planned', 'in_progress', 'completed', 'on_hold'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Indexed Columns**:
- `project_id`: Clustered primary key
- `location`: Spatial index for geographic queries
- `status`: For filtering by project status

### 3. bim_elements
BIM/IFC elements from construction models with 3D geometry.

```sql
CREATE TABLE bim_elements (
    element_id SERIAL PRIMARY KEY,
    project_id INTEGER REFERENCES projects(project_id) ON DELETE CASCADE,
    dataset_id INTEGER REFERENCES datasets(dataset_id),
    ifc_guid VARCHAR(255),           -- Global Unique Identifier from IFC
    element_type VARCHAR(100),        -- 'Wall', 'Door', 'Window', 'Slab', etc.
    element_name VARCHAR(255),
    geometry GEOMETRY(GEOMETRYZ, 4326), -- 3D geometry with Z coordinate
    properties JSONB,                 -- IFC properties as JSON
    planned_start DATE,               -- Scheduled start
    planned_end DATE,                 -- Scheduled end
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Element Types** (IFC classes):
- Wall, Door, Window, Slab, Roof, Beam, Column
- Stair, Ramp, Duct, Pipe, Cable
- Furniture, Equipment, etc.

**JSONB Properties** example:
```json
{
  "class": "IfcWall",
  "fireRating": "60min",
  "isExternal": true,
  "thickness": 0.3,
  "material": "Reinforced Concrete",
  "custom_properties": {...}
}
```

### 4. inspections
Site inspection records with imagery and point clouds.

```sql
CREATE TABLE inspections (
    inspection_id SERIAL PRIMARY KEY,
    project_id INTEGER REFERENCES projects(project_id) ON DELETE CASCADE,
    inspection_time TIMESTAMP NOT NULL,
    source VARCHAR(100),              -- 'uav', 'terrestrial', 'mobile', 'manual'
    image_path TEXT,                  -- Path to image(s)
    pointcloud_path TEXT,             -- Path to point cloud file (.ply, .las)
    gps_location GEOGRAPHY(POINT, 4326), -- Inspection location
    notes TEXT,                       -- Observer notes
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Sources**:
- `uav`: Unmanned Aerial Vehicle (drone)
- `terrestrial`: Ground-based LiDAR or camera
- `mobile`: Mobile scanning (e.g., handheld)
- `manual`: Manual site visit with photos

### 5. observations
Detected objects and instances from inspections.

```sql
CREATE TABLE observations (
    observation_id SERIAL PRIMARY KEY,
    inspection_id INTEGER REFERENCES inspections(inspection_id) ON DELETE CASCADE,
    element_id INTEGER REFERENCES bim_elements(element_id) ON DELETE SET NULL,
    object_type VARCHAR(100),         -- Detected class ('Wall', 'Window', etc.)
    confidence DOUBLE PRECISION,      -- Model confidence 0-1
    bounding_box JSONB,               -- 2D or 3D bbox coordinates
    segmentation_mask_path TEXT,      -- Path to instance mask
    observed_geometry GEOMETRY(GEOMETRYZ, 4326), -- 3D geometry of observation
    model_name VARCHAR(255),          -- Model that made detection
    model_version VARCHAR(100),       -- Model version
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Bounding Box** example (2D):
```json
{
  "x_min": 100,
  "y_min": 150,
  "x_max": 400,
  "y_max": 500,
  "coordinates_system": "image_pixels"
}
```

**Bounding Box** example (3D):
```json
{
  "center": [10.5, 20.3, 15.2],
  "dimensions": [2.0, 3.0, 2.5],
  "rotation": [0.0, 0.0, 45.0],
  "coordinates_system": "world"
}
```

### 6. progress
Construction progress tracking per element.

```sql
CREATE TABLE progress (
    progress_id SERIAL PRIMARY KEY,
    element_id INTEGER REFERENCES bim_elements(element_id) ON DELETE CASCADE,
    inspection_id INTEGER REFERENCES inspections(inspection_id) ON DELETE CASCADE,
    planned_progress DOUBLE PRECISION,  -- 0-100 percentage
    observed_progress DOUBLE PRECISION, -- 0-100 percentage
    variance DOUBLE PRECISION,          -- (observed - planned)
    confidence DOUBLE PRECISION,        -- ML confidence
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Progress States**:
- 0%: Not started
- 25%: Foundation/Preparation
- 50%: In progress
- 75%: Near completion
- 100%: Complete

### 7. dependencies
Task dependencies and constraints between BIM elements.

```sql
CREATE TABLE dependencies (
    dependency_id SERIAL PRIMARY KEY,
    parent_element_id INTEGER REFERENCES bim_elements(element_id) ON DELETE CASCADE,
    child_element_id INTEGER REFERENCES bim_elements(element_id) ON DELETE CASCADE,
    dependency_type VARCHAR(100),      -- 'finish_to_start', 'start_to_start', etc.
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(parent_element_id, child_element_id)
);
```

**Dependency Types** (MSP-based):
- `finish_to_start`: Parent must finish before child starts
- `finish_to_finish`: Parent and child finish simultaneously
- `start_to_start`: Parent and child start simultaneously
- `start_to_finish`: Child must finish before parent starts

### 8. predictions
ML model predictions for risks and delays.

```sql
CREATE TABLE predictions (
    prediction_id SERIAL PRIMARY KEY,
    project_id INTEGER REFERENCES projects(project_id) ON DELETE CASCADE,
    inspection_id INTEGER REFERENCES inspections(inspection_id) ON DELETE CASCADE,
    risk_type VARCHAR(100),            -- 'schedule_risk', 'resource_risk', 'quality_risk'
    risk_score DOUBLE PRECISION,       -- 0-1 risk score
    predicted_delay_days DOUBLE PRECISION, -- Days of predicted delay
    confidence DOUBLE PRECISION,       -- Model confidence 0-1
    explanation TEXT,                  -- Explanation of prediction
    model_name VARCHAR(255),
    model_version VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Risk Types**:
- `schedule_risk`: Risk of schedule delay
- `resource_risk`: Risk of resource shortage
- `quality_risk`: Risk of quality issues
- `safety_risk`: Risk of safety incidents

### 9. embeddings
Vector embeddings for semantic search.

```sql
CREATE TABLE embeddings (
    embedding_id SERIAL PRIMARY KEY,
    dataset_id INTEGER REFERENCES datasets(dataset_id),
    project_id INTEGER REFERENCES projects(project_id),
    element_id INTEGER REFERENCES bim_elements(element_id),
    source_type VARCHAR(100),         -- 'pointcloud', 'image', 'semantic'
    source_path TEXT,                 -- Path to source file
    embedding vector(768),            -- 768-D vector
    model_name VARCHAR(255),          -- Model that generated embedding
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**Embedding Types**:
- `pointcloud`: Point cloud embeddings (PointNet)
- `image`: Image embeddings (ResNet)
- `semantic`: Semantic embeddings (IFC encoder)
- `fusion`: Fused multi-modal embeddings

## Indexes

### Spatial Indexes
```sql
-- GIST indexes for geometry queries
CREATE INDEX idx_bim_elements_geometry ON bim_elements USING GIST (geometry);
CREATE INDEX idx_inspections_gps_location ON inspections USING GIST (gps_location);
CREATE INDEX idx_observations_geometry ON observations USING GIST (observed_geometry);
CREATE INDEX idx_projects_location ON projects USING GIST (location);
```

### Foreign Key Indexes
```sql
CREATE INDEX idx_bim_elements_project_id ON bim_elements(project_id);
CREATE INDEX idx_inspections_project_id ON inspections(project_id);
CREATE INDEX idx_observations_inspection_id ON observations(inspection_id);
CREATE INDEX idx_observations_element_id ON observations(element_id);
CREATE INDEX idx_progress_element_id ON progress(element_id);
CREATE INDEX idx_predictions_project_id ON predictions(project_id);
```

### Vector Similarity Index
```sql
-- IVFFLAT index for approximate vector search
CREATE INDEX idx_embeddings_vector ON embeddings 
  USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

## Common Queries

### 1. Get all elements in a project
```sql
SELECT * FROM bim_elements WHERE project_id = $1;
```

### 2. Find observations near a location
```sql
SELECT * FROM observations o
JOIN inspections i ON o.inspection_id = i.inspection_id
WHERE ST_DWithin(
    o.observed_geometry::geography,
    ST_Point($1, $2)::geography,
    $3  -- distance in meters
)
ORDER BY created_at DESC;
```

### 3. Get progress report
```sql
SELECT 
    be.element_name,
    be.element_type,
    p.planned_progress,
    p.observed_progress,
    p.variance,
    i.inspection_time
FROM progress p
JOIN bim_elements be ON p.element_id = be.element_id
JOIN inspections i ON p.inspection_id = i.inspection_id
WHERE be.project_id = $1
ORDER BY i.inspection_time DESC;
```

### 4. Find similar elements using embeddings
```sql
SELECT 
    e1.embedding_id,
    e1.element_id,
    e2.element_id as similar_element_id,
    1 - (e1.embedding <=> e2.embedding) as similarity
FROM embeddings e1
JOIN embeddings e2 ON true
WHERE e1.source_type = 'image'
    AND e1.embedding_id != e2.embedding_id
ORDER BY e1.embedding <=> e2.embedding
LIMIT 10;
```

### 5. Get risk predictions
```sql
SELECT 
    p.prediction_id,
    proj.name,
    p.risk_type,
    p.risk_score,
    p.predicted_delay_days,
    p.created_at
FROM predictions p
JOIN projects proj ON p.project_id = proj.project_id
WHERE p.risk_score > 0.7
    AND DATE(p.created_at) = CURRENT_DATE
ORDER BY p.risk_score DESC;
```

## Performance Optimization

### Partitioning Strategy
For large projects, consider partitioning by date:
```sql
ALTER TABLE inspections PARTITION BY RANGE (DATE_TRUNC('month', inspection_time));
ALTER TABLE observations PARTITION BY RANGE (DATE_TRUNC('month', created_at));
```

### Materialized Views
For frequent aggregations:
```sql
CREATE MATERIALIZED VIEW project_progress_summary AS
SELECT 
    pr.project_id,
    pr.name,
    COUNT(DISTINCT be.element_id) as total_elements,
    COUNT(DISTINCT CASE WHEN p.observed_progress = 100 THEN p.progress_id END) as completed_elements,
    AVG(p.observed_progress) as avg_progress,
    MAX(i.inspection_time) as last_inspection
FROM projects pr
LEFT JOIN bim_elements be ON pr.project_id = be.project_id
LEFT JOIN progress p ON be.element_id = p.element_id
LEFT JOIN inspections i ON p.inspection_id = i.inspection_id
GROUP BY pr.project_id, pr.name;
```

## Backup & Recovery

### Backup
```bash
pg_dump -U nirman -d nirman -Fc > nirman_backup.dump
```

### Restore
```bash
pg_restore -U nirman -d nirman -Fc nirman_backup.dump
```

---

For more details, see the main [README.md](README.md).
