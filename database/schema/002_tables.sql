-- ============================================
-- NIRMAN DATABASE TABLES
-- ============================================

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    source VARCHAR(500),
    modality VARCHAR(100),
    task VARCHAR(255),
    license VARCHAR(255),
    local_path TEXT,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS projects (
    project_id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    description TEXT,
    location_name VARCHAR(255),
    location GEOGRAPHY(POINT, 4326),
    planned_start DATE,
    planned_end DATE,
    status VARCHAR(50) DEFAULT 'planned',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS bim_elements (
    element_id SERIAL PRIMARY KEY,
    project_id INTEGER REFERENCES projects(project_id)
        ON DELETE CASCADE,
    dataset_id INTEGER REFERENCES datasets(dataset_id),
    ifc_guid VARCHAR(255),
    element_type VARCHAR(100),
    element_name VARCHAR(255),
    geometry GEOMETRY(GEOMETRYZ, 4326),
    properties JSONB,
    planned_start DATE,
    planned_end DATE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS inspections (
    inspection_id SERIAL PRIMARY KEY,
    project_id INTEGER REFERENCES projects(project_id)
        ON DELETE CASCADE,
    inspection_time TIMESTAMP NOT NULL,
    source VARCHAR(100),
    image_path TEXT,
    pointcloud_path TEXT,
    gps_location GEOGRAPHY(POINT, 4326),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS observations (
    observation_id SERIAL PRIMARY KEY,
    inspection_id INTEGER REFERENCES inspections(inspection_id)
        ON DELETE CASCADE,
    element_id INTEGER REFERENCES bim_elements(element_id)
        ON DELETE SET NULL,
    object_type VARCHAR(100),
    confidence DOUBLE PRECISION,
    bounding_box JSONB,
    segmentation_mask_path TEXT,
    observed_geometry GEOMETRY(GEOMETRYZ, 4326),
    model_name VARCHAR(255),
    model_version VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS progress (
    progress_id SERIAL PRIMARY KEY,
    element_id INTEGER REFERENCES bim_elements(element_id)
        ON DELETE CASCADE,
    inspection_id INTEGER REFERENCES inspections(inspection_id)
        ON DELETE CASCADE,
    planned_progress DOUBLE PRECISION,
    observed_progress DOUBLE PRECISION,
    variance DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dependencies (
    dependency_id SERIAL PRIMARY KEY,
    parent_element_id INTEGER REFERENCES bim_elements(element_id)
        ON DELETE CASCADE,
    child_element_id INTEGER REFERENCES bim_elements(element_id)
        ON DELETE CASCADE,
    dependency_type VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(parent_element_id, child_element_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id SERIAL PRIMARY KEY,
    project_id INTEGER REFERENCES projects(project_id)
        ON DELETE CASCADE,
    inspection_id INTEGER REFERENCES inspections(inspection_id)
        ON DELETE CASCADE,
    risk_type VARCHAR(100),
    risk_score DOUBLE PRECISION,
    predicted_delay_days DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    explanation TEXT,
    model_name VARCHAR(255),
    model_version VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS embeddings (
    embedding_id SERIAL PRIMARY KEY,
    dataset_id INTEGER REFERENCES datasets(dataset_id),
    project_id INTEGER REFERENCES projects(project_id),
    element_id INTEGER REFERENCES bim_elements(element_id),
    source_type VARCHAR(100),
    source_path TEXT,
    embedding vector(768),
    model_name VARCHAR(255),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
