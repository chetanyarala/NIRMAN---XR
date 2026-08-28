#!/bin/bash
# NIRMAN-XR Database Initialization Script
# Run this script after creating the PostgreSQL database
# Usage: bash scripts/init_database.sh

set -e

echo "================================================"
echo "NIRMAN-XR Database Initialization"
echo "================================================"

# Check if database credentials are provided
if [ -z "$DB_USER" ] || [ -z "$DB_NAME" ]; then
    echo "Error: DB_USER and DB_NAME environment variables must be set"
    echo "Usage: DB_USER=nirman DB_NAME=nirman DB_PASSWORD=password bash scripts/init_database.sh"
    exit 1
fi

DB_HOST=${DB_HOST:-localhost}
DB_PORT=${DB_PORT:-5432}

echo ""
echo "Database Configuration:"
echo "  Host: $DB_HOST"
echo "  Port: $DB_PORT"
echo "  User: $DB_USER"
echo "  Database: $DB_NAME"
echo ""

# Test connection
echo "Testing database connection..."
PGPASSWORD=$DB_PASSWORD psql -U $DB_USER -d $DB_NAME -h $DB_HOST -p $DB_PORT -c "SELECT version();" > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "Error: Could not connect to database"
    echo "Please ensure PostgreSQL is running and credentials are correct"
    exit 1
fi
echo "✓ Connection successful"

# Enable extensions
echo ""
echo "Enabling PostGIS and pgvector extensions..."
PGPASSWORD=$DB_PASSWORD psql -U $DB_USER -d $DB_NAME -h $DB_HOST -p $DB_PORT -f database/schema/001_extensions.sql
echo "✓ Extensions enabled"

# Create tables
echo ""
echo "Creating database schema..."
PGPASSWORD=$DB_PASSWORD psql -U $DB_USER -d $DB_NAME -h $DB_HOST -p $DB_PORT -f database/schema/002_tables.sql
echo "✓ Schema created"

# Create indexes
echo ""
echo "Creating indexes for performance..."
PGPASSWORD=$DB_PASSWORD psql -U $DB_USER -d $DB_NAME -h $DB_HOST -p $DB_PORT << 'EOF'
-- Create spatial indexes for geometry columns
CREATE INDEX IF NOT EXISTS idx_bim_elements_geometry ON bim_elements USING GIST (geometry);
CREATE INDEX IF NOT EXISTS idx_inspections_gps_location ON inspections USING GIST (gps_location);
CREATE INDEX IF NOT EXISTS idx_observations_geometry ON observations USING GIST (observed_geometry);
CREATE INDEX IF NOT EXISTS idx_projects_location ON projects USING GIST (location);

-- Create indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_bim_elements_project_id ON bim_elements(project_id);
CREATE INDEX IF NOT EXISTS idx_bim_elements_element_type ON bim_elements(element_type);
CREATE INDEX IF NOT EXISTS idx_inspections_project_id ON inspections(project_id);
CREATE INDEX IF NOT EXISTS idx_inspections_inspection_time ON inspections(inspection_time);
CREATE INDEX IF NOT EXISTS idx_observations_inspection_id ON observations(inspection_id);
CREATE INDEX IF NOT EXISTS idx_observations_element_id ON observations(element_id);
CREATE INDEX IF NOT EXISTS idx_progress_element_id ON progress(element_id);
CREATE INDEX IF NOT EXISTS idx_predictions_project_id ON predictions(project_id);
CREATE INDEX IF NOT EXISTS idx_embeddings_element_id ON embeddings(element_id);

-- Create vector index for semantic search (if pgvector is installed)
CREATE INDEX IF NOT EXISTS idx_embeddings_vector ON embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

VACUUM ANALYZE;
EOF
echo "✓ Indexes created"

# Verify installation
echo ""
echo "Verifying installation..."
PGPASSWORD=$DB_PASSWORD psql -U $DB_USER -d $DB_NAME -h $DB_HOST -p $DB_PORT << 'EOF'
\echo 'Extensions:'
SELECT extname, extversion FROM pg_extension;
\echo ''
\echo 'Tables:'
SELECT tablename FROM pg_tables WHERE schemaname = 'public';
\echo ''
\echo 'Indexes:'
SELECT indexname FROM pg_indexes WHERE schemaname = 'public' LIMIT 10;
EOF

echo ""
echo "================================================"
echo "✓ Database initialization completed successfully!"
echo "================================================"
echo ""
echo "Next steps:"
echo "1. Update .env file with your database credentials"
echo "2. Run: python -m src.data_ingestion.ifc_semantic_importer"
echo "3. Start API: python -m src.api.nirman_api"
echo ""
