#!/bin/bash
# NIRMAN-XR Quick Setup Script
# This script automates the initial setup of NIRMAN-XR

set -e

echo "================================================"
echo "NIRMAN-XR Quick Setup"
echo "================================================"
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check for required tools
echo "Checking prerequisites..."
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: Python 3 not found. Please install Python 3.9+${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Python found: $(python3 --version)${NC}"

if ! command -v psql &> /dev/null; then
    echo -e "${RED}Error: PostgreSQL client not found. Please install PostgreSQL${NC}"
    exit 1
fi
echo -e "${GREEN}✓ PostgreSQL found${NC}"

echo ""
echo "Step 1: Creating Python virtual environment..."
if [ -d ".venv" ]; then
    echo "Virtual environment already exists. Skipping..."
else
    python3 -m venv .venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

echo ""
echo "Step 2: Activating virtual environment..."
source .venv/bin/activate
echo -e "${GREEN}✓ Virtual environment activated${NC}"

echo ""
echo "Step 3: Installing Python dependencies..."
pip install --upgrade pip > /dev/null 2>&1
pip install -r requirements.txt > /dev/null 2>&1
echo -e "${GREEN}✓ Dependencies installed${NC}"

echo ""
echo "Step 4: Setting up environment configuration..."
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        cp .env.example .env
        echo -e "${YELLOW}⚠ Created .env from template. Please edit with your database credentials${NC}"
    fi
else
    echo "✓ .env file already exists"
fi

echo ""
echo "================================================"
echo -e "${GREEN}Setup completed!${NC}"
echo "================================================"
echo ""
echo "Next steps:"
echo "1. Edit .env file with your database credentials:"
echo "   nano .env"
echo ""
echo "2. Initialize PostgreSQL database:"
echo "   bash scripts/init_database.sh"
echo ""
echo "3. Start the API server:"
echo "   python -m src.api.nirman_api"
echo ""
echo "4. In another terminal, run data ingestion:"
echo "   source .venv/bin/activate"
echo "   python -m src.data_ingestion.ifc_semantic_importer"
echo ""
echo "Documentation: See README.md for full details"
echo ""
