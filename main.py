"""
NIRMAN-XR: Construction Progress Monitoring with Multi-Modal AI

This is the main entry point for the NIRMAN-XR project.
For detailed documentation, see README.md
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn
from src.api.nirman_api import app


def main():
    """Main entry point for NIRMAN-XR."""
    print("=" * 60)
    print("NIRMAN-XR: Construction Progress Monitoring")
    print("=" * 60)
    print()
    print("Starting API server...")
    print("Available endpoints:")
    print("  - Health: http://127.0.0.1:8000/health")
    print("  - Dashboard: http://127.0.0.1:8000/dashboard?projectId=<project-id>")
    print("  - API Docs: http://127.0.0.1:8000/docs")
    print()
    print("Press Ctrl+C to stop the server.")
    print()
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
