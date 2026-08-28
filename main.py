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

import asyncio
from src.api.nirman_api import app


async def main():
    """Main entry point for NIRMAN-XR."""
    print("=" * 60)
    print("NIRMAN-XR: Construction Progress Monitoring")
    print("=" * 60)
    print()
    print("Starting API server...")
    print("Available endpoints:")
    print("  - Health: http://127.0.0.1:8000/health")
    print("  - Dashboard: http://127.0.0.1:8000/dashboard")
    print("  - API Docs: http://127.0.0.1:8000/docs")
    print()
    print("To run with uvicorn:")
    print("  uvicorn src.api.nirman_api:app --host 127.0.0.1 --port 8000")
    print()


if __name__ == "__main__":
    asyncio.run(main())
