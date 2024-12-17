#!/bin/bash
#
# Launch FastAPI server
#

echo "========================================"
echo "Yelp ML Platform API Server"
echo "========================================"
echo ""

# Check if in correct environment
if [ -z "$CONDA_DEFAULT_ENV" ] || [ "$CONDA_DEFAULT_ENV" != "yelp-ml-platform" ]; then
    echo "Warning: Not in yelp-ml-platform conda environment"
    echo "Run: conda activate yelp-ml-platform"
    echo ""
fi

echo "Starting API server..."
echo "API will be available at: http://localhost:8000"
echo "API docs available at: http://localhost:8000/docs"
echo ""

# Run uvicorn server
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
