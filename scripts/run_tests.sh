#!/bin/bash
#
# Run tests for Yelp ML Platform
#

echo "========================================"
echo "Running Yelp ML Platform Tests"
echo "========================================"
echo ""

# Check if pytest is installed
if ! python -c "import pytest" &> /dev/null; then
    echo "pytest not found. Installing test dependencies..."
    pip install -r requirements.txt
fi

# Run tests based on argument
case "$1" in
    unit)
        echo "Running unit tests..."
        pytest tests/unit/ -v -m unit --tb=short
        ;;
    integration)
        echo "Running integration tests..."
        pytest tests/integration/ -v -m integration --tb=short
        ;;
    api)
        echo "Running API tests..."
        pytest tests/integration/ -v -m api --tb=short
        ;;
    coverage)
        echo "Running tests with coverage..."
        pytest tests/ -v --cov=src --cov-report=html --cov-report=term --tb=short
        echo ""
        echo "Coverage report generated in htmlcov/index.html"
        ;;
    all)
        echo "Running all tests..."
        pytest tests/ -v --tb=short
        ;;
    *)
        echo "Usage: $0 {unit|integration|api|coverage|all}"
        echo ""
        echo "Examples:"
        echo "  $0 unit        - Run unit tests only"
        echo "  $0 integration - Run integration tests only"
        echo "  $0 api         - Run API tests only"
        echo "  $0 coverage    - Run all tests with coverage report"
        echo "  $0 all         - Run all tests"
        exit 1
        ;;
esac

echo ""
echo "========================================"
echo "Tests complete!"
echo "========================================"
