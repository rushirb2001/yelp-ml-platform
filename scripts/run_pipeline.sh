#!/bin/bash
#
# Master pipeline script to run all data processing steps
#

echo "========================================"
echo "Yelp ML Platform - Data Pipeline"
echo "========================================"
echo ""

# Check if data files exist
if [ ! -f "data/raw/yelp_academic_dataset_business.json" ]; then
    echo "Error: Raw data files not found!"
    echo "Please download the Yelp dataset first."
    echo "See: data/raw/README.md"
    exit 1
fi

echo "Step 1: Processing Arizona businesses..."
python scripts/data_processing/process_arizona_data.py
if [ $? -ne 0 ]; then
    echo "Error in Arizona data processing!"
    exit 1
fi

echo ""
echo "Step 2: Processing restaurants..."
python scripts/data_processing/process_restaurants.py
if [ $? -ne 0 ]; then
    echo "Error in restaurant processing!"
    exit 1
fi

echo ""
echo "Step 3: Analyzing data..."
python scripts/data_processing/analyze_data.py
if [ $? -ne 0 ]; then
    echo "Error in data analysis!"
    exit 1
fi

echo ""
echo "========================================"
echo "Pipeline completed successfully!"
echo "========================================"
