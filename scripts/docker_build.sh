#!/bin/bash
#
# Build Docker image for Yelp ML Platform
#

echo "========================================"
echo "Building Yelp ML Platform Docker Image"
echo "========================================"
echo ""

# Build the image
docker build -t yelp-ml-platform:latest .

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "Build successful!"
    echo "========================================"
    echo ""
    echo "To run the container:"
    echo "  docker-compose up"
    echo ""
    echo "Or run standalone:"
    echo "  docker run -p 8000:8000 -v \$(pwd)/data/processed:/app/data/processed yelp-ml-platform:latest"
else
    echo ""
    echo "Build failed! Check errors above."
    exit 1
fi
