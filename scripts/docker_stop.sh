#!/bin/bash
#
# Stop Yelp ML Platform services
#

echo "Stopping Yelp ML Platform services..."

# Check if docker compose is available (V2)
if docker compose version &> /dev/null; then
    docker compose down
# Check if docker-compose is available (V1)
elif command -v docker-compose &> /dev/null; then
    docker-compose down
else
    echo "Error: Docker Compose is not installed"
    exit 1
fi

echo "Services stopped."
