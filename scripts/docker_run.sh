#!/bin/bash
#
# Run Yelp ML Platform with Docker Compose
#

echo "========================================"
echo "Starting Yelp ML Platform Services"
echo "========================================"
echo ""

# Check if docker compose is available (V2)
if docker compose version &> /dev/null; then
    COMPOSE_CMD="docker compose"
# Check if docker-compose is available (V1)
elif command -v docker-compose &> /dev/null; then
    COMPOSE_CMD="docker-compose"
else
    echo "Error: Docker Compose is not installed"
    echo "Install it from: https://docs.docker.com/compose/install/"
    exit 1
fi

# Start services
echo "Starting services with Docker Compose..."
$COMPOSE_CMD up -d

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "Services started successfully!"
    echo "========================================"
    echo ""
    echo "API available at: http://localhost:8000"
    echo "API docs at: http://localhost:8000/docs"
    echo "MLflow UI at: http://localhost:5001"
    echo ""
    echo "To view logs:"
    echo "  $COMPOSE_CMD logs -f"
    echo ""
    echo "To stop services:"
    echo "  $COMPOSE_CMD down"
else
    echo ""
    echo "Failed to start services! Check errors above."
    exit 1
fi
