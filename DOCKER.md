# Docker Deployment Guide

## Prerequisites

- Docker (version 20.10+)
- Docker Compose (version 2.0+)
- At least 8GB RAM available for Docker

## Quick Start

### 1. Build the Docker image
```bash
./scripts/docker_build.sh
```

### 2. Start the services
```bash
./scripts/docker_run.sh
```

### 3. Access the services

- **API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs
- **MLflow UI**: http://localhost:5001

### 4. Stop the services
```bash
./scripts/docker_stop.sh
```

## Manual Docker Commands

### Build image
```bash
docker build -t yelp-ml-platform:latest .
```

### Run standalone API
```bash
docker run -d \
  -p 8000:8000 \
  -v $(pwd)/data/processed:/app/data/processed:ro \
  --name yelp-api \
  yelp-ml-platform:latest
```

### Run with Docker Compose
```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## Testing the Deployment

### Health check
```bash
curl http://localhost:8000/health
```

### Test sentiment prediction
```bash
curl -X POST http://localhost:8000/predict/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "The food was amazing!"}'
```

## Troubleshooting

### Container won't start

Check logs:
```bash
docker-compose logs api
```

### Out of memory

Increase Docker memory limit in Docker Desktop settings to at least 8GB.

### Port conflicts

Change ports in `docker-compose.yml` if 8000 or 5001 are already in use.

## Production Deployment

For production, consider:

1. Use environment-specific configs
2. Set up proper secrets management
3. Configure reverse proxy (nginx)
4. Set up monitoring and logging
5. Use orchestration (Kubernetes)
