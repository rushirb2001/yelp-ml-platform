# Docker Deployment Guide

## Prerequisites

- Docker (version 20.10+)
- Docker Compose (version 2.0+)
- At least 8GB RAM allocated to Docker

## Quick Start

### Build Image
```bash
./scripts/docker_build.sh
```

### Run Services
```bash
./scripts/docker_run.sh
```

### Stop Services
```bash
./scripts/docker_stop.sh
```

## Services

### API Service
- Container: `yelp-ml-api`
- Port: `8000`
- Endpoint: `http://localhost:8000`
- Docs: `http://localhost:8000/docs`

### MLflow Service
- Container: `yelp-mlflow`
- Port: `5001`
- Endpoint: `http://localhost:5001`

## Configuration

### Environment Variables

Create `.env` file:
```bash
cp .env.example .env
```

Edit as needed:
```
APP_NAME=yelp-ml-platform
APP_VERSION=1.0.0
ENVIRONMENT=production
API_HOST=0.0.0.0
API_PORT=8000
```

### Volume Mounts

Data volumes are mounted as read-only:
```yaml
volumes:
  - ./data/processed:/app/data/processed:ro
  - ./mlruns:/mlflow/mlruns
```

## Manual Docker Commands

### Build
```bash
docker build -t yelp-ml-platform:latest .
```

### Run API Only
```bash
docker run -d \
  -p 8000:8000 \
  -v $(pwd)/data/processed:/app/data/processed:ro \
  --name yelp-api \
  yelp-ml-platform:latest
```

### View Logs
```bash
# All services
docker-compose logs -f

# API only
docker-compose logs -f api

# MLflow only
docker-compose logs -f mlflow
```

### Shell Access
```bash
docker exec -it yelp-ml-api bash
```

## Health Checks

API includes automatic health checks:
```bash
curl http://localhost:8000/health
```

## Troubleshooting

### Container Won't Start
Check logs:
```bash
docker-compose logs api
```

### Port Already in Use
Change port in `docker-compose.yml`:
```yaml
ports:
  - "8001:8000"  # Changed from 8000:8000
```

### Out of Memory
Increase Docker memory limit in Docker Desktop settings or add to `docker-compose.yml`:
```yaml
services:
  api:
    mem_limit: 8g
```

### Volume Mount Issues
Ensure `data/processed/` exists and contains model files.

## Production Deployment

For production, consider:

1. Use environment-specific configs
2. Set up reverse proxy (nginx)
3. Enable HTTPS
4. Configure logging and monitoring
5. Set resource limits
6. Use Docker secrets for sensitive data
7. Implement health check endpoints
8. Set up container orchestration (Kubernetes)
