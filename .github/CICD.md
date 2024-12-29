# CI/CD Pipeline Documentation

## Overview

This project uses GitHub Actions for continuous integration and deployment.

## Workflows

### 1. Tests (`test.yml`)

**Triggers:** Push to main/develop, Pull Requests
**Purpose:** Runs automated tests

**Steps:**
- Set up Python 3.11
- Install dependencies
- Download NLTK data
- Run unit tests
- Run integration tests
- Generate coverage report
- Upload to Codecov

**Status:** Must pass before merging PRs

### 2. Lint (`lint.yml`)

**Triggers:** Push to main/develop, Pull Requests
**Purpose:** Code quality checks

**Steps:**
- Check code formatting (Black)
- Check import sorting (isort)
- Lint with flake8

**Note:** Currently set to continue-on-error for gradual adoption

### 3. Docker Build (`docker.yml`)

**Triggers:** Push to main branch, version tags
**Purpose:** Build Docker images

**Steps:**
- Build Docker image
- Tag with version/commit SHA
- (Optional) Push to Docker Hub

## Local Development

### Run tests locally:
```bash
./scripts/run_tests.sh all
```

### Format code:
```bash
black src/ tests/
isort src/ tests/
```

### Lint code:
```bash
flake8 src/ tests/
```

## GitHub Secrets

Required secrets for full CI/CD (optional):
- `DOCKER_USERNAME`: Docker Hub username
- `DOCKER_PASSWORD`: Docker Hub access token

## Badge Status

Add these badges to your main README:
```markdown
[![Tests](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/test.yml/badge.svg)](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/test.yml)
[![Lint](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/lint.yml/badge.svg)](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/lint.yml)
[![Docker Build](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/docker.yml/badge.svg)](https://github.com/rushirb2001/yelp-ml-platform/actions/workflows/docker.yml)
```
