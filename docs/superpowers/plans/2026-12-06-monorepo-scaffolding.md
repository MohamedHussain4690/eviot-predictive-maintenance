# EVIoT Predictive Maintenance Portal — Phase 1: Monorepo Scaffolding

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Initialize a clean, production-ready monorepo folder structure with Docker, environment configs, and dependency manifests — zero implementation code, only scaffolding.

**Architecture:** Top-level compose file orchestrates backend (Python/FastAPI) and frontend (React) services. Each service has its own Dockerfile. Backend is package-structured with isolated `ml/`, `app/`, and `tests/` namespaces. Frontend directory is prepared but empty. All `__init__.py` markers and `.gitkeep` files are in place for future work.

**Tech Stack:** 
- Backend: Python 3.11+, FastAPI (dependency only in requirements.txt)
- Frontend: React (Dockerfile only, no package.json yet)
- Infra: Docker Compose, git

**Spec:** This task implements the scaffolding phase from the pasted task description — directory tree, Dockerfiles, `docker-compose.yml`, `.env.example`, `.gitignore`, Python `requirements.txt`, and all `__init__.py` package markers.

---

## Global Constraints

- Python version floor: 3.11
- No ML training scripts, ORM models, or React components in Phase 1
- All paths exact as specified in the task description
- `.gitkeep` files in leaf directories to preserve structure in git

---

## Review Focus

1. **Empty directory preservation:** `.gitkeep` files exist in all leaf directories (`data/`, `ml/artifacts/`) so git tracks the structure before code lands.
2. **Dockerfile syntax:** Both Dockerfiles have correct syntax and use minimal, reproducible base images (python:3.11-slim for backend).
3. **Port mapping in compose:** Backend and frontend ports are exposed correctly and do not conflict.
4. **Environment template completeness:** `.env.example` documents all required keys without exposing secrets.
5. **Python package markers:** All `__init__.py` files are present so imports work immediately when code is added.

---

## Task 1: Create Top-Level Configuration Files

**Files:**
- Create: `docker-compose.yml`
- Create: `.env.example`
- Create: `.gitignore`

**Interfaces:**
- Produces: Environment variable names (e.g., `DATABASE_URL`, `BACKEND_PORT`, `FRONTEND_PORT`) that all tasks assume.
