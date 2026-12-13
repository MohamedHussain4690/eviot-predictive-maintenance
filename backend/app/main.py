"""
FastAPI application entrypoint with CORS configuration, lifespan model loading, and database initialization.
"""
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.session import init_db
from app.api.routes import router
from app.services.predictor import predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan event handler for startup initialization and shutdown cleanup."""
    print("[Startup] Initializing database and seeding demo records...")
    await init_db()

    print("[Startup] Loading ML models and artifacts...")
    predictor.load_artifacts()

    yield
    print("[Shutdown] Cleaning up application resources.")


app = FastAPI(
    title="EVIoT Predictive Maintenance & Equipment Failure Early-Warning Portal",
    version="1.0.0",
    description="Enterprise-grade commercial EV fleet predictive maintenance API with ML inference, SHAP explainability, and automated ticketing.",
    lifespan=lifespan
)

# Configure CORS for local Vite development and deployed frontend clients (e.g., Vercel -> Render)
raw_cors = os.getenv("CORS_ORIGINS", "*").strip()
cors_origins = [origin.strip() for origin in raw_cors.split(",") if origin.strip()] if raw_cors != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=(cors_origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API router
app.include_router(router)


@app.get("/")
async def root():
    """Root redirect / landing info."""
    return {
        "portal": "EVIoT Predictive Maintenance & Equipment Failure Early-Warning Portal",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_check": "/api/v1/health"
    }
