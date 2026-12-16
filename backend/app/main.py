"""
FastAPI application entrypoint with CORS configuration, lifespan model loading, and database initialization.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db.session import init_db, engine
from app.api.routes import router
from app.services.predictor import predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan event handler for startup initialization and shutdown cleanup."""
    print("[Startup] Loading ML models and artifacts...")
    predictor.load_artifacts()

    print("[Startup] Initializing database and seeding records...")
    await init_db()

    yield
    print("[Shutdown] Disposing database engine and cleaning up resources.")
    await engine.dispose()


app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    description="Enterprise-grade commercial EV fleet predictive maintenance API with ML inference, SHAP explainability, and automated ticketing.",
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
    lifespan=lifespan
)

# Configure CORS for local development and deployed frontend clients (e.g., Vercel -> Render)
cors_origins = settings.cors_origins_list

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
