from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .database import engine, Base
from .models.database_models import models
from .api.routes.health import router as health_router
from .api.routes.documents import router as documents_router
from .api.routes.cases import router as cases_router
from .api.routes.admin import router as admin_router

Base.metadata.create_all(bind=engine)

app = FastAPI(title="VICHARA", version="0.1.0",
              description="Explainable, evidence-grounded legal judgment prediction research platform")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(health_router)
app.include_router(documents_router)
app.include_router(cases_router)
app.include_router(admin_router)
