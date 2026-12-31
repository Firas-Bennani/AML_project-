import logging
import os
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from app.config import SEED_DEMO
from app.database import init_db
from app.jobs.rescore_scheduler import start_scheduler, stop_scheduler
from app.models import alert, audit_log, investigation, transaction, user  # noqa: F401  (register the tables)
from app.routes import auth, transactions, alerts, audit_logs, investigations, reports, users
from app.services.investigations import close_interrupted
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=os.getenv("BACKEND_LOG_LEVEL", "INFO"))

limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    if SEED_DEMO:
        from seed import seed_if_empty
        seed_if_empty()
    close_interrupted()
    start_scheduler()
    yield
    stop_scheduler()


app = FastAPI(title="AML Platform API", version="2.0.0", lifespan=lifespan,
              description="Transaction monitoring, alerts and human-reviewed case notes.")

_cors_origins = [
    o.strip()
    for o in os.getenv(
        "BACKEND_CORS_ORIGINS",
        "http://localhost:3000,http://localhost:5173",
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.state.limiter = limiter

app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal server error occurred. Please try again later."
        },
    )


app.include_router(auth.router)
app.include_router(users.router)
app.include_router(transactions.router)
app.include_router(alerts.router)
app.include_router(investigations.router)
app.include_router(audit_logs.router)
app.include_router(reports.router)


@app.get("/")
def root():
    return {"message": "AML Platform is running", "status": "ok"}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}
