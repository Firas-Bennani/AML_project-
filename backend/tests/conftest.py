"""Backend tests run against the real AI service, in process. No mock model."""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "ai")]
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["BACKEND_SEED_DEMO"] = "false"
os.environ["BACKEND_RESCORE_INTERVAL_SECONDS"] = "3600"
os.environ.pop("DATABASE_URL", None)
os.environ.pop("SECRET_KEY", None)
os.environ.pop("LLM_MODEL", None)       # tests never call a paid model

import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import seed as seed_module  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402
from app.services import ai_client, investigations  # noqa: E402
from service import app as ai_app  # noqa: E402


class AI:
    down = False


@pytest.fixture(scope="session")
def ai():
    with TestClient(ai_app) as c:
        async def post(path, req):
            if AI.down:
                raise ai_client.AIServiceUnavailable("test")
            r = c.post(path, json=req.model_dump(mode="json"))
            r.raise_for_status()
            return r.json()
        async def events(req):
            if AI.down:
                raise httpx.ConnectError("test")
            for line in c.post("/investigate", json=req.model_dump(mode="json")).text.splitlines():
                yield json.loads(line)
        ai_client._post = post
        investigations._events = events
        yield AI


@pytest.fixture(scope="session")
def client(ai):
    from app.jobs import rescore_scheduler as job
    job.start_scheduler = lambda: None
    import app.main as main
    main.start_scheduler = lambda: None
    with TestClient(app) as c:
        db = SessionLocal()
        seed_module.seed(db)
        db.close()
        yield c


@pytest.fixture()
def db(client):
    s = SessionLocal()
    yield s
    s.close()


@pytest.fixture(scope="session")
def login(client):
    cache = {}

    def _login(role):
        if role not in cache:
            r = client.post("/auth/login", json={"email": f"{role}@aml.com", "password": f"{role.title()}123"})
            cache[role] = {"Authorization": f"Bearer {r.json()['access_token']}"}
        return cache[role]
    return _login
