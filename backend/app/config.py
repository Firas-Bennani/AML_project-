"""Settings. Everything has a safe default so `docker compose up` works alone."""
import os
import secrets
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "."))
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{DATA_DIR / 'aml.db'}"
SEED_DEMO = os.getenv("BACKEND_SEED_DEMO", "true").lower() == "true"


def _secret_key() -> str:
    """Use SECRET_KEY if set, else create one and keep it next to the database.

    A placeholder copied from .env.example must never sign real tokens.
    """
    value = os.getenv("SECRET_KEY", "")
    if value and "replace" not in value:
        if len(value) < 32:
            raise RuntimeError("SECRET_KEY must have at least 32 characters")
        return value
    path = DATA_DIR / ".secret_key"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(48))
        path.chmod(0o600)
    return path.read_text().strip()


SECRET_KEY = _secret_key()
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("BACKEND_JWT_EXPIRE_MINUTES", "480"))
MAX_LOGIN_ATTEMPTS = 5

# Analyst performance report
RED_FLAG_DISMISSAL_RATE = 80
RED_FLAG_MIN_TRANSACTIONS = 5
SEVERITY_CRITICAL = 0.85
SEVERITY_HIGH = 0.75

DEFAULT_PAGE_SIZE = 20
DEFAULT_PAGE_START = 0
ALL_TIME_START = "2000-01-01"
