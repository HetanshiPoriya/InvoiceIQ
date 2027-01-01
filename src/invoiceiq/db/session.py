"""Engine and session handling.

SQLite is the default so the project runs with no services at all; Postgres is
what docker-compose brings up. ``create_all`` is enough for a project this
size - a real deployment would use Alembic, and the models are written so that
generating an initial migration from them is mechanical.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from invoiceiq.config import get_settings
from invoiceiq.db.models import Base

_ENGINE = None
_SESSION_FACTORY: sessionmaker[Session] | None = None


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        settings = get_settings()
        url = settings.database_url
        kwargs: dict = {"future": True, "pool_pre_ping": True}
        if url.startswith("sqlite"):
            # A Celery worker and the API touch the same file from different
            # threads; SQLite needs telling that this is allowed.
            kwargs["connect_args"] = {"check_same_thread": False}
            path = url.split("///")[-1]
            if path and path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
        _ENGINE = create_engine(url, **kwargs)
    return _ENGINE


def get_session_factory() -> sessionmaker[Session]:
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None:
        _SESSION_FACTORY = sessionmaker(bind=get_engine(), expire_on_commit=False, future=True)
    return _SESSION_FACTORY


def init_db() -> None:
    """Create any missing tables."""
    Base.metadata.create_all(get_engine())


def reset_db() -> None:
    """Drop and recreate everything. Tests only."""
    engine = get_engine()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope: commit on success, roll back on failure."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _reset_for_tests() -> None:
    """Forget the cached engine so a test can point at a different database."""
    global _ENGINE, _SESSION_FACTORY
    _ENGINE = None
    _SESSION_FACTORY = None
