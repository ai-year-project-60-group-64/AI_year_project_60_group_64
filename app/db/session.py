from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker


def make_engine(url: str) -> Engine:
    """Create a SQLAlchemy engine with SQLite or pooled server settings.

    Args:
        url: SQLAlchemy connection URL for the selected database.

    Returns:
        Engine: Configured engine; SQLite permits use across request threads.
    """
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_pre_ping=True)


def get_db(request: Request) -> Iterator[Session]:
    """Provide a database session for the current request and close it afterwards.

    Args:
        request: HTTP request whose application state contains the session factory.

    Returns:
        Iterator[Session]: Generator yielding one request-scoped SQLAlchemy session.
    """
    factory: sessionmaker[Session] = request.app.state.session_factory
    with factory() as session:
        yield session


DB = Annotated[Session, Depends(get_db)]
