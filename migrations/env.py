from alembic import context
from app.core.config import Settings
from app.db.models import Base
from app.db.session import make_engine

settings = Settings()  # type: ignore[call-arg]


def run_migrations() -> None:
    if context.is_offline_mode():
        context.configure(url=settings.database_url, target_metadata=Base.metadata,
                          literal_binds=True, dialect_opts={"paramstyle": "named"}, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()
    else:
        engine = make_engine(settings.database_url)
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
            with context.begin_transaction():
                context.run_migrations()
        engine.dispose()


run_migrations()
