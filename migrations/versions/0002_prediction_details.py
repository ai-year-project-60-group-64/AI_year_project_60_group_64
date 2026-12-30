"""Store source texts, model scores and account reviews."""

import sqlalchemy as sa
from alembic import op

revision = "0002_prediction_details"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add nullable score, source-text and review columns. Alembic supplies the context; no arguments are required.

    Returns:
        None. The predictions schema is upgraded while existing rows are retained.
    """
    op.add_column("predictions", sa.Column("scores", sa.JSON(), nullable=True))
    op.add_column("predictions", sa.Column("text", sa.Text(), nullable=True))
    op.add_column("predictions", sa.Column("doctor_decision", sa.Text(), nullable=True))


def downgrade() -> None:
    """Remove the three columns added by this revision. No arguments are required.

    Returns:
        None. The base prediction columns and rows remain; values in the removed columns are discarded.
    """
    op.drop_column("predictions", "doctor_decision")
    op.drop_column("predictions", "text")
    op.drop_column("predictions", "scores")
