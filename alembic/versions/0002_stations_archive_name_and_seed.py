"""Add stations.archive_name and seed the ten model stations.

Decision D8 (train-faithful, 2026-12-17): each model slot is fed the OpenAQ
location ID its training data was downloaded from. The research repo's ID list
is shifted, so for slots 0 to 6 that location is a neighbouring station, not
the one the slot is named after. ``name`` stays the model's slot name;
``archive_name``, ``latitude`` and ``longitude`` describe where the data really
comes from, as read from the archive on 2026-12-17.

Revision ID: 7f3a9c1e5b20
Revises: dc191a0a48b1
Create Date: 2026-12-17
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "7f3a9c1e5b20"
down_revision: str | None = "dc191a0a48b1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_stations = sa.table(
    "stations",
    sa.column("id", sa.SmallInteger),
    sa.column("openaq_location_id", sa.Integer),
    sa.column("name", sa.Text),
    sa.column("archive_name", sa.Text),
    sa.column("latitude", sa.Double),
    sa.column("longitude", sa.Double),
)

# (slot name, location ID, archive name, latitude, longitude), in model order.
_SEED: tuple[tuple[str, int, str, float, float], ...] = (
    ("anand_vihar", 8472, "Bawana, Delhi - DPCC", 28.776200, 77.051074),
    ("bawana", 11603, "Chandni Chowk, Delhi - IITM", 28.656756, 77.227234),
    ("chandni_chowk", 6931, "Dwarka-Sector 8, Delhi - DPCC", 28.571027, 77.071901),
    ("dwarka_sector8", 6924, "Indirapuram, Ghaziabad - UPPCB", 28.646233, 77.358075),
    ("indirapuram", 8235, "Jahangirpuri, Delhi - DPCC", 28.732820, 77.170633),
    ("lodhi_road", 7005, "Loni, Ghaziabad - UPPCB", 28.757294, 77.278792),
    ("loni", 8239, "Okhla Phase-2, Delhi - DPCC", 28.530785, 77.271255),
    ("rohini", 10831, "Rohini, Delhi - DPCC", 28.732528, 77.119920),
    ("sector1_noida", 6980, "Sector-1, Noida - UPPCB", 28.589247, 77.321962),
    ("wazirpur", 8915, "Wazirpur, Delhi - DPCC", 28.699793, 77.165453),
)


def upgrade() -> None:
    """Apply the migration."""
    # No earlier revision or job writes stations, so NOT NULL needs no default.
    op.add_column("stations", sa.Column("archive_name", sa.Text(), nullable=False))
    op.bulk_insert(
        _stations,
        [
            {
                "id": index,
                "openaq_location_id": location_id,
                "name": name,
                "archive_name": archive_name,
                "latitude": latitude,
                "longitude": longitude,
            }
            for index, (name, location_id, archive_name, latitude, longitude) in enumerate(_SEED)
        ],
    )


def downgrade() -> None:
    """Revert the migration. Deleting the stations cascades to their rows."""
    op.execute(_stations.delete().where(_stations.c.id.in_(range(len(_SEED)))))
    op.drop_column("stations", "archive_name")
