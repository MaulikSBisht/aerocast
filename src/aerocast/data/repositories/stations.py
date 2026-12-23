"""Station reads and writes."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from aerocast.db.models import Station


class StationRecord(BaseModel):
    """A monitoring station to insert or update."""

    model_config = ConfigDict(frozen=True)

    id: int = Field(ge=0, description="Station index in the model's station axis.")
    openaq_location_id: int = Field(ge=0)
    name: str = Field(min_length=1, description="Model slot name.")
    archive_name: str = Field(min_length=1, description="The archive's name for the location.")
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)


def upsert_stations(session: Session, records: Sequence[StationRecord]) -> int:
    """Insert stations, updating any that already exist.

    Args:
        session: An open session.
        records: Stations to write. An empty sequence is a no-op.

    Returns:
        The number of rows written.
    """
    if not records:
        return 0

    statement = insert(Station).values([record.model_dump() for record in records])
    statement = statement.on_conflict_do_update(
        index_elements=[Station.id],
        set_={
            "openaq_location_id": statement.excluded.openaq_location_id,
            "name": statement.excluded.name,
            "archive_name": statement.excluded.archive_name,
            "latitude": statement.excluded.latitude,
            "longitude": statement.excluded.longitude,
        },
    )
    session.execute(statement)
    return len(records)


def list_stations(session: Session) -> list[Station]:
    """Return every station, ordered by station index.

    Args:
        session: An open session.

    Returns:
        The stations, ordered by ``id``.
    """
    return list(session.scalars(select(Station).order_by(Station.id)).all())


def get_station(session: Session, station_id: int) -> Station | None:
    """Return one station.

    Args:
        session: An open session.
        station_id: The station index.

    Returns:
        The station, or ``None`` if no such index exists.
    """
    return session.get(Station, station_id)
