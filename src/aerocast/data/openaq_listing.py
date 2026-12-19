"""Parsing of the archive's S3 ListObjectsV2 responses.

Listing ``records/csv.gz/locationid={id}/year={YYYY}/month={MM}/`` returns XML
in the S3 namespace, at most 1000 keys a page, with a continuation token when
there are more.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from xml.etree import ElementTree

from aerocast.api.errors import UpstreamError

_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


@dataclass(frozen=True)
class ListingPage:
    """The file days on one page of a listing, and where the next page starts."""

    days: frozenset[date]
    next_token: str | None


def month_prefixes(location_id: int, start: date, end: date) -> Iterator[str]:
    """Yield the key prefix of every month from ``start`` to ``end`` inclusive.

    Args:
        location_id: OpenAQ location ID.
        start: First day of the range.
        end: Last day of the range. Nothing is yielded if it precedes ``start``.

    Yields:
        One prefix per calendar month, oldest first.
    """
    if end < start:
        return
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield f"records/csv.gz/locationid={location_id}/year={year}/month={month:02d}/"
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def parse_listing(body: bytes, location_id: int) -> ListingPage:
    """Parse one ListObjectsV2 response for a location's month prefix.

    Args:
        body: The XML as downloaded.
        location_id: Location the listing was requested for.

    Returns:
        The days that have a file, and the continuation token if truncated.

    Raises:
        UpstreamError: if the XML is malformed, is not a listing, holds a key
            that is not a day file of this location, or is truncated without
            a token.
    """
    name = re.compile(rf"/location-{location_id}-(\d{{8}})\.csv\.gz$")
    try:
        # Expat bounds entity expansion, and ElementTree fetches no external entities.
        root = ElementTree.fromstring(body)  # noqa: S314
        if root.tag != f"{_NS}ListBucketResult":
            raise ValueError("response is not a bucket listing")
        days: set[date] = set()
        for key in root.iter(f"{_NS}Key"):
            match = name.search(key.text or "")
            if match is None:
                raise ValueError("unexpected object key")
            days.add(datetime.strptime(match.group(1), "%Y%m%d").date())
        token = None
        if root.findtext(f"{_NS}IsTruncated") == "true":
            token = root.findtext(f"{_NS}NextContinuationToken")
            if not token:
                raise ValueError("truncated listing has no continuation token")
    except (ElementTree.ParseError, ValueError) as error:
        raise UpstreamError(
            "archive listing could not be parsed",
            detail={"location_id": location_id, "reason": str(error)},
        ) from error
    return ListingPage(days=frozenset(days), next_token=token)
