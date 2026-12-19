"""Tier 1 tests for the OpenAQ S3 archive client. All HTTP is mocked with respx."""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest
import respx

from aerocast.api.errors import UpstreamError
from aerocast.data.openaq import ArchiveClient, archive_key, parse_day_csv

BASE_URL = "https://archive.test"
DAY = date(2026, 12, 13)
URL = f"{BASE_URL}/records/csv.gz/locationid=235/year=2026/month=12/location-235-20261213.csv.gz"
IST = timezone(timedelta(hours=5, minutes=30))
NAME = "Anand Vihar, New Delhi - DPCC-3379575"
HEADER = '"location_id","sensors_id","location","datetime","lat","lon","parameter","units","value"'


def _row(
    *,
    location_id: int = 235,
    when: str = "2026-12-13T00:45:00+05:30",
    parameter: str = "pm25",
    units: str = "µg/m³",
    value: str = "102.0",
) -> str:
    return (
        f'{location_id},12235610,"{NAME}","{when}","28.646835","77.316032",'
        f'"{parameter}","{units}","{value}"'
    )


def _payload(*rows: str, header: str = HEADER) -> bytes:
    return gzip.compress("\n".join([header, *rows, ""]).encode("utf-8"))


class _Sleeper:
    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


@pytest.fixture
def sleeper() -> _Sleeper:
    return _Sleeper()


@pytest.fixture
def http() -> Iterator[httpx.Client]:
    with httpx.Client() as client:
        yield client


def _client(
    http: httpx.Client,
    sleeper: _Sleeper,
    *,
    max_retries: int = 3,
    max_backoff: float = 30.0,
    timeout: float = 10.0,
) -> ArchiveClient:
    return ArchiveClient(
        http,
        base_url=BASE_URL,
        timeout=timeout,
        max_retries=max_retries,
        base_backoff=1.0,
        max_backoff=max_backoff,
        sleep=sleeper,
    )


def test_archive_key_zero_pads_month_and_formats_date() -> None:
    assert archive_key(235, date(2026, 1, 5)) == (
        "records/csv.gz/locationid=235/year=2026/month=01/location-235-20260105.csv.gz"
    )


@respx.mock
def test_archive_fetch_day_requests_expected_url_with_no_auth_header(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    route = respx.get(URL).respond(200, content=_payload(_row()))

    result = _client(http, sleeper).fetch_day(235, DAY)

    assert result is not None
    assert result.location_id == 235
    assert route.call_count == 1
    headers = route.calls.last.request.headers
    assert "authorization" not in headers
    assert "x-api-key" not in headers


@respx.mock
def test_archive_base_url_trailing_slash_is_tolerated(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    respx.get(URL).respond(200, content=_payload(_row()))
    client = ArchiveClient(http, base_url=f"{BASE_URL}/", sleep=sleeper)

    assert client.fetch_day(235, DAY) is not None


@respx.mock
def test_archive_fetch_day_404_returns_none(http: httpx.Client, sleeper: _Sleeper) -> None:
    route = respx.get(URL).respond(404)

    assert _client(http, sleeper).fetch_day(235, DAY) is None
    assert route.call_count == 1
    assert sleeper.waits == []


@respx.mock
def test_archive_fetch_day_403_raises_upstream_error_without_retry(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    route = respx.get(URL).respond(403)

    with pytest.raises(UpstreamError) as excinfo:
        _client(http, sleeper).fetch_day(235, DAY)

    assert route.call_count == 1
    assert sleeper.waits == []
    assert excinfo.value.detail is not None
    assert excinfo.value.detail["status"] == 403


@respx.mock
def test_archive_retries_on_5xx_then_succeeds(http: httpx.Client, sleeper: _Sleeper) -> None:
    route = respx.get(URL).mock(
        side_effect=[httpx.Response(500), httpx.Response(200, content=_payload(_row()))]
    )

    assert _client(http, sleeper).fetch_day(235, DAY) is not None
    assert route.call_count == 2
    assert sleeper.waits == [1.0]


@respx.mock
def test_archive_gives_up_after_max_retries_raises_upstream_error(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    route = respx.get(URL).respond(502)

    with pytest.raises(UpstreamError):
        _client(http, sleeper, max_retries=2).fetch_day(235, DAY)

    assert route.call_count == 3
    assert len(sleeper.waits) == 2


@respx.mock
def test_archive_503_slowdown_backoff_is_exponential_and_capped(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    respx.get(URL).respond(503, text="<Error><Code>SlowDown</Code></Error>")

    with pytest.raises(UpstreamError):
        _client(http, sleeper, max_retries=4, max_backoff=5.0).fetch_day(235, DAY)

    assert sleeper.waits == [1.0, 2.0, 4.0, 5.0]


@respx.mock
def test_archive_retry_after_header_is_honoured_and_capped(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    respx.get(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(429, headers={"Retry-After": "600"}),
            httpx.Response(200, content=_payload(_row())),
        ]
    )

    assert _client(http, sleeper).fetch_day(235, DAY) is not None
    assert sleeper.waits == [7.0, 30.0]


@pytest.mark.parametrize("header", ["Wed, 16 Dec 2026 18:30:00 GMT", "-5", "nan"])
@respx.mock
def test_archive_unusable_retry_after_falls_back_to_backoff(
    http: httpx.Client, sleeper: _Sleeper, header: str
) -> None:
    respx.get(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": header}),
            httpx.Response(200, content=_payload(_row())),
        ]
    )

    assert _client(http, sleeper).fetch_day(235, DAY) is not None
    assert sleeper.waits == [1.0]


@respx.mock
def test_archive_timeout_is_applied(http: httpx.Client, sleeper: _Sleeper) -> None:
    route = respx.get(URL).respond(200, content=_payload(_row()))

    _client(http, sleeper, timeout=3.5).fetch_day(235, DAY)

    assert route.calls.last.request.extensions["timeout"]["read"] == 3.5


@respx.mock
def test_archive_repeated_timeouts_raise_upstream_error(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    route = respx.get(URL).mock(side_effect=httpx.ReadTimeout("slow"))

    with pytest.raises(UpstreamError):
        _client(http, sleeper, max_retries=1).fetch_day(235, DAY)

    assert route.call_count == 2
    assert sleeper.waits == [1.0]


def test_parse_quoted_location_name_with_comma() -> None:
    result = parse_day_csv(_payload(_row()), 235, DAY)

    assert result.name == NAME
    assert result.lat == pytest.approx(28.646835)
    assert result.lon == pytest.approx(77.316032)
    assert len(result.readings) == 1
    assert result.readings[0].value == 102.0
    assert result.readings[0].observed_at == datetime(2026, 12, 13, 0, 45, tzinfo=IST)


def test_parse_keeps_only_model_pollutants() -> None:
    parameters = ["pm25", "pm10", "no2", "so2", "o3", "co", "no", "nox", "temperature"]
    rows = [_row(parameter=name) for name in parameters]

    result = parse_day_csv(_payload(*rows), 235, DAY)

    assert [reading.parameter for reading in result.readings] == parameters[:6]


def test_parse_ignores_non_numeric_value_of_unused_parameter() -> None:
    rows = [_row(), _row(parameter="wind_direction", value="")]

    assert len(parse_day_csv(_payload(*rows), 235, DAY).readings) == 1


def test_parse_reads_utf8_microgram_units() -> None:
    result = parse_day_csv(_payload(_row(parameter="co", value="2300.0")), 235, DAY)

    assert result.readings[0].units == "\u00b5g/m\u00b3"


def test_parse_accepts_hour_ending_midnight_of_next_day() -> None:
    result = parse_day_csv(_payload(_row(when="2026-12-14T00:00:00+05:30")), 235, DAY)

    assert result.readings[0].observed_at == datetime(2026, 12, 14, tzinfo=IST)


@pytest.mark.parametrize(
    "when",
    [
        "2026-12-13T00:00:00+05:30",
        "2026-12-14T00:15:00+05:30",
        "2026-12-12T23:45:00+05:30",
        "2026-12-13T10:00:00",
        "not-a-date",
    ],
)
def test_parse_timestamp_outside_ist_day_raises_upstream_error(when: str) -> None:
    with pytest.raises(UpstreamError):
        parse_day_csv(_payload(_row(when=when)), 235, DAY)


def test_parse_row_for_other_location_raises_upstream_error() -> None:
    with pytest.raises(UpstreamError):
        parse_day_csv(_payload(_row(), _row(location_id=50)), 235, DAY)


def test_parse_missing_column_raises_upstream_error() -> None:
    header = HEADER.replace(',"value"', "")

    with pytest.raises(UpstreamError) as excinfo:
        parse_day_csv(_payload(_row().rsplit(",", 1)[0], header=header), 235, DAY)

    assert "value" in str(excinfo.value.detail)


def test_parse_short_row_raises_upstream_error() -> None:
    with pytest.raises(UpstreamError):
        parse_day_csv(_payload(_row().rsplit(",", 1)[0]), 235, DAY)


@pytest.mark.parametrize("value", ["abc", "", "nan", "inf"])
def test_parse_non_numeric_value_raises_upstream_error(value: str) -> None:
    with pytest.raises(UpstreamError):
        parse_day_csv(_payload(_row(value=value)), 235, DAY)


def test_parse_header_only_file_raises_upstream_error() -> None:
    with pytest.raises(UpstreamError):
        parse_day_csv(_payload(), 235, DAY)


@pytest.mark.parametrize(
    "raw",
    [b"not gzip at all", _payload(_row())[:-12], gzip.compress(b"\xff\xfe\x00bad")],
    ids=["not-gzip", "truncated", "not-utf8"],
)
def test_parse_corrupt_gzip_raises_upstream_error(raw: bytes) -> None:
    with pytest.raises(UpstreamError):
        parse_day_csv(raw, 235, DAY)


LIST_URL = f"{BASE_URL}/"


def _listing(*keys: str, next_page: str | None = None) -> bytes:
    contents = "".join(f"<Contents><Key>{key}</Key></Contents>" for key in keys)
    more = "<IsTruncated>false</IsTruncated>"
    if next_page is not None:
        more = (
            "<IsTruncated>true</IsTruncated>"
            f"<NextContinuationToken>{next_page}</NextContinuationToken>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{contents}{more}</ListBucketResult>"
    ).encode()


def _prefix(year: int, month: int) -> str:
    return f"records/csv.gz/locationid=235/year={year}/month={month:02d}/"


@respx.mock
def test_archive_available_days_lists_month_prefixes_in_range(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    november = respx.get(LIST_URL, params={"list-type": "2", "prefix": _prefix(2026, 11)}).respond(
        200,
        content=_listing(archive_key(235, date(2026, 11, 1)), archive_key(235, date(2026, 11, 30))),
    )
    december = respx.get(LIST_URL, params={"list-type": "2", "prefix": _prefix(2026, 12)}).respond(
        200, content=_listing(archive_key(235, date(2026, 12, 13)))
    )

    days = _client(http, sleeper).available_days(235, date(2026, 11, 15), date(2026, 12, 13))

    assert days == {date(2026, 11, 30), date(2026, 12, 13)}
    assert november.call_count == 1
    assert december.call_count == 1


@respx.mock
def test_archive_available_days_follows_continuation_token(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    route = respx.get(LIST_URL).mock(
        side_effect=[
            httpx.Response(
                200, content=_listing(archive_key(235, date(2026, 12, 1)), next_page="next+page=")
            ),
            httpx.Response(200, content=_listing(archive_key(235, date(2026, 12, 2)))),
        ]
    )

    days = _client(http, sleeper).available_days(235, date(2026, 12, 1), date(2026, 12, 31))

    assert days == {date(2026, 12, 1), date(2026, 12, 2)}
    assert route.call_count == 2
    assert route.calls.last.request.url.params["continuation-token"] == "next+page="


@pytest.mark.parametrize(
    "body",
    [
        b"<ListBucketResult",
        b"<Error><Code>AccessDenied</Code></Error>",
        _listing("records/csv.gz/unexpected.txt"),
        _listing(f"{_prefix(2026, 12)}location-235-20261340.csv.gz"),
        b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        b"<IsTruncated>true</IsTruncated></ListBucketResult>",
    ],
    ids=["unclosed", "wrong-root", "unknown-key", "impossible-date", "truncated-no-token"],
)
@respx.mock
def test_archive_available_days_malformed_xml_raises_upstream_error(
    http: httpx.Client, sleeper: _Sleeper, body: bytes
) -> None:
    respx.get(LIST_URL).respond(200, content=body)

    with pytest.raises(UpstreamError):
        _client(http, sleeper).available_days(235, date(2026, 12, 1), date(2026, 12, 31))


@respx.mock
def test_archive_available_days_empty_month_returns_empty_set(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    respx.get(LIST_URL).respond(200, content=_listing())

    client = _client(http, sleeper)

    assert client.available_days(235, date(2026, 12, 1), date(2026, 12, 31)) == set()


@respx.mock
def test_archive_available_days_missing_bucket_raises_upstream_error(
    http: httpx.Client, sleeper: _Sleeper
) -> None:
    respx.get(LIST_URL).respond(404)

    with pytest.raises(UpstreamError):
        _client(http, sleeper).available_days(235, date(2026, 12, 1), date(2026, 12, 31))


@respx.mock
def test_archive_available_days_retries_on_5xx(http: httpx.Client, sleeper: _Sleeper) -> None:
    respx.get(LIST_URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, content=_listing())]
    )

    _client(http, sleeper).available_days(235, date(2026, 12, 1), date(2026, 12, 31))

    assert sleeper.waits == [1.0]


def test_parse_records_sensor_id() -> None:
    result = parse_day_csv(_payload(_row()), 235, DAY)

    assert result.readings[0].sensor_id == 12235610
