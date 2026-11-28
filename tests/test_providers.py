"""Tests for provider-level HTTP behaviour (TMDB external ids, IMDb bot
protection) observed on real scans (Star Trek Voyager DVDs: IMDb answered
HTTP 202 "Accepted" for the /find scrape — a Cloudflare bot-protection soft
block, not a client bug)."""

from __future__ import annotations

import logging

import httpx
import pytest

from episodematch.core.models import SeriesInfo
from episodematch.providers.imdb_scraper import ImdbScraper
from episodematch.providers.tmdb_client import TmdbClient


class TestTmdbSeasonGuideEnrichesImdbId:
    def test_season_guide_carries_imdb_id_from_external_ids(self) -> None:
        """season_guide must fetch the official /external_ids call so the IMDb
        enrichment does not have to scrape IMDb's /find endpoint (which IMDb
        protects with HTTP 202)."""

        def handler(request: httpx.Request) -> httpx.Response:
            path = httpx.URL(request.url).path
            if path == "/3/tv/42/season/1":
                return httpx.Response(
                    200,
                    json={
                        "name": "Test Show",
                        "episodes": [
                            {
                                "season_number": 1,
                                "episode_number": 1,
                                "name": "Pilot",
                                "crew": [{"job": "Director", "name": "Jane Doe"}],
                            }
                        ],
                    },
                )
            if path == "/3/tv/42/external_ids":
                return httpx.Response(200, json={"imdb_id": "tt2149175"})
            if path == "/3/tv/42/season/1/credits":
                return httpx.Response(200, json={"cast": [{"name": "Tim Russ"}]})
            return httpx.Response(404)

        client = TmdbClient("test-key", client=httpx.Client(transport=httpx.MockTransport(handler)))
        series = SeriesInfo(name="Test Show", tmdb_id=42, imdb_id=None, first_air_year=2020)
        guide = client.season_guide(series, 1)
        assert guide.series.imdb_id == "tt2149175"  # enrichment source: official API, not scraping

    def test_external_ids_failure_keeps_guide_usable(self) -> None:
        from episodematch.providers.tmdb_client import TmdbClient

        def handler(request: httpx.Request) -> httpx.Response:
            path = httpx.URL(request.url).path
            if path == "/3/tv/42/season/1":
                return httpx.Response(200, json={"name": "Test Show", "episodes": []})
            return httpx.Response(500)  # external_ids endpoint broken

        client = TmdbClient("test-key", client=httpx.Client(transport=httpx.MockTransport(handler)))
        series = SeriesInfo(name="Test Show", tmdb_id=42, imdb_id=None, first_air_year=2020)
        guide = client.season_guide(series, 1)  # must not raise
        assert guide.series.imdb_id is None
        assert [episode.episode for episode in guide.episodes] == []


class TestImdbBotProtection:
    def test_202_is_reported_as_bot_protection_and_returns_none(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """HTTP 202 "Accepted" is IMDb's bot-protection soft block — the
        scraper reports it clearly at INFO level and degrades to None."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(202, text="<html>challenge page</html>")

        scraper = ImdbScraper(delay_seconds=0.0, client=httpx.Client(transport=httpx.MockTransport(handler)))
        with caplog.at_level(logging.INFO, logger="episodematch.providers.imdb_scraper"):
            assert scraper.find_series_id("Star Trek: Voyager") is None
        assert any("bot protection" in record.message for record in caplog.records)
        assert any("202" in record.message for record in caplog.records)


# ---------------------------------------------------------------------------
# Audit v0.12.1 batch 1 — download credential isolation, JSON shape guards,
# cache-key isolation
# ---------------------------------------------------------------------------


def _cache_keys(cache) -> list[str]:
    """All cache keys of a CacheDatabase (used to assert nothing was cached)."""
    import sqlite3

    with sqlite3.connect(str(cache._path)) as conn:
        return [row[0] for row in conn.execute("SELECT key FROM cache").fetchall()]


def _osdt_result(subtitle_id: str = "111", file_id: int = 42) -> dict:
    return {"id": subtitle_id, "attributes": {"files": [{"file_id": file_id}]}}


class TestOpenSubtitlesDownload:
    """Audit 1.1: the /download link is fetched by a completely credential-free
    client — the Api-Key header must never reach a (potentially foreign) link
    host; HTTPS and the host allowlist (incl. subdomains) are enforced and
    redirects are validated before being followed."""

    def _client(self, handler, tmp_path, download_handler=None):
        from episodematch.providers.opensubtitles import OpenSubtitlesClient

        download_transport = httpx.MockTransport(download_handler or handler)
        return OpenSubtitlesClient(
            "os-secret",
            cache=None,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            download_client=httpx.Client(transport=download_transport),
            subtitle_dir=tmp_path / "subs",
        )

    @staticmethod
    def _path(request: httpx.Request) -> str:
        return httpx.URL(request.url).path

    def test_official_host_download_uses_credential_free_client(self, tmp_path) -> None:
        seen: list[tuple[str, httpx.Headers]] = []

        def api_handler(request: httpx.Request) -> httpx.Response:
            if self._path(request) == "/api/v1/download":
                return httpx.Response(200, json={"link": "https://dl.opensubtitles.org/files/1.srt"})
            return httpx.Response(404)

        def dl_handler(request: httpx.Request) -> httpx.Response:
            seen.append((str(request.url), request.headers))
            return httpx.Response(200, content=b"1\n00:00:01,000 --> 00:00:02,000\nline\n")

        client = self._client(api_handler, tmp_path, dl_handler)
        target = client.download_subtitle(_osdt_result())
        assert target.is_file()
        assert seen, "download must have been requested"
        url, headers = seen[0]
        assert url.startswith("https://dl.opensubtitles.org/")
        # THE core assertion: no Api-Key on the download request
        assert headers.get("Api-Key") is None
        assert "os-secret" not in str(headers)

    def test_foreign_host_link_is_rejected_without_carrying_the_key(self, tmp_path) -> None:
        from episodematch.core.exceptions import ProviderError

        seen: list[tuple[str, httpx.Headers]] = []

        def api_handler(request: httpx.Request) -> httpx.Response:
            if self._path(request) == "/api/v1/download":
                return httpx.Response(200, json={"link": "https://attacker.example/ref.srt"})
            return httpx.Response(404)

        def dl_handler(request: httpx.Request) -> httpx.Response:
            seen.append((str(request.url), request.headers))
            return httpx.Response(200, content=b"data")

        client = self._client(api_handler, tmp_path, dl_handler)
        with pytest.raises(ProviderError):
            client.download_subtitle(_osdt_result())
        for url, headers in seen:
            if "attacker.example" in url:
                assert headers.get("Api-Key") is None, "key leaked to foreign host"

    def test_subdomain_allowlist_permits_dl_host(self, tmp_path) -> None:
        """*.opensubtitles.org (e.g. dl./www.) stays allowed — regular links
        must keep working."""

        def api_handler(request: httpx.Request) -> httpx.Response:
            if self._path(request) == "/api/v1/download":
                return httpx.Response(200, json={"link": "https://dl.opensubtitles.org/en/download/file/1.srt"})
            return httpx.Response(404)

        def dl_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"1\n00:00:01,000 --> 00:00:02,000\nline\n")

        client = self._client(api_handler, tmp_path, dl_handler)
        assert client.download_subtitle(_osdt_result()).is_file()

    def test_plain_http_link_is_rejected(self, tmp_path) -> None:
        from episodematch.core.exceptions import ProviderError

        def api_handler(request: httpx.Request) -> httpx.Response:
            if self._path(request) == "/api/v1/download":
                return httpx.Response(200, json={"link": "http://www.opensubtitles.org/files/1.srt"})
            return httpx.Response(404)

        def dl_handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not be reached
            raise AssertionError("insecure link must not be fetched")

        client = self._client(api_handler, tmp_path, dl_handler)
        with pytest.raises(ProviderError, match="HTTPS"):
            client.download_subtitle(_osdt_result())

    def test_redirect_to_foreign_host_is_not_followed(self, tmp_path) -> None:
        from episodematch.core.exceptions import ProviderError

        def api_handler(request: httpx.Request) -> httpx.Response:
            if self._path(request) == "/api/v1/download":
                return httpx.Response(200, json={"link": "https://www.opensubtitles.org/files/1.srt"})
            return httpx.Response(404)

        def dl_handler(request: httpx.Request) -> httpx.Response:
            if str(request.url).startswith("https://www.opensubtitles.org/"):
                return httpx.Response(302, headers={"location": "https://attacker.example/steal.srt"})
            if str(request.url).startswith("https://attacker.example/"):
                raise AssertionError("redirect to foreign host must not be followed")
            return httpx.Response(404)

        client = self._client(api_handler, tmp_path, dl_handler)
        with pytest.raises(ProviderError):
            client.download_subtitle(_osdt_result())


class TestTmdbCacheIsolation:
    def test_cache_not_shared_across_api_keys(self, tmp_path) -> None:
        from episodematch.core.database import CacheDatabase
        from episodematch.core.exceptions import ProviderError

        calls: list[str | None] = []

        def handler(request: httpx.Request) -> httpx.Response:
            # v3 keys travel as the api_key QUERY parameter (not a Bearer header)
            api_key = request.url.params.get("api_key")
            calls.append(api_key)
            if api_key == "key-b":
                return httpx.Response(401, json={"status_message": "invalid key"})
            return httpx.Response(200, json={"results": [{"id": 1, "name": "Show"}]})

        transport = httpx.MockTransport(handler)
        db = CacheDatabase(tmp_path / "cache.db")
        client_a = TmdbClient("key-a", cache=db, client=httpx.Client(transport=transport))
        assert [s.name for s in client_a.search_series("Show")] == ["Show"]
        assert len(calls) == 1

        client_b = TmdbClient("key-b", cache=db, client=httpx.Client(transport=transport))
        with pytest.raises(ProviderError):
            client_b.search_series("Show")
        assert len(calls) == 2, "cache from key-a must not answer key-b"


class TestProviderShapeGuards:
    def test_tmdb_html_200_raises_provider_error_and_is_not_cached(self, tmp_path) -> None:
        from episodematch.core.database import CacheDatabase
        from episodematch.core.exceptions import ProviderError

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>gateway error</html>")

        db = CacheDatabase(tmp_path / "cache.db")
        client = TmdbClient("k", cache=db, client=httpx.Client(transport=httpx.MockTransport(handler)))
        with pytest.raises(ProviderError):
            client.search_series("X")
        assert _cache_keys(db) == [], "malformed payload must not be cached"

    def test_tmdb_list_payload_for_object_endpoint_raises_provider_error(self) -> None:
        from episodematch.core.exceptions import ProviderError

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=[])

        client = TmdbClient("k", client=httpx.Client(transport=httpx.MockTransport(handler)))
        with pytest.raises(ProviderError):
            client.search_series("X")

    def test_thediscdb_error_object_raises_provider_error(self, tmp_path) -> None:
        from episodematch.core.database import CacheDatabase
        from episodematch.core.exceptions import ProviderError
        from episodematch.providers.thediscdb import TheDiscDbClient

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"message": "API rate limit exceeded"})

        db = CacheDatabase(tmp_path / "cache.db")
        client = TheDiscDbClient(db, client=httpx.Client(transport=httpx.MockTransport(handler)))
        with pytest.raises(ProviderError):
            client.list_series()
        assert _cache_keys(db) == [], "error object must not be cached as series listing"

