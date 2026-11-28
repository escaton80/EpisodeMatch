"""SubDL REST client: alternative reference-subtitle source (pillar 2).

SubDL (https://subdl.com) offers a much more generous free tier than
OpenSubtitles (2,000 API requests/day; anonymous downloads 300/day per IP),
which makes it the practical choice when the OpenSubtitles 5-downloads-per-24h
limit is exhausted. API key from the SubDL account panel.

Search:  GET https://api.subdl.com/api/v1/subtitles
             ?api_key=…&tmdb_id=…&type=tv&season_number=…&episode_number=…&languages=EN,DE
Download: https://dl.subdl.com/<relative url from the result>  → ZIP archive
          containing .srt files (extracted here with the stdlib zipfile).
"""

from __future__ import annotations

import io
import logging
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx

from episodematch.core.database import CacheDatabase
from episodematch.core.exceptions import ProviderError, RateLimitError
from episodematch.core.models import SubtitleLine, Transcript
from episodematch.extractors.subtitle_extractor import parse_srt
from episodematch.providers.url_guard import UrlPolicyError, fetch_with_validated_redirects, is_allowed_https_url

logger = logging.getLogger(__name__)

SUBDL_API_BASE = "https://api3.subdl.com/api/v1"  # api.subdl.com does not resolve (stale docs)
SUBDL_DOWNLOAD_HOST = "https://dl.subdl.com"

# Audit v0.12.1 batch 1 (1.2): result URLs are fetched only within this host
# allowlist (subdomains included) over HTTPS — relative result paths are
# resolved against SUBDL_DOWNLOAD_HOST, absolute foreign/insecure URLs are
# skipped, and redirect hops are validated too.
SUBDL_DOWNLOAD_HOSTS = ("subdl.com",)

#: Transient 429 "service_busy" responses are retried only when the hint is short.
_MAX_THROTTLE_WAIT = 15.0


def _parse_retry_after(response: httpx.Response) -> float:
    """Seconds to wait for a 429 — the RAW hint, deliberately unclamped
    (audit v0.12.1 batch 5, 5.5c): the retry decision must see the original
    value, a long daily-quota hint must fail fast instead of being retried as
    a short throttle. Prefers the JSON body's retryAfterSeconds."""
    try:
        payload = response.json()
        seconds = float(payload.get("retryAfterSeconds") or 0)
        if seconds > 0:
            return seconds
    except (ValueError, AttributeError):
        pass
    header = response.headers.get("retry-after") or response.headers.get("x-ratelimit-reset") or "0"
    try:
        return max(0.0, float(header))
    except ValueError:
        return 1.0


def to_subdl_languages(languages: str | None) -> str:
    """Normalize an OpenSubtitles-style language spec ("de,en") to SubDL's
    uppercase 2-letter form ("EN,DE"). Unknown codes pass through uppercase."""
    parts: list[str] = []
    for code in (languages or "").split(","):
        cleaned = code.strip().upper()
        if cleaned and cleaned not in parts:
            parts.append(cleaned[:2] if len(cleaned) > 2 else cleaned)
    return ",".join(parts)


#: Audit 1.3 — unambiguous episode markers for season-pack member names. Bare
#: 3-digit numbers ("205") are deliberately NEVER read as episodes (years,
#: codec/quality tags): each pattern carries a separator or letter context.
_SE_E_PATTERN = re.compile(r"\bs(\d{1,2})\s*e(\d{1,3})\b", re.IGNORECASE)  # S02E05
_NXN_PATTERN = re.compile(r"\b(\d{1,2})x(\d{1,3})\b", re.IGNORECASE)  # 2x05
_E_ONLY_PATTERN = re.compile(r"(?<![a-z0-9])e(\d{1,3})(?!\d)", re.IGNORECASE)  # E05


def _select_episode_members(
    parsed: list[tuple[str, list[SubtitleLine]]],
    *,
    season: int,
    episode: int,
) -> list[tuple[str, list[SubtitleLine]]]:
    """Filter an archive's parsed members down to those identifying the
    requested episode.

    Multi-member archives (season/range packs) must yield the requested
    episode's SRT, not the longest file: ``S02E05`` / ``2x05`` match season
    AND episode, a standalone ``E05`` matches the episode only; a member whose
    marker names a DIFFERENT season/episode is rejected. Single-member
    archives pass through only when their name carries no episode marker at
    all (per-episode downloads often have generic names) — an explicit marker
    naming another episode is honored and the candidate is rejected. When no
    member carries a matching marker the result is empty — the caller abstains
    (skips the candidate) instead of guessing.
    """
    if len(parsed) <= 1:
        if not parsed:
            return []
        base = Path(parsed[0][0]).name.lower()
        se = _SE_E_PATTERN.search(base)
        nxn = _NXN_PATTERN.search(base)
        if se is not None or nxn is not None:
            marker_season, marker_episode = (
                (int(se.group(1)), int(se.group(2))) if se is not None else (int(nxn.group(1)), int(nxn.group(2)))
            )
            return list(parsed) if (marker_season == season and marker_episode == episode) else []
        e_only = _E_ONLY_PATTERN.search(base)
        if e_only is not None and int(e_only.group(1)) != episode:
            return []
        return list(parsed)
    matched: list[tuple[str, list[SubtitleLine]]] = []
    for name, lines in parsed:
        base = Path(name).name.lower()
        se = _SE_E_PATTERN.search(base)
        nxn = _NXN_PATTERN.search(base)
        if se is not None or nxn is not None:
            marker_season, marker_episode = (
                (int(se.group(1)), int(se.group(2))) if se is not None else (int(nxn.group(1)), int(nxn.group(2)))
            )
            if marker_season == season and marker_episode == episode:
                matched.append((name, lines))
            continue
        e_only = _E_ONLY_PATTERN.search(base)
        if e_only is not None and int(e_only.group(1)) == episode:
            matched.append((name, lines))
    return matched


class SubDlClient:
    """Searches and downloads reference subtitles from SubDL.

    Implements the same ``reference_transcript`` contract as
    :class:`~episodematch.providers.opensubtitles.OpenSubtitlesClient`, so the
    pipeline can swap between sources via configuration.
    """

    SOURCE_NAME = "SubDL"

    def __init__(
        self,
        api_key: str,
        cache: CacheDatabase | None = None,
        *,
        client: httpx.Client | None = None,
        subtitle_dir: Path | None = None,
    ) -> None:
        if not api_key:
            raise ProviderError(
                "SubDL API key is missing",
                provider="subdl",
                hint="Set EPISODEMATCH_SUBDL_API_KEY or add it in the settings view (free at subdl.com).",
            )
        self._api_key = api_key
        self._cache = cache
        self._client = client
        self._owns_client = client is None
        self._subtitle_dir = Path(subtitle_dir) if subtitle_dir else Path.cwd() / "data" / "subtitles"
        self._subtitle_dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            # follow_redirects=False: redirect hops are walked and validated by
            # fetch_with_validated_redirects (audit 1.2) — never auto-followed.
            self._client = httpx.Client(
                follow_redirects=False,
                timeout=30.0,
                headers={"User-Agent": "EpisodeMatch v0.1.0", "Accept": "application/json"},
            )
        return self._client

    # -- low level ------------------------------------------------------------------

    def _get(self, url: str, params: dict[str, Any]) -> dict:
        attempts = 0
        while True:
            attempts += 1
            try:
                response = self.client.get(url, params=params)
            except httpx.HTTPError as exc:
                raise ProviderError(f"SubDL request failed: {exc}", provider="subdl") from exc
            if response.status_code == 402:
                raise RateLimitError(
                    f"SubDL limit hit (HTTP 402): {response.text[:150]}",
                    provider="subdl",
                    status_code=402,
                )
            if response.status_code == 429:
                # SubDL returns transient "service_busy" 429s (often with a
                # retryAfterSeconds hint) when a scan searches many episodes
                # back to back. Retry briefly instead of losing the episode's
                # reference; give up once the throttle looks persistent.
                # Audit v0.12.1 batch 5 (5.5c): compare the RAW hint against
                # the cap BEFORE clamping — a long daily quota (3600 s) must
                # fail fast, not retry twice with 15 s sleeps.
                retry_after = _parse_retry_after(response)
                if retry_after <= _MAX_THROTTLE_WAIT and attempts <= 2:
                    time.sleep(retry_after)
                    continue
                raise RateLimitError(
                    f"SubDL limit hit (HTTP 429): {response.text[:150]}",
                    provider="subdl",
                    status_code=429,
                )
            break
        if response.status_code != 200:
            raise ProviderError(
                f"SubDL returned HTTP {response.status_code}: {response.text[:150]}",
                provider="subdl",
                status_code=response.status_code,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            # Audit B6: proxies/CDNs sometimes answer 200 with an HTML error page.
            raise ProviderError(
                f"SubDL returned a 200 response that is not JSON: {response.text[:150]!r}",
                provider="subdl",
            ) from exc
        if payload.get("status") is False:
            error = str(payload.get("error") or "unknown SubDL error")
            raise ProviderError(f"SubDL error: {error}", provider="subdl")
        return payload

    def search_episode_subtitles(
        self,
        *,
        tmdb_id: int | None = None,
        imdb_id: str | None = None,
        season: int | None = None,
        episode: int | None = None,
        languages: str = "en",
    ) -> list[dict[str, Any]]:
        """Search episode subtitles; returns the raw ``subtitles`` result dicts."""
        params: dict[str, Any] = {"api_key": self._api_key, "type": "tv", "languages": to_subdl_languages(languages)}
        if tmdb_id is not None:
            params["tmdb_id"] = str(tmdb_id)
        elif imdb_id is not None:
            params["imdb_id"] = imdb_id.replace("tt", "")
        else:
            raise ProviderError("SubDL search needs tmdb_id or imdb_id", provider="subdl")
        if season is not None:
            params["season_number"] = str(season)
        if episode is not None:
            params["episode_number"] = str(episode)
        payload = self._get(f"{SUBDL_API_BASE}/subtitles", params)
        return list(payload.get("subtitles") or [])

    # -- download ---------------------------------------------------------------------

    @staticmethod
    def extract_srt_members_with_names(archive_bytes: bytes) -> list[tuple[str, str]]:
        """Extract ``(member name, text)`` of every .srt member of a ZIP archive.

        Audit 1.3: season/range packs carry per-episode SRTs — the member name
        (and its episode marker) must survive the extraction so the caller can
        pick the requested episode instead of the longest file.
        """
        members: list[tuple[str, str]] = []
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
            for member in zf.infolist():
                if member.is_dir() or not member.filename.lower().endswith(".srt"):
                    continue
                members.append((member.filename, zf.read(member).decode("utf-8", errors="replace")))
        return members

    @staticmethod
    def extract_srt_members(archive_bytes: bytes) -> list[str]:
        """Extract the text of every .srt member from a downloaded ZIP archive."""
        return [text for _name, text in SubDlClient.extract_srt_members_with_names(archive_bytes)]

    def _download_candidate(self, result: dict[str, Any]) -> list[tuple[str, str]] | None:
        """Download one result (ZIP or raw SRT) and return ``(member name, text)`` pairs.

        Returns ``None`` when the candidate yields no usable content — the
        caller then moves on to the next candidate.
        """
        relative_url = str(result.get("url") or "")
        if not relative_url:
            return None
        # Audit 1.2: absolute URLs are fetched only over HTTPS inside the
        # allowlist; anything else is skipped (SSRF / mirror protection).
        if relative_url.startswith("http"):
            if not is_allowed_https_url(relative_url, SUBDL_DOWNLOAD_HOSTS):
                logger.debug("SubDL download URL outside the HTTPS allowlist rejected: %s", relative_url)
                return None
            url = relative_url
        else:
            url = f"{SUBDL_DOWNLOAD_HOST}{relative_url}"
        members_index_key = f"subdl:content:{url}:members"
        if self._cache is not None:
            # Audit 1.3: per-member cache entries — season packs must serve
            # EACH episode from the cache, not only the first ZIP member.
            cached_names = self._cache.get_json(members_index_key)
            if isinstance(cached_names, list) and cached_names:
                cached_members: list[tuple[str, str]] = []
                for name in cached_names:
                    text = self._cache.get_json(f"subdl:content:{url}::{name}")
                    if text is None:
                        cached_members = []
                        break
                    cached_members.append((str(name), str(text)))
                if cached_members:
                    return cached_members
        try:
            response = fetch_with_validated_redirects(self.client, url, allowed_hosts=SUBDL_DOWNLOAD_HOSTS)
        except UrlPolicyError as exc:
            logger.debug("SubDL download URL rejected: %s", exc)
            return None
        except httpx.HTTPError as exc:
            logger.debug("SubDL download failed for %s: %s", url, exc)
            return None
        if response.status_code != 200 or not response.content:
            logger.debug("SubDL download returned HTTP %s for %s", response.status_code, url)
            return None
        content = response.content
        if content[:2] == b"PK":  # ZIP archive (the common case)
            try:
                members = self.extract_srt_members_with_names(content)
            except (zipfile.BadZipFile, OSError) as exc:
                logger.debug("SubDL archive unreadable: %s", exc)
                return None
        else:
            members = [("", content.decode("utf-8", errors="replace"))]
        if self._cache is not None and members:
            # Audit 1.3: store every member under its own key (index + texts).
            self._cache.put_json(members_index_key, [name for name, _text in members], ttl_seconds=14 * 24 * 3600)
            for name, text in members:
                self._cache.put_json(f"subdl:content:{url}::{name}", text, ttl_seconds=14 * 24 * 3600)
        return members or None

    # -- high level -----------------------------------------------------------------------

    def reference_transcript(
        self,
        *,
        tmdb_id: int | None = None,
        imdb_id: str | None = None,
        season: int,
        episode: int,
        languages: str | None = None,
    ) -> Transcript | None:
        """Fetch the best reference subtitle for one episode and parse it to a
        transcript — same contract as the OpenSubtitles client. Returns None
        when nothing usable is found (the matcher handles that)."""
        requested = (languages or "en").lower()
        results = self.search_episode_subtitles(
            tmdb_id=tmdb_id,
            imdb_id=imdb_id,
            season=season,
            episode=episode,
            languages=requested,
        )
        if not results:
            logger.info("SubDL search returned 0 entries for S%02dE%02d (%s)", season, episode, requested)
            return None
        logger.debug("SubDL search: %d entries for S%02dE%02d (%s)", len(results), season, episode, requested)

        requested_languages = {part.strip().upper() for part in requested.split(",") if part.strip()}

        def candidate_language(item: dict[str, Any]) -> str:
            """The ISO code of a candidate, or "" when unknown.

            SubDL sends TWO language fields: ``lang`` is the full display name
            ("English") and ``language`` is the ISO 639-1 code ("EN"). Only a
            short ISO-shaped code is comparable against a requested language —
            comparing the full name against "EN" rejected 10/10 real candidates
            for The Americans S01 (v0.11.0 regression).
            """
            iso = str(item.get("language") or "").strip().upper()
            if iso and len(iso) <= 3:
                return iso
            code = str(item.get("lang") or "").strip().upper()
            return code if code and len(code) <= 3 else ""

        def _as_int(value: Any) -> int | None:
            try:
                return int(str(value).strip())
            except (TypeError, ValueError):
                return None

        def episode_covered(item: dict[str, Any], episode_number: int) -> bool:
            """Whether this package plausibly contains the wanted episode.

            full-season packs cover every episode; range packs match by
            containment (``episode_from``/``episode_end``); an unknown episode
            value (None/0/non-numeric — typical for season packs) is tolerated;
            only an explicit positive mismatch is rejected.
            """
            if bool(item.get("full_season")):
                return True
            from_value = _as_int(item.get("episode_from"))
            end_value = _as_int(item.get("episode_end"))
            if from_value is not None and end_value and from_value <= episode_number <= end_value:
                return True
            episode_value = _as_int(item.get("episode"))
            if episode_value is None or episode_value <= 0:
                return True
            return episode_value == episode_number

        def candidate_ok(item: dict[str, Any]) -> bool:
            """Audit E1: SubDL's search filter is loose and may return releases
            for other episodes/languages. Candidates that explicitly disagree
            are rejected; missing/unknown fields are tolerated (they are
            optional and season/range packs carry no episode at all)."""
            candidate_season = item.get("season")
            if candidate_season is not None and str(candidate_season) != str(season):
                return False
            language = candidate_language(item)
            if language and requested_languages and language not in requested_languages:
                return False
            return episode_covered(item, episode)

        usable = [item for item in results if candidate_ok(item)]
        if not usable:
            logger.info(
                "SubDL: all %d candidates rejected by episode/language validation (S%02dE%02d, %s)",
                len(results),
                season,
                episode,
                requested,
            )
            return None

        # Prefer results whose episode is explicitly the requested one (exact
        # episode field or range containment) and the most releases.
        def rank(item: dict[str, Any]) -> tuple[int, int]:
            episode_match = 0
            episode_value = _as_int(item.get("episode"))
            if episode_value is not None and episode_value == episode:
                episode_match = 1
            else:
                from_value = _as_int(item.get("episode_from"))
                end_value = _as_int(item.get("episode_end"))
                if from_value is not None and end_value and from_value <= episode <= end_value:
                    episode_match = 1
            has_url = 1 if item.get("url") else 0
            return (has_url, episode_match)

        for item in sorted(usable, key=rank, reverse=True):
            members = self._download_candidate(item)
            if not members:
                logger.debug("Skipping SubDL candidate %r (no content)", item.get("release_name"))
                continue
            # Audit 1.3: pick the member that identifies the REQUESTED episode
            # (unambiguous markers only); ambiguous archives are skipped —
            # the old "most parsed lines wins" rule could return E01 dialog
            # for an E02 request.
            parsed_members = [(name, parse_srt(text)) for name, text in members]
            selected = _select_episode_members(
                [(name, parsed) for name, parsed in parsed_members if parsed],
                season=season,
                episode=episode,
            )
            if not selected:
                logger.warning(
                    "SubDL archive for S%02dE%02d (release %r) has %d SRT member(s) but none "
                    "identifies episode %d — skipping this candidate",
                    season,
                    episode,
                    item.get("release_name") or "?",
                    len(parsed_members),
                    episode,
                )
                continue
            _best_name, best = max(selected, key=lambda pair: len(pair[1]))
            logger.info(
                "SubDL reference downloaded: %d lines (S%02dE%02d, release %r)",
                len(best),
                season,
                episode,
                item.get("release_name") or "?",
            )
            # Audit E1: label the transcript with the language the candidate
            # actually claims — the ISO "language" field ("EN"), not the full
            # display name (fallback: the first requested language).
            actual_language = str(item.get("language") or "").strip().lower()
            if not actual_language:
                display = str(item.get("lang") or "").strip().lower()
                if display and len(display) <= 3:
                    actual_language = display
            actual_language = actual_language or requested.split(",")[0]
            return Transcript(
                source="subdl",
                language=actual_language,
                lines=best,
            )
        logger.info(
            "No usable SubDL reference after %d candidates (S%02dE%02d, %s)",
            len(usable),
            season,
            episode,
            requested,
        )
        return None
