"""TheDiscDB client and local importer (pillar 1: disc fingerprint -> episode map).

Data source
-----------

The community database lives at https://github.com/TheDiscDb/data (MIT licensed) and
is consumed by this client in two ways:

* **GitHub (raw)** — ``data/series/<Series (Year)>/<release>/discNN.json`` files are
  fetched from ``raw.githubusercontent.com``; directory listings come from the
  GitHub contents API and are cached in SQLite.
* **Local clone** — any checkout of the repository can be imported offline.

Disc JSON shape (real example)::

    {
      "Index": 1, "Slug": "blu-ray", "Name": "... Disc 1", "Format": "Blu-Ray",
      "ContentHash": "...", "GlobalDiscId": "...",
      "Titles": [
        {
          "Index": 0,                       <- MakeMKV title number (title_tNN.mkv)
          "Comment": "...", 
          "SourceFile": "00055.mpls",       <- exact MPLS name (MakeMKV SOURCE_ID!)
          "SegmentMap": "1012",
          "Duration": "0:42:36",
          "Size": 12345678,
          "DisplaySize": "11.7 GB",
          "Item": {"Title": "Episode title", "Type": "Episode",
                   "Season": "1", "Episode": "3", "Chapters": []},
          "Tracks": [...]
        }, ...
      ]
    }
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import httpx

from episodematch.core.database import CacheDatabase
from episodematch.core.exceptions import ProviderError
from episodematch.core.models import DiscFingerprint, DiscPlaylistClip

logger = logging.getLogger(__name__)

GITHUB_RAW_BASE = "https://raw.githubusercontent.com/TheDiscDb/data/main"
GITHUB_API_BASE = "https://api.github.com/repos/TheDiscDb/data/contents"

_SERIES_LISTING_TTL = 7 * 24 * 3600.0
_DISC_TTL = 14 * 24 * 3600.0

_DURATION_RE = re.compile(r"^(?:(?P<h>\d+):)?(?P<m>\d{1,2}):(?P<s>\d{1,2})$")
_MPLS_RE = re.compile(r"(\d{4,6}\.mpls)", re.IGNORECASE)


def parse_hms_duration(text: str) -> float | None:
    """Parse TheDiscDB duration strings ("0:42:36", "42:36") into seconds."""
    match = _DURATION_RE.match(text.strip())
    if not match:
        return None
    hours = int(match["h"]) if match["h"] else 0
    return hours * 3600 + int(match["m"]) * 60 + int(match["s"])


# ---------------------------------------------------------------------------
# Parsers (pure functions over JSON dicts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscTitleEntry:
    """One ripped title/playlist inside a TheDiscDB disc."""

    make_mkv_index: int
    mpls_name: str | None
    segment_map: str | None
    duration_seconds: float | None
    size_bytes: int | None
    episode_title: str | None
    item_type: str | None
    season: int | None
    episode: int | None
    # Review 1.1: contributors hand-enter Item.Episode as free text — a
    # two-part story on ONE playlist is published as "1-2". episode stays the
    # START of the span; episode_end carries the covered last episode.
    episode_end: int | None = None
    comment: str | None = None

    @property
    def is_episode(self) -> bool:
        return (self.item_type or "").lower() == "episode" and self.episode is not None


@dataclass(frozen=True)
class ParsedDisc:
    """A fully parsed disc entry."""

    series_title: str
    release_title: str
    disc_name: str
    disc_format: str
    slug: str
    content_hash: str | None
    global_disc_id: str | None
    upc: str | None
    titles: tuple[DiscTitleEntry, ...]
    source: str = "unknown"

    def episodes(self) -> list[DiscTitleEntry]:
        return [title for title in self.titles if title.is_episode]


def parse_disc_json(payload: dict, *, series_title: str, release_title: str, source: str) -> ParsedDisc:
    """Parse one discNN.json document (tolerant of missing fields)."""
    titles: list[DiscTitleEntry] = []
    for index, raw in enumerate(payload.get("Titles") or []):
        item = raw.get("Item") or {}
        duration = parse_hms_duration(str(raw.get("Duration", ""))) if raw.get("Duration") else None
        source_file = raw.get("SourceFile")
        mpls_match = _MPLS_RE.search(str(source_file)) if source_file else None
        season = item.get("Season")
        episode = item.get("Episode")
        # Review 1.1: "1-2" means one playlist covering episodes 1 AND 2 —
        # _safe_int alone would drop the entry entirely.
        episode_int = _safe_int(episode, default=None)
        episode_end_int: int | None = None
        if episode_int is None and episode is not None:
            range_match = _EPISODE_RANGE_RE.match(str(episode))
            if range_match:
                episode_int = int(range_match.group(1))
                episode_end_int = int(range_match.group(2))
        titles.append(
            DiscTitleEntry(
                make_mkv_index=_safe_int(raw.get("Index"), default=index),
                mpls_name=mpls_match.group(1).lower() if mpls_match else None,
                segment_map=str(raw["SegmentMap"]) if raw.get("SegmentMap") is not None else None,
                duration_seconds=duration,
                size_bytes=_safe_int(raw.get("Size"), default=None),
                episode_title=_normalize_disc_title(item.get("Title")),
                item_type=item.get("Type"),
                season=_safe_int(season, default=None),
                episode=episode_int,
                episode_end=episode_end_int,
                comment=str(raw["Comment"]) if raw.get("Comment") else None,
            )
        )
    return ParsedDisc(
        series_title=series_title,
        release_title=release_title,
        disc_name=str(payload.get("Name") or ""),
        disc_format=str(payload.get("Format") or ""),
        slug=str(payload.get("Slug") or ""),
        content_hash=payload.get("ContentHash"),
        global_disc_id=payload.get("GlobalDiscId"),
        upc=None,
        titles=tuple(titles),
        source=source,
    )


def parse_release_json(payload: dict) -> str | None:
    """Extract the UPC from a release.json document."""
    return payload.get("Upc") or payload.get("UPC")


_EPISODE_RANGE_RE = re.compile(r"^\s*(\d{1,3})\s*[-–]\s*(\d{1,3})\s*$")

#: Review 1.2: some contributors paste a suggested FILENAME into Item.Title.
#: The rewrite is gated on an actual media extension inside the string, so a
#: genuine title that merely contains dots stays untouched.
_FILENAME_TITLE_PREFIX_RE = re.compile(r"^.*?\.S\d{1,3}\.?E\d{1,3}\.", re.IGNORECASE)
_MEDIA_EXT_RE = re.compile(r"\.(mkv|mp4|avi|m2ts|ts)\b", re.IGNORECASE)


def _normalize_disc_title(title: Any) -> Any:
    """Strip a suggested filename down to its real episode title (or pass through)."""
    if title is None:
        return None
    text = str(title).strip()
    if not text or not _MEDIA_EXT_RE.search(text):
        return title  # gate: no extension -> no rewrite (audit against dotted titles)
    stripped = _FILENAME_TITLE_PREFIX_RE.sub("", text)
    stripped = re.sub(r"\.(mkv|mp4|avi|m2ts|ts)$", "", stripped, flags=re.IGNORECASE)
    cleaned = stripped.strip(" ._-")
    return cleaned if cleaned else title


def _safe_int(value: Any, *, default: int | None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Matching (pure functions)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaylistMatch:
    """One scored (disc title entry, episode) match for a ripped MKV file."""

    disc: ParsedDisc
    entry: DiscTitleEntry
    score: float  # 0..1
    reasons: list[str]

    @property
    def season(self) -> int | None:
        return self.entry.season

    @property
    def episode(self) -> int | None:
        return self.entry.episode

    @property
    def episode_end(self) -> int | None:
        return self.entry.episode_end


def _duration_close(a: float | None, b: float | None, tolerance: float) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= tolerance


def disc_key(disc: ParsedDisc) -> str:
    """Stable identity key for a parsed disc (content-based, not object id)."""
    return disc.global_disc_id or f"{disc.series_title}/{disc.release_title}/{disc.slug}/{disc.disc_name}"


def score_disc_layout(
    disc: ParsedDisc,
    fingerprints: list[DiscFingerprint],
    *,
    duration_tolerance: float = 2.0,
) -> float:
    """Fraction of the disc's episode playlists confirmed by the rip (review 2.2).

    A playlist counts as confirmed when the rip contains a file with a
    **matching MPLS name AND a matching running time** — either signal alone is
    ambiguous (every disc has a `00001.mpls`; two episodes can share a length),
    but together they fingerprint the pressing. 1.0 means every published
    episode playlist of this disc was ripped as-is.
    """
    episode_entries = [entry for entry in disc.titles if entry.is_episode]
    if not episode_entries:
        return 0.0
    confirmed = 0
    for entry in episode_entries:
        if entry.mpls_name is None or entry.duration_seconds is None:
            continue
        for fingerprint in fingerprints:
            mpls = fingerprint.mpls_name.lower() if fingerprint.mpls_name else None
            if mpls != entry.mpls_name:
                continue
            if _duration_close(fingerprint.duration_seconds, entry.duration_seconds, duration_tolerance):
                confirmed += 1
                break
    return confirmed / len(episode_entries)


_LAYOUT_CONFIRMED_THRESHOLD = 0.8


def match_fingerprint(
    fingerprint: DiscFingerprint,
    discs: Iterable[ParsedDisc],
    *,
    duration_tolerance: float = 2.0,
    size_tolerance: float = 0.02,
    index_weight: float = 0.25,
    pinned: bool = False,
    disc_layout_scores: dict[str, float] | None = None,
) -> list[PlaylistMatch]:
    """Score every disc title entry against a ripped file's fingerprint.

    Score components (capped at 1.0):

    * exact MPLS name match: +0.60 (near-conclusive on its own)
    * MakeMKV title index == disc entry index **corroborated by duration**:
      +``index_weight`` (0.25 normally; with a pinned disc URL 0.90). An index
      match WITHOUT a duration match is ignored — different MakeMKV versions
      enumerate playlists differently, so bare index collisions actively
      produced wrong assignments in live testing (Castle Rock S1D2).
    * duration within tolerance: +0.20 normally, but **+0.60 when exactly ONE
      entry matches the duration** (an individual episode runtime is then
      near-conclusive), +0.35 when two or three share it.
    * size within ±2 %: +0.10 — deliberately weak, because ripped MKVs are
      usually smaller than the on-disc playlist (stripped audio, container
      overhead)
    * segment map count match: +0.05

    Review 2.1: duration uniqueness is counted **per disc** ("unique on its own
    disc" is what the evidence claims), and the full +0.70 bonus only applies to
    a *pinned* disc (Disc-URL scan) or one confirmed by the layout gate
    (``disc_layout_scores``, review 2.2). Unique durations on unpinned,
    unconfirmed discs are damped (+0.35) so that several unpinned discs cannot
    each hand out the near-conclusive bonus.
    """
    mpls = fingerprint.mpls_name.lower() if fingerprint.mpls_name else None
    all_entries = [(disc, entry) for disc in discs for entry in disc.titles]

    # Review 2.1: count duration matches per disc, not across the loaded set.
    duration_matches_by_disc: dict[int, int] = {}
    layout_confirmed_by_disc: dict[int, bool] = {}
    for disc in discs:
        duration_matches_by_disc[id(disc)] = sum(
            1
            for entry in disc.titles
            if _duration_close(fingerprint.duration_seconds, entry.duration_seconds, duration_tolerance)
        )
        layout_score = (disc_layout_scores or {}).get(disc_key(disc), 0.0)
        layout_confirmed_by_disc[id(disc)] = layout_score >= _LAYOUT_CONFIRMED_THRESHOLD

    matches: list[PlaylistMatch] = []
    for disc, entry in all_entries:
        score = 0.0
        reasons: list[str] = []
        duration_close = _duration_close(
            fingerprint.duration_seconds, entry.duration_seconds, duration_tolerance
        )
        matches_on_own_disc = duration_matches_by_disc[id(disc)]
        layout_confirmed = layout_confirmed_by_disc[id(disc)]
        if mpls and entry.mpls_name and mpls == entry.mpls_name:
            score += 0.60
            reasons.append(f"MPLS {entry.mpls_name} matches disc entry")
        # Audit A2: a title-index match against an entry whose MPLS *contradicts*
        # the rip's known MPLS is a numbering coincidence — it must never add to
        # the score, otherwise it outranks the exact MPLS identity match.
        mpls_conflict = bool(mpls and entry.mpls_name and mpls != entry.mpls_name)
        if (
            fingerprint.make_mkv_index is not None
            and entry.make_mkv_index is not None
            and fingerprint.make_mkv_index == entry.make_mkv_index
            and not mpls_conflict
        ):
            if duration_close:
                score += index_weight
                reasons.append(
                    f"MakeMKV title index {fingerprint.make_mkv_index} matches disc entry index "
                    "(corroborated by duration)"
                )
            else:
                # Bare index collision: the contributor's playlist enumeration
                # differs from this rip's — a wrong-assignment hazard, ignored.
                logger.debug(
                    "Ignoring index match %d (entry %s): duration does not corroborate",
                    fingerprint.make_mkv_index,
                    entry.episode_title or entry.mpls_name,
                )
        if duration_close:
            delta = abs((fingerprint.duration_seconds or 0.0) - (entry.duration_seconds or 0.0))
            closeness = max(0.5, 1.0 - (delta / duration_tolerance) * 0.5) if duration_tolerance else 0.5
            if matches_on_own_disc == 1:
                # Review 2.1: unique on its own disc. The full bonus only
                # applies to a pinned disc or one confirmed by the layout gate;
                # unpinned/unconfirmed discs get the damped bonus so several
                # unpinned discs cannot each hand out +0.70.
                if pinned or layout_confirmed:
                    score += 0.70
                    qualifier = "layout confirmed" if layout_confirmed else "pinned disc"
                    reasons.append(
                        f"Duration {entry.duration_seconds:.0f}s ±{delta:.1f}s "
                        f"(unique on its own disc, {qualifier})"
                    )
                else:
                    score += 0.35
                    reasons.append(
                        f"Duration {entry.duration_seconds:.0f}s ±{delta:.1f}s "
                        "(unique on its own disc, bonus damped — multiple unpinned discs)"
                    )
            else:
                duration_weight = 0.35 if matches_on_own_disc in (2, 3) else 0.20
                score += duration_weight * closeness
                reasons.append(f"Duration {entry.duration_seconds:.0f}s ±{delta:.1f}s")
        if (
            fingerprint.size_bytes
            and entry.size_bytes
            and entry.size_bytes > 0
            and abs(fingerprint.size_bytes - entry.size_bytes) / entry.size_bytes <= size_tolerance
        ):
            score += 0.10
            reasons.append(f"Size {entry.size_bytes} bytes within {size_tolerance:.0%}")
        if fingerprint.segment_count is not None and entry.segment_map:
            # Review 2.3: normalize the map string so whitespace variants
            # ("1-11,12" vs "1-11, 12") don't skew the count comparison.
            map_count = len([part for part in entry.segment_map.replace(" ", "").split(",") if part])
            if map_count == fingerprint.segment_count:
                score += 0.05
                reasons.append(f"Segment count {map_count}")
        if score > 0.0:
            matches.append(PlaylistMatch(disc=disc, entry=entry, score=min(1.0, score), reasons=reasons))
    matches.sort(key=lambda match: match.score, reverse=True)
    return matches


# ---------------------------------------------------------------------------
# Client (GitHub) + local importer
# ---------------------------------------------------------------------------


class TheDiscDbClient:
    """Fetches series/disc data from the TheDiscDb/data GitHub repository."""

    def __init__(
        self,
        cache: CacheDatabase | None = None,
        *,
        client: httpx.Client | None = None,
        github_token: str | None = None,
    ) -> None:
        self._cache = cache
        self._client = client
        self._owns_client = client is None
        self._headers = {"User-Agent": "EpisodeMatch/0.1", "Accept": "application/vnd.github+json"}
        if github_token:
            self._headers["Authorization"] = f"Bearer {github_token}"

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(follow_redirects=True, timeout=30.0, headers=self._headers)
        return self._client

    # -- series discovery ----------------------------------------------------------

    @staticmethod
    def _expect_json_list(response: httpx.Response, *, what: str) -> list[dict[str, Any]]:
        """Audit v0.12.1 batch 1 (1.4): a 200 response can still be an API
        error object ({"message": "API rate limit exceeded"}) or another
        unexpected shape — normalize into a catchable ProviderError and never
        let raw payloads (or errors) reach the cache.
        """
        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(
                f"TheDiscDb returned a 200 response that is not JSON for {what}: {response.text[:150]!r}",
                provider="thediscdb",
            ) from exc
        if not isinstance(payload, list):
            raise ProviderError(
                f"TheDiscDb returned unexpected JSON for {what}: expected a list, "
                f"got {type(payload).__name__} (API error object?)",
                provider="thediscdb",
            )
        return [item for item in payload if isinstance(item, dict)]

    def list_series(self, *, refresh: bool = False) -> list[str]:
        """List series folder names (e.g. ``24 (2001)``), cached for a week."""
        if self._cache is not None and not refresh:
            cached = self._cache.get_json("thediscdb:series-listing")
            if cached is not None:
                return [str(item) for item in cached]
        try:
            response = self.client.get(f"{GITHUB_API_BASE}/data/series")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Cannot list TheDiscDb series: {exc}", provider="thediscdb") from exc
        names = [
            str(item["name"])
            for item in self._expect_json_list(response, what="series listing")
            if item.get("type") == "dir" and item.get("name")
        ]
        if self._cache is not None:
            self._cache.put_json("thediscdb:series-listing", names, ttl_seconds=_SERIES_LISTING_TTL)
        return names

    def find_series(self, query: str) -> list[str]:
        """Case-insensitive substring search over series names."""
        needle = query.strip().lower()
        return [name for name in self.list_series() if needle in name.lower()]

    def list_releases(self, series_folder: str, *, refresh: bool = False) -> list[str]:
        """List release folder names of one series (e.g. ``season-1``, ``2022-4k``)."""
        cache_key = f"thediscdb:releases:{series_folder}"
        if self._cache is not None and not refresh:
            cached = self._cache.get_json(cache_key)
            if cached is not None:
                return [str(item) for item in cached]
        encoded = _url_encode_path(f"data/series/{series_folder}")
        try:
            response = self.client.get(f"{GITHUB_API_BASE}/{encoded}")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Cannot list releases of {series_folder!r}: {exc}",
                provider="thediscdb",
            ) from exc
        names = [
            str(item["name"])
            for item in self._expect_json_list(response, what=f"releases of {series_folder!r}")
            if item.get("type") == "dir" and item.get("name")
        ]
        if self._cache is not None:
            self._cache.put_json(cache_key, names, ttl_seconds=_SERIES_LISTING_TTL)
        return names

    # -- disc loading -----------------------------------------------------------------

    def load_release_discs(self, series_folder: str, release_folder: str, *, refresh: bool = False) -> list[ParsedDisc]:
        """Load every discNN.json of one release folder."""
        listing_key = f"thediscdb:files:{series_folder}/{release_folder}"
        ref_key = f"{listing_key}:refs"
        file_names: list[str] | None = None
        ref_names: list[str] | None = None
        if self._cache is not None and not refresh:
            cached = self._cache.get_json(listing_key)
            if cached is not None:
                file_names = [str(item) for item in cached]
            cached_refs = self._cache.get_json(ref_key)
            if cached_refs is not None:
                ref_names = [str(item) for item in cached_refs]
        if file_names is None:
            encoded = _url_encode_path(f"data/series/{series_folder}/{release_folder}")
            try:
                response = self.client.get(f"{GITHUB_API_BASE}/{encoded}")
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise ProviderError(
                    f"Cannot list release {release_folder!r} of {series_folder!r}: {exc}",
                    provider="thediscdb",
                ) from exc
            entries = self._expect_json_list(response, what=f"release {release_folder!r} of {series_folder!r}")
            file_names = [
                str(item["name"])
                for item in entries
                if str(item.get("name", "")).startswith("disc") and str(item.get("name", "")).endswith(".json")
            ]
            ref_names = [
                str(item["name"])
                for item in entries
                if str(item.get("name", "")).startswith("disc") and str(item.get("name", "")).endswith(".ref")
            ]
            if self._cache is not None:
                self._cache.put_json(listing_key, file_names, ttl_seconds=_SERIES_LISTING_TTL)
                self._cache.put_json(ref_key, ref_names, ttl_seconds=_SERIES_LISTING_TTL)

        discs: list[ParsedDisc] = []
        for file_name in sorted(file_names):
            payload = self._fetch_disc_json(series_folder, release_folder, file_name, refresh=refresh)
            if payload is None:
                continue
            release_title = release_folder
            discs.append(
                parse_disc_json(
                    payload,
                    series_title=series_folder,
                    release_title=release_title,
                    source=f"{GITHUB_RAW_BASE}/data/series/{series_folder}/{release_folder}/{file_name}",
                )
            )
        # resolve reference files (complete-series releases): the pointer names
        # an identical disc in another release — load that disc's JSON
        for ref_name in sorted(ref_names):
            resolved = self._resolve_disc_ref(series_folder, release_folder, ref_name, refresh=refresh)
            if resolved is None:
                continue
            payload, source_release = resolved
            discs.append(
                parse_disc_json(
                    payload,
                    series_title=series_folder,
                    release_title=release_folder,
                    source=f"{GITHUB_RAW_BASE}/data/{source_release} (referenced by {release_folder}/{ref_name})",
                )
            )
        return discs

    def _resolve_disc_ref(
        self,
        series_folder: str,
        release_folder: str,
        ref_name: str,
        *,
        refresh: bool,
        depth: int = 2,
    ) -> tuple[dict, str] | None:
        """Resolve a ``discNN.ref`` pointer to the referenced disc JSON.

        The pointer carries ``{"releasePath": "series/<series>/<release>",
        "disc": "discNN"}``. The target may itself be a reference file — the
        chain is depth-capped (2 levels) so cycles terminate gracefully;
        unresolvable references are skipped (return None), never fatal.
        """
        if depth <= 0:
            logger.warning(
                "TheDiscDb disc reference chain too deep (%s/%s/%s) — skipping",
                series_folder,
                release_folder,
                ref_name,
            )
            return None
        ref_cache_key = f"thediscdb:disc:{series_folder}/{release_folder}/{ref_name}"
        if self._cache is not None and not refresh:
            cached = self._cache.get_json(ref_cache_key)
            if isinstance(cached, dict) and isinstance(cached.get("payload"), dict) and cached.get("source_release"):
                return cached["payload"], str(cached["source_release"])
        ref_url = f"{GITHUB_RAW_BASE}/data/series/{_url_encode_path(series_folder)}/{_url_encode_path(release_folder)}/{ref_name}"
        try:
            response = self.client.get(ref_url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Cannot fetch disc reference %s: %s", ref_name, exc)
            return None
        try:
            ref = json.loads(response.text)
        except json.JSONDecodeError as exc:
            logger.warning("Disc reference %s is not valid JSON: %s", ref_name, exc)
            return None
        release_path = str(ref.get("releasePath") or "").strip("/")
        disc_name = str(ref.get("disc") or "")
        if not release_path or not disc_name:
            logger.warning("Disc reference %s is missing releasePath/disc — skipping", ref_name)
            return None
        parts = release_path.split("/")
        if len(parts) < 3:
            logger.warning("Disc reference %s has an unexpected releasePath %r — skipping", ref_name, release_path)
            return None
        payload = self._fetch_disc_json(parts[1], parts[2], f"{disc_name}.json", refresh=refresh)
        if payload is None:
            return None
        source_release = f"{parts[1]}/{parts[2]}"
        if self._cache is not None:
            self._cache.put_json(ref_cache_key, {"payload": payload, "source_release": source_release}, ttl_seconds=_DISC_TTL)
        return payload, source_release

    def _fetch_disc_json(self, series_folder: str, release_folder: str, file_name: str, *, refresh: bool) -> dict | None:
        cache_key = f"thediscdb:disc:{series_folder}/{release_folder}/{file_name}"
        if self._cache is not None and not refresh:
            cached = self._cache.get_json(cache_key)
            if cached is not None:
                return cached
        url = f"{GITHUB_RAW_BASE}/data/series/{_url_encode_path(series_folder)}/{_url_encode_path(release_folder)}/{file_name}"
        try:
            response = self.client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Cannot fetch %s: %s", url, exc)
            return None
        try:
            payload = json.loads(response.text)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"TheDiscDb file {file_name} is not valid JSON: {exc}", provider="thediscdb") from exc
        if self._cache is not None:
            self._cache.put_json(cache_key, payload, ttl_seconds=_DISC_TTL)
        return payload


class LocalDiscDbImporter:
    """Imports discs from a local clone of TheDiscDb/data (offline usage)."""

    def __init__(self, repo_root: Path | str) -> None:
        self._root = Path(repo_root)
        if not (self._root / "data" / "series").is_dir():
            raise ProviderError(
                f"{self._root} does not look like a TheDiscDb/data checkout (missing data/series)",
                hint="git clone https://github.com/TheDiscDb/data",
            )

    def list_series(self) -> list[str]:
        return sorted(p.name for p in (self._root / "data" / "series").iterdir() if p.is_dir())

    def find_series(self, query: str) -> list[str]:
        needle = query.strip().lower()
        return [name for name in self.list_series() if needle in name.lower()]

    def list_releases(self, series_folder: str) -> list[str]:
        series_dir = self._root / "data" / "series" / series_folder
        if not series_dir.is_dir():
            raise ProviderError(f"Series folder not found: {series_dir}", provider="thediscdb")
        return sorted(p.name for p in series_dir.iterdir() if p.is_dir())

    def _resolve_local_disc_ref(self, ref_file: Path, depth: int = 2) -> dict | None:
        """Resolve a local discNN.ref pointer to the referenced disc payload
        (depth-capped; unresolvable references are skipped gracefully)."""
        if depth <= 0:
            logger.warning("TheDiscDb disc reference chain too deep (%s) — skipping", ref_file)
            return None
        try:
            ref = json.loads(ref_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Cannot read disc reference %s: %s", ref_file, exc)
            return None
        release_path = str(ref.get("releasePath") or "").strip("/")
        disc_name = str(ref.get("disc") or "")
        if not release_path or not disc_name:
            logger.warning("Disc reference %s is missing releasePath/disc — skipping", ref_file.name)
            return None
        target = self._root / "data" / release_path / f"{disc_name}.json"
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Cannot resolve disc reference %s -> %s: %s", ref_file.name, target, exc)
            return None
        # the target may itself be a reference file — one more level (depth cap)
        if not (payload.get("Titles") or payload.get("titles")) and payload.get("releasePath") and payload.get("disc"):
            return self._resolve_local_disc_ref(target.with_suffix(".ref"), depth=depth - 1)
        return payload

    def load_release_discs(self, series_folder: str, release_folder: str) -> list[ParsedDisc]:
        release_dir = self._root / "data" / "series" / series_folder / release_folder
        if not release_dir.is_dir():
            raise ProviderError(f"Release folder not found: {release_dir}", provider="thediscdb")
        discs: list[ParsedDisc] = []
        for disc_file in sorted(release_dir.glob("disc*.json")):
            try:
                payload = json.loads(disc_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Cannot read %s: %s", disc_file, exc)
                continue
            discs.append(
                parse_disc_json(
                    payload,
                    series_title=series_folder,
                    release_title=release_folder,
                    source=str(disc_file),
                )
            )
        # complete-series releases: resolve discNN.ref pointers to the
        # referenced release discs (audit follow-up, user feedback)
        for ref_file in sorted(release_dir.glob("disc*.ref")):
            payload = self._resolve_local_disc_ref(ref_file)
            if payload is None:
                continue
            discs.append(
                parse_disc_json(
                    payload,
                    series_title=series_folder,
                    release_title=release_folder,
                    source=str(ref_file) + " (resolved)",
                )
            )
        return discs

    def load_all_releases(self, series_folder: str) -> list[ParsedDisc]:
        series_dir = self._root / "data" / "series" / series_folder
        discs: list[ParsedDisc] = []
        for release_dir in sorted(p for p in series_dir.iterdir() if p.is_dir()):
            discs.extend(self.load_release_discs(series_folder, release_dir.name))
        return discs


def _url_encode_path(path: str) -> str:
    """Percent-encode each path segment but keep '/' separators."""
    from urllib.parse import quote

    return "/".join(quote(segment) for segment in path.split("/"))


# ---------------------------------------------------------------------------
# Direct disc/release URL support (e.g. pasted from thediscdb.com)
# ---------------------------------------------------------------------------

_DISC_URL_RE = re.compile(
    r"thediscdb\.com/series/(?P<series>[^/]+)/releases/(?P<release>[^/]+)(?:/discs/(?P<disc>[^/?#]+))?",
    re.IGNORECASE,
)


def normalize_slug(text: str) -> str:
    """Fold folder names and URL slugs onto a comparable form.

    ``"South Park (1997)"`` and ``"south-park-1997"`` both become
    ``"southpark1997"``; release folders are already slugs, so they match
    themselves unchanged.
    """
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def parse_disc_url(url: str) -> dict[str, str | None] | None:
    """Extract (series_slug, release_slug, disc_slug) from a thediscdb.com URL.

    Both levels are accepted: a full disc URL
    (``.../releases/seasons-6-10-blu-ray/discs/season-06-disc-01``) and a
    release URL (without ``/discs/...``, loads every disc of the release).
    Returns None for anything else.
    """
    match = _DISC_URL_RE.search(url or "")
    if match is None:
        return None
    return {
        "series": match.group("series"),
        "release": match.group("release"),
        "disc": match.group("disc"),
    }


def resolve_discs_from_url(
    client: TheDiscDbClient | LocalDiscDbImporter,
    url: str,
) -> tuple[list[ParsedDisc], dict[str, str]]:
    """Load exactly the disc(s) a thediscdb.com URL points at.

    Works with both clients (they share the find_series/list_releases/
    load_release_discs surface). URL slugs are matched against the repository
    folder names via :func:`normalize_slug`.
    """
    parsed = parse_disc_url(url)
    if parsed is None:
        raise ProviderError(
            f"Not a TheDiscDB disc/release URL: {url!r}",
            provider="thediscdb",
            hint="Expected https://thediscdb.com/series/<series>/releases/<release>[/discs/<disc>]",
        )

    series_slug = normalize_slug(str(parsed["series"]))
    series_folders = [name for name in client.find_series(parsed["series"] or "") if normalize_slug(name) == series_slug]
    if not series_folders:
        series_folders = [name for name in client.list_series() if normalize_slug(name) == series_slug]
    if not series_folders:
        raise ProviderError(
            f"TheDiscDb series not found for URL slug {parsed['series']!r}",
            provider="thediscdb",
        )
    series_folder = series_folders[0]

    release_slug = normalize_slug(str(parsed["release"]))
    release_folder = next(
        (name for name in client.list_releases(series_folder) if normalize_slug(name) == release_slug),
        None,
    )
    if release_folder is None:
        available = ", ".join(client.list_releases(series_folder)[:8])
        raise ProviderError(
            f"Release {parsed['release']!r} not found in series {series_folder!r}",
            provider="thediscdb",
            hint=f"Available releases: {available} …",
        )

    discs = client.load_release_discs(series_folder, release_folder)
    disc_slug = parsed["disc"]
    if disc_slug:
        wanted = normalize_slug(disc_slug)
        matching = [disc for disc in discs if normalize_slug(disc.slug or "") == wanted]
        if not matching:
            available = ", ".join(sorted(disc.slug or "?" for disc in discs))
            raise ProviderError(
                f"Disc {disc_slug!r} not found in {series_folder}/{release_folder}",
                provider="thediscdb",
                hint=f"Available discs: {available}",
            )
        discs = matching

    meta = {
        "series_folder": series_folder,
        "release_folder": release_folder,
        "disc_slug": disc_slug or "",
        "url": url,
    }
    return discs, meta


def clips_from_disc(disc: ParsedDisc) -> list[DiscPlaylistClip]:
    """Convert a parsed disc into the generic playlist-clip model."""
    clips: list[DiscPlaylistClip] = []
    for order, entry in enumerate(disc.episodes(), start=1):
        clips.append(
            DiscPlaylistClip(
                season=entry.season or 0,
                episode=entry.episode or 0,
                order=order,
                title=entry.episode_title,
            )
        )
    return clips
