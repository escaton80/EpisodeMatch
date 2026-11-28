"""Shared download-URL policy for providers (audit v0.12.1 batch 1).

Provider search results and download endpoints return links we do not control.
Two rules apply everywhere:

* Only **HTTPS** URLs on an explicitly allowed host (or its subdomains) may be
  fetched — a compromised API response can otherwise point the client at an
  arbitrary host (SSRF) or at an attacker-controlled mirror.
* Downloads run on a **credential-free client** and redirects are validated
  *before* being followed, so neither the API key nor the request ever lands on
  a host outside the allowlist.
"""

from __future__ import annotations

import httpx


class UrlPolicyError(Exception):
    """A URL violates the download policy (scheme/host/redirect target)."""


def is_allowed_https_url(url: str, allowed_hosts: tuple[str, ...]) -> bool:
    """Whether ``url`` is HTTPS on one of ``allowed_hosts`` (subdomains included).

    ``("opensubtitles.org",)`` therefore permits ``www.``, ``dl.``, ``s1.`` …
    but not ``opensubtitles.org.attacker.example``.
    """
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        return False
    if parsed.scheme != "https":
        return False
    host = (parsed.host or "").lower()
    if not host:
        return False
    return any(host == entry or host.endswith("." + entry) for entry in allowed_hosts)


def fetch_with_validated_redirects(
    client: httpx.Client,
    url: str,
    *,
    allowed_hosts: tuple[str, ...],
    max_redirects: int = 5,
) -> httpx.Response:
    """GET ``url`` via ``client``, following redirects only within the allowlist.

    The client must be created with ``follow_redirects=False``; this function
    performs the redirect chain itself so every hop is policy-checked. Raises
    :class:`UrlPolicyError` on any scheme/host violation, missing redirect
    target or redirect loop.
    """
    current = url
    for _hop in range(max_redirects + 1):
        if not is_allowed_https_url(current, allowed_hosts):
            raise UrlPolicyError(
                f"download URL outside the allowed HTTPS hosts ({current!r})"
            )
        response = client.get(current)
        if response.status_code in (301, 302, 303, 307, 308):
            location = response.headers.get("location")
            if not location:
                raise UrlPolicyError(f"redirect without Location header at {current!r}")
            current = str(httpx.URL(current).join(location))
            continue
        return response
    raise UrlPolicyError(f"too many redirects starting at {url!r}")
