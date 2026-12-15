"""GitHub API source for repository search."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

try:
    import requests
except Exception:  # pragma: no cover
    requests = None


@dataclass
class GithubRepo:
    full_name: str
    title: str
    url: str
    description: str
    stars: int
    forks: int
    language: str | None
    updated_at: str
    license: str | None


class GithubSource:
    """
    GitHub Search API wrapper (repos discovery).
    Token optional but recommended (GITHUB_TOKEN).
    """

    def __init__(self, token: str | None = None):
        self.token = token

    def _headers(self) -> dict[str, str]:
        h = {"Accept": "application/vnd.github+json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def search(
        self,
        topic: str,
        *,
        k: int = 10,
        min_stars: int = 0,
        languages: Sequence[str] | None = None,
        timeout_s: int = 30,
    ) -> list[GithubRepo]:
        if requests is None:
            raise RuntimeError("GithubSource requires 'requests'. Install: pip install -e \".[research]\"")

        q = f"{topic} stars:>={int(min_stars)}"
        if languages:
            # first language only (simple v0.2)
            q += f" language:{languages[0]}"

        url = "https://api.github.com/search/repositories"
        r = requests.get(
            url,
            headers=self._headers(),
            params={"q": q, "sort": "stars", "order": "desc", "per_page": int(k)},
            timeout=timeout_s,
        )
        r.raise_for_status()
        data = r.json()

        out: list[GithubRepo] = []
        for it in data.get("items", []):
            lic = it.get("license") or {}
            out.append(
                GithubRepo(
                    full_name=it["full_name"],
                    title=it["name"],
                    url=it["html_url"],
                    description=it.get("description") or "",
                    stars=int(it.get("stargazers_count", 0)),
                    forks=int(it.get("forks_count", 0)),
                    language=it.get("language"),
                    updated_at=it.get("updated_at", ""),
                    license=(lic.get("spdx_id") if isinstance(lic, dict) else None),
                )
            )

        if languages:
            allowed = set(languages)
            out = [x for x in out if (x.language in allowed)]

        return out
