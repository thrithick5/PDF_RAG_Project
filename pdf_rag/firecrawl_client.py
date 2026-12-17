from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import requests


class FirecrawlClient:
    def __init__(self, api_key: str, base_url: str = "https://api.firecrawl.dev/v2") -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    def map_site(self, url: str, limit: int = 50) -> list[dict[str, Any]]:
        response = self.session.post(
            f"{self.base_url}/map",
            json={"url": url, "limit": limit},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        return payload.get("links", [])

    def parse_pdf(self, pdf_path: Path, mode: str = "auto") -> str:
        options = {
            "formats": ["markdown"],
            "parsers": [{"type": "pdf", "mode": mode}],
            "pageMarkers": True,
        }
        with pdf_path.open("rb") as handle:
            response = requests.post(
                f"{self.base_url}/parse",
                headers={"Authorization": self.session.headers["Authorization"]},
                files={
                    "file": (pdf_path.name, handle, "application/pdf"),
                    "options": (None, json.dumps(options), "application/json"),
                },
                timeout=300,
            )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", payload)
        return str(data.get("markdown", "")).strip()

    def scrape_url_to_pdf(self, url: str, output_path: Path) -> Path:
        response = self.session.post(
            f"{self.base_url}/scrape",
            json={"url": url, "formats": []},
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", payload)

        for key in ("pdf", "content", "base64"):
            encoded = data.get(key)
            if isinstance(encoded, str) and encoded:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(base64.b64decode(encoded))
                return output_path

        raise ValueError("Firecrawl scrape response did not contain PDF bytes.")
