"""Download the public documents listed in rag/data/sources.json into rag/data/external/.

    python -m rag.fetch_sources            # download only what is missing
    python -m rag.fetch_sources --force    # download everything again

Never raises: a failed download is reported and skipped (the sample policies still work).
"""
from __future__ import annotations

import argparse
import re
import sys

import requests
from bs4 import BeautifulSoup
from loguru import logger

from .loaders import load_manifest
from .paths import DATA_DIR

HEADERS = {"User-Agent": "Mozilla/5.0 (PeopleThrive student project; educational use)"}
TIMEOUT = 60


def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript", "svg"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    title = (soup.title.get_text(strip=True) if soup.title else "").strip()
    text = root.get_text("\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return f"{title}\n\n{text}" if title else text


def fetch_one(entry: dict, force: bool = False) -> tuple[str, str]:
    """Returns (status, message). status in: downloaded | exists | skipped | failed."""
    if not entry.get("url") or not entry.get("fetch") or not entry.get("file"):
        return "skipped", "not downloadable"
    target = DATA_DIR / entry["file"]
    if target.exists() and not force:
        return "exists", "already on disk"
    try:
        resp = requests.get(entry["url"], headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry["fetch"] == "pdf":
            if not resp.content.startswith(b"%PDF"):
                return "failed", "the URL did not return a PDF"
            target.write_bytes(resp.content)
        else:
            text = _html_to_text(resp.text)
            if len(text) < 200:
                return "failed", "page text is too short (blocked or empty page?)"
            target.write_text(text, encoding="utf-8")
        return "downloaded", f"saved to {target.relative_to(DATA_DIR.parent)}"
    except Exception as exc:  # noqa: BLE001 - network errors must not crash the pipeline
        return "failed", f"{type(exc).__name__}: {exc}"


def fetch_all(force: bool = False) -> dict[str, str]:
    results: dict[str, str] = {}
    for entry in load_manifest():
        status, message = fetch_one(entry, force)
        results[entry["id"]] = status
        if status != "skipped":
            log = logger.info if status in {"downloaded", "exists"} else logger.warning
            log(f"[{status}] {entry['id']}: {message}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args(argv)
    results = fetch_all(force=args.force)
    failed = [k for k, v in results.items() if v == "failed"]
    if failed:
        logger.warning(f"Could not download: {failed}. You can save them manually into rag/data/external/ "
                       f"using the file names in rag/data/sources.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
