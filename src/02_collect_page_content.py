"""Step 2: use supplied page content/HTML when available; optionally fetch accessible pages."""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from urllib.parse import urlparse, urljoin
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup

from common import load_config, project_path, ensure_parent


def html_to_text(html) -> str:
    # Parse response bytes where possible so BeautifulSoup can detect the page's
    # actual character encoding instead of relying on requests.Response.text.
    soup = BeautifulSoup(html or b"", "html.parser")
    for node in soup(["script", "style", "noscript", "svg", "template"]):
        node.decompose()
    return re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()


def looks_like_html(value) -> bool:
    sample = value or b""
    if isinstance(sample, bytes):
        # HTML tags are ASCII, so this is enough to recognize markup without
        # prematurely guessing the document's text encoding.
        sample = sample[:1000].decode("ascii", errors="ignore").lower()
    else:
        sample = sample[:1000].lower()
    return "<html" in sample or "<!doctype html" in sample or "<body" in sample


def simplify_amazon_url(url: str) -> str:
    """Drop Amazon search/tracking parameters while preserving the original CSV URL."""
    parsed = urlparse(url)
    if "amazon." not in parsed.netloc.lower():
        return url
    match = re.search(r"/dp/([A-Z0-9]{10})(?:/|$)", parsed.path, flags=re.IGNORECASE)
    if not match:
        return url
    return f"{parsed.scheme or 'https'}://{parsed.netloc}/dp/{match.group(1).upper()}"


class RespectfulFetcher:
    def __init__(self, user_agent: str, timeout: int, retry_attempts: int = 1, retry_backoff: float = 2.0):
        self.user_agent = user_agent
        self.timeout = timeout
        self.retry_attempts = max(0, retry_attempts)
        self.retry_backoff = max(0.0, retry_backoff)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept": "text/html,application/xhtml+xml"})
        self.robots_cache: dict[str, tuple[str, RobotFileParser | None, int | None]] = {}

    def robots_permission(self, url: str) -> tuple[bool | None, str, int | None]:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self.robots_cache:
            robots_url = urljoin(origin, "/robots.txt")
            try:
                response = self.session.get(robots_url, timeout=self.timeout)
                status = response.status_code
                if status == 404:
                    self.robots_cache[origin] = ("no_robots_file", None, status)
                elif status == 200:
                    parser = RobotFileParser()
                    parser.set_url(robots_url)
                    parser.parse(response.text.splitlines())
                    self.robots_cache[origin] = ("robots_loaded", parser, status)
                elif 400 <= status < 500:
                    # Treat access-denied robots files conservatively; do not fetch the page.
                    self.robots_cache[origin] = ("robots_access_denied", None, status)
                else:
                    self.robots_cache[origin] = ("robots_unavailable", None, status)
            except requests.RequestException:
                self.robots_cache[origin] = ("robots_unavailable", None, None)

        status_name, parser, status_code = self.robots_cache[origin]
        if status_name == "no_robots_file":
            return True, status_name, status_code
        if status_name == "robots_loaded" and parser is not None:
            return parser.can_fetch(self.user_agent, url), status_name, status_code
        return None, status_name, status_code

    def fetch(self, url: str) -> tuple[bytes, str, str | None, int | None]:
        allowed, robots_status, robots_http = self.robots_permission(url)
        if allowed is False:
            return b"", "skipped_robots_disallow", robots_status, robots_http
        if allowed is None:
            return b"", "skipped_robots_unknown_or_denied", robots_status, robots_http

        for attempt in range(self.retry_attempts + 1):
            try:
                response = self.session.get(url, timeout=self.timeout, allow_redirects=True)
                if response.status_code != 200:
                    # Retry only transient server/rate-limit responses. Do not
                    # repeatedly request permanent errors such as 403 or 404.
                    if response.status_code in (429, 500, 502, 503, 504) and attempt < self.retry_attempts:
                        delay = self.retry_backoff * (attempt + 1)
                        print(f"[RETRY] HTTP {response.status_code} for {url}; retrying in {delay:g}s")
                        time.sleep(delay)
                        continue
                    return b"", f"http_{response.status_code}", robots_status, robots_http

                content_type = response.headers.get("Content-Type", "").lower()
                body = response.content
                # Some servers omit or mislabel Content-Type. Accept actual HTML
                # based on its body, while continuing to reject binary responses.
                if looks_like_html(body) or "html" in content_type or "text/" in content_type:
                    return body, "fetched", robots_status, robots_http

                preview = body[:180].decode("utf-8", errors="replace")
                preview = re.sub(r"\s+", " ", preview).strip()
                print(
                    "[NON-HTML RESPONSE] "
                    f"url={response.url} content_type={content_type or 'missing'} "
                    f"bytes={len(body)} preview={preview!r}"
                )
                label = content_type[:80] if content_type else "missing"
                return b"", f"non_html_content_type:{label}", robots_status, robots_http

            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt < self.retry_attempts:
                    delay = self.retry_backoff * (attempt + 1)
                    print(f"[RETRY] {type(exc).__name__} for {url}; retrying in {delay:g}s")
                    time.sleep(delay)
                    continue
                return b"", f"request_error:{type(exc).__name__}", robots_status, robots_http
            except requests.RequestException as exc:
                return b"", f"request_error:{type(exc).__name__}", robots_status, robots_http

        return b"", "request_error:retries_exhausted", robots_status, robots_http


def read_local_html(value: str) -> bytes:
    if not value:
        return b""
    p = project_path(value)
    if not p.exists() or not p.is_file():
        return b""
    try:
        return p.read_bytes()
    except OSError:
        return b""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--no-fetch", action="store_true", help="Never request page URLs; only use supplied content/files.")
    parser.add_argument("--input", default=None, help="Override prepared CSV path.")
    parser.add_argument("--output", default=None, help="Override enriched CSV path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    input_path = project_path(args.input or cfg["paths"]["prepared_csv"])
    output_path = args.output or cfg["paths"]["enriched_csv"]
    if not input_path.exists():
        raise FileNotFoundError(f"Prepared file not found: {input_path}. Run 01_prepare_dataset.py first.")

    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    settings = cfg.get("page_collection", {})
    fetch_missing = bool(settings.get("fetch_missing_content", False)) and not args.no_fetch
    timeout = int(settings.get("timeout_seconds", 30))
    retry_attempts = int(settings.get("retry_attempts", 1))
    retry_backoff = float(settings.get("retry_backoff_seconds", 2.0))
    pause = float(settings.get("pause_seconds", 1.0))
    max_chars = int(settings.get("max_content_characters", 30000))
    user_agent = settings.get("user_agent", "AcademicGEOStudyBot/1.0")
    fetcher = RespectfulFetcher(user_agent, timeout, retry_attempts, retry_backoff)
    html_dir = project_path(cfg["paths"].get("html_dir", "data/interim/html"))
    html_dir.mkdir(parents=True, exist_ok=True)

    for source in ("amazon", "brand"):
        content_col = f"{source}_content"
        html_col = f"{source}_html_path"
        url_col = f"{source}_url"
        status_col = f"{source}_fetch_status"
        robots_col = f"{source}_robots_status"
        df[status_col] = df.get(status_col, "")
        df[robots_col] = df.get(robots_col, "")
        if content_col not in df.columns:
            df[content_col] = ""
        if html_col not in df.columns:
            df[html_col] = ""

    for idx, row in df.iterrows():
        product_id = str(row.get("product_id", f"row{idx}"))
        safe_product_id = re.sub(r"[^A-Za-z0-9._-]+", "_", product_id)[:80] or f"row{idx}"
        for source in ("amazon", "brand"):
            content_col = f"{source}_content"
            html_col = f"{source}_html_path"
            url_col = f"{source}_url"
            status_col = f"{source}_fetch_status"
            robots_col = f"{source}_robots_status"
            current_content = str(df.at[idx, content_col] or "").strip()
            html_path_value = str(df.at[idx, html_col] or "").strip()
            html = read_local_html(html_path_value) if html_path_value else ""

            if html:
                text = html_to_text(html)
                df.at[idx, content_col] = text[:max_chars]
                df.at[idx, status_col] = "loaded_local_html"
                continue

            if current_content:
                if looks_like_html(current_content):
                    html = current_content
                    df.at[idx, content_col] = html_to_text(html)[:max_chars]
                    saved_html = html_dir / f"{safe_product_id}_{source}.html"
                    saved_html.write_text(html, encoding="utf-8", errors="replace")
                    df.at[idx, html_col] = str(saved_html.relative_to(project_path(".")))
                    df.at[idx, status_col] = "parsed_html_from_input_column"
                else:
                    df.at[idx, content_col] = current_content[:max_chars]
                    df.at[idx, status_col] = "used_supplied_text"
                continue

            if not fetch_missing:
                df.at[idx, status_col] = "missing_not_fetched"
                continue

            url = str(row.get(url_col, "")).strip()
            if not url:
                df.at[idx, status_col] = "missing_url"
                continue
            fetch_url = simplify_amazon_url(url) if source == "amazon" else url
            if fetch_url != url:
                print(f"[URL] Using simplified Amazon URL for fetching: {fetch_url}")
            html, fetch_status, robots_status, robots_http = fetcher.fetch(fetch_url)
            df.at[idx, status_col] = fetch_status
            df.at[idx, robots_col] = f"{robots_status};http={robots_http}"
            if html:
                saved_html = html_dir / f"{safe_product_id}_{source}.html"
                # Save the original response bytes; decoding happens during
                # text extraction so characters are not corrupted by requests.
                saved_html.write_bytes(html)
                df.at[idx, html_col] = str(saved_html.relative_to(project_path(".")))
                df.at[idx, content_col] = html_to_text(html)[:max_chars]
            time.sleep(pause)

    out = ensure_parent(output_path)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Products processed: {len(df):,}")
    for source in ("amazon", "brand"):
        print(f"{source.title()} content available: {(df[f'{source}_content'].astype(str).str.len() > 0).sum():,}/{len(df):,}")
        print(f"{source.title()} fetch statuses:\n{df[f'{source}_fetch_status'].value_counts(dropna=False).to_string()}")
    print(f"Output: {out}")
    print("Next: python src/03_measure_geo.py")


if __name__ == "__main__":
    main()
