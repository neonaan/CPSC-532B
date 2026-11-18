"""Shared helpers for the Amazon-vs-brand GEO citation study."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else ROOT / "config.yaml"
    if not path.is_absolute():
        path = ROOT / path
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def ensure_parent(path: str | Path) -> Path:
    p = project_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        # Handles pandas NaN without importing pandas here.
        if value != value:
            return ""
    except Exception:
        pass
    return str(value).strip()


def stable_product_id(brand: str, product_name: str) -> str:
    raw = f"{brand.strip().lower()}|{product_name.strip().lower()}".encode("utf-8")
    return "P" + hashlib.sha1(raw).hexdigest()[:12].upper()


def valid_http_url(value: Any) -> bool:
    text = clean_text(value)
    try:
        parsed = urlparse(text)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def normalized_host(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower().strip(".")
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def normalized_url(url: str) -> str:
    """Normalize a URL for conservative exact-page matching."""
    try:
        p = urlparse(url.strip())
        host = normalized_host(url)
        # Remove common tracking parameters but preserve product-identifying query values.
        tracking_prefixes = ("utm_", "ref", "tag", "fbclid", "gclid", "psc", "_")
        tracking_keys = {"sp", "searchclick"}
        query = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
                 if not k.lower().startswith(tracking_prefixes) and k.lower() not in tracking_keys]
        path = re.sub(r"/{2,}", "/", p.path or "/").rstrip("/") or "/"
        return urlunparse((p.scheme.lower() or "https", host, path, "", urlencode(query), ""))
    except Exception:
        return url.strip().rstrip("/")


def host_is_same_or_subdomain(candidate_url: str, reference_url: str) -> bool:
    candidate = normalized_host(candidate_url)
    reference = normalized_host(reference_url)
    return bool(candidate and reference and (candidate == reference or candidate.endswith("." + reference)))


def extract_amazon_asin(url: str) -> str | None:
    patterns = [
        r"/(?:dp|gp/product|gp/aw/d|product-reviews)/([A-Z0-9]{10})(?:[/?]|$)",
        r"[?&](?:asin)=([A-Z0-9]{10})(?:&|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url or "", flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def is_amazon_host(host: str) -> bool:
    host = (host or "").lower()
    return host == "amazon.com" or host.endswith(".amazon.com") or bool(re.fullmatch(r"amazon\.[a-z.]{2,8}", host)) or ".amazon." in host


def classify_citation(url: str, amazon_url: str, brand_url: str) -> dict[str, bool | str]:
    """Classify both domain-level and exact product-page matches."""
    cited_host = normalized_host(url)
    amazon_host_match = host_is_same_or_subdomain(url, amazon_url) or (
        is_amazon_host(cited_host) and is_amazon_host(normalized_host(amazon_url))
    )
    brand_host_match = host_is_same_or_subdomain(url, brand_url)

    amazon_asin = extract_amazon_asin(amazon_url)
    cited_asin = extract_amazon_asin(url)
    if amazon_asin:
        amazon_product_page_match = bool(cited_asin and cited_asin == amazon_asin)
    else:
        amazon_product_page_match = amazon_host_match and (
            normalized_url(url) == normalized_url(amazon_url)
        )

    brand_product_page_match = brand_host_match and (
        normalized_url(url) == normalized_url(brand_url)
    )

    if amazon_host_match:
        category = "amazon"
    elif brand_host_match:
        category = "brand_website"
    else:
        category = "other"

    return {
        "source_category": category,
        "amazon_domain_match": amazon_host_match,
        "amazon_product_page_match": amazon_product_page_match,
        "brand_domain_match": brand_host_match,
        "brand_product_page_match": brand_product_page_match,
    }


def append_jsonl(path: str | Path, obj: dict[str, Any]) -> None:
    p = ensure_parent(path)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = project_path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"WARNING: Skipping malformed JSONL line {line_no} in {p}")
    return rows
