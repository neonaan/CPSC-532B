"""Step 3: measure transparent page-level GEO-related features (not a single GEO score)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlparse, urljoin
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup

from common import load_config, project_path, ensure_parent, normalized_host

SPEC_TERMS = [
    "specification", "specifications", "dimensions", "weight", "materials", "capacity",
    "connectivity", "battery", "warranty", "compatibility", "power", "voltage",
    "resolution", "frequency", "processor", "memory", "ingredients", "size", "colour",
    "color", "model number", "technical details", "features"
]
PRICE_PATTERN = re.compile(
    r"(?:\$|US\$|CA\$|£|€|¥)\s?\d|\b(?:USD|CAD|GBP|EUR)\s?\d|\d[\d,.]*\s?(?:dollars|USD|CAD|GBP|EUR)\b",
    flags=re.IGNORECASE,
)


def load_html(html_path_value: str) -> str:
    if not html_path_value:
        return ""
    p = project_path(html_path_value)
    if not p.exists() or not p.is_file():
        return ""
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def flatten_schema_types(value) -> list[str]:
    types: list[str] = []
    if isinstance(value, dict):
        t = value.get("@type")
        if isinstance(t, str):
            types.append(t)
        elif isinstance(t, list):
            types.extend(str(x) for x in t)
        for child in value.values():
            if isinstance(child, (dict, list)):
                types.extend(flatten_schema_types(child))
    elif isinstance(value, list):
        for child in value:
            types.extend(flatten_schema_types(child))
    return types


def page_features(content: str, html: str) -> dict:
    text = content or ""
    word_count = len(re.findall(r"\b\w+\b", text, flags=re.UNICODE))
    lower = text.casefold()
    spec_count = sum(lower.count(term.casefold()) for term in SPEC_TERMS)
    features = {
        "content_char_count": len(text),
        "content_word_count": word_count,
        "specification_term_count": spec_count,
        "has_price_text": bool(PRICE_PATTERN.search(text)),
        "heading_count": None,
        "jsonld_product_present": None,
        "jsonld_type_count": None,
        "html_available_for_audit": bool(html),
    }
    if html:
        soup = BeautifulSoup(html, "html.parser")
        features["heading_count"] = len(soup.find_all(re.compile(r"^h[1-6]$")))
        all_types: list[str] = []
        for script in soup.find_all("script", attrs={"type": re.compile("ld\\+json", re.I)}):
            try:
                parsed = json.loads(script.string or script.get_text())
                all_types.extend(flatten_schema_types(parsed))
            except (json.JSONDecodeError, TypeError):
                continue
        product_types = {t.casefold() for t in all_types}
        features["jsonld_product_present"] = int("product" in product_types)
        features["jsonld_type_count"] = len(all_types)
    return features


class RobotsAuditor:
    def __init__(self, timeout: int = 10):
        self.timeout = timeout
        self.session = requests.Session()
        self.cache: dict[str, tuple[str, RobotFileParser | None, int | None]] = {}

    def check(self, url: str, user_agent: str) -> tuple[bool | None, str, int | None]:
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self.cache:
            try:
                response = self.session.get(urljoin(origin, "/robots.txt"), timeout=self.timeout,
                                            headers={"User-Agent": "AcademicGEOStudyRobotsAudit/1.0"})
                if response.status_code == 404:
                    self.cache[origin] = ("no_robots_file", None, 404)
                elif response.status_code == 200:
                    rp = RobotFileParser()
                    rp.set_url(urljoin(origin, "/robots.txt"))
                    rp.parse(response.text.splitlines())
                    self.cache[origin] = ("robots_loaded", rp, 200)
                elif 400 <= response.status_code < 500:
                    self.cache[origin] = ("robots_access_denied", None, response.status_code)
                else:
                    self.cache[origin] = ("robots_unavailable", None, response.status_code)
            except requests.RequestException:
                self.cache[origin] = ("robots_unavailable", None, None)

        status, rp, http_status = self.cache[origin]
        if status == "no_robots_file":
            return True, status, http_status
        if status == "robots_loaded" and rp is not None:
            return rp.can_fetch(user_agent, url), status, http_status
        return None, status, http_status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", default=None, help="Override enriched products CSV path.")
    parser.add_argument("--output", default=None, help="Override GEO features CSV path.")
    parser.add_argument("--no-robots", action="store_true", help="Skip robots.txt checks.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    input_path = project_path(args.input or cfg["paths"]["enriched_csv"])
    output_path = args.output or cfg["paths"]["geo_features_csv"]
    if not input_path.exists():
        raise FileNotFoundError(f"Enriched products file not found: {input_path}. Run step 2 first.")
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    geo_cfg = cfg.get("geo_measurement", {})
    check_robots = bool(geo_cfg.get("check_robots_txt", True)) and not args.no_robots
    crawler_agents = geo_cfg.get("crawler_user_agents", [])
    auditor = RobotsAuditor()

    records: list[dict] = []
    for _, row in df.iterrows():
        for source in ("amazon", "brand"):
            content = str(row.get(f"{source}_content", "") or "")
            html = load_html(str(row.get(f"{source}_html_path", "") or ""))
            url = str(row.get(f"{source}_url", "") or "")
            features = page_features(content, html)
            rec = {
                "product_id": row.get("product_id", ""),
                "brand": row.get("brand", ""),
                "product_name": row.get("product_name", ""),
                "category": row.get("category", ""),
                "source_type": "amazon" if source == "amazon" else "brand_website",
                "url": url,
                "domain": normalized_host(url),
                **features,
            }
            if check_robots and url:
                for agent in crawler_agents:
                    allowed, status, http_status = auditor.check(url, agent)
                    safe_agent = re.sub(r"[^a-z0-9]+", "_", agent.casefold()).strip("_")
                    rec[f"robots_{safe_agent}_allowed"] = allowed
                    rec[f"robots_{safe_agent}_status"] = status
                    rec[f"robots_{safe_agent}_http_status"] = http_status
            records.append(rec)

    out = ensure_parent(output_path)
    features_df = pd.DataFrame(records)
    features_df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Page-level feature rows: {len(features_df):,} (two per product where both pages are present)")
    print(f"Output: {out}")
    print("Note: these are observable proxies, not a validated composite GEO score.")
    print("Next: review prompts/product_recommendation.txt, then run 04_run_llm_experiment.py --dry-run")


if __name__ == "__main__":
    main()
