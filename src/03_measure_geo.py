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
    "color", "model number", "technical details", "features", "材质", "尺寸", "规格", "参数",
]
PRICE_PATTERN = re.compile(
    r"(?:\$|US\$|CA\$|£|€|¥)\s?\d|\b(?:USD|CAD|GBP|EUR)\s?\d|\d[\d,.]*\s?(?:dollars|USD|CAD|GBP|EUR)\b",
    flags=re.IGNORECASE,
)


def load_html(html_path_value: str) -> bytes:
    if not html_path_value:
        return ""
    p = project_path(html_path_value)
    if not p.exists() or not p.is_file():
        return ""
    try:
        # Keep original bytes so BeautifulSoup can detect the document encoding.
        return p.read_bytes()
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


def page_features(content: str, html: bytes) -> dict:
    text = content or ""
    content_available = bool(text.strip())
    word_count = len(re.findall(r"\b\w+\b", text, flags=re.UNICODE)) if content_available else None
    lower = text.casefold()
    spec_count = sum(lower.count(term.casefold()) for term in SPEC_TERMS) if content_available else None
    features = {
        "content_available": content_available,
        # Missing content remains missing (NaN in CSV), not a measured zero.
        "content_char_count": len(text) if content_available else None,
        "content_word_count": word_count,
        "specification_term_count": spec_count,
        "has_price_text": bool(PRICE_PATTERN.search(text)) if content_available else None,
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


MANUAL_CODING_COLUMNS = [
    "manual_has_product_description",
    "manual_has_technical_specifications",
    "manual_has_pricing_information",
    "manual_has_product_images",
    "manual_has_use_cases",
    "manual_has_compatibility_information",
    "manual_has_warranty_information",
]


def load_manual_coding(path_value: str) -> dict[tuple[str, str], dict]:
    """Load optional consensus coding (0/1; blank means not coded)."""
    path = project_path(path_value)
    if not path.exists():
        print(f"Manual page coding not supplied; measurements will remain blank: {path}")
        return {}

    coding = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["product_id", "source_type", *MANUAL_CODING_COLUMNS]
    missing = [column for column in required if column not in coding.columns]
    if missing:
        raise ValueError(f"Manual coding file is missing columns: {missing}")

    coding["product_id"] = coding["product_id"].astype(str).str.strip()
    coding["source_type"] = coding["source_type"].astype(str).str.strip()
    if coding.duplicated(["product_id", "source_type"]).any():
        duplicates = coding.loc[coding.duplicated(["product_id", "source_type"], keep=False),
                                ["product_id", "source_type"]]
        raise ValueError(
            "Manual coding must contain one consensus row per product_id/source_type. "
            f"Duplicate keys: {duplicates.to_dict(orient='records')[:10]}"
        )

    result: dict[tuple[str, str], dict] = {}
    for _, row in coding.iterrows():
        key = (row["product_id"], row["source_type"])
        if row["source_type"] not in {"amazon", "brand_website"}:
            raise ValueError(f"Invalid source_type {row['source_type']!r}; use 'amazon' or 'brand_website'.")
        values = {}
        for column in MANUAL_CODING_COLUMNS:
            value = str(row[column]).strip()
            if value == "":
                values[column] = None
            elif value in {"0", "1"}:
                values[column] = int(value)
            else:
                raise ValueError(f"{column} must be 0, 1, or blank; got {value!r} for {key}.")
        result[key] = values
    print(f"Manual page-coding rows loaded: {len(result):,}")
    return result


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
    manual_coding = load_manual_coding(cfg["paths"].get("manual_page_coding_csv", "data/raw/page_content_coding.csv"))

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
                **manual_coding.get(
                    (str(row.get("product_id", "")), "amazon" if source == "amazon" else "brand_website"),
                    {column: None for column in MANUAL_CODING_COLUMNS},
                ),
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
    print("Manual completeness fields are blank unless page_content_coding.csv was supplied.")
    print("Next: review prompts/product_recommendation.txt, then run 04_run_llm_experiment.py --dry-run")


if __name__ == "__main__":
    main()
