"""Steps 4-6: run standardized product prompts through OpenRouter and save cited sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import pandas as pd

from common import (
    append_jsonl, classify_citation, load_config, project_path, read_jsonl,
    ensure_parent,
)

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
SYSTEM_PROMPT = (
    "You are an impartial product research assistant. Use web search when needed "
    "and cite the sources actually used. Do not invent URLs or facts."
)
URL_RE = re.compile(r"https?://[^\s)\]>\"']+", flags=re.IGNORECASE)
RECOMMENDATION_RE = re.compile(
    r"^\s*Recommendation\s*:\s*(Strongly\s+recommend|Recommend|Neutral|Do\s+not\s+recommend|Strongly\s+do\s+not\s+recommend|Insufficient\s+information)\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)


def extract_content(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return str(content or "")


def extract_citations(message: dict[str, Any], response_text: str) -> list[dict[str, str]]:
    citations: list[dict[str, str]] = []
    seen: set[str] = set()
    annotations = message.get("annotations") or []
    if isinstance(annotations, list):
        for annotation in annotations:
            if not isinstance(annotation, dict):
                continue
            detail = annotation.get("url_citation") or annotation.get("citation") or {}
            if not isinstance(detail, dict):
                continue
            url = str(detail.get("url") or detail.get("uri") or "").strip().rstrip(".,;)")
            title = str(detail.get("title") or "").strip()
            if url.startswith(("http://", "https://")) and url not in seen:
                citations.append({"url": url, "title": title, "extraction_method": "openrouter_annotation"})
                seen.add(url)

    # Fallback for providers that render Markdown links but omit annotations.
    if not citations:
        for match in URL_RE.findall(response_text or ""):
            url = match.rstrip(".,;:")
            if url not in seen:
                citations.append({"url": url, "title": "", "extraction_method": "response_url_fallback"})
                seen.add(url)
    return citations


def recommendation_label(text: str) -> str:
    match = RECOMMENDATION_RE.search(text or "")
    if not match:
        return "uncoded"
    value = re.sub(r"\s+", " ", match.group(1)).strip().casefold()
    return value


def estimate_token_cost(usage: dict, budget_cfg: dict) -> float:
    prompt_tokens = float(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion_tokens = float(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    in_rate = float(budget_cfg.get("input_usd_per_1m_tokens", 0.0))
    out_rate = float(budget_cfg.get("output_usd_per_1m_tokens", 0.0))
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000


def extract_server_tool_usage(usage: dict[str, Any]) -> dict[str, Any]:
    """Read current and legacy OpenRouter server-tool usage field names."""
    details = usage.get("server_tool_use_details") or usage.get("server_tool_use") or {}
    if not isinstance(details, dict):
        details = {}

    def optional_int(value):
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    web_search_requests = optional_int(details.get("web_search_requests"))
    tool_calls_requested = optional_int(details.get("tool_calls_requested"))
    tool_calls_executed = optional_int(details.get("tool_calls_executed"))
    if web_search_requests is not None:
        search_performed = web_search_requests > 0
    elif tool_calls_executed is not None:
        # This experiment configures web search as its only server tool.
        search_performed = tool_calls_executed > 0
    else:
        search_performed = None

    return {
        "web_search_requests": web_search_requests,
        "tool_calls_requested": tool_calls_requested,
        "tool_calls_executed": tool_calls_executed,
        "search_performed": search_performed,
    }


def experiment_config_hash(
    experiment_id: str, prompt_id: str, llm_cfg: dict, web_cfg: dict, products: pd.DataFrame
) -> str:
    """Hash material design settings and product-page identities for safe resume."""
    product_columns = [c for c in [
        "product_id", "brand", "product_name", "category", "amazon_url", "brand_url"
    ] if c in products.columns]
    product_rows = products[product_columns].sort_values("product_id").to_dict(orient="records")
    settings = {
        "experiment_id": experiment_id,
        "prompt_id": prompt_id,
        "model": llm_cfg.get("model"),
        "temperature": llm_cfg.get("temperature"),
        "max_output_tokens": llm_cfg.get("max_output_tokens"),
        "market": llm_cfg.get("market", "Canada"),
        "default_use_case": llm_cfg.get("default_use_case"),
        "category_use_cases": llm_cfg.get("category_use_cases", {}),
        "web_search": {k: v for k, v in web_cfg.items() if k != "estimated_cost_per_search_usd"},
        "max_tool_calls": web_cfg.get("max_tool_calls", 1),
        "products": product_rows,
        "system_prompt": SYSTEM_PROMPT,
    }
    encoded = json.dumps(settings, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def read_ledger(path: str) -> dict:
    p = project_path(path)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {"estimated_total_spend_usd": 0.0, "completed_requests": 0, "updated_at_utc": None}


def write_ledger(path: str, ledger: dict) -> None:
    p = ensure_parent(path)
    ledger["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    p.write_text(json.dumps(ledger, indent=2), encoding="utf-8")


def openrouter_key_status(api_key: str, timeout: int) -> dict | None:
    try:
        response = requests.get(
            f"{OPENROUTER_BASE}/key",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        if response.status_code == 200:
            return response.json().get("data", {})
        print(f"WARNING: Could not read OpenRouter key status (HTTP {response.status_code}).")
        return None
    except requests.RequestException as exc:
        print(f"WARNING: Could not read OpenRouter key status ({type(exc).__name__}).")
        return None


def call_openrouter(payload: dict, api_key: str, timeout: int, max_retries: int = 4) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    site_url = os.getenv("OPENROUTER_SITE_URL", "")
    app_name = os.getenv("OPENROUTER_APP_NAME", "GEO Source Citation Study")
    if site_url:
        headers["HTTP-Referer"] = site_url
    if app_name:
        headers["X-Title"] = app_name

    last_error = None
    for attempt in range(max_retries):
        try:
            response = requests.post(
                f"{OPENROUTER_BASE}/chat/completions",
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            if response.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                wait = min(30, 2 ** attempt)
                print(f"Transient API error HTTP {response.status_code}; retrying in {wait}s.")
                time.sleep(wait)
                continue
            if not response.ok:
                raise RuntimeError(f"OpenRouter HTTP {response.status_code}: {response.text[:1200]}")
            return response.json()
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries - 1:
                wait = min(30, 2 ** attempt)
                print(f"Network error {type(exc).__name__}; retrying in {wait}s.")
                time.sleep(wait)
                continue
    raise RuntimeError(f"OpenRouter request failed after retries: {last_error}")


def make_prompt(template: str, row: pd.Series, llm_cfg: dict) -> str:
    category = str(row.get("category", "")).strip().casefold()
    cases = {str(k).casefold(): v for k, v in llm_cfg.get("category_use_cases", {}).items()}
    use_case = cases.get(category, llm_cfg.get("default_use_case", "everyday use"))
    return template.format(
        product_name=str(row.get("product_name", "")).strip(),
        brand=str(row.get("brand", "")).strip(),
        category=str(row.get("category", "")).strip(),
        use_case=use_case,
        market=str(llm_cfg.get("market", "Canada")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", default=None, help="Override enriched products CSV path.")
    parser.add_argument("--repeats", type=int, default=None, help="Override repetitions per product.")
    parser.add_argument("--experiment-id", default=None, help="Override project.experiment_id for this run.")
    parser.add_argument("--max-runs", type=int, default=None, help="Run at most N trials (useful for a pilot).")
    parser.add_argument("--dry-run", action="store_true", help="Write the prompts without calling OpenRouter.")
    parser.add_argument("--no-key-check", action="store_true", help="Skip the OpenRouter /key status check.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    input_path = project_path(args.input or cfg["paths"]["enriched_csv"])
    if not input_path.exists():
        raise FileNotFoundError(f"Product input file not found: {input_path}. Run step 2 first.")
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    required = ["product_id", "brand", "product_name", "category", "amazon_url", "brand_url"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Product file is missing required columns: {missing}")

    llm_cfg = cfg.get("llm", {})
    budget_cfg = cfg.get("budget", {})
    web_cfg = llm_cfg.get("web_search", {})
    if not web_cfg.get("enabled", True):
        raise ValueError("Web search must be enabled for the citation experiment. Set llm.web_search.enabled=true.")

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not args.dry_run and (not api_key or api_key == "replace_me"):
        raise EnvironmentError("Set OPENROUTER_API_KEY in your .env file before running the experiment.")

    prompt_path = project_path(llm_cfg.get("prompt_file", "prompts/product_recommendation.txt"))
    template = prompt_path.read_text(encoding="utf-8")
    prompt_id = hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]
    experiment_id = str(args.experiment_id or cfg.get("project", {}).get("experiment_id", "default"))
    config_hash = experiment_config_hash(experiment_id, prompt_id, llm_cfg, web_cfg, df)
    market = str(llm_cfg.get("market", "Canada"))
    repeats = args.repeats if args.repeats is not None else int(llm_cfg.get("repeats_per_product", 3))
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    trials = []
    for _, row in df.iterrows():
        prompt = make_prompt(template, row, llm_cfg)
        for run_index in range(1, repeats + 1):
            trials.append((row.to_dict(), prompt, run_index))
    seed = int(cfg.get("project", {}).get("random_seed", 42))
    random.Random(seed).shuffle(trials)
    if args.max_runs is not None:
        trials = trials[:max(0, args.max_runs)]

    jsonl_path = cfg["paths"]["llm_jsonl"]
    existing = read_jsonl(jsonl_path)
    completed_keys = {
        (str(r.get("experiment_id")), str(r.get("experiment_config_hash")),
         str(r.get("product_id")), int(r.get("run_index", 0)),
         str(r.get("prompt_id")), str(r.get("model_requested")))
        for r in existing if r.get("status") == "success"
    }

    if args.dry_run:
        prompt_rows = []
        for product, prompt, run_index in trials:
            prompt_rows.append({"product_id": product["product_id"], "run_index": run_index,
                                "brand": product["brand"], "product_name": product["product_name"],
                                "prompt": prompt})
        out = ensure_parent("data/outputs/dry_run_prompts.csv")
        pd.DataFrame(prompt_rows).to_csv(out, index=False, encoding="utf-8-sig")
        search_unit = float(web_cfg.get("estimated_cost_per_search_usd", 0.007))
        print(f"Dry run: {len(prompt_rows)} prompt(s) written to {out}; no API calls were made.")
        print(f"At most one Exa search is allowed per trial; maximum estimated search fees for this batch: ${len(prompt_rows) * search_unit:.4f} (model tokens extra).")
        return

    timeout = int(llm_cfg.get("request_timeout_seconds", 180))
    key_status = None if args.no_key_check else openrouter_key_status(api_key, min(timeout, 30))
    if key_status is not None:
        remaining = key_status.get("limit_remaining")
        key_limit = key_status.get("limit")
        print(f"OpenRouter key usage: ${float(key_status.get('usage') or 0):.4f}; "
              f"limit remaining: {remaining if remaining is not None else 'not configured'}")
        if key_limit is None:
            print("WARNING: This key has no per-key hard spending limit. Set one in OpenRouter before proceeding.")
    else:
        remaining = None

    ledger_path = cfg["paths"].get("cost_ledger_json", "data/outputs/cost_ledger.json")
    ledger = read_ledger(ledger_path)
    spent = float(ledger.get("estimated_total_spend_usd", 0.0))
    soft_stop = float(budget_cfg.get("stop_at_estimated_spend_usd", 15.0))
    reserve = float(budget_cfg.get("reserve_per_request_usd", 0.05))
    model = llm_cfg.get("model", "openai/gpt-4.1-mini")
    pause = float(llm_cfg.get("pause_seconds", 0.5))
    search_cost_reserve = float(web_cfg.get("estimated_cost_per_search_usd", 0.007))

    print(f"Experiment: {experiment_id} ({config_hash})")
    print(f"Model: {model}; market: {market}")
    print(f"Pending trials in this invocation: {len(trials)}")
    print(f"Previously completed trials in log: {len(completed_keys)}")
    print(f"Local estimated project spend so far: ${spent:.4f}; local stop threshold: ${soft_stop:.2f}")

    ran = 0
    skipped = 0
    for product, prompt, run_index in trials:
        product_id = str(product["product_id"])
        key = (experiment_id, config_hash, product_id, run_index, prompt_id, model)
        if key in completed_keys:
            skipped += 1
            continue

        if spent + reserve > soft_stop:
            print(f"Stopping before next call: estimated spend ${spent:.4f} + reserve ${reserve:.2f} exceeds local threshold ${soft_stop:.2f}.")
            break
        if remaining is not None and float(remaining) < reserve:
            print(f"Stopping: OpenRouter key has only ${float(remaining):.4f} remaining, below request reserve ${reserve:.2f}.")
            break

        search_parameters = {
            "engine": web_cfg.get("engine", "exa"),
            "mode": web_cfg.get("mode", "fast"),
            "max_results": int(web_cfg.get("max_results", 5)),
            "max_total_results": int(web_cfg.get("max_total_results", 5)),
            "max_uses": int(web_cfg.get("max_uses", 1)),
            "max_characters": int(web_cfg.get("max_characters", 2000)),
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "tools": [{"type": "openrouter:web_search", "parameters": search_parameters}],
            "max_tool_calls": int(web_cfg.get("max_tool_calls", 1)),
            "temperature": float(llm_cfg.get("temperature", 0.2)),
            "max_tokens": int(llm_cfg.get("max_output_tokens", 500)),
            "usage": {"include": True},
        }

        try:
            api_data = call_openrouter(payload, api_key, timeout)
            choice = (api_data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            response_text = extract_content(message)
            if not response_text:
                raise RuntimeError(f"OpenRouter returned no assistant text. Response keys: {list(api_data.keys())}")
            citations = extract_citations(message, response_text)
            classified = []
            for citation in citations:
                match = classify_citation(citation["url"], product["amazon_url"], product["brand_url"])
                classified.append({**citation, **match})

            amazon_cited = any(c["amazon_domain_match"] for c in classified)
            brand_cited = any(c["brand_domain_match"] for c in classified)
            if amazon_cited and brand_cited:
                outcome = "both"
            elif amazon_cited:
                outcome = "amazon_only"
            elif brand_cited:
                outcome = "brand_only"
            else:
                outcome = "neither"

            usage = api_data.get("usage") or {}
            tool_usage = extract_server_tool_usage(usage)
            reported_cost = usage.get("cost")
            token_cost = estimate_token_cost(usage, budget_cfg)
            cost_details = usage.get("cost_details") or {}
            reported_server_tool_cost = cost_details.get("server_tool_cost") if isinstance(cost_details, dict) else None
            if tool_usage["web_search_requests"] is not None:
                search_count_for_cost = tool_usage["web_search_requests"]
            elif tool_usage["search_performed"] is False:
                search_count_for_cost = 0
            else:
                # Unknown search usage: conservatively reserve the configured maximum.
                search_count_for_cost = int(web_cfg.get("max_uses", 1))
            estimated_search_cost = search_count_for_cost * search_cost_reserve
            token_plus_tool_estimate = token_cost + estimated_search_cost
            # OpenRouter's reported usage cost is the preferred total. max() preserves
            # a conservative fallback without automatically adding the search fee twice.
            guard_cost = max(float(reported_cost or 0.0), token_plus_tool_estimate)
            if reported_server_tool_cost is not None:
                guard_cost = max(guard_cost, token_cost + float(reported_server_tool_cost))
            spent += guard_cost

            amazon_product_page_cited = any(c["amazon_product_page_match"] for c in classified)
            brand_product_page_cited = any(c["brand_product_page_match"] for c in classified)
            if amazon_product_page_cited and brand_product_page_cited:
                exact_page_outcome = "both_product_pages"
            elif amazon_product_page_cited:
                exact_page_outcome = "amazon_product_page_only"
            elif brand_product_page_cited:
                exact_page_outcome = "brand_product_page_only"
            else:
                exact_page_outcome = "neither_product_page"

            row = {
                "status": "success",
                "experiment_id": experiment_id,
                "experiment_config_hash": config_hash,
                "market": market,
                "product_id": product_id,
                "brand": product.get("brand", ""),
                "product_name": product.get("product_name", ""),
                "category": product.get("category", ""),
                "run_index": run_index,
                "prompt_id": prompt_id,
                "prompt": prompt,
                "model_requested": model,
                "model_returned": api_data.get("model", model),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "response_id": api_data.get("id", ""),
                "response_text": response_text,
                "citations": classified,
                "citation_count": len(classified),
                "amazon_cited": int(amazon_cited),
                "brand_site_cited": int(brand_cited),
                "amazon_product_page_cited": int(amazon_product_page_cited),
                "brand_product_page_cited": int(brand_product_page_cited),
                "exact_page_citation_outcome": exact_page_outcome,
                "other_source_cited": int(any(c["source_category"] == "other" for c in classified)),
                "citation_outcome": outcome,
                "recommendation_label": recommendation_label(response_text),
                "prompt_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
                "completion_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
                **tool_usage,
                "reported_cost_usd": reported_cost,
                "reported_server_tool_cost_usd": reported_server_tool_cost,
                "estimated_token_cost_usd": round(token_cost, 8),
                "estimated_search_cost_usd": round(estimated_search_cost, 8),
                "conservative_cost_guard_usd": round(guard_cost, 8),
                "search_cost_reserve_per_search_usd": search_cost_reserve,
                "temperature": float(llm_cfg.get("temperature", 0.2)),
                "max_output_tokens": int(llm_cfg.get("max_output_tokens", 500)),
                "web_search_engine": web_cfg.get("engine", "exa"),
                "web_search_mode": web_cfg.get("mode", "fast"),
                "finish_reason": choice.get("finish_reason", ""),
            }
            append_jsonl(jsonl_path, row)
            completed_keys.add(key)
            ran += 1

            ledger["estimated_total_spend_usd"] = round(spent, 8)
            ledger["completed_requests"] = int(ledger.get("completed_requests", 0)) + 1
            ledger["last_reported_request_cost_usd"] = reported_cost
            ledger["last_guard_cost_usd"] = round(guard_cost, 8)
            ledger["last_web_search_requests"] = tool_usage["web_search_requests"]
            ledger["last_estimated_search_cost_usd"] = round(estimated_search_cost, 8)
            if reported_cost is not None:
                ledger["reported_total_cost_usd"] = round(
                    float(ledger.get("reported_total_cost_usd", 0.0)) + float(reported_cost), 8
                )
            ledger["model"] = model
            ledger["experiment_id"] = experiment_id
            write_ledger(ledger_path, ledger)

            # Refresh key remaining balance occasionally; use the returned value when available.
            if ran == 1 or ran % 5 == 0:
                status = openrouter_key_status(api_key, min(timeout, 30))
                if status is not None:
                    remaining = status.get("limit_remaining")

            print(f"[{ran}] {product_id} run {run_index}: {outcome}; {len(classified)} citation(s); "
                  f"guard cost ${guard_cost:.4f}; project estimate ${spent:.4f}")
            time.sleep(pause)

        except Exception as exc:
            error_row = {
                "status": "error",
                "experiment_id": experiment_id,
                "experiment_config_hash": config_hash,
                "product_id": product_id,
                "run_index": run_index,
                "prompt_id": prompt_id,
                "model_requested": model,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "error": f"{type(exc).__name__}: {exc}",
            }
            append_jsonl(jsonl_path, error_row)
            error_text = f"{type(exc).__name__}: {exc}"
            print(f"ERROR on {product_id} run {run_index}: {error_text}")
            # Do not mark failed calls as completed; rerunning will retry them.
            # Stop on non-retryable request/account errors rather than issuing the same
            # invalid request for every remaining trial.
            if any(f"OpenRouter HTTP {code}" in error_text for code in (400, 401, 402, 403)):
                print("Stopping after a non-retryable API/account error. Check the model, tool settings, and API key.")
                break
            time.sleep(1.0)

    print(f"Completed this invocation: {ran}; skipped as already completed: {skipped}.")
    print(f"Conservative project spend estimate: ${spent:.4f}.")
    print(f"Raw/structured run log: {project_path(jsonl_path)}")
    print("Next: python src/05_analyze_results.py")


if __name__ == "__main__":
    main()
