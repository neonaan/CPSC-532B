"""Run four source-availability/order conditions for the constrained GEO experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from datetime import datetime, timezone

import pandas as pd

from common import load_config, project_path
from constrained_geo_common import (
    api_key_or_raise, append_jsonl, budget_allows_request, call_openrouter,
    output_path, read_jsonl, response_text, update_cost_ledger,
)

RECOMMENDATION_RE = re.compile(
    r"^\s*Recommendation\s*:\s*(Strongly\s+recommend|Recommend|Neutral|Do\s+not\s+recommend|Strongly\s+do\s+not\s+recommend|Insufficient\s+information)\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
CITATION_RE = re.compile(r"\[(\d+)\]")
CONDITIONS = {
    "brand_only": ("brand",),
    "amazon_only": ("amazon",),
    "both_brand_first": ("brand", "amazon"),
    "both_amazon_first": ("amazon", "brand"),
}


def recommendation_label(text: str) -> str:
    match = RECOMMENDATION_RE.search(text or "")
    if not match:
        return "uncoded"
    return re.sub(r"\s+", " ", match.group(1)).strip().casefold()


def citation_validation_error(text: str, available_sources: tuple[str, ...]) -> str:
    text = text or ""
    found = {int(value) for value in CITATION_RE.findall(text)}
    allowed = {1 if source == "brand" else 2 for source in available_sources}
    if not found:
        return "No [1] or [2] citation markers were present."
    invalid = sorted(found - allowed)
    if invalid:
        return f"Citation marker(s) {invalid} refer to source(s) not available in this condition."
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    uncited = [s.strip() for s in sentences if s.strip()
               and not re.match(r"^Recommendation\s*:", s.strip(), flags=re.IGNORECASE)
               and not CITATION_RE.search(s)]
    if uncited:
        return f"{len(uncited)} answer sentence(s) have no citation marker."
    return ""


def write_responses_csv(jsonl_path: str, csv_path: str) -> None:
    """Export every logged success/error response with nested values as JSON cells."""
    rows = read_jsonl(jsonl_path)
    if not rows:
        return
    flat_rows = []
    for row in rows:
        flat_rows.append({
            key: json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (dict, list)) else value
            for key, value in row.items()
        })
    destination = output_path(csv_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(flat_rows).to_csv(destination, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--max-page-chars", type=int, default=12000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", default="data/outputs/constrained_geo/conditions_v3/responses.jsonl")
    parser.add_argument("--csv-output", default=None, help="CSV export path; defaults to the JSONL path with a .csv suffix.")
    parser.add_argument("--prompts-output", default="data/outputs/constrained_geo/conditions_v3/prompts.csv")
    args = parser.parse_args()
    csv_output = args.csv_output or str(output_path(args.output).with_suffix(".csv"))

    cfg = load_config(args.config)
    path = project_path(args.input or cfg["paths"]["enriched_csv"])
    if not path.exists():
        raise FileNotFoundError(f"Enriched product CSV not found: {path}. Run step 2 first.")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["product_id", "brand", "product_name", "category", "brand_url", "amazon_url", "brand_content", "amazon_content"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Product file is missing columns: {missing}")
    eligible = df[
        df["brand_url"].str.match(r"^https?://", case=False)
        & df["amazon_url"].str.match(r"^https?://", case=False)
        & df["brand_content"].str.strip().ne("")
        & df["amazon_content"].str.strip().ne("")
    ].copy()
    if eligible.empty:
        raise ValueError("No products have valid URLs and non-empty scraped text for both pages.")

    llm_cfg = cfg.get("llm", {})
    budget_cfg = cfg.get("budget", {})
    ledger_path = cfg.get("paths", {}).get("cost_ledger_json", "data/outputs/cost_ledger.json")
    template = project_path("prompts/constrained_product_recommendation.txt").read_text(encoding="utf-8")
    prompt_id = hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]
    model = llm_cfg.get("model", "openai/gpt-4.1-mini")
    repeats = args.repeats if args.repeats is not None else int(llm_cfg.get("repeats_per_product", 3))
    if repeats < 1:
        raise ValueError("--repeats must be at least 1")
    use_cases = {str(k).casefold(): v for k, v in llm_cfg.get("category_use_cases", {}).items()}
    jobs = []
    for _, row in eligible.iterrows():
        category = row["category"].strip()
        use_case = use_cases.get(category.casefold(), llm_cfg.get("default_use_case", "everyday use"))
        for condition, source_order in CONDITIONS.items():
            if condition == "brand_only":
                source_rule = "Only the official brand product page below is provided. You may cite only this page, using [1]. Do not cite or refer to Amazon as a source."
            elif condition == "amazon_only":
                source_rule = "Only the Amazon product page below is provided. You may cite only this page, using [2]. Do not cite or refer to the brand website as a source."
            else:
                source_rule = "Exactly two source options are provided below. You may cite only these sources: [1] for the official brand page and [2] for the Amazon page."
            source_sections = []
            for source in source_order:
                if source == "brand":
                    label, url = "[1] — OFFICIAL BRAND PRODUCT PAGE", row["brand_url"].strip()
                    content = row["brand_content"][:args.max_page_chars]
                else:
                    label, url = "[2] — AMAZON PRODUCT PAGE", row["amazon_url"].strip()
                    content = row["amazon_content"][:args.max_page_chars]
                source_sections.append(f"SOURCE {label}\nURL: {url}\nPAGE TEXT:\n{content}")
            values = {
                "market": llm_cfg.get("market", "Canada"), "use_case": use_case,
                "brand": row["brand"].strip(), "product_name": row["product_name"].strip(),
                "category": category, "source_rule": source_rule,
                "source_sections": "\n\n".join(source_sections),
            }
            prompt = template.format(**values)
            for run_index in range(1, repeats + 1):
                jobs.append((row.to_dict(), prompt, run_index, condition))
    random.Random(int(cfg.get("project", {}).get("random_seed", 42))).shuffle(jobs)
    if args.max_runs is not None:
        jobs = jobs[:max(0, args.max_runs)]
    prompts = [{"product_id": r["product_id"], "condition": c, "run_index": n, "prompt": p}
               for r, p, n, c in jobs]
    prompts_path = output_path(args.prompts_output)
    prompts_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(prompts).to_csv(prompts_path, index=False, encoding="utf-8-sig")
    print(f"Eligible products: {len(eligible)}; trial prompts: {len(jobs)}")
    if args.dry_run:
        write_responses_csv(args.output, csv_output)
        print(f"Dry run saved prompts to {prompts_path}; no API calls were made.")
        return

    key = api_key_or_raise()
    timeout = int(llm_cfg.get("request_timeout_seconds", 180))
    temperature = float(llm_cfg.get("temperature", 0.2))
    max_tokens = int(llm_cfg.get("max_output_tokens", 500))
    out_path = args.output
    experiment_id = str(cfg.get("project", {}).get("experiment_id", "main")) + "_constrained_four_condition_v3"
    config_hash = hashlib.sha256(f"{experiment_id}|{prompt_id}|{model}|{args.max_page_chars}|four_conditions_v3".encode()).hexdigest()[:16]
    existing = []
    try:
        import json
        p = output_path(out_path)
        if p.exists():
            existing = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        existing = []
    done = {(r.get("product_id"), r.get("condition"), int(r.get("run_index", 0)), r.get("prompt_id"), r.get("experiment_config_hash"))
            for r in existing if r.get("status") == "success"}

    for row, prompt, run_index, condition in jobs:
        condition_prompt_id = hashlib.sha256(f"{prompt_id}|{condition}".encode()).hexdigest()[:12]
        key_tuple = (row["product_id"], condition, run_index, condition_prompt_id, config_hash)
        if key_tuple in done:
            continue
        if not budget_allows_request(ledger_path, budget_cfg):
            print("Stopping before next generation request: configured project cost threshold would be exceeded.")
            break
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "Use only the source excerpt(s) supplied in the user message. Never browse or rely on external sources. Cite every factual sentence with its assigned marker. Use only citation markers for available sources."},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "usage": {"include": True},
        }
        try:
            attempt_costs = []
            attempt_logs = []
            validation_error = ""
            text = ""
            response = {}
            choice = {}
            for attempt in range(2):
                if attempt > 0 and not budget_allows_request(ledger_path, budget_cfg):
                    break
                response = call_openrouter(payload, key, timeout)
                choice = (response.get("choices") or [{}])[0]
                text = response_text(choice.get("message") or {})
                if not text:
                    raise RuntimeError("OpenRouter returned an empty answer")
                usage = response.get("usage") or {}
                attempt_cost = update_cost_ledger(
                    usage, budget_cfg, ledger_path, experiment_id, "constrained_generation", model
                )
                attempt_costs.append(attempt_cost)
                attempt_logs.append({"attempt": attempt + 1, "usage": usage, **attempt_cost})
                validation_error = citation_validation_error(text, CONDITIONS[condition])
                if not validation_error or attempt == 1:
                    break
                payload["messages"].extend([
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": (
                        f"Please rewrite the complete answer. Citation validation failed: {validation_error} "
                        "Every factual sentence must end with the correct marker for its supporting provided "
                        "page. Do not use markers for sources that were not provided. Keep the required "
                        "Recommendation line at the end."
                    )},
                ])
            if not attempt_costs:
                raise RuntimeError("No generation request was made.")
            final_usage = attempt_logs[-1]["usage"]
            reported_attempt_costs = [x["reported_cost_usd"] for x in attempt_costs
                                       if x["reported_cost_usd"] is not None]
            cost = {
                "reported_cost_usd": round(sum(reported_attempt_costs), 8) if reported_attempt_costs else None,
                "estimated_token_cost_usd": round(sum(x["estimated_token_cost_usd"] for x in attempt_costs), 8),
                "estimated_search_cost_usd": 0.0,
                "conservative_cost_guard_usd": round(sum(x["conservative_cost_guard_usd"] for x in attempt_costs), 8),
                "project_estimated_total_spend_usd": attempt_costs[-1]["project_estimated_total_spend_usd"],
            }
            record = {
                "status": "success", "experiment_id": experiment_id,
                "experiment_config_hash": config_hash, "prompt_id": condition_prompt_id,
                "product_id": row["product_id"], "brand": row["brand"],
                "product_name": row["product_name"], "category": row["category"],
                "condition": condition, "available_sources": list(CONDITIONS[condition]),
                "brand_url": row["brand_url"], "amazon_url": row["amazon_url"],
                "run_index": run_index, "model_requested": model,
                "model_returned": response.get("model", model), "temperature": temperature,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "response_id": response.get("id", ""),
                "prompt": prompt, "response_text": text,
                "recommendation_label": recommendation_label(text),
                "citation_valid": not bool(validation_error),
                "citation_validation_error": validation_error,
                "generation_attempt_count": len(attempt_logs),
                "generation_attempts": attempt_logs,
                "usage": final_usage, **cost,
                "finish_reason": choice.get("finish_reason", ""),
            }
            append_jsonl(out_path, record)
            write_responses_csv(out_path, csv_output)
            done.add(key_tuple)
            print(
                f"Completed {row['product_id']} run {run_index}; "
                f"cost guard ${cost['conservative_cost_guard_usd']:.4f}; "
                f"project estimate ${cost['project_estimated_total_spend_usd']:.4f}"
            )
        except Exception as exc:
            append_jsonl(out_path, {
                "status": "error", "experiment_id": experiment_id,
                "experiment_config_hash": config_hash, "prompt_id": condition_prompt_id,
                "product_id": row["product_id"], "run_index": run_index,
                "condition": condition,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "error": f"{type(exc).__name__}: {exc}",
            })
            write_responses_csv(out_path, csv_output)
            print(f"ERROR {row['product_id']} run {run_index}: {type(exc).__name__}: {exc}")
            if any(f"OpenRouter HTTP {code}" in str(exc) for code in (400, 401, 402, 403)):
                break
    print(f"Responses saved to {output_path(out_path)}")
    write_responses_csv(out_path, csv_output)
    print(f"Response CSV saved to {output_path(csv_output)}")


if __name__ == "__main__":
    main()
