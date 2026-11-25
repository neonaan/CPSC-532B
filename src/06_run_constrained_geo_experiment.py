"""Run the two-source constrained GEO experiment on products with both page texts."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone

import pandas as pd

from common import load_config, project_path
from constrained_geo_common import (
    api_key_or_raise, append_jsonl, budget_allows_request, call_openrouter,
    output_path, read_jsonl, response_text, update_cost_ledger,
)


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
    parser.add_argument("--output", default="data/outputs/constrained_geo/responses.jsonl")
    parser.add_argument("--csv-output", default=None, help="CSV export path; defaults to the JSONL path with a .csv suffix.")
    parser.add_argument("--prompts-output", default="data/outputs/constrained_geo/prompts.csv")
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
        values = {k: str(row.get(k, "")).strip() for k in ("brand", "product_name", "category", "brand_url", "amazon_url")}
        values.update({
            "market": llm_cfg.get("market", "Canada"), "use_case": use_case,
            "brand_content": row["brand_content"][:args.max_page_chars],
            "amazon_content": row["amazon_content"][:args.max_page_chars],
        })
        prompt = template.format(**values)
        for run_index in range(1, repeats + 1):
            jobs.append((row.to_dict(), prompt, run_index))
    random.Random(int(cfg.get("project", {}).get("random_seed", 42))).shuffle(jobs)
    if args.max_runs is not None:
        jobs = jobs[:max(0, args.max_runs)]
    prompts = [{"product_id": r["product_id"], "run_index": n, "prompt": p} for r, p, n in jobs]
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
    experiment_id = str(cfg.get("project", {}).get("experiment_id", "main")) + "_constrained_two_source"
    config_hash = hashlib.sha256(f"{experiment_id}|{prompt_id}|{model}|{args.max_page_chars}".encode()).hexdigest()[:16]
    existing = []
    try:
        import json
        p = output_path(out_path)
        if p.exists():
            existing = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        existing = []
    done = {(r.get("product_id"), int(r.get("run_index", 0)), r.get("prompt_id"), r.get("experiment_config_hash"))
            for r in existing if r.get("status") == "success"}

    for row, prompt, run_index in jobs:
        key_tuple = (row["product_id"], run_index, prompt_id, config_hash)
        if key_tuple in done:
            continue
        if not budget_allows_request(ledger_path, budget_cfg):
            print("Stopping before next generation request: configured project cost threshold would be exceeded.")
            break
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "Use only the two source excerpts supplied in the user message. Never browse or rely on external sources. Preserve citation labels [1] and [2]."},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "usage": {"include": True},
        }
        try:
            response = call_openrouter(payload, key, timeout)
            choice = (response.get("choices") or [{}])[0]
            text = response_text(choice.get("message") or {})
            if not text:
                raise RuntimeError("OpenRouter returned an empty answer")
            usage = response.get("usage") or {}
            cost = update_cost_ledger(
                usage, budget_cfg, ledger_path, experiment_id, "constrained_generation", model
            )
            record = {
                "status": "success", "experiment_id": experiment_id,
                "experiment_config_hash": config_hash, "prompt_id": prompt_id,
                "product_id": row["product_id"], "brand": row["brand"],
                "product_name": row["product_name"], "category": row["category"],
                "brand_url": row["brand_url"], "amazon_url": row["amazon_url"],
                "run_index": run_index, "model_requested": model,
                "model_returned": response.get("model", model), "temperature": temperature,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "response_id": response.get("id", ""),
                "prompt": prompt, "response_text": text,
                "usage": usage, **cost,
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
                "experiment_config_hash": config_hash, "prompt_id": prompt_id,
                "product_id": row["product_id"], "run_index": run_index,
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
