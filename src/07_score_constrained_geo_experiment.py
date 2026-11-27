"""Compute citation-position/count metrics and GEO-style LLM scores."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone

import pandas as pd

from common import load_config, project_path
from constrained_geo_common import (
    api_key_or_raise, append_jsonl, budget_allows_request, call_openrouter,
    geo_measures, output_path, read_jsonl, response_text, update_cost_ledger,
)

METRICS = ["diversity", "follow", "influence", "relevance", "subjcount", "subjpos", "uniqueness"]
CSV_COLUMNS = [
    "product_id", "condition", "brand", "product_name", "category", "successful_runs",
    "brand_first_citation_rate", "amazon_first_citation_rate", "no_citation_rate",
    "brand_citations_per_run", "amazon_citations_per_run",
    "brand_cited_words_per_run", "amazon_cited_words_per_run",
    *[f"brand_{metric}_mean" for metric in METRICS],
    *[f"amazon_{metric}_mean" for metric in METRICS],
    "brand_geo_score_mean", "amazon_geo_score_mean",
    "brand_more_geo_win_rate", "amazon_more_geo_win_rate", "geo_tie_rate",
    "not_comparable_single_source_rate",
]


def parse_json(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Evaluator did not return JSON: {text[:300]}")
        return json.loads(match.group(0))


def numeric_score(scores: dict, source: str, metric: str) -> float:
    try:
        return float(scores[source][metric])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def write_overall_csv(scores_path: str, csv_path: str) -> None:
    """Write one repeat-averaged row per product plus a study-level summary."""
    records = [r for r in read_jsonl(scores_path) if r.get("status") == "success"]
    if not records:
        return
    frame_rows = []
    for record in records:
        llm_scores = record.get("llm_geo_scores") or {}
        measures = {
            "product_id": record.get("product_id", ""),
            "condition": record.get("condition", "legacy_both"),
            "brand": record.get("brand", ""),
            "product_name": record.get("product_name", ""),
            "category": record.get("category", ""),
            "first": record.get("first_cited_source", "none"),
            "brand_citations": record.get("source_1_citation_count", 0),
            "amazon_citations": record.get("source_2_citation_count", 0),
            "brand_words": record.get("source_1_cited_word_count", 0),
            "amazon_words": record.get("source_2_cited_word_count", 0),
            "winner": str(llm_scores.get("more_geo_source", "")).casefold(),
        }
        for metric in METRICS:
            measures[f"brand_{metric}"] = numeric_score(llm_scores, "brand", metric)
            measures[f"amazon_{metric}"] = numeric_score(llm_scores, "amazon", metric)
        frame_rows.append(measures)
    trials = pd.DataFrame(frame_rows)
    products = []
    for (product_id, condition), group in trials.groupby(["product_id", "condition"], dropna=False, sort=True):
        row = {
            "product_id": product_id,
            "condition": condition,
            "brand": group["brand"].dropna().iloc[0] if group["brand"].notna().any() else "",
            "product_name": group["product_name"].dropna().iloc[0] if group["product_name"].notna().any() else "",
            "category": group["category"].dropna().iloc[0] if group["category"].notna().any() else "",
            "successful_runs": len(group),
            "brand_first_citation_rate": (group["first"] == "brand").mean(),
            "amazon_first_citation_rate": (group["first"] == "amazon").mean(),
            "no_citation_rate": (group["first"] == "none").mean(),
            "brand_citations_per_run": group["brand_citations"].mean(),
            "amazon_citations_per_run": group["amazon_citations"].mean(),
            "brand_cited_words_per_run": group["brand_words"].mean(),
            "amazon_cited_words_per_run": group["amazon_words"].mean(),
            "brand_more_geo_win_rate": (group["winner"] == "brand").mean(),
            "amazon_more_geo_win_rate": (group["winner"] == "amazon").mean(),
            "geo_tie_rate": (group["winner"] == "tie").mean(),
            "not_comparable_single_source_rate": (group["winner"] == "not_comparable_single_source").mean(),
        }
        for metric in METRICS:
            row[f"brand_{metric}_mean"] = group[f"brand_{metric}"].mean()
            row[f"amazon_{metric}_mean"] = group[f"amazon_{metric}"].mean()
        row["brand_geo_score_mean"] = pd.Series([row[f"brand_{m}_mean"] for m in METRICS]).mean()
        row["amazon_geo_score_mean"] = pd.Series([row[f"amazon_{m}_mean"] for m in METRICS]).mean()
        products.append(row)

    result = pd.DataFrame(products)
    overall_rows = []
    for condition, group in result.groupby("condition", sort=True):
        overall = {"product_id": f"ALL_PRODUCTS_{condition}", "condition": condition,
                   "brand": "", "product_name": "Unweighted mean of product results",
                   "category": "", "successful_runs": int(group["successful_runs"].sum())}
        for column in CSV_COLUMNS:
            if column not in overall and column in group.columns:
                overall[column] = group[column].mean()
        overall_rows.append(overall)
    result = pd.concat([result, pd.DataFrame(overall_rows)], ignore_index=True)
    path = output_path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result[CSV_COLUMNS].to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Product-level and overall CSV saved to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--responses", default="data/outputs/constrained_geo/conditions_v3/responses.jsonl")
    parser.add_argument("--output", default="data/outputs/constrained_geo/conditions_v3/scores.jsonl")
    parser.add_argument("--csv-output", default="data/outputs/constrained_geo/conditions_v3/product_condition_results.csv")
    parser.add_argument("--input", default=None, help="Enriched product CSV; used to supply both scraped page texts to the evaluator.")
    parser.add_argument("--max-page-chars", type=int, default=6000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = [r for r in read_jsonl(args.responses) if r.get("status") == "success"]
    if not rows:
        raise ValueError(f"No successful experiment responses found in {args.responses}")
    page_path = project_path(args.input or cfg["paths"]["enriched_csv"])
    pages = pd.read_csv(page_path, dtype=str, keep_default_na=False).set_index("product_id").to_dict("index")
    prompt_dir = project_path("prompts/geval")
    eval_prompts = {
        metric: (prompt_dir / f"{metric}_detailed.txt").read_text(encoding="utf-8")
        for metric in METRICS
    }

    already = read_jsonl(args.output)
    completed = {(r.get("response_id") or f"{r.get('product_id')}:{r.get('run_index')}") for r in already if r.get("status") == "success"}
    pending = [r for r in rows if (r.get("response_id") or f"{r.get('product_id')}:{r.get('run_index')}") not in completed]
    if args.limit is not None:
        pending = pending[:max(0, args.limit)]
    print(f"Successful answers: {len(rows)}; pending GEO evaluations: {len(pending)}")
    if args.dry_run:
        print("Dry run: evaluator prompts were not sent and no CSV was written.")
        return
    key = api_key_or_raise() if pending else None
    llm_cfg = cfg.get("llm", {})
    budget_cfg = cfg.get("budget", {})
    ledger_path = cfg.get("paths", {}).get("cost_ledger_json", "data/outputs/cost_ledger.json")
    model = llm_cfg.get("evaluator_model", llm_cfg.get("model", "openai/gpt-4.1-mini"))
    timeout = int(llm_cfg.get("request_timeout_seconds", 180))

    for row in pending:
        if not budget_allows_request(ledger_path, budget_cfg):
            print("Stopping before next GEO evaluation request: configured project cost threshold would be exceeded.")
            break
        page = pages.get(str(row["product_id"]))
        if not page:
            print(f"Skipping {row['product_id']}: no matching scraped page row.")
            continue
        metrics = geo_measures(row.get("response_text", ""))
        condition = str(row.get("condition", "both_brand_first"))
        available = row.get("available_sources") or ["brand", "amazon"]
        if isinstance(available, str):
            try:
                available = json.loads(available)
            except json.JSONDecodeError:
                available = ["brand", "amazon"]
        query = (
            f"Assess {row.get('brand', '')} {row.get('product_name', '')} "
            f"({row.get('category', '')}) for the shopper use case."
        )
        # Attach the actual citation-bearing sentences for each source as in the
        # supplied GEO method, together with both underlying scraped page texts.
        system = (
            "You are a careful evaluator applying the provided GEO citation criteria. "
            "Score each available source using only the answer, its cited sentences, and "
            "the supplied page text. Return valid JSON only. Each available metric score "
            "is an integer from 1 to 5. Do not reward a source for uncited page content."
        )
        metric_text = "\n\n".join(
            f"METRIC {metric.upper()}\n{prompt}" for metric, prompt in eval_prompts.items()
        )
        source_blocks = []
        # Present source material to the evaluator in a fixed order so its own
        # order preference does not mirror the generator's order treatment.
        evaluation_order = [source for source in ("brand", "amazon") if source in available]
        for source in evaluation_order:
            if source == "brand":
                source_blocks.append(f"""SOURCE [1] — Brand page ({row.get('brand_url', '')})
Cited sentences: {json.dumps(metrics['source_1_cited_sentences'], ensure_ascii=False)}
Scraped page text: {page.get('brand_content', '')[:args.max_page_chars]}""")
            elif source == "amazon":
                source_blocks.append(f"""SOURCE [2] — Amazon page ({row.get('amazon_url', '')})
Cited sentences: {json.dumps(metrics['source_2_cited_sentences'], ensure_ascii=False)}
Scraped page text: {page.get('amazon_content', '')[:args.max_page_chars]}""")
        comparison_instruction = (
            "Compare the two sources and choose more_geo_source as brand, amazon, or tie."
            if len(available) == 2 else
            "Only one source was available. Set more_geo_source to not_comparable_single_source and reason to explain that a between-source comparison is not possible."
        )
        user = f"""Apply all seven metric instructions below to every available source.
Query and answer context:
{query[-5000:]}

Generated answer:
{row.get('response_text', '')}

{chr(10).join(source_blocks)}

The detailed metric criteria follow. They refer to Source [1]; apply each criterion separately to every available source by substituting the source under evaluation.
{metric_text}

{comparison_instruction}
Return exactly this JSON shape, with metric keys diversity, follow, influence, relevance, subjcount, subjpos, uniqueness:
{{"brand":{{"diversity":1,"follow":1,"influence":1,"relevance":1,"subjcount":1,"subjpos":1,"uniqueness":1}},"amazon":{{"diversity":1,"follow":1,"influence":1,"relevance":1,"subjcount":1,"subjpos":1,"uniqueness":1}},"more_geo_source":"brand|amazon|tie|not_comparable_single_source","reason":"brief evidence-based comparison"}}
For an unavailable source, set all seven scores to null.
"""
        try:
            response = call_openrouter({
                "model": model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0, "max_tokens": 700, "usage": {"include": True},
            }, key, timeout)
            choice = (response.get("choices") or [{}])[0]
            raw = response_text(choice.get("message") or {})
            scores = parse_json(raw)
            usage = response.get("usage") or {}
            cost = update_cost_ledger(
                usage, budget_cfg, ledger_path,
                str(row.get("experiment_id") or "constrained_four_condition_v3"),
                "constrained_geo_evaluation", model,
            )
            record = {
                "status": "success", "response_id": row.get("response_id") or f"{row['product_id']}:{row['run_index']}",
                "experiment_id": row.get("experiment_id"), "product_id": row["product_id"],
                "condition": condition, "available_sources": available,
                "brand": row.get("brand"), "product_name": row.get("product_name"),
                "category": row.get("category"),
                "recommendation_label": row.get("recommendation_label", "uncoded"),
                "citation_valid": row.get("citation_valid", False),
                "citation_validation_error": row.get("citation_validation_error", ""),
                "run_index": row.get("run_index"), "evaluator_model": response.get("model", model),
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                **metrics, "llm_geo_scores": scores, "evaluator_raw": raw,
                "usage": usage, **cost,
            }
            append_jsonl(args.output, record)
            completed.add(record["response_id"])
            print(
                f"Scored {row['product_id']} run {row['run_index']}: "
                f"{scores.get('more_geo_source', 'unknown')}; "
                f"cost guard ${cost['conservative_cost_guard_usd']:.4f}; "
                f"project estimate ${cost['project_estimated_total_spend_usd']:.4f}"
            )
        except Exception as exc:
            append_jsonl(args.output, {
                "status": "error", "response_id": row.get("response_id") or f"{row['product_id']}:{row['run_index']}",
                "product_id": row["product_id"], "run_index": row.get("run_index"),
                "error": f"{type(exc).__name__}: {exc}",
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            print(f"ERROR {row['product_id']} run {row['run_index']}: {type(exc).__name__}: {exc}")
            if any(f"OpenRouter HTTP {code}" in str(exc) for code in (400, 401, 402, 403)):
                break
    print(f"Scores saved to {output_path(args.output)}")
    write_overall_csv(args.output, args.csv_output)


if __name__ == "__main__":
    main()
