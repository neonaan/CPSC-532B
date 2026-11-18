"""Step 7: create response-level, citation-level, product-level, and exploratory GEO summaries."""
from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import load_config, project_path, read_jsonl, ensure_parent


def bootstrap_mean_ci(values: np.ndarray, repetitions: int, confidence: float, seed: int) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(repetitions, len(values)), replace=True).mean(axis=1)
    alpha = 1.0 - confidence
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", default=None, help="Override JSONL experiment log.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    jsonl_path = args.input or cfg["paths"]["llm_jsonl"]
    records = read_jsonl(jsonl_path)
    successful = [r for r in records if r.get("status") == "success"]
    if not successful:
        raise ValueError(f"No successful LLM responses found in {project_path(jsonl_path)}")

    responses = pd.DataFrame(successful)
    bool_cols = [
        "amazon_cited", "brand_site_cited", "amazon_product_page_cited",
        "brand_product_page_cited", "other_source_cited",
    ]
    for col in bool_cols:
        if col in responses.columns:
            responses[col] = pd.to_numeric(responses[col], errors="coerce").fillna(0).astype(int)

    responses_path = ensure_parent(cfg["paths"]["responses_csv"])
    response_export_cols = [
        c for c in [
            "product_id", "brand", "product_name", "category", "run_index", "prompt_id",
            "model_requested", "model_returned", "created_at_utc", "response_id", "prompt",
            "response_text", "citation_count", "amazon_cited", "brand_site_cited",
            "amazon_product_page_cited", "brand_product_page_cited", "other_source_cited",
            "citation_outcome", "recommendation_label", "prompt_tokens", "completion_tokens",
            "reported_cost_usd", "estimated_token_cost_usd", "conservative_cost_guard_usd",
            "finish_reason", "citations",
        ] if c in responses.columns
    ]
    responses[response_export_cols].to_csv(responses_path, index=False, encoding="utf-8-sig")

    citation_rows = []
    for _, row in responses.iterrows():
        citations = row.get("citations", [])
        if isinstance(citations, str):
            try:
                citations = json.loads(citations)
            except json.JSONDecodeError:
                citations = []
        if not isinstance(citations, list):
            continue
        for citation in citations:
            if isinstance(citation, dict):
                citation_rows.append({
                    "product_id": row.get("product_id"),
                    "run_index": row.get("run_index"),
                    "brand": row.get("brand"),
                    "product_name": row.get("product_name"),
                    "url": citation.get("url", ""),
                    "title": citation.get("title", ""),
                    "source_category": citation.get("source_category", "other"),
                    "amazon_domain_match": citation.get("amazon_domain_match", False),
                    "amazon_product_page_match": citation.get("amazon_product_page_match", False),
                    "brand_domain_match": citation.get("brand_domain_match", False),
                    "brand_product_page_match": citation.get("brand_product_page_match", False),
                    "extraction_method": citation.get("extraction_method", ""),
                })
    citations_path = ensure_parent(cfg["paths"]["citations_csv"])
    citation_columns = [
        "product_id", "run_index", "brand", "product_name", "url", "title",
        "source_category", "amazon_domain_match", "amazon_product_page_match",
        "brand_domain_match", "brand_product_page_match", "extraction_method",
    ]
    pd.DataFrame(citation_rows, columns=citation_columns).to_csv(
        citations_path, index=False, encoding="utf-8-sig"
    )

    # Product is the unit for paired comparisons; repetitions are averaged within product.
    product_summary = responses.groupby(
        ["product_id", "brand", "product_name", "category"], dropna=False
    ).agg(
        n_successful_runs=("run_index", "count"),
        amazon_citation_rate=("amazon_cited", "mean"),
        brand_site_citation_rate=("brand_site_cited", "mean"),
        amazon_product_page_citation_rate=("amazon_product_page_cited", "mean"),
        brand_product_page_citation_rate=("brand_product_page_cited", "mean"),
        other_source_rate=("other_source_cited", "mean"),
    ).reset_index()
    product_summary["brand_minus_amazon_citation_rate"] = (
        product_summary["brand_site_citation_rate"] - product_summary["amazon_citation_rate"]
    )
    product_summary_path = ensure_parent(cfg["paths"]["product_summary_csv"])
    product_summary.to_csv(product_summary_path, index=False, encoding="utf-8-sig")

    outcome_counts = responses["citation_outcome"].value_counts(dropna=False).to_dict()
    n_responses = len(responses)
    overall_rows = [
        {"metric": "successful_responses", "value": n_responses},
        {"metric": "unique_products", "value": responses["product_id"].nunique()},
        {"metric": "amazon_domain_citation_rate", "value": responses["amazon_cited"].mean()},
        {"metric": "brand_website_domain_citation_rate", "value": responses["brand_site_cited"].mean()},
        {"metric": "amazon_exact_product_page_citation_rate", "value": responses["amazon_product_page_cited"].mean()},
        {"metric": "brand_exact_product_page_citation_rate", "value": responses["brand_product_page_cited"].mean()},
        {"metric": "other_source_citation_rate", "value": responses["other_source_cited"].mean()},
    ]
    for outcome in ["amazon_only", "brand_only", "both", "neither"]:
        count = int(outcome_counts.get(outcome, 0))
        overall_rows.append({"metric": f"outcome_count_{outcome}", "value": count})
        overall_rows.append({"metric": f"outcome_share_{outcome}", "value": count / n_responses})

    analysis_cfg = cfg.get("analysis", {})
    boot_reps = int(analysis_cfg.get("bootstrap_repetitions", 5000))
    confidence = float(analysis_cfg.get("confidence_level", 0.95))
    diffs = product_summary["brand_minus_amazon_citation_rate"].to_numpy(dtype=float)
    mean_diff = float(np.nanmean(diffs)) if len(diffs) else np.nan
    ci_low, ci_high = bootstrap_mean_ci(
        diffs, boot_reps, confidence, int(cfg.get("project", {}).get("random_seed", 42))
    )
    overall_rows.extend([
        {"metric": "mean_product_level_brand_minus_amazon_rate", "value": mean_diff},
        {"metric": f"brand_minus_amazon_rate_bootstrap_{confidence:.0%}_ci_lower", "value": ci_low},
        {"metric": f"brand_minus_amazon_rate_bootstrap_{confidence:.0%}_ci_upper", "value": ci_high},
    ])

    overall_path = ensure_parent(cfg["paths"]["overall_summary_csv"])
    pd.DataFrame(overall_rows).to_csv(overall_path, index=False, encoding="utf-8-sig")

    # Exploratory correlations: link each source's page-level features to that source's
    # product-level citation rate. Results are descriptive and not causal.
    geo_path = project_path(cfg["paths"]["geo_features_csv"])
    association_rows = []
    if geo_path.exists():
        geo = pd.read_csv(geo_path)
        feature_candidates = [
            "content_char_count", "content_word_count", "specification_term_count",
            "has_price_text", "heading_count", "jsonld_product_present",
        ]
        crawler_cols = [c for c in geo.columns if c.startswith("robots_") and c.endswith("_allowed")]
        feature_candidates.extend(crawler_cols)
        geo = geo.merge(
            product_summary[["product_id", "amazon_citation_rate", "brand_site_citation_rate"]],
            on="product_id", how="left",
        )
        for source_type, outcome_col in [
            ("amazon", "amazon_citation_rate"),
            ("brand_website", "brand_site_citation_rate"),
        ]:
            subset = geo[geo["source_type"] == source_type]
            for feature in feature_candidates:
                if feature not in subset.columns:
                    continue
                pair = subset[[feature, outcome_col]].copy()
                pair[feature] = pd.to_numeric(pair[feature], errors="coerce")
                pair[outcome_col] = pd.to_numeric(pair[outcome_col], errors="coerce")
                pair = pair.dropna()
                if len(pair) < 5 or pair[feature].nunique() < 2 or pair[outcome_col].nunique() < 2:
                    continue
                rho, p_value = spearmanr(pair[feature], pair[outcome_col])
                association_rows.append({
                    "source_type": source_type,
                    "feature": feature,
                    "n_products": len(pair),
                    "spearman_rho": float(rho),
                    "p_value_exploratory": float(p_value),
                })
    associations_path = ensure_parent(cfg["paths"]["geo_associations_csv"])
    pd.DataFrame(association_rows).to_csv(associations_path, index=False, encoding="utf-8-sig")

    print(f"Successful responses: {n_responses:,}")
    print(f"Unique products: {responses['product_id'].nunique():,}")
    print("Citation outcome shares:")
    for outcome in ["amazon_only", "brand_only", "both", "neither"]:
        print(f"  {outcome:12s} {outcome_counts.get(outcome, 0):4d} ({outcome_counts.get(outcome, 0) / n_responses:.1%})")
    print(f"Mean product-level brand-minus-Amazon citation-rate difference: {mean_diff:.3f}")
    print(f"Product-level bootstrap CI: [{ci_low:.3f}, {ci_high:.3f}]")
    print("\nOutputs:")
    print(f"  Response-level: {responses_path}")
    print(f"  Citation-level: {citations_path}")
    print(f"  Product-level:  {product_summary_path}")
    print(f"  Overall:        {overall_path}")
    print(f"  GEO links:      {associations_path}")
    print("Interpret the GEO correlations as exploratory associations, not causal effects.")


if __name__ == "__main__":
    main()
