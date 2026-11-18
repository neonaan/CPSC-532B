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
    experiment_id = str(cfg.get("project", {}).get("experiment_id", "default"))
    successful_all = [r for r in records if r.get("status") == "success"]
    successful = [r for r in successful_all if str(r.get("experiment_id", "legacy")) == experiment_id]
    if not successful:
        available = sorted({str(r.get("experiment_id", "legacy")) for r in successful_all})
        raise ValueError(
            f"No successful responses found for experiment_id={experiment_id!r} in "
            f"{project_path(jsonl_path)}. Available experiment IDs: {available}. "
            "Run step 4 with the current experiment_id first, or change project.experiment_id."
        )
    config_hashes = {str(r.get("experiment_config_hash")) for r in successful
                     if r.get("experiment_config_hash")}
    if len(config_hashes) > 1:
        raise ValueError(
            f"Experiment {experiment_id!r} contains multiple configuration hashes: "
            f"{sorted(config_hashes)}. Do not pool changed settings; use a new experiment_id "
            "or a separate JSONL output file."
        )

    responses = pd.DataFrame(successful)
    bool_cols = [
        "amazon_cited", "brand_site_cited", "amazon_product_page_cited",
        "brand_product_page_cited", "other_source_cited",
    ]
    for col in bool_cols:
        if col in responses.columns:
            responses[col] = pd.to_numeric(responses[col], errors="coerce").fillna(0).astype(int)
    for col in ["web_search_requests", "tool_calls_requested", "tool_calls_executed"]:
        if col not in responses.columns:
            responses[col] = np.nan
        responses[col] = pd.to_numeric(responses[col], errors="coerce")
    if "search_performed" not in responses.columns:
        responses["search_performed"] = np.where(
            responses["web_search_requests"].notna(),
            responses["web_search_requests"].fillna(0).gt(0),
            np.nan,
        )
    else:
        responses["search_performed"] = responses["search_performed"].map(
            lambda value: True if value is True or str(value).casefold() == "true"
            else False if value is False or str(value).casefold() == "false"
            else np.nan
        )
    if "exact_page_citation_outcome" not in responses.columns:
        responses["exact_page_citation_outcome"] = "neither_product_page"

    responses_path = ensure_parent(cfg["paths"]["responses_csv"])
    response_export_cols = [
        c for c in [
            "experiment_id", "experiment_config_hash", "market",
            "product_id", "brand", "product_name", "category", "run_index", "prompt_id",
            "model_requested", "model_returned", "temperature", "max_output_tokens",
            "web_search_engine", "web_search_mode", "created_at_utc", "response_id", "prompt",
            "response_text", "citation_count", "amazon_cited", "brand_site_cited",
            "amazon_product_page_cited", "brand_product_page_cited", "other_source_cited",
            "citation_outcome", "exact_page_citation_outcome", "recommendation_label",
            "web_search_requests", "tool_calls_requested", "tool_calls_executed", "search_performed",
            "prompt_tokens", "completion_tokens", "reported_cost_usd",
            "reported_server_tool_cost_usd", "estimated_token_cost_usd", "estimated_search_cost_usd",
            "conservative_cost_guard_usd",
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
                    "experiment_id": row.get("experiment_id"),
                    "experiment_config_hash": row.get("experiment_config_hash"),
                    "market": row.get("market"),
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
        "experiment_id", "experiment_config_hash", "market",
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
        n_search_confirmed_runs=("search_performed", lambda values: int(pd.Series(values).eq(True).sum())),
    ).reset_index()
    product_summary["brand_minus_amazon_citation_rate"] = (
        product_summary["brand_site_citation_rate"] - product_summary["amazon_citation_rate"]
    )
    product_summary["brand_minus_amazon_exact_page_rate"] = (
        product_summary["brand_product_page_citation_rate"] - product_summary["amazon_product_page_citation_rate"]
    )
    product_summary.insert(0, "experiment_id", experiment_id)
    product_summary_path = ensure_parent(cfg["paths"]["product_summary_csv"])
    product_summary.to_csv(product_summary_path, index=False, encoding="utf-8-sig")

    outcome_counts = responses["citation_outcome"].value_counts(dropna=False).to_dict()
    exact_outcome_counts = responses["exact_page_citation_outcome"].value_counts(dropna=False).to_dict()
    n_responses = len(responses)
    overall_rows = [
        {"metric": "experiment_id", "value": experiment_id},
        {"metric": "experiment_config_hash", "value": next(iter(config_hashes), "")},
        {"metric": "successful_responses", "value": n_responses},
        {"metric": "unique_products", "value": responses["product_id"].nunique()},
        {"metric": "amazon_domain_citation_rate_secondary", "value": responses["amazon_cited"].mean()},
        {"metric": "brand_website_domain_citation_rate_secondary", "value": responses["brand_site_cited"].mean()},
        {"metric": "amazon_exact_product_page_citation_rate_primary", "value": responses["amazon_product_page_cited"].mean()},
        {"metric": "brand_exact_product_page_citation_rate_primary", "value": responses["brand_product_page_cited"].mean()},
        {"metric": "other_source_citation_rate", "value": responses["other_source_cited"].mean()},
        {"metric": "responses_with_known_search_usage", "value": int(responses["search_performed"].notna().sum())},
        {"metric": "responses_with_confirmed_web_search", "value": int(responses["search_performed"].eq(True).sum())},
        {"metric": "responses_with_zero_web_searches", "value": int(responses["search_performed"].eq(False).sum())},
    ]
    for outcome in ["amazon_only", "brand_only", "both", "neither"]:
        count = int(outcome_counts.get(outcome, 0))
        overall_rows.append({"metric": f"domain_outcome_count_{outcome}", "value": count})
        overall_rows.append({"metric": f"domain_outcome_share_{outcome}", "value": count / n_responses})
    for outcome in ["amazon_product_page_only", "brand_product_page_only", "both_product_pages", "neither_product_page"]:
        count = int(exact_outcome_counts.get(outcome, 0))
        overall_rows.append({"metric": f"exact_page_outcome_count_{outcome}", "value": count})
        overall_rows.append({"metric": f"exact_page_outcome_share_{outcome}", "value": count / n_responses})

    analysis_cfg = cfg.get("analysis", {})
    boot_reps = int(analysis_cfg.get("bootstrap_repetitions", 5000))
    confidence = float(analysis_cfg.get("confidence_level", 0.95))
    seed = int(cfg.get("project", {}).get("random_seed", 42))

    # Primary comparison: exact product-page citation rates, averaged within product.
    exact_diffs = product_summary["brand_minus_amazon_exact_page_rate"].to_numpy(dtype=float)
    mean_exact_diff = float(np.nanmean(exact_diffs)) if len(exact_diffs) else np.nan
    exact_ci_low, exact_ci_high = bootstrap_mean_ci(exact_diffs, boot_reps, confidence, seed)
    # Secondary comparison: any citation on the corresponding domain.
    domain_diffs = product_summary["brand_minus_amazon_citation_rate"].to_numpy(dtype=float)
    mean_domain_diff = float(np.nanmean(domain_diffs)) if len(domain_diffs) else np.nan
    domain_ci_low, domain_ci_high = bootstrap_mean_ci(domain_diffs, boot_reps, confidence, seed + 1)
    overall_rows.extend([
        {"metric": "PRIMARY_mean_product_level_brand_minus_amazon_exact_page_rate", "value": mean_exact_diff},
        {"metric": f"PRIMARY_exact_page_difference_bootstrap_{confidence:.0%}_ci_lower", "value": exact_ci_low},
        {"metric": f"PRIMARY_exact_page_difference_bootstrap_{confidence:.0%}_ci_upper", "value": exact_ci_high},
        {"metric": "SECONDARY_mean_product_level_brand_minus_amazon_domain_rate", "value": mean_domain_diff},
        {"metric": f"SECONDARY_domain_difference_bootstrap_{confidence:.0%}_ci_lower", "value": domain_ci_low},
        {"metric": f"SECONDARY_domain_difference_bootstrap_{confidence:.0%}_ci_upper", "value": domain_ci_high},
    ])

    # Sensitivity analysis restricted to responses with an explicitly observed search.
    searched = responses[responses["search_performed"].eq(True)].copy()
    overall_rows.extend([
        {"metric": "search_confirmed_responses", "value": len(searched)},
        {"metric": "search_confirmed_amazon_exact_page_citation_rate", "value": searched["amazon_product_page_cited"].mean() if len(searched) else np.nan},
        {"metric": "search_confirmed_brand_exact_page_citation_rate", "value": searched["brand_product_page_cited"].mean() if len(searched) else np.nan},
    ])
    if len(searched):
        searched_product = searched.groupby("product_id", dropna=False).agg(
            amazon_rate=("amazon_product_page_cited", "mean"),
            brand_rate=("brand_product_page_cited", "mean"),
        )
        searched_diffs = (searched_product["brand_rate"] - searched_product["amazon_rate"]).to_numpy(dtype=float)
        searched_mean = float(np.nanmean(searched_diffs))
        searched_ci_low, searched_ci_high = bootstrap_mean_ci(
            searched_diffs, boot_reps, confidence, seed + 2
        )
    else:
        searched_mean = searched_ci_low = searched_ci_high = np.nan
    overall_rows.extend([
        {"metric": "SENSITIVITY_mean_product_level_brand_minus_amazon_exact_page_rate_search_confirmed", "value": searched_mean},
        {"metric": f"SENSITIVITY_search_confirmed_difference_bootstrap_{confidence:.0%}_ci_lower", "value": searched_ci_low},
        {"metric": f"SENSITIVITY_search_confirmed_difference_bootstrap_{confidence:.0%}_ci_upper", "value": searched_ci_high},
    ])

    overall_path = ensure_parent(cfg["paths"]["overall_summary_csv"])
    pd.DataFrame(overall_rows).to_csv(overall_path, index=False, encoding="utf-8-sig")

    # Exploratory correlations use exact product-page citation rates (primary outcome).
    # They are suppressed below a pre-specified product-level sample-size threshold.
    geo_path = project_path(cfg["paths"]["geo_features_csv"])
    association_rows = []
    min_geo_n = int(analysis_cfg.get("min_products_for_geo_associations", 30))
    if geo_path.exists():
        geo = pd.read_csv(geo_path)
        feature_candidates = [
            "content_char_count", "content_word_count", "specification_term_count",
            "has_price_text", "heading_count", "jsonld_product_present",
            "manual_has_product_description", "manual_has_technical_specifications",
            "manual_has_pricing_information", "manual_has_product_images",
            "manual_has_use_cases", "manual_has_compatibility_information",
            "manual_has_warranty_information",
        ]
        crawler_cols = [c for c in geo.columns if c.startswith("robots_") and c.endswith("_allowed")]
        feature_candidates.extend(crawler_cols)
        geo = geo.merge(
            product_summary[["product_id", "amazon_product_page_citation_rate", "brand_product_page_citation_rate"]],
            on="product_id", how="left",
        )
        for source_type, outcome_col in [
            ("amazon", "amazon_product_page_citation_rate"),
            ("brand_website", "brand_product_page_citation_rate"),
        ]:
            subset = geo[geo["source_type"] == source_type]
            for feature in feature_candidates:
                if feature not in subset.columns:
                    continue
                pair = subset[["product_id", feature, outcome_col]].copy()
                pair[feature] = pd.to_numeric(pair[feature], errors="coerce")
                pair[outcome_col] = pd.to_numeric(pair[outcome_col], errors="coerce")
                pair = pair.dropna().drop_duplicates("product_id")
                n_products = pair["product_id"].nunique()
                if n_products < min_geo_n:
                    association_rows.append({
                        "source_type": source_type, "outcome": "exact_product_page_citation_rate",
                        "feature": feature, "n_products": n_products,
                        "minimum_products_required": min_geo_n,
                        "status": "skipped_insufficient_n",
                        "spearman_rho": np.nan, "p_value_exploratory": np.nan,
                    })
                    continue
                if pair[feature].nunique() < 2 or pair[outcome_col].nunique() < 2:
                    association_rows.append({
                        "source_type": source_type, "outcome": "exact_product_page_citation_rate",
                        "feature": feature, "n_products": n_products,
                        "minimum_products_required": min_geo_n,
                        "status": "skipped_no_variation",
                        "spearman_rho": np.nan, "p_value_exploratory": np.nan,
                    })
                    continue
                rho, p_value = spearmanr(pair[feature], pair[outcome_col])
                association_rows.append({
                    "source_type": source_type, "outcome": "exact_product_page_citation_rate",
                    "feature": feature, "n_products": n_products,
                    "minimum_products_required": min_geo_n, "status": "exploratory_association",
                    "spearman_rho": float(rho),
                    "p_value_exploratory": float(p_value),
                })
    associations_path = ensure_parent(cfg["paths"]["geo_associations_csv"])
    pd.DataFrame(association_rows).to_csv(associations_path, index=False, encoding="utf-8-sig")

    print(f"Experiment: {experiment_id}")
    print(f"Successful responses: {n_responses:,}")
    print(f"Unique products: {responses['product_id'].nunique():,}")
    print(f"Responses with confirmed web search: {len(searched):,}")
    print("Primary exact product-page outcome shares:")
    for outcome in ["amazon_product_page_only", "brand_product_page_only", "both_product_pages", "neither_product_page"]:
        print(f"  {outcome:28s} {exact_outcome_counts.get(outcome, 0):4d} ({exact_outcome_counts.get(outcome, 0) / n_responses:.1%})")
    print("Secondary domain-level outcome shares:")
    for outcome in ["amazon_only", "brand_only", "both", "neither"]:
        print(f"  {outcome:12s} {outcome_counts.get(outcome, 0):4d} ({outcome_counts.get(outcome, 0) / n_responses:.1%})")
    print(f"PRIMARY exact-page brand-minus-Amazon difference: {mean_exact_diff:.3f}")
    print(f"Primary product-level bootstrap CI: [{exact_ci_low:.3f}, {exact_ci_high:.3f}]")
    print(f"Secondary domain-level difference: {mean_domain_diff:.3f}")
    if len(searched):
        print(f"Search-confirmed exact-page difference: {searched_mean:.3f}")
    print("\nOutputs:")
    print(f"  Response-level: {responses_path}")
    print(f"  Citation-level: {citations_path}")
    print(f"  Product-level:  {product_summary_path}")
    print(f"  Overall:        {overall_path}")
    print(f"  GEO links:      {associations_path}")
    print(f"GEO associations require at least {min_geo_n} products and use exact-page citation rates.")
    print("Interpret GEO correlations as exploratory associations, not causal effects.")


if __name__ == "__main__":
    main()
