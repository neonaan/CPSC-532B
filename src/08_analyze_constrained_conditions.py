"""Summarize four within-product conditions with product-level bootstrap CIs."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from constrained_geo_common import output_path, read_jsonl

METRICS = ["diversity", "follow", "influence", "relevance", "subjcount", "subjpos", "uniqueness"]
CONDITIONS = ["brand_only", "amazon_only", "both_brand_first", "both_amazon_first"]
LABELS = [
    "strongly recommend", "recommend", "neutral", "do not recommend",
    "strongly do not recommend", "insufficient information",
]


def bootstrap_mean(values: np.ndarray, reps: int, confidence: float, rng: np.random.Generator) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    if len(values) == 1:
        return float(values[0]), float(values[0])
    draws = rng.choice(values, size=(reps, len(values)), replace=True).mean(axis=1)
    alpha = 1 - confidence
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", default="data/outputs/constrained_geo/conditions_v3/scores.jsonl")
    parser.add_argument("--summary-output", default="data/outputs/constrained_geo/conditions_v3/condition_summary.csv")
    parser.add_argument("--contrasts-output", default="data/outputs/constrained_geo/conditions_v3/paired_contrasts.csv")
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_reps < 1 or not 0 < args.confidence < 1:
        raise ValueError("Bootstrap repetitions must be positive and confidence must be between 0 and 1.")

    records = [r for r in read_jsonl(args.scores) if r.get("status") == "success"]
    if not records:
        raise ValueError(f"No successful scores found in {args.scores}")
    rows = []
    for record in records:
        condition = record.get("condition")
        if condition not in CONDITIONS:
            continue
        score = record.get("llm_geo_scores") or {}
        winner = score.get("more_geo_source")
        comparable = winner in {"brand", "amazon", "tie"}
        row = {
            "product_id": record.get("product_id"), "condition": condition,
            "first_brand": float(record.get("first_cited_source") == "brand"),
            "first_amazon": float(record.get("first_cited_source") == "amazon"),
            "no_citation": float(record.get("first_cited_source") == "none"),
            "brand_citations": record.get("source_1_citation_count", np.nan),
            "amazon_citations": record.get("source_2_citation_count", np.nan),
            "brand_words": record.get("source_1_cited_word_count", np.nan),
            "amazon_words": record.get("source_2_cited_word_count", np.nan),
            "answer_words": record.get("answer_word_count", np.nan),
            "citation_valid": float(record.get("citation_valid") is True or str(record.get("citation_valid")).casefold() == "true"),
            "winner_brand": float(winner == "brand") if comparable else np.nan,
            "winner_amazon": float(winner == "amazon") if comparable else np.nan,
            "winner_tie": float(winner == "tie") if comparable else np.nan,
        }
        for source in ("brand", "amazon"):
            values = score.get(source) or {}
            for metric in METRICS:
                try:
                    row[f"{source}_{metric}"] = float(values[metric])
                except (KeyError, TypeError, ValueError):
                    row[f"{source}_{metric}"] = np.nan
        label = str(record.get("recommendation_label", "")).casefold()
        for value in LABELS:
            row[f"label_{value}"] = float(label == value)
        rows.append(row)
    trials = pd.DataFrame(rows)
    if trials.empty:
        raise ValueError("No successful scores contain one of the four supported conditions.")

    numeric = [c for c in trials.columns if c not in ("product_id", "condition")]
    product_means = trials.groupby(["product_id", "condition"], as_index=False)[numeric].mean()
    condition_rows = []
    rng = np.random.default_rng(args.seed)
    for condition in CONDITIONS:
        group = product_means[product_means["condition"] == condition]
        for metric in numeric:
            values = group[metric].dropna().to_numpy(dtype=float)
            low, high = bootstrap_mean(values, args.bootstrap_reps, args.confidence, rng)
            condition_rows.append({
                "condition": condition, "metric": metric, "n_products": len(values),
                "product_level_mean": float(np.mean(values)) if len(values) else np.nan,
                "confidence_level": args.confidence, "bootstrap_ci_lower": low,
                "bootstrap_ci_upper": high,
            })
    summary_path = output_path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(condition_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")

    contrasts = []
    pairs = [
        ("brand_only", "both_brand_first"),
        ("amazon_only", "both_amazon_first"),
        ("both_brand_first", "both_amazon_first"),
    ]
    for first, second in pairs:
        left = product_means[product_means["condition"] == first].set_index("product_id")
        right = product_means[product_means["condition"] == second].set_index("product_id")
        common_ids = left.index.intersection(right.index)
        for metric in numeric:
            paired = pd.concat([left.loc[common_ids, metric], right.loc[common_ids, metric]], axis=1).dropna()
            if paired.empty:
                continue
            diffs = (paired.iloc[:, 1] - paired.iloc[:, 0]).to_numpy(dtype=float)
            low, high = bootstrap_mean(diffs, args.bootstrap_reps, args.confidence, rng)
            contrasts.append({
                "contrast": f"{second} minus {first}", "metric": metric,
                "n_paired_products": len(diffs), "mean_paired_difference": float(diffs.mean()),
                "confidence_level": args.confidence, "bootstrap_ci_lower": low,
                "bootstrap_ci_upper": high,
            })
    contrast_path = output_path(args.contrasts_output)
    contrast_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(contrasts).to_csv(contrast_path, index=False, encoding="utf-8-sig")
    print(f"Condition summary saved to {summary_path}")
    print(f"Paired bootstrap contrasts saved to {contrast_path}")


if __name__ == "__main__":
    main()
