"""Step 1: normalize, validate, and sample the product dataset."""
from __future__ import annotations

import argparse
import pandas as pd

from common import clean_text, load_config, project_path, stable_product_id, valid_http_url, ensure_parent

CANONICAL_FIELDS = [
    "product_id", "brand", "product_name", "category", "amazon_url", "brand_url",
    "amazon_content", "brand_content", "amazon_html_path", "brand_html_path",
    "amazon_price", "amazon_rating", "amazon_review_count",
]
REQUIRED_FIELDS = ["brand", "product_name", "amazon_url", "brand_url"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--sample-size", type=int, default=None,
                        help="Override config sampling.sample_size; 0 means use all eligible products.")
    parser.add_argument("--category", default=None,
                        help="Override config sampling.category; use an exact category value.")
    parser.add_argument("--output", default=None, help="Override prepared CSV output path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    input_path = project_path(cfg["paths"]["input_csv"])
    output_path = args.output or cfg["paths"]["prepared_csv"]
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}\n"
            "Put your source data there or change paths.input_csv in config.yaml."
        )

    raw = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    mapping = cfg.get("columns", {})
    data = pd.DataFrame(index=raw.index)
    for field in CANONICAL_FIELDS:
        source_col = mapping.get(field, field)
        data[field] = raw[source_col] if source_col in raw.columns else ""

    missing_required = [f for f in REQUIRED_FIELDS if not data[f].map(clean_text).any()]
    if missing_required:
        raise ValueError(
            f"Required field(s) not found or entirely empty: {missing_required}. "
            f"Edit the column mappings in config.yaml. Input columns: {list(raw.columns)}"
        )

    for col in CANONICAL_FIELDS:
        data[col] = data[col].map(clean_text)

    data["product_id"] = data.apply(
        lambda r: r["product_id"] or stable_product_id(r["brand"], r["product_name"]), axis=1
    )
    data["category"] = data["category"].replace("", "Uncategorized")

    sampling = cfg.get("sampling", {})
    require_amazon = sampling.get("require_amazon_url", True)
    require_brand = sampling.get("require_brand_url", True)
    if require_amazon:
        data = data[data["amazon_url"].map(valid_http_url)]
    if require_brand:
        data = data[data["brand_url"].map(valid_http_url)]
    data = data[data["brand"].ne("") & data["product_name"].ne("")].copy()

    before_dedupe = len(data)
    data = data.drop_duplicates(subset=["product_id"], keep="first").copy()
    removed_duplicates = before_dedupe - len(data)

    category = args.category if args.category is not None else sampling.get("category")
    if category:
        data = data[data["category"].str.casefold() == str(category).casefold()].copy()
        if data.empty:
            raise ValueError(f"No rows remain after filtering category={category!r}.")
    elif data["category"].nunique(dropna=False) > 1:
        print("WARNING: More than one product category is present. For the baseline study, "
              "set sampling.category or pass --category so the pilot/main sample is within one category.")

    sample_size = args.sample_size if args.sample_size is not None else int(sampling.get("sample_size", 0))
    seed = int(sampling.get("random_seed", cfg.get("project", {}).get("random_seed", 42)))
    eligible_n = len(data)
    if sample_size > 0 and sample_size < len(data):
        data = data.sample(n=sample_size, random_state=seed).copy()
    elif sample_size > len(data):
        print(f"WARNING: Requested {sample_size} products, but only {len(data)} are eligible; using all.")

    data = data.sort_values(["category", "brand", "product_name"]).reset_index(drop=True)
    out = ensure_parent(output_path)
    data.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"Input rows:              {len(raw):,}")
    print(f"Removed duplicate IDs:   {removed_duplicates:,}")
    print(f"Eligible after filters:  {eligible_n:,}")
    print(f"Products written:        {len(data):,}")
    print(f"Output:                  {out}")
    print("Next: python src/02_collect_page_content.py")


if __name__ == "__main__":
    main()
