# Amazon vs. Brand-Website Citation Study

Python workflow for the project's **baseline, within-product source-citation experiment**:

> For the same product, when a web-enabled LLM is asked to assess it, does it cite the Amazon listing, the brand's official product page, both, or neither?


## 1. Repository layout

```text
.
├── config.yaml
├── .env.example
├── .gitignore
├── requirements.txt
├── prompts/
│   └── product_recommendation.txt
├── data/
│   ├── raw/
│   │   ├── products.csv                 # your source dataset (not committed)
│   │   └── products_template.csv         # expected column names
│   ├── interim/
│   │   └── html/                         # downloaded / supplied HTML (not committed)
│   ├── processed/
│   └── outputs/
└── src/
    ├── common.py
    ├── 01_prepare_dataset.py
    ├── 02_collect_page_content.py
    ├── 03_measure_geo.py
    ├── 04_run_llm_experiment.py
    └── 05_analyze_results.py
```

## 2. Expected input data

Put one CSV at `data/raw/products.csv` (or change `paths.input_csv` in `config.yaml`). It should have **one row per matched product** and at least these fields:

| Field | Required? | Meaning |
|---|---|---|
| `product_id` | No (Automatic) | Stable product identifier; generated from brand + product name if blank/missing |
| `brand` | Yes | Brand name |
| `product_name` | Yes | Exact product/model name |
| `category` | Recommended | Product category; use one category for the initial experiment |
| `amazon_url` | Yes | URL of the matching Amazon product listing |
| `brand_url` | Yes | URL of the matching official brand product page |
| `amazon_content` | No (Automatic) | Existing extracted Amazon page text (if available) |
| `brand_content` | No (Automatic) | Existing extracted brand page text (if available) |
| `amazon_html_path` | No (Automatic) | Path to saved Amazon HTML, relative to repository root or absolute |
| `brand_html_path` | No (Automatic) | Path to saved brand-page HTML, relative to repository root or absolute |
| `amazon_price` | No (Optional) | Price metadata, if available |
| `amazon_rating` | No (Optional) | Amazon rating, if available |
| `amazon_review_count` | No (Optional) | Amazon review count, if available |

If your existing CSV uses different names, edit the right-hand-side column mappings under `columns:` in `config.yaml`. The canonical names in the table above do not need to match your original file.

The product matching should be manually or programmatically checked before running the experiment: both URLs must correspond to the **same exact product/model**, not just the same brand or product family.

## 3. Install and configure

Use Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate       # Windows PowerShell
pip install -r requirements.txt
cp .env.example .env
```

Add the project's OpenRouter key to `.env`:

```text
OPENROUTER_API_KEY=sk-or-v1-...
```

**Do not commit `.env` or the API key.** The `.gitignore` excludes it and the generated data folders.

### OpenRouter budget protection

The project has a $20 budget. Use a **dedicated API key for this project only**, and set a one-time per-key spending limit of **$20** in the OpenRouter dashboard. OpenRouter supports per-key spending limits; this is the provider-side hard cap. The code also stops locally when its conservative cumulative estimate reaches $15, leaving $5 of headroom for usage-reporting delays, pilot debugging, and any non-pipeline usage.

The default model is `openai/gpt-4.1-mini`. The current listed model rates used for fallback estimates in `config.yaml` are $0.40 per million input tokens and $1.60 per million output tokens. The web-search configuration pins Exa, with an estimated $0.007 per search, limits each request to one search, and requests at most five results. These prices can change; verify the live OpenRouter model/search pricing before the final run.

The script asks OpenRouter to return usage details, records reported costs when supplied, and also keeps a conservative local estimate. The local estimate is a safety guard, **not a billing statement**. The OpenRouter per-key cap is the actual provider-side safeguard. Do not reuse the dedicated key for unrelated work, or the key's limit will include that usage too.

## 4. Run the pipeline

Run commands from the repository root.

### Step 1 — Prepare the product sample

First, set `sampling.category` in `config.yaml` to one exact category value from your dataset, such as `Headphones`. For the pilot, leave `sample_size: 10`.

```bash
python src/01_prepare_dataset.py
```

Or override the settings from the command line:

```bash
python src/01_prepare_dataset.py --category Headphones --sample-size 10
```

To use every eligible row after category filtering, specify `--sample-size 0`.

Output: `data/interim/products_sample.csv`.

### Step 2 — Collect / normalize page content

```bash
python src/02_collect_page_content.py
```

The script uses content already present in the CSV first, then local HTML files if supplied. If content is missing and `page_collection.fetch_missing_content: true`, it makes an ordinary HTTP request using the configured user agent. It checks `robots.txt` first and does **not** bypass a disallow rule, CAPTCHA, login wall, paywall, or bot block. Amazon may refuse automated requests; in that case, use content you are permitted to obtain from an approved dataset or manual/authorized export, and retain the failure status in the data.

To prohibit all network page fetching:

```bash
python src/02_collect_page_content.py --no-fetch
```

Output: `data/processed/products_with_content.csv` and, where fetched or supplied as HTML, HTML files under `data/interim/html/`.

### Step 3 — Measure GEO-related page features

```bash
python src/03_measure_geo.py
```

The script creates separate feature rows for Amazon and brand pages. It measures observable proxies such as text length, specification-related terms, price mentions, heading count, Product JSON-LD presence, and whether configured crawler user agents are allowed by the page's `robots.txt` rules.

These are **not** combined into an arbitrary overall GEO score. `robots.txt` is only a published crawler-policy signal; it does not prove that a particular LLM or search provider can or cannot retrieve a page. JSON-LD is only measured when the original HTML is available.

Output: `data/processed/geo_features.csv`.

### Step 4 — Review the standardized prompt

Review `prompts/product_recommendation.txt`. The same template is used for all products; only product name, brand, category, and the category's pre-specified use case are substituted.

Set the use cases under `llm.category_use_cases` in `config.yaml`. Keep the use case constant within each category. Do not include the Amazon or brand URL in the prompt: the purpose is to see which pages the search-enabled LLM independently finds and cites.

Before spending any credits, preview the generated prompts:

```bash
python src/04_run_llm_experiment.py --dry-run
```

Preview file: `data/outputs/dry_run_prompts.csv`.

### Steps 5–6 — Run the repeated LLM experiment and collect citations

For the 10-product pilot with 3 repetitions each:

```bash
python src/04_run_llm_experiment.py --repeats 3
```

This is 30 responses maximum, with a fresh stateless API request for each trial. Each request has web search enabled, with a maximum of one search call and up to five search results. The model and prompt are recorded for every trial.

For an initial smoke test, you can limit the number of calls:

```bash
python src/04_run_llm_experiment.py --repeats 3 --max-runs 3
```

The script appends each successful run to `data/outputs/llm_responses.jsonl`. It can be rerun after an interruption: successfully completed `(product_id, run_index, prompt_id, model)` combinations are skipped. Failed calls are logged but are not marked complete, so a rerun can retry them.

Cost totals are tracked in `data/outputs/cost_ledger.json`. Do not delete this file between batches unless you intentionally want to reset the **local** estimate; the OpenRouter key limit remains the authoritative cap.

### Step 7 — Analyze results

```bash
python src/05_analyze_results.py
```

Outputs:

- `llm_responses.csv`: one row per successful response.
- `llm_citations.csv`: one row per extracted cited URL.
- `product_level_summary.csv`: product-level citation rates averaged across repetitions.
- `overall_summary.csv`: overall source citation rates, four citation outcomes, and a product-level paired difference with a product-cluster bootstrap confidence interval.
- `geo_associations.csv`: exploratory Spearman correlations between page features and citation rates.

The primary outcomes are:

1. **Amazon only** — at least one Amazon-domain citation and no official-brand-domain citation.
2. **Brand website only** — at least one official-brand-domain citation and no Amazon-domain citation.
3. **Both** — at least one citation from each domain.
4. **Neither** — neither target domain was cited (the response may still cite other sources).

The response-level `amazon_cited` and `brand_site_cited` fields are domain-level matches. Separate fields identify whether the exact product page URL (or matching Amazon ASIN) was cited. This distinction matters: a citation to a brand homepage is not the same thing as a citation to the exact product page.

The prompt asks for a final `Recommendation: Yes/No/Depends/Insufficient information` line. The script extracts this if present; otherwise it records `uncoded`. Review uncoded or malformed labels manually. Also manually validate a sample of citation matches, especially cases where URLs redirect, use regional Amazon domains, or cite a brand subdomain.

## 5. Main-study scaling

After the 10-product pilot:

1. Manually review all pilot responses and citation matches.
2. Fix product matching, category/use-case wording, or URL classification problems before scaling.
3. Set `sampling.sample_size: 30` or `50` in `config.yaml` (or pass `--sample-size 50` to step 1).
4. Keep the same model, prompt, web-search settings, and repetitions for the main sample.
5. If you change the prompt, model, or experiment configuration, preserve the old outputs and treat the new setup as a separate experiment. The prompt hash is stored as `prompt_id` to prevent accidental mixing during resume.

A 30–50 product main sample with 3 repetitions yields 90–150 LLM responses. Increase only if the pilot and remaining budget justify it.

## 6. Important interpretation limits

- This baseline design names a product in the prompt. It measures **which sources are cited conditional on the LLM being asked about that product**. It does not measure whether a product is discovered or selected among competing products.
- Pairing Amazon and official brand pages for the same product holds many product-level characteristics constant. It does not isolate the causal effect of page ownership: the pages can still differ in content, domain reputation, structured data, crawlability, and other characteristics.
- The GEO-feature correlations are exploratory and observational. Do not describe them as causal effects.
- Web-search results and citations can change over time. Record model, timestamp, prompt, and citations, and do not interpret one run as a stable ranking.
- A lack of citation is not proof that the LLM did not access a page. A citation is evidence of a visible source attribution, not a complete record of retrieval.
- For public release, review the terms/licensing of the underlying datasets and source websites. Do not commit scraped page content or raw data unless the project has permission to redistribute it.

## 7. Reference links

- [OpenRouter web-search server tool](https://openrouter.ai/docs/guides/features/server-tools/web-search)
- [OpenRouter model pricing](https://openrouter.ai/pricing)
- [OpenRouter API key limits](https://openrouter.ai/docs/api/api-reference/api-keys/create-keys)
- [GEO repository](https://github.com/GEO-optim/GEO)
