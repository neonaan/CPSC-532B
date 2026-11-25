# Constrained two-source GEO experiment

This add-on holds the available source set fixed for each product. It includes a
product only when the enriched CSV has a valid Amazon URL, a valid brand URL,
and non-empty text for both pages. It does not change the baseline runner or
baseline outputs.

Run after `src/02_collect_page_content.py`:

```bash
python src/06_run_constrained_geo_experiment.py --dry-run
python src/06_run_constrained_geo_experiment.py --repeats 3
python src/07_score_constrained_geo_experiment.py
```

The first command saves full prompts for inspection without making model calls.
The runner uses the model in `config.yaml` and writes only beneath
`data/outputs/constrained_geo/`. It can be resumed; successful product/run
combinations are skipped. `--max-runs N` supports a small pilot, and
`--max-page-chars N` bounds the supplied text per page. Both page URLs and
scraped text are included in the prompt. The model is told to use no outside
information and to cite the brand page as `[1]` and Amazon as `[2]`; no web
search tool is enabled. Each logged response is also exported to
`responses.csv` for spreadsheet review; nested fields such as token usage are
JSON-encoded within their CSV cells. Use `--csv-output PATH` to choose another
CSV destination.

The scoring step reports which source is cited first, number of citations,
answer words attributed to citation-bearing sentences, and per-source cited
sentences. It then asks an LLM to score both sources on the seven detailed GEO
criteria supplied in `prompts/geval/` (diversity, follow-up likelihood,
influence, relevance, subjective count, subjective position, and uniqueness)
and declare which source appears more GEO-effective for that answer. Scores
and the evaluator's raw response are retained in JSONL. Evaluator model can be
set with `llm.evaluator_model`; otherwise the configured generation model is
used.

Each successful generation and GEO-evaluation call also updates the shared
`data/outputs/cost_ledger.json`. Part 2 adds provider-reported cost when
available or a configured token-cost fallback, observes the existing project
stop threshold, and records per-experiment/per-stage totals. Since Part 2 does
not use web search, its estimated search cost is zero.

After scoring, the script also writes
`data/outputs/constrained_geo/overall_results.csv`. It has one row per product
with averages across successful repeats, source-first and evaluator-win rates,
and mean scores for each GEO dimension. The final `ALL_PRODUCTS` row is the
unweighted mean across product rows; `successful_runs` is the total number of
scored runs.

This design improves control over which candidates the generator can cite and
measures source use conditional on both pages being provided. It is a more
controlled comparison, but by itself it does not identify a causal effect of
changing a page's GEO features: the brand and Amazon pages still differ in many
ways, and LLM scoring is judgment-based. Interpret the result as a constrained
source comparison unless page features are independently manipulated.
