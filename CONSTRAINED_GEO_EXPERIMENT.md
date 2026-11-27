# Four-condition constrained GEO experiment

This add-on runs four source-availability/order conditions for every product:
brand page only, Amazon page only, both with brand first, and both with Amazon
first. It includes a product only when the enriched CSV has valid URLs and
non-empty text for both pages. It does not change the baseline runner or
baseline outputs. Run after `src/02_collect_page_content.py`.

```bash
python src/06_run_constrained_geo_experiment.py --dry-run
python src/06_run_constrained_geo_experiment.py --repeats 3
python src/07_score_constrained_geo_experiment.py
python src/08_analyze_constrained_conditions.py
```

The preview saves one prompt per product/condition/repeat under
`data/outputs/constrained_geo/conditions_v3/prompts.csv`. The runner writes
responses and a spreadsheet-friendly CSV beneath the same `conditions_v3/`
directory. Citation labels remain stable in every condition: `[1]` is the
brand page and `[2]` is Amazon. The single-source conditions only include and
allow citation to their assigned page. The two-source conditions include both
pages and vary which appears first. No web search is enabled.

The runner can be resumed; it skips successful product/condition/run
combinations. `--max-runs N` caps shuffled trials across all conditions, so it
may not include a balanced set for every product. `--max-page-chars N` bounds
the provided text per page. Generation uses the model and repetition defaults
in `config.yaml` and keeps the redesigned study in separate files so it is not
mixed with earlier two-source runs. Every successful generated answer is then
scored in one evaluator request, so three repeats require up to 24 total model
requests per product (12 generation and 12 evaluation), plus corrective
generation retries when citation validation fails; the configured budget guard
may stop the run earlier. The runner checks for an allowed citation marker on
every answer sentence except the final recommendation line, retries once with
an explicit correction if needed, and records `citation_valid` plus the reason
if the retry still does not meet the check.

The scoring step calculates first-cited source, citation count, citation-bearing
word count, and cited sentences. It then applies the same seven detailed GEO
criteria stored in `prompts/geval/`: diversity, follow-up likelihood,
influence, relevance, subjective count, subjective position, and uniqueness.
Only available sources receive scores; in a single-source condition, a
between-source winner is not reported. Scores and raw evaluator responses are
retained in `scores.jsonl`. The evaluator model can be set with
`llm.evaluator_model`; otherwise the configured generation model is used.

After scoring, `src/08_analyze_constrained_conditions.py` averages repeated
runs within each product-condition and resamples products to estimate
confidence intervals. It writes `condition_summary.csv` and
`paired_contrasts.csv`. The paired contrasts compare each single-source
condition with its corresponding both-source condition where that source is
first, and compare brand-first with Amazon-first. The default is 5,000
product-level bootstrap samples and 95% percentile intervals. This preserves
the within-product pairing and avoids treating repeated answers as independent
products.

Each successful generation and GEO-evaluation API call updates the shared
`data/outputs/cost_ledger.json`, using provider-reported cost when available or
a configured token-cost fallback. The run observes the existing project spend
threshold and records per-experiment/per-stage totals. Part 2 has no search
cost because web search is disabled.

This design controls the source set and permits an order-sensitivity
comparison. It does not by itself identify the causal effect of specific GEO
page features: the brand and Amazon pages still differ in many attributes, and
the GEO scores involve LLM judgment. Interpret the single-versus-both
comparisons as effects of the supplied source condition, and the order contrast
as presentation-order sensitivity. Claims about changing page optimization
features require an intervention on those features or another credible
identification strategy.
