"""Helpers for the constrained, two-source GEO experiment."""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from common import ROOT, ensure_parent

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
CITATION_RE = re.compile(r"\[(\s*[12]\s*)\]")
WORD_RE = re.compile(r"\b[\w’'-]+\b", flags=re.UNICODE)


def call_openrouter(payload: dict, api_key: str, timeout: int, retries: int = 4) -> dict:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    site_url = os.getenv("OPENROUTER_SITE_URL", "")
    if site_url:
        headers["HTTP-Referer"] = site_url
    headers["X-Title"] = os.getenv("OPENROUTER_APP_NAME", "Constrained GEO Experiment")
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.post(
                f"{OPENROUTER_BASE}/chat/completions", headers=headers,
                json=payload, timeout=timeout,
            )
            if response.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(min(30, 2 ** attempt))
                continue
            if not response.ok:
                raise RuntimeError(f"OpenRouter HTTP {response.status_code}: {response.text[:1200]}")
            return response.json()
        except requests.RequestException as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"OpenRouter request failed after retries: {last_error}")


def response_text(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            if line.strip():
                rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def append_jsonl(path: str | Path, row: dict) -> None:
    p = ensure_parent(path)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def output_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def citations_in(text: str) -> list[int]:
    return [int(m.group(1).strip()) for m in CITATION_RE.finditer(text or "")]


def sentence_rows(text: str) -> list[tuple[str, list[int]]]:
    # Citation marker is retained with the sentence to make attribution auditable.
    chunks = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [(s.strip(), citations_in(s)) for s in chunks if s.strip()]


def geo_measures(text: str) -> dict[str, Any]:
    sentences = sentence_rows(text)
    ordered = citations_in(text)
    first = ordered[0] if ordered else None
    word_counts = {i: 0 for i in (1, 2)}
    cited_sentences = {i: [] for i in (1, 2)}
    for sentence, refs in sentences:
        for ref in set(refs):
            word_counts[ref] += len(WORD_RE.findall(CITATION_RE.sub("", sentence)))
            cited_sentences[ref].append(sentence)
    return {
        "first_cited_source_index": first,
        "first_cited_source": {1: "brand", 2: "amazon"}.get(first, "none"),
        "source_1_citation_count": ordered.count(1),
        "source_2_citation_count": ordered.count(2),
        "source_1_cited_word_count": word_counts[1],
        "source_2_cited_word_count": word_counts[2],
        "source_1_cited_sentences": cited_sentences[1],
        "source_2_cited_sentences": cited_sentences[2],
        "answer_word_count": len(WORD_RE.findall(text or "")),
    }


def api_key_or_raise() -> str:
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key or key == "replace_me":
        raise EnvironmentError("Set OPENROUTER_API_KEY in .env before making API calls.")
    return key


def read_cost_ledger(path: str | Path) -> dict:
    ledger_path = output_path(path)
    if ledger_path.exists():
        try:
            data = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {"estimated_total_spend_usd": 0.0, "completed_requests": 0, "updated_at_utc": None}


def estimated_token_cost(usage: dict, budget_cfg: dict) -> float:
    input_tokens = float(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    output_tokens = float(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    input_rate = float(budget_cfg.get("input_usd_per_1m_tokens", 0.0))
    output_rate = float(budget_cfg.get("output_usd_per_1m_tokens", 0.0))
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


def budget_allows_request(ledger_path: str | Path, budget_cfg: dict) -> bool:
    ledger = read_cost_ledger(ledger_path)
    spent = float(ledger.get("estimated_total_spend_usd", 0.0))
    stop_at = float(budget_cfg.get("stop_at_estimated_spend_usd", float("inf")))
    reserve = float(budget_cfg.get("reserve_per_request_usd", 0.0))
    return spent + reserve <= stop_at


def update_cost_ledger(
    usage: dict,
    budget_cfg: dict,
    ledger_path: str | Path,
    experiment_id: str,
    stage: str,
    model: str,
) -> dict:
    """Add a no-search generation/evaluation request to the shared project ledger."""
    ledger = read_cost_ledger(ledger_path)
    reported = usage.get("cost")
    try:
        reported = float(reported) if reported is not None else None
    except (TypeError, ValueError):
        reported = None
    token_cost = estimated_token_cost(usage, budget_cfg)
    guard_cost = max(reported or 0.0, token_cost)
    now = datetime.now(timezone.utc).isoformat()
    ledger["estimated_total_spend_usd"] = round(
        float(ledger.get("estimated_total_spend_usd", 0.0)) + guard_cost, 8
    )
    ledger["completed_requests"] = int(ledger.get("completed_requests", 0)) + 1
    ledger["updated_at_utc"] = now
    ledger["last_reported_request_cost_usd"] = reported
    ledger["last_guard_cost_usd"] = round(guard_cost, 8)
    ledger["last_estimated_token_cost_usd"] = round(token_cost, 8)
    ledger["last_estimated_search_cost_usd"] = 0.0
    ledger["last_web_search_requests"] = 0
    ledger["last_cost_experiment_id"] = experiment_id
    ledger["last_cost_stage"] = stage
    ledger["last_cost_model"] = model
    if reported is not None:
        ledger["reported_total_cost_usd"] = round(
            float(ledger.get("reported_total_cost_usd", 0.0)) + reported, 8
        )
    by_experiment = ledger.setdefault("by_experiment", {})
    if not isinstance(by_experiment, dict):
        by_experiment = ledger["by_experiment"] = {}
    breakdown = by_experiment.setdefault(experiment_id, {})
    breakdown["completed_requests"] = int(breakdown.get("completed_requests", 0)) + 1
    breakdown["estimated_total_spend_usd"] = round(
        float(breakdown.get("estimated_total_spend_usd", 0.0)) + guard_cost, 8
    )
    breakdown["last_stage"] = stage
    breakdown["last_model"] = model
    breakdown["updated_at_utc"] = now
    if reported is not None:
        breakdown["reported_total_cost_usd"] = round(
            float(breakdown.get("reported_total_cost_usd", 0.0)) + reported, 8
        )
    by_stage = breakdown.setdefault("by_stage", {})
    stage_breakdown = by_stage.setdefault(stage, {})
    stage_breakdown["completed_requests"] = int(stage_breakdown.get("completed_requests", 0)) + 1
    stage_breakdown["estimated_total_spend_usd"] = round(
        float(stage_breakdown.get("estimated_total_spend_usd", 0.0)) + guard_cost, 8
    )
    if reported is not None:
        stage_breakdown["reported_total_cost_usd"] = round(
            float(stage_breakdown.get("reported_total_cost_usd", 0.0)) + reported, 8
        )
    stage_breakdown["last_model"] = model
    stage_breakdown["updated_at_utc"] = now
    ledger_path = output_path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return {
        "reported_cost_usd": reported,
        "estimated_token_cost_usd": round(token_cost, 8),
        "estimated_search_cost_usd": 0.0,
        "conservative_cost_guard_usd": round(guard_cost, 8),
        "project_estimated_total_spend_usd": ledger["estimated_total_spend_usd"],
    }
