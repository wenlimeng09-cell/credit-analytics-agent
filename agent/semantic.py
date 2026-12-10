"""Semantic layer loader and credit metric lookup utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
METRICS_PATH = CONFIG_DIR / "metrics.yaml"
SCHEMA_PATH = CONFIG_DIR / "schema.yaml"


def load_metrics_config() -> dict[str, Any]:
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_schema_config() -> dict[str, Any]:
    with SCHEMA_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def lookup_metric_spec(metric_query: str) -> dict[str, Any]:
    """Match a natural-language metric query against the semantic registry.

    Returns matched metric specs, global credit rules (maturity threshold, MTD policy,
    NULL vs 0% policy), and fallback list of all available metric keys if no exact match.
    """
    cfg = load_metrics_config()
    metrics: dict[str, dict[str, Any]] = cfg.get("metrics", {})
    q = metric_query.strip().lower()

    matched: list[dict[str, Any]] = []
    for key, spec in metrics.items():
        haystack = [
            key.lower(),
            str(spec.get("display_name", "")).lower(),
            *[str(a).lower() for a in spec.get("aliases", [])],
        ]
        # Match if query equals/contains any alias or alias contains query
        if any((q and (q in h or h in q)) for h in haystack):
            matched.append({"metric_key": key, **spec})

    # Token-level fallback for multi-metric Chinese/English queries like "复借率和FPD7"
    if not matched and q:
        for key, spec in metrics.items():
            tokens = [key.lower()] + [str(a).lower() for a in spec.get("aliases", [])]
            if any(tok and tok in q for tok in tokens):
                matched.append({"metric_key": key, **spec})

    return {
        "query": metric_query,
        "as_of_date": cfg.get("as_of_date"),
        "global_rules": cfg.get("global_rules", {}),
        "matched_count": len(matched),
        "matched_metrics": matched,
        "available_metric_keys": list(metrics.keys()),
    }


def get_schema_summary_text() -> str:
    """Format concise schema prompt text for LLM SQL generation."""
    cfg = load_schema_config()
    lines = [f"AS_OF_DATE: {cfg.get('as_of_date')}"]
    for tname, tinfo in cfg.get("tables", {}).items():
        lines.append(f"\nTable `{tname}` ({tinfo.get('grain', '')}): {tinfo.get('description', '')}")
        for col, desc in tinfo.get("columns", {}).items():
            lines.append(f"  - {col}: {desc}")
    return "\n".join(lines)
