"""Helpers for assembling the quality_report.json payload."""
from dataclasses import asdict
from typing import Any

from .gates import GateResult


def build_quality_report(
    document_id: str,
    routing_log: list[dict[str, Any]],
    gate_results: list[GateResult],
    feature_scores: dict[str, float],
) -> dict[str, Any]:
    """Assemble a complete quality report from gate results and routing decisions."""
    return {
        "document_id": document_id,
        "routing": routing_log,
        "gates": [asdict(g) for g in gate_results],
        "passed": all(g.passed for g in gate_results if g.severity == "error"),
        "warnings": [g.name for g in gate_results if g.severity == "warning"],
        "info": [g.name for g in gate_results if g.severity == "info"],
        "feature_scores": feature_scores,
    }
