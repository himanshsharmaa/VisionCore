"""
Generate BENCHMARKS.md from evaluation results.

Run after evaluations complete to produce formatted markdown for docs/.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def load_json_if_exists(path: Path) -> dict | list | None:
    """Load JSON file if it exists."""
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def format_number(val: float | int | None, decimals: int = 3) -> str:
    """Format number for markdown table."""
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def generate_cv_table(cv_results: list[dict]) -> str:
    """Generate CV benchmark markdown table."""
    if not cv_results:
        return "No CV results available."

    lines = [
        "### CV Benchmark Results",
        "",
        "| Model | Backend | Device | FPS | p50 (ms) | p95 (ms) | p99 (ms) | Overall Recall |",
        "|-------|---------|--------|-----|----------|----------|----------|----------------|",
    ]

    for r in cv_results:
        latency = r.get("latency", {})
        lines.append(
            f"| {r.get('model', 'N/A')} | {r.get('backend', 'N/A')} | "
            f"{r.get('device', 'N/A')} | "
            f"{format_number(r.get('latency', {}).get('fps'), 1)} | "
            f"{format_number(latency.get('p50_ms'))} | "
            f"{format_number(latency.get('p95_ms'))} | "
            f"{format_number(latency.get('p99_ms'))} | "
            f"{format_number(r.get('overall_recall'))} |"
        )

    # Sliced recall table
    lines.extend(["", "#### Sliced Recall by Condition", ""])
    lines.append("| Model/Backend | " + " | ".join([
        "Overall", "Day", "Night", "Dusk", "Small", "Occluded"
    ]) + " |")
    lines.append("|" + "|".join(["---"] * 7) + "|")

    for r in cv_results:
        recalls = r.get("recall_by_slice", {})
        line = f"| {r.get('model', 'N/A')}/{r.get('backend', 'N/A')} "
        line += f"| {format_number(r.get('overall_recall'))} "
        line += f"| {format_number(recalls.get('day'))} "
        line += f"| {format_number(recalls.get('night'))} "
        line += f"| {format_number(recalls.get('dusk'))} "
        line += f"| {format_number(recalls.get('small'))} "
        line += f"| {format_number(recalls.get('occluded'))} |"
        lines.append(line)

    return "\n".join(lines)


def generate_rag_ablation_table(rag_data: dict) -> str:
    """Generate RAG ablation markdown table."""
    ablation = rag_data.get("ablation_results", [])
    if not ablation:
        return "No RAG ablation results available."

    lines = [
        "### RAG Retrieval Ablation Results",
        "",
        "| Mode | Recall@5 | MRR@5 | Citation Precision | "
        "Abstention Accuracy | Faithfulness | Answer Relevancy |",
        "|------|----------|-------|-------------------|---------------------|--------------|------------------|",
    ]

    for r in ablation:
        gen = r.get("generation") or {}
        lines.append(
            f"| {r.get('mode', 'N/A')} | "
            f"{format_number(r.get('recall_at_5'))} | "
            f"{format_number(r.get('mrr_at_5'))} | "
            f"{format_number(r.get('citation_precision'))} | "
            f"{format_number(r.get('abstention_accuracy'))} | "
            f"{format_number(gen.get('faithfulness'))} | "
            f"{format_number(gen.get('answer_relevancy'))} |"
        )

    return "\n".join(lines)


def generate_overall_metrics(rag_data: dict) -> str:
    """Generate overall metrics summary."""
    lines = [
        "### Overall RAG Metrics (Best Mode: hybrid_rerank)",
        "",
        f"- **Recall@5**: {format_number(rag_data.get('overall_recall_at_5'))}",
        f"- **MRR@5**: {format_number(rag_data.get('overall_mrr_at_5'))}",
        f"- **Citation Precision**: {format_number(rag_data.get('overall_citation_precision'))}",
        f"- **Abstention Accuracy**: {format_number(rag_data.get('overall_abstention_accuracy'))}",
        f"- **Faithfulness**: {format_number(rag_data.get('overall_faithfulness'))}",
        f"- **Answer Relevancy**: {format_number(rag_data.get('overall_answer_relevancy'))}",
        f"- **Latency p50**: {format_number(rag_data.get('latency_p50_ms'), 1)} ms",
        f"- **Latency p95**: {format_number(rag_data.get('latency_p95_ms'), 1)} ms",
        "",
    ]
    return "\n".join(lines)


def generate_golden_queries_summary() -> str:
    """Generate summary of golden query dataset."""
    with open("visioncore/evals/golden_queries.json") as f:
        data = json.load(f)

    total_q = len(data['answerable_queries']) + len(data['unanswerable_queries'])
    lines = [
        "### Golden Query Dataset",
        "",
        f"- **Total Queries**: {total_q}",
        f"- **Answerable**: {len(data['answerable_queries'])} (with ground-truth event_ids)",
        f"- **Unanswerable**: {len(data['unanswerable_queries'])} (for abstention testing)",
        "",
    ]
    return "\n".join(lines)


def generate_regression_thresholds() -> str:
    """Generate regression threshold summary."""
    from visioncore.evals.test_regression import Thresholds

    lines = [
        "### Regression Thresholds (CI Gates)",
        "",
        "| Metric | Threshold |",
        "|--------|-----------|",
        f"| CV Overall Recall | ≥ {Thresholds.CV_RECALL_THRESHOLD} |",
        f"| CV ONNX p99 Latency | ≤ {Thresholds.CV_P99_LATENCY_MS} ms |",
        f"| RAG Recall@5 | ≥ {Thresholds.RAG_RECALL_AT_5} |",
        f"| RAG MRR@5 | ≥ {Thresholds.RAG_MRR_AT_5} |",
        f"| RAG Citation Precision | ≥ {Thresholds.RAG_CITATION_PRECISION} |",
        f"| RAG Abstention Accuracy | ≥ {Thresholds.RAG_ABSTENTION_ACCURACY} |",
        f"| Faithfulness | ≥ {Thresholds.RAG_FAITHFULNESS} |",
        f"| Answer Relevancy | ≥ {Thresholds.RAG_ANSWER_RELEVANCY} |",
        "",
    ]
    return "\n".join(lines)


def main():
    """Main entry point - generate BENCHMARKS.md."""
    cv_path = Path("artifacts/eval_cv_results.json")
    rag_path = Path("artifacts/eval_rag_results.json")

    cv_data = load_json_if_exists(cv_path) or []
    rag_data = load_json_if_exists(rag_path) or {}

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md_lines = [
        "# VisionCore Benchmarks",
        "",
        f"*Auto-generated on {timestamp}*",
        "",
        "---",
        "",
        "## CV Benchmarks",
        "",
        generate_cv_table(cv_data),
        "",
        "---",
        "",
        "## RAG Benchmarks",
        "",
        generate_overall_metrics(rag_data),
        "",
        generate_rag_ablation_table(rag_data),
        "",
        "---",
        "",
        generate_golden_queries_summary(),
        "",
        "---",
        "",
        generate_regression_thresholds(),
        "",
        "---",
        "",
        f"*Generated by `scripts/generate_benchmarks.py` on {timestamp}*",
    ]

    output_path = Path("docs/BENCHMARKS.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(md_lines))
    print(f"Generated {output_path}")


if __name__ == "__main__":
    main()
