"""Reproducible passage-level retrieval experiments; no fabricated results."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import statistics

from .demo import demo_pdfs
from .embeddings import configured_embedder
from .search import SearchService
from .store import Store

DEMO_QUESTIONS = [
    ("Can I turn in my homework late?", "Academic Policies.pdf", 1),
    ("What happens if I miss a test?", "Academic Policies.pdf", 2),
    ("How long can I keep a borrowed book?", "Library Services.pdf", 1),
    ("Where can students work together?", "Library Services.pdf", 2),
    ("How do I dispose of old batteries?", "Campus Sustainability.pdf", 1),
    (
        "How can I get between campus buildings without a car?",
        "Campus Sustainability.pdf",
        2,
    ),
]


def ranking_metrics(
    ranked: list[str], relevant: set[str], k: int
) -> tuple[float, float]:
    """Return recall and reciprocal rank for the first k results."""
    if not relevant:
        raise ValueError(
            "Every evaluation question must have at least one relevant passage."
        )
    top_results = list(dict.fromkeys(ranked[:k]))
    recall = len(set(top_results) & relevant) / len(relevant)
    for rank, passage_id in enumerate(top_results, start=1):
        if passage_id in relevant:
            return recall, 1 / rank
    return recall, 0.0


def demo_cases(service: SearchService) -> list[dict]:
    for name, data in demo_pdfs():
        service.ingest(data, name)
    passages = service.store.passages()
    cases = []
    for query, name, page in DEMO_QUESTIONS:
        relevant_ids = [
            passage["id"]
            for passage in passages
            if passage["document"] == name and passage["page"] == page
        ]
        cases.append({"query": query, "relevant_ids": relevant_ids})
    return cases


def evaluate(
    service: SearchService, cases: list[dict], k: int = 5, repeats: int = 3
) -> dict:
    """Validate labels, prepare the index and measure both retrieval methods."""
    if not cases or not 1 <= k <= 20 or not 1 <= repeats <= 20:
        raise ValueError(
            "Provide labeled questions, k between 1 and 20, and 1–20 repeats."
        )
    service.ensure_ocr_documents()
    passages = service.store.passages()
    _validate_cases(cases, {passage["id"] for passage in passages})
    indexing = service.index()
    report = _experiment_details(service, cases, passages, k, repeats, indexing)
    for method in ("bm25", "semantic"):
        report["methods"][method] = _measure_method(service, cases, method, k, repeats)
    return report


def _validate_cases(cases, known_ids):
    for case in cases:
        query = case.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Each evaluation question needs a nonempty query.")
        relevant_ids = case.get("relevant_ids")
        if (
            not isinstance(relevant_ids, list)
            or not relevant_ids
            or any(not isinstance(passage_id, str) for passage_id in relevant_ids)
        ):
            raise ValueError(
                "Each question needs a nonempty list of relevant passage IDs."
            )
        if set(relevant_ids) - known_ids:
            raise ValueError(
                "Evaluation labels contain passage IDs missing from this collection."
            )


def _experiment_details(service, cases, passages, k, repeats, indexing):
    """Record enough context to identify the data and model behind a result."""
    corpus_json = json.dumps(passages, sort_keys=True).encode()
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "k": k,
        "repeats": repeats,
        "query_count": len(cases),
        "passage_count": len(passages),
        "model": service.embedder.model_id,
        "embedding_cache_key": service.embedder.key,
        "corpus_sha256": hashlib.sha256(corpus_json).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "indexing": indexing,
        "timing": (
            "Server retrieval only; warmed model; excludes parsing, indexing, HTTP, "
            "and answer generation."
        ),
        "methods": {},
    }


def _measure_method(service, cases, method, k, repeats):
    # Exclude the first model load from query timings.
    service.search(cases[0]["query"], method, k)
    details = []
    latencies = []
    for case in cases:
        runs = [service.search(case["query"], method, k) for _ in range(repeats)]
        retrieved_ids = [passage["id"] for passage in runs[-1]["results"]]
        recall, mrr = ranking_metrics(retrieved_ids, set(case["relevant_ids"]), k)
        latencies.extend(run["latency_ms"] for run in runs)
        details.append(
            {
                "query": case["query"],
                "recall": recall,
                "mrr": mrr,
                "relevant_ids": case["relevant_ids"],
                "retrieved_ids": retrieved_ids,
            }
        )
    return {
        "recall": statistics.mean(question["recall"] for question in details),
        "mrr": statistics.mean(question["mrr"] for question in details),
        "median_latency_ms": statistics.median(latencies),
        "queries": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cases", type=Path, help="JSON list of {query, relevant_ids}")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use original synthetic smoke-test documents and questions",
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("evaluation/results.json"))
    args = parser.parse_args()
    if bool(args.cases) == args.demo:
        parser.error("Choose exactly one of --cases or --demo.")
    service = SearchService(
        Store(args.data_dir / "library.sqlite3"), configured_embedder(args.data_dir)
    )
    cases = demo_cases(service) if args.demo else json.loads(args.cases.read_text())
    report = evaluate(service, cases, args.k, args.repeats)
    report["dataset"] = "synthetic smoke test" if args.demo else str(args.cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {key: value for key, value in metrics.items() if key != "queries"}
                for name, metrics in report["methods"].items()
            },
            indent=2,
        )
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
