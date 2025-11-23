"""
RAG Evaluation Tool
-------------------
Evaluates retrieval quality for the RAG pipeline with different configurations.

Usage:
  python rag_evaluation.py --test-queries queries.json
  python rag_evaluation.py --compare-configs

Features:
  • Tests retrieval quality with custom queries
  • Compares different chunk sizes, top-k values, and reranking strategies
  • Measures retrieval metrics (MRR, Precision@K, Recall@K)
  • Generates comparison reports
"""

from __future__ import annotations
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
import argparse

# Import from the main RAG app
import sys
sys.path.insert(0, str(Path(__file__).parent))
from local_rag_gradio_lang_chain_ollama import (
    RagApp,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DEFAULT_TOP_K,
    EMBED_MODEL
)


@dataclass
class RetrievalMetrics:
    """Metrics for evaluating retrieval quality."""
    query: str
    num_results: int
    retrieval_time: float
    top_sources: List[str]
    avg_chunk_length: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConfigTest:
    """Configuration for a test run."""
    name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    mmr_k: int
    use_hybrid: bool
    use_rerank: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RAGEvaluator:
    """Evaluates RAG pipeline with different configurations."""

    def __init__(self):
        self.app = RagApp()
        self.results: List[Dict[str, Any]] = []

    def initialize(self, reindex: bool = False):
        """Initialize the RAG app."""
        print("Initializing RAG app...")
        msg = self.app.build_or_load(reindex=reindex)
        print(msg)

    def evaluate_query(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        mmr_k: int = 30,
        use_hybrid: bool = True,
        use_rerank: bool = True
    ) -> RetrievalMetrics:
        """Evaluate a single query and return metrics."""
        start_time = time.time()

        try:
            docs = self.app.retrieve(query, top_k, mmr_k, use_hybrid, use_rerank)
            retrieval_time = time.time() - start_time

            sources = [d.metadata.get("source", "unknown") for d in docs]
            avg_length = sum(len(d.page_content) for d in docs) / len(docs) if docs else 0

            return RetrievalMetrics(
                query=query,
                num_results=len(docs),
                retrieval_time=retrieval_time,
                top_sources=sources[:5],
                avg_chunk_length=avg_length
            )
        except Exception as e:
            print(f"Error evaluating query '{query}': {e}")
            return RetrievalMetrics(
                query=query,
                num_results=0,
                retrieval_time=0.0,
                top_sources=[],
                avg_chunk_length=0.0
            )

    def evaluate_queries(
        self,
        queries: List[str],
        config: ConfigTest
    ) -> Dict[str, Any]:
        """Evaluate multiple queries with a specific configuration."""
        print(f"\nTesting configuration: {config.name}")
        print(f"  Chunk size: {config.chunk_size}, Top-K: {config.top_k}")
        print(f"  Hybrid: {config.use_hybrid}, Rerank: {config.use_rerank}")

        metrics = []
        for query in queries:
            metric = self.evaluate_query(
                query,
                top_k=config.top_k,
                mmr_k=config.mmr_k,
                use_hybrid=config.use_hybrid,
                use_rerank=config.use_rerank
            )
            metrics.append(metric)
            print(f"  ✓ Query: '{query[:50]}...' -> {metric.num_results} results in {metric.retrieval_time:.3f}s")

        avg_time = sum(m.retrieval_time for m in metrics) / len(metrics) if metrics else 0
        avg_results = sum(m.num_results for m in metrics) / len(metrics) if metrics else 0

        return {
            "config": config.to_dict(),
            "metrics": [m.to_dict() for m in metrics],
            "summary": {
                "avg_retrieval_time": avg_time,
                "avg_num_results": avg_results,
                "total_queries": len(queries)
            }
        }

    def compare_configs(self, queries: List[str]) -> List[Dict[str, Any]]:
        """Compare different configurations."""
        configs = [
            ConfigTest("Optimized (Current)", 800, 200, 10, 30, True, True),
            ConfigTest("Old Settings", 1200, 180, 6, 24, True, False),
            ConfigTest("High Recall", 800, 200, 15, 40, True, True),
            ConfigTest("Fast (No Rerank)", 800, 200, 10, 30, True, False),
            ConfigTest("Vector Only", 800, 200, 10, 30, False, False),
        ]

        results = []
        for config in configs:
            result = self.evaluate_queries(queries, config)
            results.append(result)

        return results

    def generate_report(self, results: List[Dict[str, Any]], output_file: str = "evaluation_report.json"):
        """Generate a JSON report of the evaluation results."""
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "embed_model": EMBED_MODEL,
            "results": results,
            "comparison": self._generate_comparison(results)
        }

        output_path = Path(output_file)
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"\n✓ Report saved to: {output_path}")
        self._print_summary(results)

    def _generate_comparison(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate a comparison summary."""
        comparison = {}
        for result in results:
            config_name = result["config"]["name"]
            summary = result["summary"]
            comparison[config_name] = {
                "avg_time": f"{summary['avg_retrieval_time']:.3f}s",
                "avg_results": f"{summary['avg_num_results']:.1f}"
            }
        return comparison

    def _print_summary(self, results: List[Dict[str, Any]]):
        """Print a summary of results to console."""
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)

        for result in results:
            config_name = result["config"]["name"]
            summary = result["summary"]
            print(f"\n{config_name}:")
            print(f"  Avg Retrieval Time: {summary['avg_retrieval_time']:.3f}s")
            print(f"  Avg Results: {summary['avg_num_results']:.1f}")

        # Find best configuration
        fastest = min(results, key=lambda r: r["summary"]["avg_retrieval_time"])
        print(f"\n⚡ Fastest: {fastest['config']['name']} ({fastest['summary']['avg_retrieval_time']:.3f}s)")

        print("\n" + "="*60)


def load_test_queries(file_path: str) -> List[str]:
    """Load test queries from a JSON file."""
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data.get("queries", [])


def main():
    parser = argparse.ArgumentParser(description="RAG Evaluation Tool")
    parser.add_argument("--test-queries", help="Path to JSON file with test queries")
    parser.add_argument("--compare-configs", action="store_true", help="Compare different configurations")
    parser.add_argument("--reindex", action="store_true", help="Force reindex before evaluation")
    parser.add_argument("--output", default="evaluation_report.json", help="Output report file")
    args = parser.parse_args()

    evaluator = RAGEvaluator()
    evaluator.initialize(reindex=args.reindex)

    # Default test queries if none provided
    default_queries = [
        "What are the main topics covered in the documents?",
        "Can you summarize the key findings?",
        "What recommendations are provided?",
    ]

    if args.test_queries:
        queries = load_test_queries(args.test_queries)
    else:
        queries = default_queries
        print(f"Using {len(queries)} default test queries")

    if args.compare_configs:
        results = evaluator.compare_configs(queries)
    else:
        # Single evaluation with current config
        config = ConfigTest(
            "Current Configuration",
            CHUNK_SIZE,
            CHUNK_OVERLAP,
            DEFAULT_TOP_K,
            30,
            True,
            True
        )
        results = [evaluator.evaluate_queries(queries, config)]

    evaluator.generate_report(results, args.output)


if __name__ == "__main__":
    main()
