"""
=============================================================================
RAG Context Engine — Semantic Query Interface
File: query.py
=============================================================================

PURPOSE:
    Executes semantic search against the ChromaDB vector store.
    Applies cosine similarity threshold gating to prevent hallucination.
    Returns structured results with source attribution and confidence scores.

ANTI-HALLUCINATION GATE:
    If best match cosine similarity < 0.70 threshold:
    → Returns deterministic fallback: "Context Not Found in Enterprise Repositories"
    → Zero creative generation from out-of-context data

USAGE:
    python query.py "What is our data retention policy?"
    python query.py "Q4 revenue forecast" --top-k 3
    python query.py "GDPR compliance" --category policy
    python query.py "security incident response" --threshold 0.80
    python query.py --interactive                    # REPL mode
    python query.py --benchmark                      # Run test queries

=============================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Third-party imports
try:
    import chromadb
    from langchain_huggingface import HuggingFaceEmbeddings
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.markdown import Markdown
    from rich import print as rprint
    from rich.syntax import Syntax
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install -r requirements.txt")
    sys.exit(1)

# Local imports
from config import (
    CHROMA_DIR, LOGS_DIR,
    EMBEDDING_CONFIG, VECTOR_STORE_CONFIG, RETRIEVAL_CONFIG,
)

# =============================================================================
# LOGGING SETUP
# =============================================================================

log_file = LOGS_DIR / f"query_{datetime.now().strftime('%Y%m%d')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_file)],
)
logger = logging.getLogger(__name__)
console = Console()


# =============================================================================
# RESULT DATA STRUCTURE
# =============================================================================

class QueryResult:
    """
    Structured result from a semantic search query.

    Attributes:
        found:          True if results above threshold were found
        query:          Original query string
        threshold:      Similarity threshold used
        results:        List of matched chunks with metadata and scores
        fallback_used:  True if no results met the threshold
        query_time_ms:  Time taken to execute query (milliseconds)
        total_matches:  Total candidates retrieved before threshold filtering
    """

    def __init__(
        self,
        query:          str,
        threshold:      float,
        query_time_ms:  float,
    ):
        self.query         = query
        self.threshold     = threshold
        self.query_time_ms = query_time_ms
        self.found         = False
        self.fallback_used = False
        self.results:      List[Dict] = []
        self.total_matches = 0

    def add_result(
        self,
        document:   str,
        metadata:   Dict,
        distance:   float,
        similarity: float,
    ) -> None:
        self.results.append({
            "document":   document,
            "metadata":   metadata,
            "distance":   distance,
            "similarity": similarity,
        })

    def to_dict(self) -> Dict:
        return {
            "query":         self.query,
            "found":         self.found,
            "threshold":     self.threshold,
            "fallback_used": self.fallback_used,
            "query_time_ms": round(self.query_time_ms, 2),
            "total_matches": self.total_matches,
            "results": [
                {
                    "rank":       i + 1,
                    "similarity": round(r["similarity"], 4),
                    "source":     r["metadata"].get("source", "unknown"),
                    "category":   r["metadata"].get("category", "unknown"),
                    "chunk_index": r["metadata"].get("chunk_index", "0"),
                    "excerpt":    r["document"][:200] + "..." if len(r["document"]) > 200 else r["document"],
                }
                for i, r in enumerate(self.results)
            ],
        }


# =============================================================================
# SIMILARITY CONVERSION
# =============================================================================

def distance_to_similarity(distance: float) -> float:
    """
    Convert ChromaDB cosine distance to cosine similarity.

    ChromaDB stores cosine DISTANCE (0 = identical, 2 = opposite).
    We need cosine SIMILARITY (1 = identical, -1 = opposite).

    For normalized vectors: similarity = 1 - distance
    """
    return max(0.0, min(1.0, 1.0 - distance))


# =============================================================================
# RAG QUERY ENGINE CLASS
# =============================================================================

class RAGQueryEngine:
    """
    Production-grade RAG query engine with:
    - Local HuggingFace embedding model (zero API cost)
    - ChromaDB semantic vector search
    - Cosine similarity threshold gating (anti-hallucination)
    - Metadata filtering for scoped retrieval
    - Structured output with source attribution
    """

    def __init__(
        self,
        similarity_threshold: Optional[float] = None,
        top_k:                Optional[int]   = None,
    ):
        self.threshold = similarity_threshold or RETRIEVAL_CONFIG.similarity_threshold
        self.top_k     = top_k or RETRIEVAL_CONFIG.top_k

        # Load embedding model
        console.print(f"[cyan]Loading embedding model:[/cyan] {EMBEDDING_CONFIG.model_name}")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_CONFIG.model_name,
            model_kwargs={"device": EMBEDDING_CONFIG.device},
            encode_kwargs={
                "normalize_embeddings": EMBEDDING_CONFIG.normalize,
                "batch_size": EMBEDDING_CONFIG.batch_size,
            },
        )
        console.print("[green]✓[/green] Embedding model ready")

        # Connect to ChromaDB
        console.print(f"[cyan]Connecting to ChromaDB:[/cyan] {CHROMA_DIR}")
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))

        try:
            self.collection = self.client.get_collection(
                name=VECTOR_STORE_CONFIG.collection_name,
            )
            vector_count = self.collection.count()
            console.print(
                f"[green]✓[/green] Collection: [cyan]{VECTOR_STORE_CONFIG.collection_name}[/cyan] "
                f"({vector_count:,} vectors indexed)"
            )

            if vector_count == 0:
                console.print(
                    "[yellow]⚠ Warning:[/yellow] Collection is empty. "
                    "Run [bold]python ingest.py[/bold] first."
                )

        except Exception as e:
            console.print(
                f"[red]✗ Collection not found:[/red] {VECTOR_STORE_CONFIG.collection_name}\n"
                f"Run [bold]python ingest.py[/bold] to create and populate the index."
            )
            raise RuntimeError(
                f"ChromaDB collection not found. Run 'python ingest.py' first. Error: {e}"
            )

    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for the query string.
        Uses the same model as ingestion to ensure vector space alignment.
        """
        return self.embedding_model.embed_query(query)

    def search(
        self,
        query:             str,
        category_filter:   Optional[str] = None,
        source_filter:     Optional[str] = None,
        file_type_filter:  Optional[str] = None,
        top_k_override:    Optional[int] = None,
    ) -> QueryResult:
        """
        Execute semantic search with metadata filtering and threshold gating.

        ANTI-HALLUCINATION LOGIC:
        1. Embed the query into vector space
        2. Retrieve top-k nearest neighbors from ChromaDB
        3. Convert distances to cosine similarity scores
        4. Apply threshold gate: similarity >= self.threshold
        5. If no results pass → return deterministic fallback
        6. If results pass → return structured results with attribution

        Args:
            query:            Natural language question
            category_filter:  Filter by document category (e.g., "policy", "finance")
            source_filter:    Filter by source filename (e.g., "annual_report.pdf")
            file_type_filter: Filter by file type (e.g., "pdf", "txt")
            top_k_override:   Override default top_k for this query

        Returns:
            QueryResult object with found results or fallback response
        """
        start_time = time.perf_counter()
        top_k = top_k_override or self.top_k

        result = QueryResult(
            query=query,
            threshold=self.threshold,
            query_time_ms=0.0,
        )

        # Build metadata filter (ChromaDB WHERE clause)
        where_clause = self._build_where_clause(
            category_filter=category_filter,
            source_filter=source_filter,
            file_type_filter=file_type_filter,
        )

        try:
            # Generate query embedding
            query_embedding = self.embed_query(query)

            # Execute vector search
            search_kwargs = {
                "query_embeddings": [query_embedding],
                "n_results": min(top_k * 2, self.collection.count() or 1),
                "include": ["documents", "metadatas", "distances"],
            }

            if where_clause:
                search_kwargs["where"] = where_clause

            raw_results = self.collection.query(**search_kwargs)

            # Parse raw results
            documents = raw_results.get("documents", [[]])[0]
            metadatas = raw_results.get("metadatas", [[]])[0]
            distances = raw_results.get("distances", [[]])[0]

            result.total_matches = len(documents)

            # Apply threshold gate — THE ANTI-HALLUCINATION GATE
            passed_threshold = []
            for doc, meta, dist in zip(documents, metadatas, distances):
                similarity = distance_to_similarity(dist)

                if similarity >= self.threshold:
                    passed_threshold.append((doc, meta, dist, similarity))

            # Limit to top_k results
            passed_threshold = passed_threshold[:top_k]

            if not passed_threshold:
                # FALLBACK: No results met the threshold
                result.found         = False
                result.fallback_used = True
                logger.info(
                    f"FALLBACK triggered for query: '{query[:80]}' "
                    f"(best similarity: {distance_to_similarity(distances[0]) if distances else 0:.3f}, "
                    f"threshold: {self.threshold})"
                )
            else:
                # RESULTS FOUND: Populate result object
                result.found = True
                for doc, meta, dist, similarity in passed_threshold:
                    result.add_result(
                        document=doc,
                        metadata=meta,
                        distance=dist,
                        similarity=similarity,
                    )
                logger.info(
                    f"Found {len(passed_threshold)} results for query: '{query[:80]}' "
                    f"(best similarity: {passed_threshold[0][3]:.3f})"
                )

        except Exception as e:
            logger.error(f"Query failed: {e}")
            result.found = False
            result.fallback_used = True

        finally:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            result.query_time_ms = elapsed_ms

        return result

    def _build_where_clause(
        self,
        category_filter:  Optional[str],
        source_filter:    Optional[str],
        file_type_filter: Optional[str],
    ) -> Optional[Dict]:
        """
        Build ChromaDB metadata filter clause.
        Supports single and compound AND filters.
        """
        conditions = []

        if category_filter:
            conditions.append({"category": {"$eq": category_filter.lower()}})
        if source_filter:
            conditions.append({"source": {"$eq": source_filter}})
        if file_type_filter:
            conditions.append({"file_type": {"$eq": file_type_filter.lower().lstrip(".")}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}


# =============================================================================
# OUTPUT RENDERING
# =============================================================================

def render_result(result: QueryResult, verbose: bool = False) -> None:
    """
    Render query results to the terminal with rich formatting.
    """
    console.print()

    if result.fallback_used or not result.found:
        # FALLBACK RESPONSE — displayed clearly as a system response
        fallback_text = RETRIEVAL_CONFIG.fallback_response.format(
            threshold=result.threshold
        )

        console.print(Panel(
            f"[bold yellow]⚠ CONTEXT NOT FOUND[/bold yellow]\n\n"
            f"{fallback_text}\n\n"
            f"[dim]Query:       {result.query}[/dim]\n"
            f"[dim]Threshold:   {result.threshold:.0%} similarity required[/dim]\n"
            f"[dim]Candidates:  {result.total_matches} retrieved, 0 met threshold[/dim]\n"
            f"[dim]Query time:  {result.query_time_ms:.1f}ms[/dim]",
            title="[bold yellow]RAG Engine — Fallback Response[/bold yellow]",
            border_style="yellow",
        ))
        return

    # SUCCESS RESPONSE — results found above threshold
    console.print(Panel(
        f"[bold green]✓ Found {len(result.results)} relevant context(s)[/bold green]\n"
        f"[dim]Query: {result.query}[/dim]\n"
        f"[dim]Best similarity: {result.results[0]['similarity']:.1%} "
        f"(threshold: {result.threshold:.0%})[/dim]\n"
        f"[dim]Query time: {result.query_time_ms:.1f}ms[/dim]",
        title="[bold blue]RAG Engine — Semantic Search Results[/bold blue]",
        border_style="green",
    ))

    for i, res in enumerate(result.results, start=1):
        meta       = res["metadata"]
        similarity = res["similarity"]
        document   = res["document"]
        source     = meta.get("source", "unknown")
        category   = meta.get("category", "general")
        chunk_idx  = meta.get("chunk_index", "0")
        total_chks = meta.get("total_chunks", "?")
        date_mod   = meta.get("date_modified", "")[:10]
        page_num   = meta.get("page_number", "-1")

        # Confidence color coding
        if similarity >= 0.90:
            confidence_color = "bold green"
            confidence_label = "VERY HIGH"
        elif similarity >= 0.80:
            confidence_color = "green"
            confidence_label = "HIGH"
        elif similarity >= 0.70:
            confidence_color = "yellow"
            confidence_label = "GOOD"
        else:
            confidence_color = "red"
            confidence_label = "LOW"

        page_str = f"  Page {page_num}" if page_num != "-1" else ""

        console.print(
            f"\n[bold]Result {i}[/bold] — "
            f"[{confidence_color}]{similarity:.1%} similarity ({confidence_label})[/{confidence_color}]\n"
            f"[cyan]Source:[/cyan] {source}  "
            f"[cyan]Category:[/cyan] {category}  "
            f"[cyan]Chunk:[/cyan] {chunk_idx}/{total_chks}"
            f"{page_str}  "
            f"[dim]Modified: {date_mod}[/dim]"
        )

        # Display document excerpt
        if verbose:
            console.print(Panel(document, border_style="dim", padding=(0, 1)))
        else:
            excerpt = document[:400] + ("..." if len(document) > 400 else "")
            console.print(Panel(excerpt, border_style="dim", padding=(0, 1)))

    # Source attribution table
    if len(result.results) > 1:
        table = Table(
            title="Source Attribution Summary",
            show_header=True,
            header_style="bold cyan",
            border_style="dim",
        )
        table.add_column("Rank",       justify="center", width=6)
        table.add_column("Source",     style="cyan")
        table.add_column("Category",   style="yellow")
        table.add_column("Similarity", justify="right", style="green")
        table.add_column("Chunk",      justify="center", style="dim")

        for i, res in enumerate(result.results, start=1):
            meta = res["metadata"]
            table.add_row(
                str(i),
                meta.get("source", "unknown"),
                meta.get("category", "general"),
                f"{res['similarity']:.1%}",
                f"{meta.get('chunk_index', '?')}/{meta.get('total_chunks', '?')}",
            )

        console.print(table)


# =============================================================================
# BENCHMARK QUERIES
# =============================================================================

BENCHMARK_QUERIES = [
    {
        "query":    "What is the company data retention policy?",
        "category": "policy",
        "expected": "policy document",
    },
    {
        "query":    "Q4 revenue forecast and financial projections",
        "category": "finance",
        "expected": "financial document",
    },
    {
        "query":    "Employee onboarding procedures and benefits",
        "category": "hr",
        "expected": "hr document",
    },
    {
        "query":    "Security incident response playbook",
        "category": "security",
        "expected": "security document",
    },
    {
        "query":    "xyzzy magic dragon invisible pink unicorn",
        "category": None,
        "expected": "FALLBACK (no match expected)",
    },
]


def run_benchmark(engine: RAGQueryEngine) -> None:
    """
    Run a set of benchmark queries to validate the engine.
    Tests both positive matches and the fallback gate.
    """
    console.print(Panel(
        "[bold blue]Running benchmark queries...[/bold blue]",
        border_style="blue",
    ))

    table = Table(
        title="Benchmark Results",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
    )
    table.add_column("Query",      style="white",  max_width=40)
    table.add_column("Found",      justify="center")
    table.add_column("Best Score", justify="right")
    table.add_column("Time (ms)",  justify="right")
    table.add_column("Expected",   style="dim")

    for bq in BENCHMARK_QUERIES:
        result = engine.search(
            query=bq["query"],
            category_filter=bq.get("category"),
            top_k_override=3,
        )

        found_icon  = "[green]✓[/green]" if result.found else "[yellow]⚠[/yellow]"
        best_score  = f"{result.results[0]['similarity']:.1%}" if result.results else "N/A"

        table.add_row(
            bq["query"][:40],
            found_icon,
            best_score,
            f"{result.query_time_ms:.0f}",
            bq["expected"],
        )

    console.print(table)


# =============================================================================
# INTERACTIVE REPL MODE
# =============================================================================

def run_interactive(engine: RAGQueryEngine) -> None:
    """
    Run an interactive query REPL for continuous testing.
    Type 'quit' or 'exit' to stop.
    Type 'help' to see commands.
    """
    console.print(Panel(
        "[bold blue]RAG Context Engine — Interactive Query Mode[/bold blue]\n\n"
        "Commands:\n"
        "  [cyan]<query>[/cyan]              Ask any question\n"
        "  [cyan]filter:category <cat>[/cyan] Set category filter\n"
        "  [cyan]threshold <value>[/cyan]    Set similarity threshold (0.0-1.0)\n"
        "  [cyan]stats[/cyan]               Show collection statistics\n"
        "  [cyan]benchmark[/cyan]           Run benchmark queries\n"
        "  [cyan]quit[/cyan]               Exit",
        border_style="blue",
    ))

    active_category = None

    while True:
        try:
            user_input = console.input("\n[bold cyan]Query >[/bold cyan] ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q"):
                console.print("[dim]Goodbye.[/dim]")
                break

            elif user_input.lower() == "help":
                console.print(
                    "Commands: quit | stats | benchmark | filter:category <cat> | threshold <val>"
                )

            elif user_input.lower() == "stats":
                count = engine.collection.count()
                console.print(f"[cyan]Collection:[/cyan] {VECTOR_STORE_CONFIG.collection_name}")
                console.print(f"[cyan]Vectors:[/cyan] {count:,}")
                console.print(f"[cyan]Threshold:[/cyan] {engine.threshold:.0%}")
                if active_category:
                    console.print(f"[cyan]Active filter:[/cyan] category={active_category}")

            elif user_input.lower() == "benchmark":
                run_benchmark(engine)

            elif user_input.lower().startswith("filter:category "):
                active_category = user_input.split(" ", 1)[1].strip() or None
                if active_category:
                    console.print(f"[yellow]Category filter set:[/yellow] {active_category}")
                else:
                    console.print("[yellow]Category filter cleared[/yellow]")

            elif user_input.lower().startswith("threshold "):
                try:
                    new_threshold = float(user_input.split(" ", 1)[1].strip())
                    if 0.0 <= new_threshold <= 1.0:
                        engine.threshold = new_threshold
                        console.print(f"[yellow]Threshold updated:[/yellow] {new_threshold:.0%}")
                    else:
                        console.print("[red]Threshold must be between 0.0 and 1.0[/red]")
                except ValueError:
                    console.print("[red]Invalid threshold value[/red]")

            else:
                # Execute semantic search
                result = engine.search(
                    query=user_input,
                    category_filter=active_category,
                )
                render_result(result, verbose=False)

        except KeyboardInterrupt:
            console.print("\n[dim]Use 'quit' to exit[/dim]")
        except EOFError:
            break


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Context Engine — Semantic Query Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python query.py "What is our data retention policy?"
  python query.py "Q4 revenue" --category finance
  python query.py "security incident" --threshold 0.80 --top-k 3
  python query.py --interactive
  python query.py --benchmark
  python query.py "any query" --json
        """
    )
    parser.add_argument("query",         nargs="?",     help="Search query string")
    parser.add_argument("--category",    type=str,      help="Filter by document category")
    parser.add_argument("--source",      type=str,      help="Filter by source filename")
    parser.add_argument("--file-type",   type=str,      help="Filter by file type (pdf, txt, etc.)")
    parser.add_argument("--threshold",   type=float,    help="Similarity threshold (default: 0.70)")
    parser.add_argument("--top-k",       type=int,      help="Max results to return (default: 5)")
    parser.add_argument("--verbose",     action="store_true", help="Show full document text")
    parser.add_argument("--json",        action="store_true", help="Output raw JSON result")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive REPL")
    parser.add_argument("--benchmark",   action="store_true", help="Run benchmark queries")

    args = parser.parse_args()

    if not args.interactive and not args.benchmark and not args.query:
        parser.print_help()
        sys.exit(0)

    # Header
    if not args.json:
        console.print(Panel(
            "[bold blue]RAG Context Engine — Semantic Query Interface[/bold blue]\n"
            "[dim]Local Embeddings • ChromaDB Vector Search • Anti-Hallucination Gate[/dim]",
            border_style="blue",
        ))
        console.print()

    # Initialize engine
    try:
        engine = RAGQueryEngine(
            similarity_threshold=args.threshold,
            top_k=args.top_k,
        )
    except RuntimeError as e:
        console.print(f"[red]Initialization failed:[/red] {e}")
        sys.exit(1)

    # Execute mode
    if args.interactive:
        run_interactive(engine)

    elif args.benchmark:
        run_benchmark(engine)

    elif args.query:
        result = engine.search(
            query=args.query,
            category_filter=args.category,
            source_filter=args.source,
            file_type_filter=args.file_type,
        )

        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            render_result(result, verbose=args.verbose)

        # Exit code: 0 = found, 1 = fallback
        sys.exit(0 if result.found else 1)


if __name__ == "__main__":
    main()
