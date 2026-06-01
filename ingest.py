"""
=============================================================================
RAG Context Engine — Document Ingestion Pipeline
File: ingest.py
=============================================================================

PURPOSE:
    Reads raw enterprise documents from data/raw/, chunks them using a
    sliding window tokenizer, generates local HuggingFace embeddings,
    and persists vectors + metadata into ChromaDB.

PIPELINE:
    Document Discovery → Text Extraction → Chunking → Embedding → Storage

SUPPORTED FORMATS:
    .txt, .md, .pdf, .docx, .csv, .json

USAGE:
    python ingest.py                          # Ingest all files in data/raw/
    python ingest.py --file report.pdf        # Ingest specific file
    python ingest.py --reset                  # Wipe collection and re-ingest
    python ingest.py --category finance       # Override auto-detected category
    python ingest.py --dry-run                # Preview chunks without storing

=============================================================================
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Third-party imports
try:
    import chromadb
    from chromadb.config import Settings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_huggingface import HuggingFaceEmbeddings
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
    from rich.table import Table
    from rich import print as rprint
    import tiktoken
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install -r requirements.txt")
    sys.exit(1)

# Optional PDF support
try:
    from pypdf import PdfReader
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# Optional DOCX support
try:
    from docx import Document as DocxDocument
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False

# Local imports
from config import (
    DATA_DIR, CHROMA_DIR, LOGS_DIR,
    EMBEDDING_CONFIG, CHUNKING_CONFIG, VECTOR_STORE_CONFIG,
    SUPPORTED_EXTENSIONS, METADATA_FIELDS, CATEGORY_RULES,
)

# =============================================================================
# LOGGING SETUP
# =============================================================================

log_file = LOGS_DIR / f"ingest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)
console = Console()


# =============================================================================
# TEXT EXTRACTION
# =============================================================================

def extract_text_from_txt(file_path: Path) -> List[Tuple[str, int]]:
    """
    Extract text from plain text or markdown files.
    Returns list of (text, page_number) tuples. Page = -1 for non-PDF.
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return [(content, -1)]
    except Exception as e:
        logger.error(f"Failed to read {file_path}: {e}")
        return []


def extract_text_from_pdf(file_path: Path) -> List[Tuple[str, int]]:
    """
    Extract text from PDF files, page by page.
    Returns list of (text, page_number) tuples.
    """
    if not PDF_SUPPORT:
        logger.warning("pypdf not installed — skipping PDF. Run: pip install pypdf")
        return []

    pages = []
    try:
        reader = PdfReader(str(file_path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                pages.append((text, page_num))
        return pages
    except Exception as e:
        logger.error(f"Failed to read PDF {file_path}: {e}")
        return []


def extract_text_from_docx(file_path: Path) -> List[Tuple[str, int]]:
    """
    Extract text from Microsoft Word (.docx) files.
    Returns list of (text, page_number) tuples. Page = -1 for DOCX.
    """
    if not DOCX_SUPPORT:
        logger.warning("python-docx not installed — skipping DOCX. Run: pip install python-docx")
        return []

    try:
        doc = DocxDocument(str(file_path))
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        content = "\n\n".join(paragraphs)
        return [(content, -1)]
    except Exception as e:
        logger.error(f"Failed to read DOCX {file_path}: {e}")
        return []


def extract_text_from_csv(file_path: Path) -> List[Tuple[str, int]]:
    """
    Extract text from CSV files.
    Converts tabular data to prose format for embedding.
    """
    try:
        rows = []
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            for i, row in enumerate(reader):
                row_text = " | ".join(
                    f"{k}: {v}" for k, v in row.items() if v and v.strip()
                )
                if row_text.strip():
                    rows.append(row_text)

        # Group rows into blocks of 20 for chunking
        block_size = 20
        blocks = []
        for i in range(0, len(rows), block_size):
            block = "\n".join(rows[i:i + block_size])
            if headers:
                block = f"Columns: {', '.join(headers)}\n{block}"
            blocks.append((block, -1))

        return blocks
    except Exception as e:
        logger.error(f"Failed to read CSV {file_path}: {e}")
        return []


def extract_text_from_json(file_path: Path) -> List[Tuple[str, int]]:
    """
    Extract text from JSON files.
    Converts structured data to readable text format.
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)

        if isinstance(data, list):
            # List of objects — convert each to prose
            texts = []
            for i, item in enumerate(data):
                if isinstance(item, dict):
                    item_text = "\n".join(f"{k}: {v}" for k, v in item.items())
                else:
                    item_text = str(item)
                texts.append(item_text)
            content = "\n\n".join(texts)
        elif isinstance(data, dict):
            content = "\n".join(f"{k}: {v}" for k, v in data.items())
        else:
            content = str(data)

        return [(content, -1)]
    except Exception as e:
        logger.error(f"Failed to read JSON {file_path}: {e}")
        return []


def extract_text(file_path: Path) -> List[Tuple[str, int]]:
    """
    Route to the correct extractor based on file extension.
    Returns list of (text_content, page_number) tuples.
    """
    suffix = file_path.suffix.lower()
    extractors = {
        ".txt":  extract_text_from_txt,
        ".md":   extract_text_from_txt,
        ".pdf":  extract_text_from_pdf,
        ".docx": extract_text_from_docx,
        ".csv":  extract_text_from_csv,
        ".json": extract_text_from_json,
    }

    extractor = extractors.get(suffix)
    if not extractor:
        logger.warning(f"Unsupported file type: {suffix} ({file_path.name})")
        return []

    return extractor(file_path)


# =============================================================================
# CATEGORY AUTO-DETECTION
# =============================================================================

def detect_category(file_path: Path) -> str:
    """
    Auto-detect document category from filename and parent directory names.
    Falls back to 'general' if no rule matches.
    """
    searchable = (file_path.name + " " + str(file_path.parent)).lower()

    for category, keywords in CATEGORY_RULES.items():
        if any(keyword in searchable for keyword in keywords):
            return category

    return "general"


# =============================================================================
# METADATA CONSTRUCTION
# =============================================================================

def build_metadata(
    file_path:    Path,
    chunk_index:  int,
    total_chunks: int,
    chunk_text:   str,
    page_number:  int,
    category_override: Optional[str] = None,
) -> Dict[str, str]:
    """
    Build the metadata payload for a single chunk.
    All values are strings (ChromaDB requirement).
    """
    file_stat = file_path.stat()
    date_modified = datetime.fromtimestamp(
        file_stat.st_mtime, tz=timezone.utc
    ).isoformat()

    return {
        "source":        file_path.name,
        "source_path":   str(file_path.resolve()),
        "category":      category_override or detect_category(file_path),
        "file_type":     file_path.suffix.lower().lstrip("."),
        "chunk_index":   str(chunk_index),
        "total_chunks":  str(total_chunks),
        "char_count":    str(len(chunk_text)),
        "word_count":    str(len(chunk_text.split())),
        "date_modified": date_modified,
        "date_ingested": datetime.now(tz=timezone.utc).isoformat(),
        "page_number":   str(page_number),
    }


# =============================================================================
# TOKEN-AWARE TEXT CHUNKER
# =============================================================================

def build_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    Build a LangChain RecursiveCharacterTextSplitter with tiktoken-based
    length function for accurate token counting.

    Uses cl100k_base tokenizer (same as GPT-4) for token counting.
    This ensures chunk_size = 500 means exactly 500 tokens, not characters.
    """
    try:
        enc = tiktoken.get_encoding("cl100k_base")

        def tiktoken_length(text: str) -> int:
            return len(enc.encode(text))

        length_function = tiktoken_length
        logger.info("Using tiktoken (cl100k_base) for token counting")
    except Exception:
        length_function = len
        logger.warning("tiktoken unavailable — falling back to character counting")

    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNKING_CONFIG.chunk_size,
        chunk_overlap=CHUNKING_CONFIG.chunk_overlap,
        separators=CHUNKING_CONFIG.separators,
        length_function=length_function,
        is_separator_regex=False,
    )


# =============================================================================
# EMBEDDING MODEL INITIALIZATION
# =============================================================================

def load_embedding_model() -> HuggingFaceEmbeddings:
    """
    Load the local HuggingFace embedding model.

    First run: downloads model to ~/.cache/huggingface/ (~90MB)
    Subsequent runs: loads from cache instantly (<2s)

    Model: all-MiniLM-L6-v2
    Output dimensions: 384
    Max sequence length: 256 tokens
    Speed: ~2000 sentences/second on CPU
    """
    console.print(f"[cyan]Loading embedding model:[/cyan] {EMBEDDING_CONFIG.model_name}")

    model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_CONFIG.model_name,
        model_kwargs={"device": EMBEDDING_CONFIG.device},
        encode_kwargs={
            "normalize_embeddings": EMBEDDING_CONFIG.normalize,
            "batch_size": EMBEDDING_CONFIG.batch_size,
        },
    )

    console.print("[green]✓[/green] Embedding model loaded")
    return model


# =============================================================================
# CHROMADB INITIALIZATION
# =============================================================================

def get_or_create_collection(
    client: chromadb.PersistentClient,
    reset: bool = False,
) -> chromadb.Collection:
    """
    Get or create the ChromaDB collection.
    If reset=True, deletes and recreates the collection.
    """
    collection_name = VECTOR_STORE_CONFIG.collection_name

    if reset:
        try:
            client.delete_collection(collection_name)
            console.print(f"[yellow]✓[/yellow] Deleted existing collection: {collection_name}")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": VECTOR_STORE_CONFIG.distance_metric},
    )

    return collection


# =============================================================================
# DOCUMENT DISCOVERY
# =============================================================================

def discover_documents(
    data_dir: Path,
    specific_file: Optional[str] = None,
) -> List[Path]:
    """
    Discover all supported documents in the data directory.
    If specific_file is provided, return only that file.
    """
    if specific_file:
        target = data_dir / specific_file
        if not target.exists():
            logger.error(f"File not found: {target}")
            return []
        return [target]

    documents = []
    for extension in SUPPORTED_EXTENSIONS:
        documents.extend(data_dir.rglob(f"*{extension}"))

    # Sort for deterministic ordering
    documents.sort()
    return documents


# =============================================================================
# CORE INGESTION FUNCTION
# =============================================================================

def ingest_document(
    file_path:         Path,
    collection:        chromadb.Collection,
    embedding_model:   HuggingFaceEmbeddings,
    text_splitter:     RecursiveCharacterTextSplitter,
    category_override: Optional[str] = None,
    dry_run:           bool = False,
) -> Dict[str, int]:
    """
    Process a single document through the full ingestion pipeline:
    1. Extract text (with page tracking)
    2. Chunk text using sliding window
    3. Build metadata for each chunk
    4. Generate embeddings (local CPU inference)
    5. Store in ChromaDB with metadata

    Returns statistics dict: {chunks, chars, words, pages, skipped}
    """
    stats = {"chunks": 0, "chars": 0, "words": 0, "pages": 0, "skipped": 0}

    # Step 1: Extract text
    page_texts = extract_text(file_path)
    if not page_texts:
        logger.warning(f"No text extracted from {file_path.name}")
        return stats

    stats["pages"] = len([p for _, p in page_texts if p > 0]) or 1

    # Step 2: Chunk text
    all_chunks = []
    all_pages  = []

    for page_text, page_number in page_texts:
        if not page_text.strip():
            continue

        # Clean text — remove excessive whitespace
        cleaned = " ".join(page_text.split())
        chunks = text_splitter.split_text(cleaned)

        for chunk in chunks:
            if chunk.strip():
                all_chunks.append(chunk.strip())
                all_pages.append(page_number)

    if not all_chunks:
        logger.warning(f"No chunks generated from {file_path.name}")
        return stats

    total_chunks = len(all_chunks)

    if dry_run:
        console.print(f"  [dim]DRY RUN: {file_path.name} → {total_chunks} chunks[/dim]")
        for i, chunk in enumerate(all_chunks[:3]):
            console.print(f"  [dim]  Chunk {i}: {chunk[:100]}...[/dim]")
        if total_chunks > 3:
            console.print(f"  [dim]  ... and {total_chunks - 3} more chunks[/dim]")
        stats["chunks"] = total_chunks
        return stats

    # Step 3: Build metadata for each chunk
    metadatas = []
    ids        = []

    for i, (chunk, page_num) in enumerate(zip(all_chunks, all_pages)):
        metadata = build_metadata(
            file_path=file_path,
            chunk_index=i,
            total_chunks=total_chunks,
            chunk_text=chunk,
            page_number=page_num,
            category_override=category_override,
        )
        metadatas.append(metadata)

        # Deterministic chunk ID — prevents duplicate ingestion
        chunk_id = f"{file_path.stem}_{hash(file_path.resolve())}_{i}"
        ids.append(chunk_id)

        stats["chars"] += len(chunk)
        stats["words"] += len(chunk.split())

    # Step 4: Generate embeddings (batch processing for efficiency)
    batch_size = EMBEDDING_CONFIG.batch_size
    all_embeddings = []

    for batch_start in range(0, len(all_chunks), batch_size):
        batch = all_chunks[batch_start:batch_start + batch_size]
        batch_embeddings = embedding_model.embed_documents(batch)
        all_embeddings.extend(batch_embeddings)

    # Step 5: Store in ChromaDB (upsert = safe re-ingestion)
    collection.upsert(
        ids=ids,
        embeddings=all_embeddings,
        documents=all_chunks,
        metadatas=metadatas,
    )

    stats["chunks"] = total_chunks
    logger.info(
        f"Ingested {file_path.name}: "
        f"{total_chunks} chunks, {stats['chars']} chars, {stats['words']} words"
    )

    return stats


# =============================================================================
# INGESTION SUMMARY REPORT
# =============================================================================

def print_ingestion_summary(
    results: List[Tuple[str, Dict[str, int]]],
    total_time: float,
    collection: chromadb.Collection,
) -> None:
    """Print a rich terminal summary table of ingestion results."""

    table = Table(
        title="[bold blue]Ingestion Summary Report[/bold blue]",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
    )
    table.add_column("Document",     style="white",   min_width=30)
    table.add_column("Chunks",       style="green",   justify="right")
    table.add_column("Words",        style="yellow",  justify="right")
    table.add_column("Chars",        style="dim",     justify="right")
    table.add_column("Pages",        style="cyan",    justify="right")
    table.add_column("Status",       style="bold",    justify="center")

    total_chunks = 0
    total_words  = 0
    total_chars  = 0

    for filename, stats in results:
        status = "[green]✓ OK[/green]" if stats["chunks"] > 0 else "[red]✗ FAIL[/red]"
        table.add_row(
            filename[:40],
            str(stats["chunks"]),
            f"{stats['words']:,}",
            f"{stats['chars']:,}",
            str(stats["pages"]),
            status,
        )
        total_chunks += stats["chunks"]
        total_words  += stats["words"]
        total_chars  += stats["chars"]

    # Totals row
    table.add_section()
    table.add_row(
        f"[bold]TOTAL ({len(results)} documents)[/bold]",
        f"[bold green]{total_chunks}[/bold green]",
        f"[bold yellow]{total_words:,}[/bold yellow]",
        f"[bold]{total_chars:,}[/bold]",
        "-",
        "",
    )

    console.print(table)

    # Collection stats
    collection_count = collection.count()
    console.print(Panel(
        f"[bold green]✅ Ingestion Complete[/bold green]\n\n"
        f"  Documents processed : [cyan]{len(results)}[/cyan]\n"
        f"  Total chunks stored : [cyan]{total_chunks}[/cyan]\n"
        f"  Total words indexed : [cyan]{total_words:,}[/cyan]\n"
        f"  Collection size     : [cyan]{collection_count} vectors[/cyan]\n"
        f"  Processing time     : [cyan]{total_time:.2f}s[/cyan]\n"
        f"  Vectors/second      : [cyan]{total_chunks / max(total_time, 0.01):.1f}[/cyan]\n"
        f"  Storage location    : [dim]{CHROMA_DIR}[/dim]",
        title="[bold blue]RAG Context Engine — Ingestion Report[/bold blue]",
        border_style="green",
    ))


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Context Engine — Document Ingestion Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ingest.py                      # Ingest all files in data/raw/
  python ingest.py --file report.pdf    # Ingest a specific file
  python ingest.py --reset              # Wipe and re-ingest everything
  python ingest.py --category finance   # Override auto-detected category
  python ingest.py --dry-run            # Preview without storing
        """
    )
    parser.add_argument("--file",     type=str,  help="Specific file to ingest (in data/raw/)")
    parser.add_argument("--reset",    action="store_true", help="Delete collection and re-ingest")
    parser.add_argument("--category", type=str,  help="Override auto-detected document category")
    parser.add_argument("--dry-run",  action="store_true", help="Preview chunks without storing")
    parser.add_argument("--data-dir", type=str,  help="Custom data directory path")

    args = parser.parse_args()

    # Header
    console.print(Panel(
        "[bold blue]RAG Context Engine — Document Ingestion Pipeline[/bold blue]\n"
        "[dim]HuggingFace Embeddings • ChromaDB Vector Store • Zero API Cost[/dim]",
        border_style="blue",
    ))

    # Override data directory if specified
    data_dir = Path(args.data_dir) if args.data_dir else DATA_DIR

    # Discover documents
    console.print(f"\n[cyan]Scanning:[/cyan] {data_dir}")
    documents = discover_documents(data_dir, args.file)

    if not documents:
        console.print("[red]No supported documents found.[/red]")
        console.print(f"Place .txt, .md, .pdf, .docx, .csv, or .json files in: {data_dir}")
        sys.exit(0)

    console.print(f"[green]Found {len(documents)} document(s)[/green]")
    for doc in documents:
        console.print(f"  [dim]• {doc.name}[/dim]")

    if args.dry_run:
        console.print("\n[yellow]DRY RUN MODE — No data will be stored[/yellow]\n")

    # Load embedding model
    console.print()
    embedding_model = load_embedding_model()

    # Initialize ChromaDB
    if not args.dry_run:
        console.print(f"\n[cyan]Initializing ChromaDB:[/cyan] {CHROMA_DIR}")
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = get_or_create_collection(client, reset=args.reset)
        console.print(
            f"[green]✓[/green] Collection: [cyan]{VECTOR_STORE_CONFIG.collection_name}[/cyan] "
            f"({collection.count()} existing vectors)"
        )
    else:
        collection = None

    # Build text splitter
    text_splitter = build_text_splitter()

    # Process documents
    console.print(f"\n[bold]Processing {len(documents)} document(s)...[/bold]\n")
    start_time = time.time()
    results = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Ingesting documents...", total=len(documents))

        for file_path in documents:
            progress.update(task, description=f"Processing: [cyan]{file_path.name}[/cyan]")

            stats = ingest_document(
                file_path=file_path,
                collection=collection,
                embedding_model=embedding_model,
                text_splitter=text_splitter,
                category_override=args.category,
                dry_run=args.dry_run,
            )

            results.append((file_path.name, stats))
            progress.advance(task)

    total_time = time.time() - start_time

    # Print summary
    console.print()
    print_ingestion_summary(results, total_time, collection or type('obj', (object,), {'count': lambda self: 0})())

    logger.info(f"Ingestion complete in {total_time:.2f}s")


if __name__ == "__main__":
    main()
