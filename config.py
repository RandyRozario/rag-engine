"""
=============================================================================
RAG Context Engine — Configuration
File: config.py
=============================================================================
Central configuration for all pipeline components.
All settings are tunable without touching application code.
=============================================================================
"""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

BASE_DIR       = Path(__file__).parent
DATA_DIR       = BASE_DIR / "data" / "raw"
PROCESSED_DIR  = BASE_DIR / "data" / "processed"
CHROMA_DIR     = BASE_DIR / "chroma_db"
LOGS_DIR       = BASE_DIR / "logs"

# Ensure directories exist
for directory in [DATA_DIR, PROCESSED_DIR, CHROMA_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# =============================================================================
# EMBEDDING MODEL CONFIGURATION
# =============================================================================

@dataclass
class EmbeddingConfig:
    """
    HuggingFace embedding model configuration.

    all-MiniLM-L6-v2: 384-dimensional embeddings, 22M parameters.
    Runs on CPU in ~50ms per chunk. Zero API cost. MIT licensed.

    Alternative models (drop-in replacements):
      - all-mpnet-base-v2     : Higher accuracy, slower (768 dims)
      - all-MiniLM-L12-v2     : Balance of speed and accuracy
      - multi-qa-MiniLM-L6-cos-v1 : Optimized for Q&A retrieval
    """
    model_name:    str  = "sentence-transformers/all-MiniLM-L6-v2"
    device:        str  = "cpu"                 # Use 'cuda' if GPU available
    normalize:     bool = True                  # L2 normalize for cosine similarity
    batch_size:    int  = 32                    # Embedding batch size


# =============================================================================
# CHUNKING CONFIGURATION
# =============================================================================

@dataclass
class ChunkingConfig:
    """
    Text chunking parameters for the ingestion pipeline.

    chunk_size:    Target tokens per chunk (500 = ~375 words)
    chunk_overlap: Overlap between adjacent chunks (50 = 10% of 500)
                   Overlap prevents context loss at chunk boundaries.
    separators:    Priority-ordered list of split points
    """
    chunk_size:      int        = 500
    chunk_overlap:   int        = 50           # 10% overlap
    separators:      List[str]  = field(default_factory=lambda: [
        "\n\n",    # Paragraph boundary (highest priority)
        "\n",      # Line boundary
        ". ",      # Sentence boundary
        ", ",      # Clause boundary
        " ",       # Word boundary
        "",        # Character boundary (last resort)
    ])
    length_function: str        = "tiktoken"   # "tiktoken" or "chars"


# =============================================================================
# VECTOR STORE CONFIGURATION
# =============================================================================

@dataclass
class VectorStoreConfig:
    """
    ChromaDB local vector store configuration.

    collection_name: Logical namespace for this corpus.
                     Multiple collections can coexist in the same Chroma instance.
    persist_directory: Where ChromaDB writes its SQLite + HNSW index files.
    distance_metric: "cosine" for semantic similarity.
                     Range: 0.0 (identical) to 2.0 (opposite).
    """
    collection_name:    str  = "enterprise_knowledge_base"
    persist_directory:  str  = str(CHROMA_DIR)
    distance_metric:    str  = "cosine"


# =============================================================================
# RETRIEVAL CONFIGURATION
# =============================================================================

@dataclass
class RetrievalConfig:
    """
    Semantic search and threshold configuration.

    similarity_threshold: Minimum cosine similarity score to return a result.
                          ChromaDB returns distance (0=identical, 2=opposite).
                          Threshold = 1 - cosine_similarity.
                          0.70 similarity → 0.30 distance threshold.

    THRESHOLD TUNING GUIDE:
      > 0.90 similarity: Near-exact match (very strict)
      > 0.80 similarity: High confidence match
      > 0.70 similarity: Good match (recommended enterprise default)
      > 0.60 similarity: Loose match (may return tangentially related content)
      < 0.60 similarity: Return FALLBACK_RESPONSE (prevent hallucination)

    top_k: Number of chunks to retrieve per query.
    fallback_response: Deterministic response when no match found.
    """
    similarity_threshold: float = 0.50
    top_k:                int   = 5
    fallback_response:    str   = (
        "Context Not Found in Enterprise Repositories. "
        "The query topic does not match any indexed document with sufficient "
        "confidence (threshold: {threshold:.0%}). "
        "Please refine your query or contact the knowledge management team "
        "to ensure the relevant documentation has been indexed."
    )
    # MMR (Maximal Marginal Relevance) for diversity in results
    use_mmr:              bool  = False
    mmr_lambda:           float = 0.5     # 0=max diversity, 1=max relevance


# =============================================================================
# SUPPORTED FILE TYPES
# =============================================================================

SUPPORTED_EXTENSIONS = {
    ".txt":  "text",
    ".md":   "markdown",
    ".pdf":  "pdf",
    ".docx": "word",
    ".csv":  "csv",
    ".json": "json",
}


# =============================================================================
# METADATA SCHEMA
# =============================================================================
# Every chunk stored in ChromaDB carries these metadata fields.
# They enable filtered retrieval without re-embedding.

METADATA_FIELDS = [
    "source",          # Original filename
    "source_path",     # Full file path
    "category",        # Document category (auto-detected or user-defined)
    "file_type",       # Extension: txt, pdf, docx, etc.
    "chunk_index",     # Position of this chunk in the document (0-indexed)
    "total_chunks",    # Total chunks from this document
    "char_count",      # Character count of this chunk
    "date_modified",   # File last modified timestamp (ISO 8601)
    "date_ingested",   # When this chunk was indexed (ISO 8601)
    "word_count",      # Approximate word count
    "page_number",     # Page number (PDF only, else -1)
]


# =============================================================================
# CATEGORY DETECTION RULES
# =============================================================================
# Auto-detect document category from filename/path keywords.
# Used to populate the 'category' metadata field.

CATEGORY_RULES = {
    "policy":      ["policy", "policies", "compliance", "regulation", "gdpr", "hipaa"],
    "finance":     ["finance", "financial", "revenue", "budget", "forecast", "p&l", "invoice"],
    "hr":          ["hr", "human-resources", "onboarding", "employee", "handbook", "benefits"],
    "technical":   ["technical", "architecture", "api", "spec", "documentation", "readme"],
    "operations":  ["operations", "ops", "runbook", "playbook", "sop", "procedure"],
    "sales":       ["sales", "crm", "pipeline", "customer", "prospect", "proposal"],
    "legal":       ["legal", "contract", "agreement", "nda", "terms", "license"],
    "security":    ["security", "devsecops", "vulnerability", "incident", "threat"],
    "product":     ["product", "roadmap", "feature", "sprint", "backlog", "release"],
}


# =============================================================================
# GLOBAL CONFIG INSTANCES
# =============================================================================

EMBEDDING_CONFIG   = EmbeddingConfig()
CHUNKING_CONFIG    = ChunkingConfig()
VECTOR_STORE_CONFIG = VectorStoreConfig()
RETRIEVAL_CONFIG   = RetrievalConfig()
