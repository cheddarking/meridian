"""Stage-0 Oracle #1: Compression, Retrieval, Anti-Slop, and Cold-Start Discovery."""

from oracle1.corpus import (
    BenchmarkDataset,
    CrawlDocument,
    GroundTruthDocument,
    Query,
    generate_benchmark,
    load_external_benchmark,
)

__all__ = [
    "BenchmarkDataset",
    "CrawlDocument",
    "GroundTruthDocument",
    "Query",
    "generate_benchmark",
    "load_external_benchmark",
]
