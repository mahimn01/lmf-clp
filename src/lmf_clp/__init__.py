"""LMF-CLP: Lazy-Meet Factoring over Content-Addressed Ledgers."""

from .acl import AclChange, AclProvider, InMemoryAcl
from .bm25 import (
    Bm25DocumentChunks,
    bm25_rank_indices,
    build_bm25_document_chunks,
    build_bm25_nonoverlap_chunks,
    build_fulltext_view_and_window,
    join_bm25_document_chunks,
    select_bm25_window,
    tokenize_terms,
)
from .ledger import AddressedSpan, ClaimRecord, ClpDocumentLedger, build_document_ledger
from .store import (
    ArtifactRegistry,
    ArtifactSpec,
    IsolatedPerUserStore,
    LmfStore,
    MonolithicLatticeStore,
    Part,
    Refused,
    Result,
)
from .verify import GateVerdict, safe_eval_decimal_expr, verify_and_score

__all__ = [
    "AclChange",
    "AclProvider",
    "AddressedSpan",
    "ArtifactRegistry",
    "ArtifactSpec",
    "Bm25DocumentChunks",
    "ClaimRecord",
    "ClpDocumentLedger",
    "GateVerdict",
    "InMemoryAcl",
    "IsolatedPerUserStore",
    "LmfStore",
    "MonolithicLatticeStore",
    "Part",
    "Refused",
    "Result",
    "bm25_rank_indices",
    "build_bm25_document_chunks",
    "build_bm25_nonoverlap_chunks",
    "build_document_ledger",
    "build_fulltext_view_and_window",
    "join_bm25_document_chunks",
    "safe_eval_decimal_expr",
    "select_bm25_window",
    "tokenize_terms",
    "verify_and_score",
]
