"""Okapi BM25 sub-tokenized retrieval and permission-factored chunk-RAG baseline (LMF-BM25)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Sequence

from .ledger import AddressedSpan, MergedLedgerView, WorkingWindow, sha256_text
from .store import Part, canonical_json

_CAMEL_RE_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_RE_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "from",
        "this",
        "what",
        "which",
        "when",
        "where",
        "who",
        "whom",
        "whose",
        "how",
        "much",
        "many",
        "are",
        "was",
        "were",
        "been",
        "being",
        "have",
        "has",
        "had",
        "does",
        "did",
        "will",
        "would",
        "should",
        "could",
        "into",
        "onto",
        "over",
        "under",
        "between",
        "across",
        "after",
        "before",
        "both",
        "each",
        "only",
        "than",
        "then",
        "there",
        "their",
        "about",
        "according",
        "considering",
        "current",
        "currently",
        "value",
        "setting",
        "configured",
    }
)


def tokenize_terms(text: str) -> list[str]:
    """Split snake_case, kebab-case, dotted paths, and camelCase into normalized BM25 terms."""
    expanded = _CAMEL_RE_2.sub(r"\1 \2", text)
    expanded = _CAMEL_RE_1.sub(r"\1 \2", expanded)
    expanded = re.sub(r"[/_.:-]+", " ", expanded).lower()
    out: list[str] = []
    for tok in _TOKEN_RE.findall(expanded):
        if tok in _STOPWORDS:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss") and not tok.endswith("ms"):
            tok = tok[:-1]
        out.append(tok)
    return out


def bm25_rank_indices(
    query: str,
    corpus_texts: Sequence[str],
    top_k: int = 6,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[float, int]]:
    """Standard Okapi BM25 ranking shared identically by LMF-BM25 and LMF-CLP."""
    if not corpus_texts:
        return []
    q_terms = tokenize_terms(query)
    if not q_terms:
        return [(0.0, idx) for idx in range(min(top_k, len(corpus_texts)))]

    doc_tokens = [tokenize_terms(t) for t in corpus_texts]
    n_docs = len(doc_tokens)
    avgdl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for dt in doc_tokens:
        for term in set(dt):
            df[term] += 1

    scored: list[tuple[float, int]] = []
    q_counts = Counter(q_terms)
    for idx, dt in enumerate(doc_tokens):
        if not dt:
            continue
        tf = Counter(dt)
        dl = len(dt)
        score = 0.0
        for term, q_w in q_counts.items():
            f = tf.get(term, 0)
            if f == 0:
                continue
            n_q = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / max(1e-6, avgdl)))
            score += q_w * idf * ((f * (k1 + 1.0)) / denom)
        if score > 0.0:
            scored.append((score, idx))

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    if len(scored) < top_k:
        seen = {idx for _, idx in scored}
        for idx in range(n_docs):
            if idx not in seen:
                scored.append((0.0, idx))
            if len(scored) >= top_k:
                break
    return scored[:top_k]


@dataclass(frozen=True)
class Bm25DocumentChunks:
    """Per-document chunk index for standard 'index once, security-trim on read' RAG."""

    doc_id: str
    version: int
    chunks: tuple[AddressedSpan, ...]

    def to_bytes(self) -> bytes:
        return canonical_json(
            {
                "doc_id": self.doc_id,
                "version": self.version,
                "chunks": [asdict(c) for c in self.chunks],
            }
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> "Bm25DocumentChunks":
        d = json.loads(raw.decode("utf-8"))
        return cls(
            doc_id=d["doc_id"],
            version=int(d["version"]),
            chunks=tuple(AddressedSpan(**c) for c in d["chunks"]),
        )


def build_bm25_document_chunks(
    doc_id: str,
    version: int,
    text: str,
    chunk_lines: int = 3,
    overlap_lines: int = 1,
    max_chunk_chars: int = 420,
) -> Bm25DocumentChunks:
    """Split a document into overlapping fixed-size chunks with no AST/supersession parsing."""
    raw_lines = text.splitlines()
    meta_prefix = ""
    if len(raw_lines) >= 2 and raw_lines[0].startswith("Title: "):
        meta_prefix = f"{raw_lines[0].strip()} | {raw_lines[1].strip()}\n"
    # Break very long single-line paragraphs (e.g., news articles) into sentence lines first
    norm_lines: list[str] = []
    for ln in raw_lines:
        s = ln.strip()
        if not s:
            continue
        if len(s) <= max_chunk_chars:
            norm_lines.append(s)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", s)
            buf = ""
            for sent in sentences:
                if not buf:
                    buf = sent
                elif len(buf) + 1 + len(sent) <= max_chunk_chars:
                    buf = f"{buf} {sent}"
                else:
                    norm_lines.append(buf)
                    buf = sent
            if buf:
                norm_lines.append(buf)

    if not norm_lines:
        norm_lines = [text.strip()]

    step = max(1, chunk_lines - overlap_lines)
    chunks: list[AddressedSpan] = []
    for start in range(0, len(norm_lines), step):
        end = min(len(norm_lines), start + chunk_lines)
        raw_body = "\n".join(norm_lines[start:end])
        body = f"{meta_prefix}{raw_body}" if (meta_prefix and start > 0) else raw_body
        c_sha = sha256_text(body)
        sid = f"{doc_id}@{version}:c{start + 1}-{end}#{c_sha[:10]}"
        chunks.append(
            AddressedSpan(
                span_id=sid,
                doc_id=doc_id,
                version=version,
                start_line=start + 1,
                end_line=end,
                text_sha256=c_sha,
                symbol_path=doc_id,
                text=body,
            )
        )
        if end >= len(norm_lines):
            break

    return Bm25DocumentChunks(doc_id=doc_id, version=version, chunks=tuple(chunks))


def build_bm25_nonoverlap_chunks(
    doc_id: str,
    version: int,
    text: str,
    chunk_lines: int = 3,
    max_chunk_chars: int = 420,
) -> Bm25DocumentChunks:
    """Split a document into non-overlapping fixed-size chunks (isolating overlap from AST/supersession)."""
    raw_lines = text.splitlines()
    meta_prefix = ""
    body_start_line = 0
    if len(raw_lines) >= 2 and raw_lines[0].startswith("Title: "):
        meta_prefix = f"{raw_lines[0].strip()} | {raw_lines[1].strip()}\n"
        body_start_line = 2
    norm_lines: list[str] = []
    for ln in raw_lines[body_start_line:]:
        s = ln.strip()
        if not s:
            continue
        if len(s) <= max_chunk_chars:
            norm_lines.append(s)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", s)
            buf = ""
            for sent in sentences:
                if not buf:
                    buf = sent
                elif len(buf) + 1 + len(sent) <= max_chunk_chars:
                    buf = f"{buf} {sent}"
                else:
                    norm_lines.append(buf)
                    buf = sent
            if buf:
                norm_lines.append(buf)

    if not norm_lines:
        norm_lines = [text.strip()]

    step = max(1, chunk_lines)
    chunks: list[AddressedSpan] = []
    for start in range(0, len(norm_lines), step):
        end = min(len(norm_lines), start + chunk_lines)
        raw_body = "\n".join(norm_lines[start:end])
        body = f"{meta_prefix}{raw_body}" if meta_prefix else raw_body
        c_sha = sha256_text(body)
        sid = f"{doc_id}@{version}:nc{start + 1}-{end}#{c_sha[:10]}"
        chunks.append(
            AddressedSpan(
                span_id=sid,
                doc_id=doc_id,
                version=version,
                start_line=start + 1,
                end_line=end,
                text_sha256=c_sha,
                symbol_path=doc_id,
                text=body,
            )
        )

    return Bm25DocumentChunks(doc_id=doc_id, version=version, chunks=tuple(chunks))


def join_bm25_document_chunks(_kind: str, parts: Sequence[Part]) -> bytes:
    """Zero-token read-time union of entitled per-document chunk lists."""
    docs = [Bm25DocumentChunks.from_bytes(p.payload) for p in parts]
    all_chunks: list[AddressedSpan] = []
    for d in docs:
        all_chunks.extend(d.chunks)
    view = MergedLedgerView(
        doc_versions=tuple((d.doc_id, d.version) for d in docs),
        merkle_root=sha256_text("|".join(c.span_id for c in all_chunks)),
        spans=tuple(all_chunks),
        active_claims=(),
        superseded_span_ids=(),
    )
    return view.to_bytes()


def select_bm25_window(
    view: MergedLedgerView,
    question_text: str,
    max_chunks: int = 6,
    max_context_chars: int | None = None,
) -> WorkingWindow:
    """Select top entitled chunks via Okapi BM25, optionally bounded to a matched character budget."""
    spans = list(view.spans)
    rank_limit = len(spans) if max_context_chars is not None else max_chunks
    ranked = bm25_rank_indices(
        question_text,
        [f"{s.doc_id} {s.text}" for s in spans],
        top_k=max(1, min(len(spans), rank_limit)) if spans else 0,
    )
    candidates = [spans[idx] for _, idx in ranked]
    chosen: list[AddressedSpan] = []
    aliases: list[tuple[str, str]] = []
    blocks: list[str] = []
    cur_chars = 0

    for sp in candidates:
        if len(chosen) >= max_chunks:
            break
        alias = f"@{len(chosen) + 1}"
        blk = f"[{alias}] (doc: {sp.doc_id}@{sp.version})\n{sp.text}"
        if max_context_chars is not None and blocks:
            new_chars = cur_chars + 2 + len(blk)
            if new_chars > max_context_chars:
                # Nearest-target rule avoids downward quantization bias on coarser chunks
                if (new_chars - max_context_chars) < (max_context_chars - cur_chars):
                    chosen.append(sp)
                    aliases.append((alias, sp.span_id))
                    blocks.append(blk)
                    cur_chars = new_chars
                break
            cur_chars = new_chars
        else:
            cur_chars = (cur_chars + 2 + len(blk)) if blocks else len(blk)
        chosen.append(sp)
        aliases.append((alias, sp.span_id))
        blocks.append(blk)

    return WorkingWindow(
        queried_targets=(),
        exact_hits=(),
        near_misses=(),
        selected_spans=tuple(chosen),
        formatted_context="\n\n".join(blocks),
        alias_map=tuple(aliases),
    )


def build_fulltext_view_and_window(
    docs: Sequence[tuple[str, int, str]],
) -> tuple[MergedLedgerView, WorkingWindow]:
    """Wrap raw entitled full documents as @1..@k so Isolated-Full + Gate uses the exact same verifier."""
    spans: list[AddressedSpan] = []
    aliases: list[tuple[str, str]] = []
    blocks: list[str] = []
    for i, (doc_id, version, text) in enumerate(docs, start=1):
        lines = text.splitlines()
        c_sha = sha256_text(text)
        sid = f"{doc_id}@{version}:1-{max(1, len(lines))}#{c_sha[:10]}"
        sp = AddressedSpan(
            span_id=sid,
            doc_id=doc_id,
            version=version,
            start_line=1,
            end_line=max(1, len(lines)),
            text_sha256=c_sha,
            symbol_path=doc_id,
            text=text,
        )
        spans.append(sp)
        alias = f"@{i}"
        aliases.append((alias, sid))
        blocks.append(f"[{alias}] (doc: {doc_id}@{version})\n{text}")
    view = MergedLedgerView(
        doc_versions=tuple((d, v) for d, v, _ in docs),
        merkle_root=sha256_text("|".join(s.span_id for s in spans)),
        spans=tuple(spans),
        active_claims=(),
        superseded_span_ids=(),
    )
    win = WorkingWindow(
        queried_targets=(),
        exact_hits=(),
        near_misses=(),
        selected_spans=tuple(spans),
        formatted_context="\n\n".join(blocks),
        alias_map=tuple(aliases),
    )
    return view, win
