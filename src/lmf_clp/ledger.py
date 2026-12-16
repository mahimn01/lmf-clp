"""Content-addressed span and claim ledger components (unifying CLP with LMF)."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Sequence

from .store import Part, canonical_json


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_ws(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class AddressedSpan:
    span_id: str
    doc_id: str
    version: int
    start_line: int
    end_line: int
    text_sha256: str
    symbol_path: str
    text: str


@dataclass(frozen=True)
class ClaimRecord:
    subject: str
    attribute: str
    value_str: str
    span_id: str
    doc_id: str
    version: int
    span_sha256: str
    quote: str
    seq_order: int = 0


@dataclass(frozen=True)
class ClpDocumentLedger:
    doc_id: str
    version: int
    doc_sha256: str
    merkle_root: str
    spans: tuple[AddressedSpan, ...]
    claims: tuple[ClaimRecord, ...]

    def to_bytes(self) -> bytes:
        return canonical_json(
            {
                "doc_id": self.doc_id,
                "version": self.version,
                "doc_sha256": self.doc_sha256,
                "merkle_root": self.merkle_root,
                "spans": [asdict(s) for s in self.spans],
                "claims": [asdict(c) for c in self.claims],
            }
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> "ClpDocumentLedger":
        d = json.loads(raw.decode("utf-8"))
        return cls(
            doc_id=d["doc_id"],
            version=int(d["version"]),
            doc_sha256=d["doc_sha256"],
            merkle_root=d["merkle_root"],
            spans=tuple(AddressedSpan(**s) for s in d["spans"]),
            claims=tuple(ClaimRecord(**c) for c in d["claims"]),
        )


_KV_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?`?([A-Za-z_][A-Za-z0-9_./-]*)`?\s*(?::|=)\s*`?([^`\n#]+?)`?\s*(?:#.*)?$"
)
_NOTE_UPDATE = re.compile(
    r"\[seq=(\d+)\]\s+service\s+`?([A-Za-z0-9_-]+)`?\s+([a-z][a-z0-9_ ]*?)\s*=\s*([^\n.]+)",
    re.IGNORECASE,
)


def _merkle_root(spans: Sequence[AddressedSpan]) -> str:
    leaves = sorted(f"{s.span_id}:{s.text_sha256}" for s in spans)
    if not leaves:
        return sha256_text("")
    level = [sha256_text(x) for x in leaves]
    while len(level) > 1:
        nxt: list[str] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(sha256_text(left + right))
        level = nxt
    return level[0]


def _module_prefix(doc_id: str) -> str:
    clean = doc_id.removesuffix(".py").removesuffix(".md").removesuffix(".yaml").strip("/")
    return clean.replace("/", ".")


def build_document_ledger(doc_id: str, version: int, text: str) -> ClpDocumentLedger:
    """Build a deterministic content-addressed span and claim ledger from a single document."""
    lines = text.splitlines()
    doc_sha = sha256_text(text)
    mod = _module_prefix(doc_id)
    spans: list[AddressedSpan] = []
    claims: list[ClaimRecord] = []

    covered_lines: set[int] = set()
    is_config_doc = doc_id.endswith((".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf"))

    if doc_id.endswith(".py"):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in tree.body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    s_line = node.lineno
                    e_line = getattr(node, "end_lineno", s_line) or s_line
                    chunk = "\n".join(lines[s_line - 1 : e_line])
                    c_sha = sha256_text(chunk)
                    target_node = node.targets[0] if isinstance(node, ast.Assign) else node.target
                    val_node = node.value
                    if isinstance(target_node, ast.Name) and val_node is not None:
                        covered_lines.update(range(s_line, e_line + 1))
                        sym = f"{mod}.{target_node.id}"
                        sid = f"{doc_id}@{version}:{s_line}-{e_line}#{c_sha[:10]}"
                        spans.append(AddressedSpan(sid, doc_id, version, s_line, e_line, c_sha, sym, chunk))
                        val_src = ast.get_source_segment(text, val_node) or chunk.split("=", 1)[-1].strip()
                        claims.append(
                            ClaimRecord(
                                subject=sym,
                                attribute="value",
                                value_str=val_src.strip().strip("'\""),
                                span_id=sid,
                                doc_id=doc_id,
                                version=version,
                                span_sha256=c_sha,
                                quote=normalize_ws(chunk),
                                seq_order=version * 1000 + s_line,
                            )
                        )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    s_line = node.lineno
                    e_line = getattr(node, "end_lineno", s_line) or s_line
                    covered_lines.update(range(s_line, e_line + 1))
                    chunk = "\n".join(lines[s_line - 1 : e_line])
                    c_sha = sha256_text(chunk)
                    sym = f"{mod}.{node.name}"
                    sid = f"{doc_id}@{version}:{s_line}-{e_line}#{c_sha[:10]}"
                    spans.append(AddressedSpan(sid, doc_id, version, s_line, e_line, c_sha, sym, chunk))
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        n_defs = len(node.args.defaults)
                        if n_defs:
                            for arg, dval in zip(node.args.args[-n_defs:], node.args.defaults):
                                dsrc = ast.get_source_segment(text, dval) or ""
                                claims.append(
                                    ClaimRecord(
                                        subject=f"{sym}.{arg.arg}",
                                        attribute="default",
                                        value_str=dsrc.strip().strip("'\""),
                                        span_id=sid,
                                        doc_id=doc_id,
                                        version=version,
                                        span_sha256=c_sha,
                                        quote=normalize_ws(chunk),
                                        seq_order=version * 1000 + s_line,
                                    )
                                )

    # Parse structured key-value rules / operational notes for config and mixed docs
    for idx, line in enumerate(lines, start=1):
        if idx in covered_lines:
            continue
        m_note = _NOTE_UPDATE.search(line)
        if m_note:
            covered_lines.add(idx)
            seq_num = int(m_note.group(1))
            svc = m_note.group(2).strip()
            attr = normalize_ws(m_note.group(3).lower())
            val = m_note.group(4).strip().strip("`")
            c_sha = sha256_text(line)
            sid = f"{doc_id}@{version}:{idx}-{idx}#{c_sha[:10]}"
            sym = f"service.{svc}.{attr.replace(' ', '_')}"
            spans.append(AddressedSpan(sid, doc_id, version, idx, idx, c_sha, sym, line))
            claims.append(
                ClaimRecord(
                    subject=sym,
                    attribute=attr,
                    value_str=val,
                    span_id=sid,
                    doc_id=doc_id,
                    version=version,
                    span_sha256=c_sha,
                    quote=normalize_ws(line),
                    seq_order=seq_num,
                )
            )
            continue
        if not doc_id.endswith(".py"):
            m_kv = _KV_LINE.match(line)
            if m_kv:
                key_name = m_kv.group(1).strip()
                # In prose (.md/.txt), only treat explicit snake_case / dotted / UPPER_CASE keys as KV settings,
                # never English prose headers like "Title: ..." or "Source: ...".
                if is_config_doc or "_" in key_name or "." in key_name or key_name.isupper():
                    covered_lines.add(idx)
                    val = m_kv.group(2).strip()
                    c_sha = sha256_text(line)
                    sid = f"{doc_id}@{version}:{idx}-{idx}#{c_sha[:10]}"
                    sym = f"{mod}.{key_name}" if "." not in key_name else key_name
                    spans.append(AddressedSpan(sid, doc_id, version, idx, idx, c_sha, sym, line))
                    claims.append(
                        ClaimRecord(
                            subject=sym,
                            attribute="setting",
                            value_str=val.strip("'\""),
                            span_id=sid,
                            doc_id=doc_id,
                            version=version,
                            span_sha256=c_sha,
                            quote=normalize_ws(line),
                            seq_order=version * 1000 + idx,
                        )
                    )

    # Emit paragraph/sentence spans for all remaining uncovered prose lines (never dropping mixed prose!)
    if not doc_id.endswith(".py") and not is_config_doc and lines:
        norm_lines: list[tuple[int, str]] = []
        for idx_l, raw_ln in enumerate(lines, start=1):
            if idx_l in covered_lines:
                norm_lines.append((idx_l, ""))
                continue
            s = raw_ln.strip()
            if not s:
                norm_lines.append((idx_l, ""))
            elif len(s) <= 420:
                norm_lines.append((idx_l, s))
            else:
                buf_s = ""
                for sent in re.split(r"(?<=[.!?])\s+", s):
                    if not buf_s:
                        buf_s = sent
                    elif len(buf_s) + 1 + len(sent) <= 420:
                        buf_s = f"{buf_s} {sent}"
                    else:
                        norm_lines.append((idx_l, buf_s))
                        buf_s = sent
                if buf_s:
                    norm_lines.append((idx_l, buf_s))

        paragraphs: list[tuple[int, int, str]] = []
        buf: list[str] = []
        p_start = 1
        p_end = 1
        for orig_ln, seg in norm_lines:
            if not seg:
                if buf:
                    paragraphs.append((p_start, p_end, "\n".join(buf)))
                    buf = []
            else:
                if not buf:
                    p_start = orig_ln
                p_end = orig_ln
                buf.append(seg)
                if sum(len(x) for x in buf) >= 1050:
                    paragraphs.append((p_start, p_end, "\n".join(buf)))
                    buf = []
        if buf:
            paragraphs.append((p_start, p_end, "\n".join(buf)))
        if not paragraphs and not spans:
            paragraphs = [(1, len(lines), text)]
        for s_ln, e_ln, p_txt in paragraphs:
            c_sha = sha256_text(p_txt)
            sid = f"{doc_id}@{version}:{s_ln}-{e_ln}#{c_sha[:10]}"
            spans.append(AddressedSpan(sid, doc_id, version, s_ln, e_ln, c_sha, mod, p_txt))
    elif not spans and lines:
        c_sha = sha256_text(text)
        sid = f"{doc_id}@{version}:1-{len(lines)}#{c_sha[:10]}"
        spans.append(AddressedSpan(sid, doc_id, version, 1, len(lines), c_sha, mod, text))

    return ClpDocumentLedger(
        doc_id=doc_id,
        version=version,
        doc_sha256=doc_sha,
        merkle_root=_merkle_root(spans),
        spans=tuple(spans),
        claims=tuple(claims),
    )


@dataclass(frozen=True)
class MergedLedgerView:
    doc_versions: tuple[tuple[str, int], ...]
    merkle_root: str
    spans: tuple[AddressedSpan, ...]
    active_claims: tuple[ClaimRecord, ...]
    superseded_span_ids: tuple[str, ...]

    def to_bytes(self) -> bytes:
        return canonical_json(
            {
                "doc_versions": [[d, v] for d, v in self.doc_versions],
                "merkle_root": self.merkle_root,
                "spans": [asdict(s) for s in self.spans],
                "active_claims": [asdict(c) for c in self.active_claims],
                "superseded_span_ids": list(self.superseded_span_ids),
            }
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> "MergedLedgerView":
        d = json.loads(raw.decode("utf-8"))
        return cls(
            doc_versions=tuple((x[0], int(x[1])) for x in d["doc_versions"]),
            merkle_root=d["merkle_root"],
            spans=tuple(AddressedSpan(**s) for s in d["spans"]),
            active_claims=tuple(ClaimRecord(**c) for c in d["active_claims"]),
            superseded_span_ids=tuple(d["superseded_span_ids"]),
        )


def join_document_ledgers(_kind: str, parts: Sequence[Part]) -> bytes:
    """Exact O(sum |C_i|) deterministic union of single-document CLP ledgers with supersession tracking."""
    ledgers = [ClpDocumentLedger.from_bytes(p.payload) for p in parts]
    all_spans: list[AddressedSpan] = []
    by_subject: dict[tuple[str, str], list[ClaimRecord]] = {}
    for lg in ledgers:
        all_spans.extend(lg.spans)
        for c in lg.claims:
            by_subject.setdefault((c.subject, c.attribute), []).append(c)

    active: list[ClaimRecord] = []
    superseded: set[str] = set()
    for key in sorted(by_subject):
        chain = sorted(by_subject[key], key=lambda c: (c.seq_order, c.version, c.doc_id))
        active.append(chain[-1])
        for old in chain[:-1]:
            if old.span_id != chain[-1].span_id:
                superseded.add(old.span_id)

    view = MergedLedgerView(
        doc_versions=tuple((lg.doc_id, lg.version) for lg in ledgers),
        merkle_root=_merkle_root(all_spans),
        spans=tuple(all_spans),
        active_claims=tuple(active),
        superseded_span_ids=tuple(sorted(superseded)),
    )
    return view.to_bytes()


def _edit_distance_le2(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        prev = dp[0]
        dp[0] = i
        row_min = dp[0]
        for j, cb in enumerate(b, start=1):
            cur = dp[j]
            cost = 0 if ca == cb else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
            if dp[j] < row_min:
                row_min = dp[j]
        if row_min > 2:
            return 3
    return dp[-1]


def _is_near_miss_symbol(asked_leaf: str, cand_leaf: str) -> bool:
    a = asked_leaf.lower()
    b = cand_leaf.lower()
    if a == b:
        return False
    if 0 < _edit_distance_le2(a, b) <= 2:
        return True
    ta = [x for x in a.split("_") if x]
    tb = [x for x in b.split("_") if x]
    if len(ta) >= 2 and len(tb) >= 2:
        shared = len(set(ta) & set(tb))
        sym_diff = len(set(ta) ^ set(tb))
        if shared >= 2 and sym_diff <= 2:
            return True
    return False


_BACKTICK_IDENT = re.compile(r"`([A-Za-z_][A-Za-z0-9_./-]*)`")
_WORDS = re.compile(r"[A-Za-z0-9_]{3,}")


@dataclass(frozen=True)
class WorkingWindow:
    queried_targets: tuple[str, ...]
    exact_hits: tuple[str, ...]
    near_misses: tuple[tuple[str, str], ...]  # (queried_target, different_existing_symbol)
    selected_spans: tuple[AddressedSpan, ...]
    formatted_context: str
    alias_map: tuple[tuple[str, str], ...] = ()

    def resolve_span_id(self, raw_ref: str) -> str:
        cleaned = raw_ref.strip().strip("[]")
        amap = dict(self.alias_map)
        if cleaned in amap:
            return amap[cleaned]
        if f"@{cleaned}" in amap:
            return amap[f"@{cleaned}"]
        # Handle "@1 | path@v:lines#sha" if model echoed the full header
        if "|" in cleaned:
            left = cleaned.split("|", 1)[0].strip()
            if left in amap:
                return amap[left]
            right = cleaned.split("|", 1)[1].strip()
            return right
        return cleaned


def select_working_window(
    view: MergedLedgerView,
    question_text: str,
    max_spans: int = 8,
    include_certificates: bool = True,
    max_context_chars: int | None = None,
    include_symbol_in_bm25: bool = True,
) -> WorkingWindow:
    """Select live spans using shared sub-tokenized Okapi BM25, optionally matched to a character budget."""
    from .bm25 import bm25_rank_indices

    targets = tuple(dict.fromkeys(_BACKTICK_IDENT.findall(question_text)))
    superseded = set(view.superseded_span_ids)
    live_spans = [s for s in view.spans if s.span_id not in superseded]

    exact_hits: list[str] = []
    near_misses: list[tuple[str, str]] = []
    chosen_ids: set[str] = set()
    candidates: list[AddressedSpan] = []

    for t in targets:
        t_leaf = t.rsplit(".", 1)[-1]
        matched = [
            s
            for s in live_spans
            if s.symbol_path == t
            or s.symbol_path.endswith("." + t)
            or ("." not in t and s.symbol_path.rsplit(".", 1)[-1] == t_leaf)
        ]
        if matched:
            exact_hits.append(t)
            for s in matched:
                if s.span_id not in chosen_ids:
                    chosen_ids.add(s.span_id)
                    candidates.append(s)
        else:
            for s in live_spans:
                s_leaf = s.symbol_path.rsplit(".", 1)[-1]
                if _is_near_miss_symbol(t_leaf, s_leaf):
                    near_misses.append((t, s.symbol_path))

    # Rank remaining live spans with the exact same sub-tokenized Okapi BM25 scorer as LMF-BM25
    rem_spans = [s for s in live_spans if s.span_id not in chosen_ids]
    need = len(rem_spans) if max_context_chars is not None else max(0, max_spans - len(candidates))
    if rem_spans and need > 0:
        rank_texts = (
            [f"{s.doc_id} {s.symbol_path} {s.text}" for s in rem_spans]
            if include_symbol_in_bm25
            else [f"{s.doc_id} {s.text}" for s in rem_spans]
        )
        ranked = bm25_rank_indices(
            question_text,
            rank_texts,
            top_k=need,
        )
        for score, idx in ranked:
            if max_context_chars is None and score <= 0.0 and candidates:
                break
            sp = rem_spans[idx]
            chosen_ids.add(sp.span_id)
            candidates.append(sp)

    blocks: list[str] = []
    if include_certificates and (near_misses or (targets and len(exact_hits) < len(targets))):
        missing_t = [t for t in targets if t not in exact_hits]
        cert_lines = [f"ADDRESS-MISS CERTIFICATE: No entitled span defines `{m}`." for m in missing_t]
        for asked, confuser in near_misses[:4]:
            cert_lines.append(
                f"  Note: `{confuser}` is a DIFFERENT identifier (do NOT substitute it for `{asked}`)."
            )
        blocks.append("\n".join(cert_lines))

    cur_chars = sum(len(b) for b in blocks)
    chosen: list[AddressedSpan] = []
    aliases: list[tuple[str, str]] = []
    for s in candidates:
        if len(chosen) >= max_spans:
            break
        alias = f"@{len(chosen) + 1}"
        mod_pref = _module_prefix(s.doc_id)
        if s.symbol_path in {s.doc_id, mod_pref}:
            hdr = f"[{alias}] (doc: {s.doc_id}@{s.version})"
        else:
            hdr = f"[{alias}] (doc: {s.doc_id}@{s.version}, symbol: {s.symbol_path})"
        blk = f"{hdr}\n{s.text}"
        if max_context_chars is not None and chosen:
            new_chars = cur_chars + 2 + len(blk)
            if new_chars > max_context_chars:
                if (new_chars - max_context_chars) < (max_context_chars - cur_chars):
                    chosen.append(s)
                    aliases.append((alias, s.span_id))
                    blocks.append(blk)
                    cur_chars = new_chars
                break
            cur_chars = new_chars
        else:
            cur_chars = (cur_chars + 2 + len(blk)) if blocks else len(blk)
        chosen.append(s)
        aliases.append((alias, s.span_id))
        blocks.append(blk)

    return WorkingWindow(
        queried_targets=targets,
        exact_hits=tuple(exact_hits),
        near_misses=tuple(dict.fromkeys(near_misses)),
        selected_spans=tuple(chosen),
        formatted_context="\n\n".join(blocks),
        alias_map=tuple(aliases),
    )
