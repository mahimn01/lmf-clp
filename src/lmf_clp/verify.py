"""Deterministic compositional quote-and-expression verification gate."""

from __future__ import annotations

import ast
import itertools
import json
import re
from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, InvalidOperation
from typing import Sequence

from .ledger import AddressedSpan, MergedLedgerView, WorkingWindow, normalize_ws

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![A-Za-z0-9_.])")
_TRIM_ELLIPSIS_RE = re.compile(r"^(?:\.{2,}|…)+\s*|\s*(?:\.{2,}|…)+$")


def canonical_decimal(token: str) -> Decimal:
    clean = token.replace(",", "").replace("_", "")
    ctx = Context(prec=max(28, len(clean) + 4), Emax=MAX_EMAX, Emin=MIN_EMIN)
    return Decimal(clean).normalize(ctx)


def extract_numbers(text: str) -> list[Decimal]:
    out: list[Decimal] = []
    for m in _NUMBER_RE.finditer(text):
        try:
            out.append(canonical_decimal(m.group(1)))
        except (InvalidOperation, ValueError):
            continue
    return out


def safe_eval_decimal_expr(
    expr_text: str,
    allowed_literals: set[Decimal],
) -> tuple[bool, Decimal | bool | None]:
    """Safely evaluate an arithmetic or single comparison expression over quoted Decimal literals."""
    expr_clean = expr_text.strip()
    if not expr_clean or len(expr_clean) > 160:
        return False, None
    try:
        tree = ast.parse(expr_clean, mode="eval")
    except SyntaxError:
        return False, None

    def _eval_num(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = canonical_decimal(str(node.value))
            if val not in allowed_literals:
                raise ValueError(f"unquoted_literal:{val}")
            return val
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            inner = _eval_num(node.operand)
            return inner if isinstance(node.op, ast.UAdd) else (-inner).normalize()
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left = _eval_num(node.left)
            right = _eval_num(node.right)
            if isinstance(node.op, ast.Add):
                return (left + right).normalize()
            if isinstance(node.op, ast.Sub):
                return (left - right).normalize()
            if isinstance(node.op, ast.Mult):
                return (left * right).normalize()
            if right == 0:
                raise ZeroDivisionError
            return (left / right).normalize()
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "abs"
            and len(node.args) == 1
            and not node.keywords
        ):
            return abs(_eval_num(node.args[0])).normalize()
        raise ValueError("unsupported_ast_node")

    try:
        body = tree.body
        if isinstance(body, ast.Compare) and len(body.ops) == 1 and len(body.comparators) == 1:
            lhs = _eval_num(body.left)
            rhs = _eval_num(body.comparators[0])
            op = body.ops[0]
            if isinstance(op, ast.Gt):
                return True, lhs > rhs
            if isinstance(op, ast.GtE):
                return True, lhs >= rhs
            if isinstance(op, ast.Lt):
                return True, lhs < rhs
            if isinstance(op, ast.LtE):
                return True, lhs <= rhs
            if isinstance(op, ast.Eq):
                return True, lhs == rhs
            if isinstance(op, ast.NotEq):
                return True, lhs != rhs
            return False, None
        return True, _eval_num(body)
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return False, None


@dataclass(frozen=True)
class CitationItem:
    span_id: str
    target: str
    quote: str
    value: str | None = None


@dataclass(frozen=True)
class ParsedModelAnswer:
    status: str  # "ANSWER" or "UNANSWERABLE"
    answer: str
    op: str  # "lookup", "arith", "diff", "sum", "gt", "lt", "eq"
    citations: tuple[CitationItem, ...]
    raw_text: str
    expr: str = ""


@dataclass(frozen=True)
class GateVerdict:
    passed: bool
    reason: str
    witnessed_spans: tuple[str, ...] = ()
    detail: str = ""


def parse_structured_response(raw_text: str) -> ParsedModelAnswer:
    """Parse JSON block from model response; fall back conservatively if malformed."""
    text = raw_text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            obj = json.loads(snippet)
            status = str(obj.get("status", "ANSWER")).upper().strip()
            ans = str(obj.get("answer", "")).strip()
            if status == "UNANSWERABLE" or ans.upper() in {"UNANSWERABLE", "INSUFFICIENT INFORMATION", "INSUFFICIENT INFORMATION."}:
                return ParsedModelAnswer("UNANSWERABLE", "UNANSWERABLE", "lookup", (), raw_text)
            op = str(obj.get("op", "lookup")).lower().strip()
            expr = str(obj.get("expr", "") or "").strip()
            cits = []
            for c in obj.get("citations", []) or []:
                if isinstance(c, dict):
                    cits.append(
                        CitationItem(
                            span_id=str(c.get("span_id", "")).strip(),
                            target=str(c.get("target", "")).strip().strip("`"),
                            quote=str(c.get("quote", "")).strip(),
                            value=str(c["value"]).strip() if c.get("value") is not None else None,
                        )
                    )
            return ParsedModelAnswer("ANSWER", ans, op, tuple(cits), raw_text, expr=expr)
        except Exception:
            pass
    up = text.upper()
    if "UNANSWERABLE" in up or "INSUFFICIENT INFORMATION" in up:
        return ParsedModelAnswer("UNANSWERABLE", "UNANSWERABLE", "lookup", (), raw_text)
    return ParsedModelAnswer("ANSWER", text.splitlines()[0][:200] if text else "", "lookup", (), raw_text)


def verify_compositional_answer(
    parsed: ParsedModelAnswer,
    view: MergedLedgerView,
    window: WorkingWindow,
) -> GateVerdict:
    """Deterministic verbatim-quote and arbitrary multi-operand Decimal verification gate."""
    if parsed.status == "UNANSWERABLE":
        if window.queried_targets and len(window.exact_hits) == len(window.queried_targets):
            return GateVerdict(False, "premature_abstention_with_exact_target")
        return GateVerdict(True, "verified_abstention")

    if not parsed.answer:
        return GateVerdict(False, "empty_answer")

    span_map: dict[str, AddressedSpan] = {s.span_id: s for s in view.spans}
    superseded = set(view.superseded_span_ids)

    if not parsed.citations:
        return GateVerdict(False, "no_citations")

    passing_cits: list[tuple[CitationItem, AddressedSpan, str]] = []
    operand_decimals: list[Decimal] = []

    for cit in parsed.citations:
        resolved_id = window.resolve_span_id(cit.span_id)
        sp = span_map.get(resolved_id)
        if sp is None:
            return GateVerdict(False, "unknown_or_unentitled_span", detail=cit.span_id)
        if resolved_id in superseded:
            return GateVerdict(False, "stale_superseded", detail=resolved_id)
        norm_span = normalize_ws(sp.text)
        trimmed_q = _TRIM_ELLIPSIS_RE.sub("", cit.quote.strip()).strip().strip('"')
        norm_quote = normalize_ws(trimmed_q)
        min_len = min(8, len(norm_span))
        if len(norm_quote) < min_len or norm_quote not in norm_span:
            return GateVerdict(False, "quote_not_verbatim_in_span", detail=cit.span_id)
        passing_cits.append((cit, sp, norm_quote))
        if cit.value is not None and str(cit.value).strip():
            nums = extract_numbers(str(cit.value))
            quote_nums_here = set(extract_numbers(norm_quote))
            for n in nums:
                if n not in quote_nums_here:
                    return GateVerdict(False, "operand_not_in_quote", detail=str(n))
                operand_decimals.append(n)
        else:
            operand_decimals.extend(extract_numbers(norm_quote))

    # If the question explicitly enclosed target identifiers in backticks, require each to be witnessed
    for q_target in window.queried_targets:
        q_leaf = q_target.rsplit(".", 1)[-1]
        witnessed = False
        for _cit, sp, norm_quote in passing_cits:
            if (
                sp.symbol_path == q_target
                or sp.symbol_path.endswith("." + q_target)
                or ("." not in q_target and sp.symbol_path.rsplit(".", 1)[-1] == q_leaf)
            ):
                witnessed = True
                break
            if re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(q_leaf)}(?![A-Za-z0-9_.-])", norm_quote):
                witnessed = True
                break
        if not witnessed:
            return GateVerdict(False, "target_not_witnessed", detail=q_target)

    ans_nums = extract_numbers(parsed.answer)
    all_quote_text = " ".join(nq for _, _, nq in passing_cits)
    quoted_nums = set(extract_numbers(all_quote_text))

    derived_allowed: set[Decimal] = set(quoted_nums)
    expr_bool_result: bool | None = None
    has_digit_expr = bool(parsed.expr and re.search(r"\d", parsed.expr))
    needs_derivation = any(n not in quoted_nums for n in ans_nums) or (
        parsed.answer.strip().lower().rstrip(".") in {"yes", "no"} and parsed.op in {"gt", "lt", "eq"}
    )
    if has_digit_expr:
        ok_expr, val_expr = safe_eval_decimal_expr(parsed.expr, quoted_nums)
        if not ok_expr:
            if needs_derivation or any(
                n not in quoted_nums for n in extract_numbers(parsed.expr)
            ):
                return GateVerdict(False, "invalid_or_unquoted_expr", detail=parsed.expr)
        elif isinstance(val_expr, bool):
            expr_bool_result = val_expr
        elif isinstance(val_expr, Decimal):
            derived_allowed.add(val_expr.normalize())
            derived_allowed.add(abs(val_expr).normalize())

    # Also include exact signed combinations (+/-) over up to the first 4 distinct quoted operands (runs alongside explicit expr)
    uniq_ops = list(dict.fromkeys(operand_decimals))[:4]
    for r in range(2, len(uniq_ops) + 1):
        for comb in itertools.combinations(uniq_ops, r):
            for signs in itertools.product((1, -1), repeat=r):
                val = sum((Decimal(sgn) * x for sgn, x in zip(signs, comb)), Decimal(0)).normalize()
                derived_allowed.add(val)
                derived_allowed.add(abs(val).normalize())

    for n in ans_nums:
        if n not in derived_allowed:
            return GateVerdict(False, "value_not_witnessed_or_derived", detail=str(n))

    ans_low = parsed.answer.strip().lower().rstrip(".")
    if not ans_nums and ans_low not in {"yes", "no", "true", "false"}:
        tokens = [
            t
            for t in re.findall(r"[A-Za-z0-9_.-]{2,}", parsed.answer)
            if t.lower() not in {"the", "and", "for", "with", "from"}
        ]
        if tokens and not any(
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])", all_quote_text, re.IGNORECASE)
            for tok in tokens
        ):
            return GateVerdict(False, "answer_token_not_in_quotes", detail=parsed.answer)

    if ans_low in {"yes", "no"}:
        stated = ans_low == "yes"
        if expr_bool_result is not None:
            if expr_bool_result != stated:
                return GateVerdict(False, "boolean_expr_contradicts_answer", detail=parsed.expr)
        elif len(operand_decimals) >= 2 and parsed.op in {"gt", "lt", "eq"}:
            a, b = operand_decimals[0], operand_decimals[1]
            expected = {"gt": a > b, "lt": a < b, "eq": a == b}[parsed.op]
            if expected != stated:
                return GateVerdict(False, "boolean_derivation_contradicts_operands", detail=f"{a} {parsed.op} {b}")

    return GateVerdict(
        True,
        "verified",
        witnessed_spans=tuple(dict.fromkeys(sp.span_id for _, sp, _ in passing_cits)),
    )


@dataclass(frozen=True)
class UncertaintySignals:
    target_exact_ratio: float
    near_miss_flag: float
    span_count: float
    mean_token_logprob: float
    gate_passed: float
    repaired_flag: float

    def as_vector(self) -> list[float]:
        return [
            self.target_exact_ratio,
            self.near_miss_flag,
            self.span_count,
            self.mean_token_logprob,
            self.gate_passed,
            self.repaired_flag,
        ]


def verify_and_score(
    parsed: ParsedModelAnswer,
    view: MergedLedgerView,
    window: WorkingWindow,
    mean_logprob: float = -0.2,
    repaired: bool = False,
) -> tuple[GateVerdict, UncertaintySignals]:
    verdict = verify_compositional_answer(parsed, view, window)
    n_t = len(window.queried_targets)
    exact_ratio = (len(window.exact_hits) / n_t) if n_t > 0 else 1.0
    sigs = UncertaintySignals(
        target_exact_ratio=exact_ratio,
        near_miss_flag=1.0 if window.near_misses else 0.0,
        span_count=float(len(window.selected_spans)),
        mean_token_logprob=float(mean_logprob),
        gate_passed=1.0 if verdict.passed else 0.0,
        repaired_flag=1.0 if repaired else 0.0,
    )
    return verdict, sigs


def compute_ece_aurc(probs: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> dict[str, float]:
    """Expected Calibration Error (ECE) and Area Under the Risk-Coverage Curve (AURC)."""
    import numpy as np

    p = np.asarray(probs, dtype=float)
    y = np.asarray(correct, dtype=float)
    n = len(p)
    if n == 0:
        return {"ece": 0.0, "aurc": 0.0}

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y[mask].mean() - p[mask].mean()))

    order = np.argsort(-p)
    y_sorted = y[order]
    cum_errors = np.cumsum(1.0 - y_sorted)
    ks = np.arange(1, n + 1, dtype=float)
    risks = cum_errors / ks
    aurc = float(np.mean(risks))
    return {"ece": round(float(ece), 4), "aurc": round(aurc, 4)}
