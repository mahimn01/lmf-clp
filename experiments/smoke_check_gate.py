"""15-second live smoke check of amended @1 alias resolution on Qwen3.5-4B-4bit."""

from __future__ import annotations

from lmf_clp.ledger import MergedLedgerView, build_document_ledger, join_document_ledgers, select_working_window
from lmf_clp.mlx_engine import LocalMlxGenerator
from lmf_clp.store import ArtifactRegistry, ArtifactSpec, LmfStore
from lmf_clp.verify import parse_structured_response, verify_and_score
from exp2_stageb_mlx import CLP_SYNTH_SYS_ALLOWED, CLP_SYNTH_SYS_FORCED, build_benchmark


def main() -> None:
    gen = LocalMlxGenerator("mlx-community/Qwen3.5-4B-4bit")
    acl, docs_v1, _, queries, _ = build_benchmark(20261206)
    reg = ArtifactRegistry(
        [ArtifactSpec("clp_ledger", lambda _k, d, v, t: build_document_ledger(d, v, t).to_bytes(), join_document_ledgers, "1")]
    )
    store = LmfStore(acl=acl, registry=reg)
    for d, t in docs_v1.items():
        store.put_document(d, t, precompute=False)

    # Test 1 query from each category
    seen_cats: set[str] = set()
    for q in queries:
        if q.category in seen_cats or q.category == "post_edit":
            continue
        seen_cats.add(q.category)
        res = store.query(q.principal, q.doc_ids, kind="clp_ledger")
        view = MergedLedgerView.from_bytes(res.payload)
        win = select_working_window(view, q.question, max_spans=6)
        out = gen.generate(CLP_SYNTH_SYS_ALLOWED, f"{win.formatted_context}\n\nQuestion: {q.question}", max_tokens=160)
        parsed = parse_structured_response(out.text)
        verdict, _ = verify_and_score(parsed, view, win, mean_logprob=out.mean_logprob)
        print(f"\n--- {q.category} | gold={q.gold_answer} ---")
        print("RAW:", out.text)
        print("VERDICT:", verdict)
        if q.category == "near_miss":
            out_f = gen.generate(CLP_SYNTH_SYS_FORCED, f"{win.formatted_context}\n\nQuestion: {q.question}", max_tokens=160)
            parsed_f = parse_structured_response(out_f.text)
            verdict_f, _ = verify_and_score(parsed_f, view, win, mean_logprob=out_f.mean_logprob)
            print("FORCED RAW:", out_f.text)
            print("FORCED VERDICT (should be passed=False):", verdict_f)


if __name__ == "__main__":
    main()
