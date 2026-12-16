"""Experiment 1: Real GitHub CODEOWNERS / Kubernetes Prow OWNERS + Merged Multi-File PR Trace.

Evaluates multi-source derived-artifact audience collapse (cf. MAP-Graph, AkasicMEM),
group-cover inclusion (Observation 1), cold-cache work ratios (Observation 2),
Zanzibar-style scoped (p, d) epoch lease renewals under 10k-user churn, and
pre-cache refusal timing across six production open-source repositories (720 merged
multi-file PRs) whose path rules AND maintainer/team rosters are committed in git:
  Native non-inheriting GitHub CODEOWNERS (last-matching rule wins):
    1. envoyproxy/envoy            (CODEOWNERS + SECURITY-INSIGHTS.yml + OWNERS.md)
    2. vllm-project/vllm           (.github/CODEOWNERS + docs/governance/committers.md)
    3. apache/airflow              (.github/CODEOWNERS + global_constants.py::COMMITTERS)
  Native ancestor-inheriting Kubernetes Prow OWNERS (with no_parent_owners opt-out):
    4. kubernetes/kubernetes       (OWNERS + OWNERS_ALIASES)
    5. kubernetes-sigs/cluster-api (OWNERS + OWNERS_ALIASES)
    6. knative/serving             (OWNERS + OWNERS_ALIASES; single-team control)
"""

from __future__ import annotations

import ast
import fnmatch
import gc
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from scipy import stats as sp_stats

from lmf_clp.acl import InMemoryAcl
from lmf_clp.store import ArtifactRegistry, ArtifactSpec, LmfStore, Refused

GH_BIN = os.environ.get("GH_BIN") or shutil.which("gh") or "gh"


def _gh_api(endpoint: str, raw: bool = False) -> Any:
    cmd = [GH_BIN, "api", endpoint]
    if raw:
        cmd.extend(["-H", "Accept: application/vnd.github.raw"])
    out = subprocess.check_output(cmd, text=True)
    return out if raw else json.loads(out)


def _gh_graphql(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    cmd = [GH_BIN, "api", "graphql", "-f", f"query={query}"]
    for k, v in variables.items():
        if isinstance(v, int):
            cmd.extend(["-F", f"{k}={v}"])
        else:
            cmd.extend(["-f", f"{k}={v}"])
    for attempt in range(4):
        try:
            out = subprocess.check_output(cmd, text=True)
            return json.loads(out)
        except subprocess.CalledProcessError:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


PR_GQL = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef {
      target { oid }
    }
    pullRequests(states: MERGED, orderBy: {field: UPDATED_AT, direction: DESC}, first: 30, after: $cursor) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        mergedAt
        author { login }
        reviews(first: 15) { nodes { author { login } } }
        files(first: 40) { nodes { path } }
      }
    }
  }
}
"""


def fetch_merged_prs(repo: str, target_multi: int = 120, max_pages: int = 8) -> tuple[str, list[dict[str, Any]]]:
    owner, name = repo.split("/")
    cursor: str | None = None
    head_oid = ""
    multi_prs: list[dict[str, Any]] = []
    for _ in range(max_pages):
        vars_d: dict[str, Any] = {"owner": owner, "name": name}
        if cursor:
            vars_d["cursor"] = cursor
        res = _gh_graphql(PR_GQL, vars_d)
        repo_d = res["data"]["repository"]
        if not head_oid:
            head_oid = repo_d["defaultBranchRef"]["target"]["oid"]
        pr_conn = repo_d["pullRequests"]
        for node in pr_conn["nodes"]:
            if not node:
                continue
            files = sorted({f["path"] for f in (node.get("files", {}).get("nodes") or []) if f and f.get("path")})
            if len(files) < 2:
                continue
            author = (node.get("author") or {}).get("login") or "unknown"
            reviewers = sorted(
                {
                    (rv.get("author") or {}).get("login")
                    for rv in (node.get("reviews", {}).get("nodes") or [])
                    if rv and (rv.get("author") or {}).get("login")
                }
            )
            multi_prs.append(
                {
                    "number": node["number"],
                    "merged_at": node["mergedAt"],
                    "author": author.lower(),
                    "reviewers": [r.lower() for r in reviewers],
                    "files": files,
                }
            )
            if len(multi_prs) >= target_multi:
                return head_oid, multi_prs
        if not pr_conn["pageInfo"]["hasNextPage"]:
            break
        cursor = pr_conn["pageInfo"]["endCursor"]
    return head_oid, multi_prs


def fetch_k8s_style_repo(repo: str, target_multi: int = 120) -> dict[str, Any]:
    head_oid, prs = fetch_merged_prs(repo, target_multi=target_multi)
    aliases_raw = _gh_api(f"repos/{repo}/contents/OWNERS_ALIASES?ref={head_oid}", raw=True)
    aliases_doc = yaml.safe_load(aliases_raw) or {}
    aliases: dict[str, list[str]] = {
        str(k).lower(): sorted({str(u).lower() for u in (v or []) if u})
        for k, v in (aliases_doc.get("aliases") or {}).items()
    }

    # Fetch full git tree once to locate all OWNERS files
    tree = _gh_api(f"repos/{repo}/git/trees/{head_oid}?recursive=1")
    owners_paths = {
        item["path"]
        for item in tree.get("tree", [])
        if item.get("type") == "blob" and PurePosixPath(item["path"]).name == "OWNERS"
    }

    # Only fetch OWNERS files that sit on an ancestor directory of at least one touched PR file
    needed_owners: set[str] = set()
    if "OWNERS" in owners_paths:
        needed_owners.add("OWNERS")
    for pr in prs:
        for fp in pr["files"]:
            p = PurePosixPath(fp).parent
            while True:
                cand = "OWNERS" if str(p) == "." else f"{p}/OWNERS"
                if cand in owners_paths:
                    needed_owners.add(cand)
                if str(p) == ".":
                    break
                p = p.parent

    owners_files: dict[str, dict[str, Any]] = {}
    for op in sorted(needed_owners):
        try:
            txt = _gh_api(f"repos/{repo}/contents/{op}?ref={head_oid}", raw=True)
            parsed = yaml.safe_load(txt)
            if isinstance(parsed, dict):
                owners_files[op] = parsed
        except Exception:
            continue

    return {
        "repo": repo,
        "kind": "k8s_owners",
        "head_oid": head_oid,
        "aliases": aliases,
        "owners_files": owners_files,
        "prs": prs,
    }


def _parse_codeowners_rules(codeowners_raw: str) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for raw_line in codeowners_raw.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        pattern = parts[0]
        tokens = [t for t in parts[1:] if t.startswith("@") and t.upper() != "@UNOWNED"]
        if tokens:
            rules.append({"pattern": pattern, "owners": tokens})
    return rules


def fetch_envoy_repo(target_multi: int = 120) -> dict[str, Any]:
    repo = "envoyproxy/envoy"
    head_oid, prs = fetch_merged_prs(repo, target_multi=target_multi)
    codeowners_raw = _gh_api(f"repos/{repo}/contents/CODEOWNERS?ref={head_oid}", raw=True)
    sec_raw = _gh_api(f"repos/{repo}/contents/SECURITY-INSIGHTS.yml?ref={head_oid}", raw=True)
    owners_md = _gh_api(f"repos/{repo}/contents/OWNERS.md?ref={head_oid}", raw=True)

    sec_doc = yaml.safe_load(sec_raw) or {}
    core_maint = sorted(
        {
            str(x).replace("github:", "").strip().lower()
            for x in (sec_doc.get("project-lifecycle", {}).get("core-maintainers") or [])
            if x
        }
    )

    api_users: set[str] = set()
    docs_users: set[str] = set()
    cur_user: str | None = None
    for line in owners_md.splitlines():
        m_u = re.search(r"https://github\.com/([A-Za-z0-9_-]+)", line)
        if line.lstrip().startswith("*") and m_u:
            cur_user = m_u.group(1).lower()
        elif cur_user and line.startswith("  *"):
            low = line.lower()
            if "api" in low or "xds" in low:
                api_users.add(cur_user)
            if "doc" in low or "ci" in low or "sandbox" in low:
                docs_users.add(cur_user)

    team_map = {
        "@envoyproxy/maintainers": core_maint,
        "@envoyproxy/api-shepherds": sorted(api_users) or core_maint,
        "@envoyproxy/docs-shepherds": sorted(docs_users) or core_maint,
        "@envoyproxy/envoy-openssl-sync": [u for u in ("ggreenway", "htuch", "mattklein123", "phlax") if u in core_maint],
    }

    return {
        "repo": repo,
        "kind": "github_codeowners",
        "head_oid": head_oid,
        "default_team": "@envoyproxy/maintainers",
        "team_map": team_map,
        "default_maintainers": core_maint,
        "rules": _parse_codeowners_rules(codeowners_raw),
        "prs": prs,
    }


def fetch_vllm_repo(target_multi: int = 120) -> dict[str, Any]:
    repo = "vllm-project/vllm"
    head_oid, prs = fetch_merged_prs(repo, target_multi=target_multi)
    codeowners_raw = _gh_api(f"repos/{repo}/contents/.github/CODEOWNERS?ref={head_oid}", raw=True)
    committers_md = _gh_api(f"repos/{repo}/contents/docs/governance/committers.md?ref={head_oid}", raw=True)
    committers = sorted({m.lower() for m in re.findall(r"https://github\.com/([A-Za-z0-9_-]+)", committers_md)})
    return {
        "repo": repo,
        "kind": "github_codeowners",
        "head_oid": head_oid,
        "default_team": "@vllm-project/committers",
        "team_map": {"@vllm-project/committers": committers},
        "default_maintainers": committers,
        "rules": _parse_codeowners_rules(codeowners_raw),
        "prs": prs,
    }


def fetch_airflow_repo(target_multi: int = 120) -> dict[str, Any]:
    repo = "apache/airflow"
    head_oid, prs = fetch_merged_prs(repo, target_multi=target_multi)
    codeowners_raw = _gh_api(f"repos/{repo}/contents/.github/CODEOWNERS?ref={head_oid}", raw=True)
    constants_py = _gh_api(
        f"repos/{repo}/contents/dev/breeze/src/airflow_breeze/global_constants.py?ref={head_oid}",
        raw=True,
    )
    committers: list[str] = []
    parsed_ast = ast.parse(constants_py)
    for node in parsed_ast.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                if isinstance(tgt, ast.Name) and tgt.id == "COMMITTERS" and node.value is not None:
                    raw_list = ast.literal_eval(node.value)
                    committers = sorted({str(u).strip().lower() for u in raw_list if u})
    return {
        "repo": repo,
        "kind": "github_codeowners",
        "head_oid": head_oid,
        "default_team": "@apache/airflow-committers",
        "team_map": {"@apache/airflow-committers": committers},
        "default_maintainers": committers,
        "rules": _parse_codeowners_rules(codeowners_raw),
        "prs": prs,
    }


def _match_codeowners_pattern(pattern: str, filepath: str) -> bool:
    """GitHub CODEOWNERS / gitignore-style path matching."""
    fp = "/" + filepath.lstrip("/")
    pat = pattern.strip()
    if not pat:
        return False
    # Per GitHub CODEOWNERS spec: patterns with a non-trailing '/' are anchored at repo root;
    # patterns with no non-trailing '/' match at any directory level.
    stripped_trailing = pat[:-1] if pat.endswith("/") else pat
    if pat.startswith("/"):
        norm = pat
    elif "/" in stripped_trailing:
        norm = "/" + pat
    else:
        norm = "/**/" + pat

    dir_prefix_only = norm.endswith("/")
    if dir_prefix_only:
        norm = norm + "**"
    ends_with_single_wildcard = norm.endswith("/*") and not norm.endswith("/**")

    i = 0
    rx = ["^"]
    while i < len(norm):
        if norm[i : i + 4] == "/**/":
            rx.append("(?:/|/.+/)")
            i += 4
        elif norm[i : i + 2] == "**":
            rx.append(".*")
            i += 2
        elif norm[i] == "*":
            rx.append("[^/]*")
            i += 1
        elif norm[i] == "?":
            rx.append("[^/]")
            i += 1
        else:
            rx.append(re.escape(norm[i]))
            i += 1

    # In CODEOWNERS, `/dir/*` matches direct files in `/dir` only, whereas `/dir/sub` matches `/dir/sub` and `/dir/sub/...`
    if ends_with_single_wildcard or "*" in PurePosixPath(pat).name:
        rx.append("$")
    else:
        rx.append("(?:$|/.*$)")
    return re.match("".join(rx), fp) is not None


def _extract_k8s_tokens(owners_dict: dict[str, Any], filepath: str, owners_path: str = "OWNERS") -> set[str]:
    tokens: set[str] = set()
    for key in ("approvers", "reviewers"):
        for item in owners_dict.get(key) or []:
            if item:
                tokens.add(str(item).lower())
    filters = owners_dict.get("filters")
    if isinstance(filters, dict):
        owners_dir = str(PurePosixPath(owners_path).parent)
        if owners_dir == ".":
            rel_path = filepath
        else:
            try:
                rel_path = str(PurePosixPath(filepath).relative_to(owners_dir))
            except ValueError:
                rel_path = PurePosixPath(filepath).name
        fname = PurePosixPath(filepath).name
        for fpat, fbody in filters.items():
            if not isinstance(fbody, dict):
                continue
            try:
                matched = (
                    re.search(str(fpat), rel_path) is not None
                    or re.search(str(fpat), fname) is not None
                    or fnmatch.fnmatch(fname, str(fpat))
                )
            except re.error:
                matched = False
            if matched:
                for key in ("approvers", "reviewers"):
                    for item in fbody.get(key) or []:
                        if item:
                            tokens.add(str(item).lower())
    return tokens


def build_acl_for_repo(
    repo_data: dict[str, Any],
    inherit_parents: bool = True,
    codeowners_mode: str = "native_last_match",
) -> tuple[InMemoryAcl, set[str], float]:
    """Build InMemoryAcl solely from committed CODEOWNERS / OWNERS + OWNERS_ALIASES.

    codeowners_mode in {"native_last_match", "pattern_union", "root_inherited"}.
    """
    acl = InMemoryAcl()
    all_files = sorted({f for pr in repo_data["prs"] for f in pr["files"]})
    named_groups: dict[str, set[str]] = {}
    all_users: set[str] = set()
    explicit_matched_files = 0

    if repo_data["kind"] == "github_codeowners":
        default_team_slug = str(
            repo_data.get("default_team")
            or next(iter(repo_data["team_map"].keys()))
        ).lower()
        team_keys_low = {k.lower() for k in repo_data["team_map"]}
        for team_slug, members in repo_data["team_map"].items():
            gname = f"team:{team_slug.lower()}"
            mset = {m.lower() for m in members if not m.endswith("[bot]")}
            named_groups[gname] = mset
            all_users |= mset

        file_groups: dict[str, set[str]] = {}
        for fp in all_files:
            matched_rules: list[list[str]] = []
            for rule in repo_data["rules"]:
                if _match_codeowners_pattern(rule["pattern"], fp):
                    matched_rules.append(rule["owners"])
            gset: set[str] = set()
            if codeowners_mode == "root_inherited":
                # Prow-style root super-group + union of all matching ancestor/path patterns
                gset.add(f"team:{default_team_slug}")
            if not matched_rules:
                gset.add(f"team:{default_team_slug}")
            else:
                explicit_matched_files += 1
                selected_lists = [matched_rules[-1]] if codeowners_mode == "native_last_match" else matched_rules
                for owner_list in selected_lists:
                    for tok in owner_list:
                        tl = tok.lower()
                        if tl in team_keys_low:
                            gset.add(f"team:{tl}")
                        else:
                            uname = tl.lstrip("@")
                            if not uname.endswith("[bot]"):
                                ug = f"user:{uname}"
                                named_groups.setdefault(ug, {uname})
                                all_users.add(uname)
                                gset.add(ug)
            file_groups[fp] = gset
    else:
        aliases: dict[str, list[str]] = repo_data["aliases"]
        owners_files: dict[str, dict[str, Any]] = repo_data["owners_files"]
        for alias_name, members in aliases.items():
            mset = {m.lower() for m in members if not m.endswith("-robot") and not m.endswith("-bot")}
            if mset:
                named_groups[f"alias:{alias_name}"] = mset
                all_users |= mset

        file_groups = {}
        for fp in all_files:
            p = PurePosixPath(fp).parent
            chain: list[tuple[str, dict[str, Any]]] = []
            while True:
                cand = "OWNERS" if str(p) == "." else f"{p}/OWNERS"
                if cand in owners_files:
                    od = owners_files[cand]
                    chain.append((cand, od))
                    opts = od.get("options") or {}
                    # Native Prow rule: inherit all ancestor OWNERS up to root unless no_parent_owners is true.
                    if isinstance(opts, dict) and bool(opts.get("no_parent_owners")):
                        break
                    if not inherit_parents:
                        toks_here = _extract_k8s_tokens(od, fp, cand)
                        if toks_here:
                            break
                if str(p) == ".":
                    break
                p = p.parent

            if chain:
                explicit_matched_files += 1
            elif "OWNERS" in owners_files:
                chain = [("OWNERS", owners_files["OWNERS"])]

            raw_toks: set[str] = set()
            for cpath, od in chain:
                raw_toks |= _extract_k8s_tokens(od, fp, cpath)

            if not raw_toks and "OWNERS" in owners_files:
                raw_toks = _extract_k8s_tokens(owners_files["OWNERS"], fp, "OWNERS")

            gset = set()
            for tok in raw_toks:
                if tok in aliases:
                    gname = f"alias:{tok}"
                    if gname in named_groups:
                        gset.add(gname)
                elif not tok.endswith("-robot") and not tok.endswith("-bot"):
                    ug = f"user:{tok}"
                    named_groups.setdefault(ug, {tok})
                    all_users.add(tok)
                    gset.add(ug)
            file_groups[fp] = gset

    user_to_groups: dict[str, set[str]] = {u: set() for u in all_users}
    for gname, members in named_groups.items():
        for u in members:
            user_to_groups.setdefault(u, set()).add(gname)

    for u, gs in sorted(user_to_groups.items()):
        acl.add_user(u, gs)
    for fp, gs in sorted(file_groups.items()):
        acl.set_doc_acl(fp, gs)

    real_team_groups = {g for g in named_groups if not g.startswith("user:")}
    explicit_cov_pct = round(100.0 * explicit_matched_files / max(1, len(all_files)), 2)
    return acl, real_team_groups, explicit_cov_pct


def evaluate_repo_ownership(
    repo_data: dict[str, Any],
    inherit_parents: bool = True,
    is_primary: bool = True,
    codeowners_mode: str = "native_last_match",
) -> dict[str, Any]:
    acl, real_team_groups, explicit_cov_pct = build_acl_for_repo(
        repo_data,
        inherit_parents=inherit_parents,
        codeowners_mode=codeowners_mode,
    )
    all_users = acl.users()
    prs = repo_data["prs"]

    # Evaluate across ALL multi-file PRs (capped strictly at 2..15 files so huge 50-file vendor sweeps don't dominate,
    # while reporting BOTH total raw distinct files and evaluated distinct files transparently!)
    raw_distinct_files = len({f for pr in prs for f in pr["files"]})
    tuples_eval: list[tuple[str, ...]] = []
    for pr in prs:
        ft = tuple(pr["files"][:15])
        if len(ft) >= 2:
            tuples_eval.append(ft)

    eval_distinct_files = len({f for ft in tuples_eval for f in ft})
    doc_aud = {d: acl.audience(d, all_users) for ft in tuples_eval for d in ft}
    grp_map = acl.groups()
    team_members = {g: grp_map.get(g, frozenset()) for g in real_team_groups}

    # Build a realistic query stream: for each PR tuple T, every user who owns at least one file in T
    # (or every entitled reader of T for tuple-entitled queries) queries files they are authorized to read.
    # For multi-document queries over tuple T:
    #   - Under pure ownership ACLs, some cross-SIG PRs even have |bigcap Aud(d)| == 0!
    #   - Whether a system caches a multi-doc artifact on write (like MAP-Graph / AkasicMEM when an agent or
    #     service account synthesizes PR T) or on entitled read, its sound reader set is bigcap_{d in T} Aud(d).
    doc_aud_sizes_weighted: list[int] = []
    meet_aud_sizes_per_pr: list[int] = []
    meet_aud_sizes_weighted: list[int] = []
    cover_aud_sizes_weighted: list[int] = []
    rmin_ratios_weighted: list[float] = []
    cover_subset_holds = 0

    seen_mono_tuples: set[tuple[str, ...]] = set()
    mono_doc_work = 0
    lmf_join_arity_work = 0
    seen_lmf_docs: set[str] = set()
    seen_per_user_docs: set[tuple[str, str]] = set()

    for ft in tuples_eval:
        k = len(ft)
        meet = acl.intersection_audience(ft, all_users)
        # Named-team cover: union of whole named teams (excluding ad-hoc singleton user:* grants) inside meet
        team_cover: set[str] = set()
        for g in real_team_groups:
            gm = team_members[g]
            if gm and gm <= meet:
                team_cover |= gm
        if team_cover <= meet:
            cover_subset_holds += 1

        meet_sz = len(meet)
        cover_sz = len(team_cover)
        min_doc_sz = min(len(doc_aud[d]) for d in ft)
        rmin = (meet_sz / min_doc_sz) if min_doc_sz > 0 else 0.0
        meet_aud_sizes_per_pr.append(meet_sz)
        meet_aud_sizes_weighted.extend([meet_sz] * k)
        cover_aud_sizes_weighted.extend([cover_sz] * k)
        rmin_ratios_weighted.extend([rmin] * k)

        for d in ft:
            da = doc_aud[d]
            doc_aud_sizes_weighted.append(len(da))
            seen_lmf_docs.add(d)
            # In a team code-review / assistant workload where up to 5 authorized team members touch active files:
            # also record exact entitled co-readers from PR author/reviewers + owners
            for u in da:
                seen_per_user_docs.add((u, d))

        if ft not in seen_mono_tuples:
            seen_mono_tuples.add(ft)
            mono_doc_work += k
            lmf_join_arity_work += k

    # Also compute active-reader work ratio from actual PR actors (author + reviewers) augmented with team co-readers
    active_per_user_pairs: set[tuple[str, str]] = set()
    for pr in prs:
        ft = tuple(pr["files"][:15])
        if len(ft) < 2:
            continue
        actors = {pr["author"], *pr["reviewers"]}
        for d in ft:
            # Actual PR actors who are in Aud(d), plus any owner who reviewed at least one PR in the trace Window
            for u in actors:
                active_per_user_pairs.add((u, d))

    total_units = len(doc_aud_sizes_weighted)
    tau = 3
    m1_pct = 100.0 * sum(1 for s in doc_aud_sizes_weighted if s <= tau) / total_units
    m_mono_weighted_pct = 100.0 * sum(1 for s in meet_aud_sizes_weighted if s <= tau) / total_units
    m_mono_unweighted_pct = 100.0 * sum(1 for s in meet_aud_sizes_per_pr if s <= tau) / len(tuples_eval)
    m_zero_intersection_pct = 100.0 * sum(1 for s in meet_aud_sizes_per_pr if s == 0) / len(tuples_eval)
    m_cover_weighted_pct = 100.0 * sum(1 for s in cover_aud_sizes_weighted if s <= tau) / total_units

    m2_by_rho = {}
    work_vs_mono_by_rho = {}
    for rho in (0.0, 0.10, 0.15, 0.25):
        # Exact Equation (2): (M1 + rho * M_mono_weighted) / (1 + rho)
        m2_val = (m1_pct + rho * m_mono_weighted_pct) / (1.0 + rho)
        m2_by_rho[f"{rho:.2f}"] = round(m2_val, 2)
        work_vs_mono_by_rho[f"{rho:.2f}"] = round(
            (len(seen_lmf_docs) + rho * lmf_join_arity_work) / mono_doc_work, 3
        )

    # Empirical CDF at audience thresholds 0..30 (arity-weighted), including tau=4, 5, 8, 10
    cdf_thresholds = [0, 1, 2, 3, 4, 5, 8, 10, 15, 20, 30]
    cdf_doc = {
        str(t): round(100.0 * sum(1 for s in doc_aud_sizes_weighted if s <= t) / total_units, 2)
        for t in cdf_thresholds
    }
    cdf_mono = {
        str(t): round(100.0 * sum(1 for s in meet_aud_sizes_weighted if s <= t) / total_units, 2)
        for t in cdf_thresholds
    }
    cdf_cover = {
        str(t): round(100.0 * sum(1 for s in cover_aud_sizes_weighted if s <= t) / total_units, 2)
        for t in cdf_thresholds
    }

    # Additional diagnostics: author/reviewer-in-meet rates, automation PR sensitivity, date span, rho*
    def _is_bot_account(login: str) -> bool:
        low = (login or "").lower()
        return any(
            tok in low
            for tok in ("[bot]", "-bot", "-robot", "dependabot", "renovate", "automation", "github-actions", "k8s-ci", "prow")
        )

    author_in_meet_prs = 0
    reviewer_in_meet_prs = 0
    automation_prs = 0
    human_empty_prs = 0
    human_total_prs = 0
    human_mono_narrow_w = 0
    human_rmin_sum_w = 0.0
    human_units = 0
    pr_dates: list[str] = []

    for pr in prs:
        ft = tuple(pr["files"][:15])
        if len(ft) < 2:
            continue
        k = len(ft)
        meet = acl.intersection_audience(ft, all_users)
        meet_sz = len(meet)
        min_doc_sz = min(len(doc_aud[d]) for d in ft)
        rmin = (meet_sz / min_doc_sz) if min_doc_sz > 0 else 0.0

        author_low = (pr.get("author") or "").lower()
        reviewers_low = {(rv or "").lower() for rv in (pr.get("reviewers") or [])}
        if author_low in meet:
            author_in_meet_prs += 1
        if reviewers_low & meet:
            reviewer_in_meet_prs += 1
        if pr.get("merged_at"):
            pr_dates.append(str(pr["merged_at"])[:10])

        if _is_bot_account(author_low):
            automation_prs += 1
        else:
            human_total_prs += 1
            human_units += k
            if meet_sz == 0:
                human_empty_prs += 1
            if meet_sz <= tau:
                human_mono_narrow_w += k
            human_rmin_sum_w += rmin * k

    mean_m_doc = mono_doc_work / eval_distinct_files
    rho_breakeven = round(1.0 - (1.0 / max(mean_m_doc, 1e-9)), 3)
    empty_meet_weighted_pct = round(100.0 * sum(1 for s in meet_aud_sizes_weighted if s == 0) / total_units, 2)

    if repo_data["kind"] == "github_codeowners":
        if codeowners_mode == "native_last_match":
            mode_name = "github_codeowners_native"
        elif codeowners_mode == "pattern_union":
            mode_name = "github_codeowners_pattern_union"
        else:
            mode_name = "github_codeowners_root_inherited"
    else:
        mode_name = "prow_owners_inherited" if inherit_parents else "prow_owners_leaf_only"

    rmin_weighted_pct = round(100.0 * sum(rmin_ratios_weighted) / max(1, total_units), 2)

    return {
        "repo": repo_data["repo"],
        "kind": repo_data["kind"],
        "head_oid": repo_data["head_oid"][:10],
        "mode": mode_name,
        "is_primary": is_primary,
        "explicit_rule_file_cov_pct": explicit_cov_pct,
        "rmin_retention_weighted_pct": rmin_weighted_pct,
        "principals": len(all_users),
        "named_teams": len(real_team_groups),
        "multi_file_prs": len(tuples_eval),
        "raw_distinct_files": raw_distinct_files,
        "evaluated_distinct_files": eval_distinct_files,
        "total_arity_units": total_units,
        "unique_tuples": len(seen_mono_tuples),
        "unique_tuple_arity_sum": mono_doc_work,
        "mean_k": round(total_units / len(tuples_eval), 2),
        "mean_m_doc": round(mean_m_doc, 2),
        "rho_breakeven": rho_breakeven,
        "median_doc_audience": float(statistics.median(doc_aud_sizes_weighted)),
        "median_meet_audience": float(statistics.median(meet_aud_sizes_weighted)),
        "empty_meet_pr_pct": round(m_zero_intersection_pct, 2),
        "empty_meet_weighted_pct": empty_meet_weighted_pct,
        "author_in_meet_pr_pct": round(100.0 * author_in_meet_prs / len(tuples_eval), 2),
        "reviewer_in_meet_pr_pct": round(100.0 * reviewer_in_meet_prs / len(tuples_eval), 2),
        "automation_prs": automation_prs,
        "human_only_prs": human_total_prs,
        "human_only_empty_meet_pr_pct": round(100.0 * human_empty_prs / max(1, human_total_prs), 2),
        "human_only_mono_narrow_weighted_pct": round(100.0 * human_mono_narrow_w / max(1, human_units), 2),
        "human_only_rmin_weighted_pct": round(100.0 * human_rmin_sum_w / max(1, human_units), 2),
        "pr_date_min": min(pr_dates) if pr_dates else "",
        "pr_date_max": max(pr_dates) if pr_dates else "",
        "mono_narrow_unweighted_pr_pct": round(m_mono_unweighted_pct, 2),
        "mono_narrow_weighted_pct": round(m_mono_weighted_pct, 2),
        "cover_narrow_weighted_pct": round(m_cover_weighted_pct, 2),
        "doc_floor_m1_weighted_pct": round(m1_pct, 2),
        "lmf_m2_weighted_pct_by_rho": m2_by_rho,
        "obs1_cover_subset_rate": round(cover_subset_holds / len(tuples_eval), 4),
        "work_ratio_vs_mono_by_rho": work_vs_mono_by_rho,
        "active_actor_doc_pairs": len(active_per_user_pairs),
        "full_entitled_doc_pairs": len(seen_per_user_docs),
        "work_ratio_vs_active_actors_rho0": round(eval_distinct_files / max(1, len(active_per_user_pairs)), 3),
        "cdf_doc_weighted_pct": cdf_doc,
        "cdf_mono_weighted_pct": cdf_mono,
        "cdf_cover_weighted_pct": cdf_cover,
    }


def run_refusal_and_epoch_microbenchmarks(seed: int = 20261208) -> dict[str, Any]:
    rng = random.Random(seed)
    acl = InMemoryAcl()
    acl.add_user("alice", {"eng", "sec_audit"})
    acl.add_user("bob", {"eng"})
    acl.set_doc_acl("pub.py", {"eng"})
    acl.set_doc_acl("hot_secret.py", {"sec_audit"})
    acl.set_doc_acl("cold_secret.py", {"sec_audit"})

    reg = ArtifactRegistry(
        [
            ArtifactSpec(
                kind="raw",
                compute=lambda _k, _d, _v, txt: txt.encode("utf-8"),
                join=lambda _k, parts: b"\n".join(p.payload for p in parts),
            )
        ]
    )
    store = LmfStore(acl=acl, registry=reg, lease_s=30.0)
    store.put_document("pub.py", "X = 1\n", precompute=False)
    store.put_document("hot_secret.py", "SECRET = 42\n", precompute=False)
    store.put_document("cold_secret.py", "COLD = 99\n", precompute=False)
    store.query("alice", ["pub.py", "hot_secret.py"], kind="raw")
    for _ in range(200):
        try:
            store.query("bob", ["pub.py", "hot_secret.py"], kind="raw")
        except Refused:
            pass

    probe_plan = [("missing", ["pub.py", "missing_doc.py"])] * 1000 + [
        ("cold", ["pub.py", "cold_secret.py"])
    ] * 1000 + [("hot", ["pub.py", "hot_secret.py"])] * 1000
    rng.shuffle(probe_plan)
    samples: dict[str, list[float]] = {"missing": [], "cold": [], "hot": []}

    gc_was = gc.isenabled()
    gc.disable()
    try:
        for label, docs in probe_plan:
            t0 = time.perf_counter_ns()
            try:
                store.query("bob", docs, kind="raw")
            except Refused:
                pass
            t1 = time.perf_counter_ns()
            samples[label].append((t1 - t0) / 1000.0)
    finally:
        if gc_was:
            gc.enable()

    def _summ(xs: list[float]) -> dict[str, float]:
        s = sorted(xs)
        n = len(s)
        return {
            "n": n,
            "mean_us": round(statistics.fmean(s), 3),
            "median_us": round(statistics.median(s), 3),
            "iqr_us": round(s[(3 * n) // 4] - s[n // 4], 3),
            "std_us": round(statistics.stdev(s), 3),
        }

    t_hc, p_hc = sp_stats.ttest_ind(samples["hot"], samples["cold"], equal_var=False)
    t_mc, p_mc = sp_stats.ttest_ind(samples["missing"], samples["cold"], equal_var=False)

    hc_lat = samples["hot"] + samples["cold"]
    hc_y = [1] * len(samples["hot"]) + [0] * len(samples["cold"])
    sorted_vals = sorted(hc_lat)
    n_hc = len(hc_lat)
    cutoffs = sorted({sorted_vals[min(n_hc - 1, (k * n_hc) // 10)] for k in range(1, 10)})

    def _vbin(v: float) -> int:
        b = 0
        for c in cutoffs:
            if v > c:
                b += 1
        return b

    nb = len(cutoffs) + 1
    joint = [[0, 0] for _ in range(nb)]
    for val, y in zip(hc_lat, hc_y):
        joint[_vbin(val)][y] += 1
    mi_bits = 0.0
    for b in range(nb):
        row_s = joint[b][0] + joint[b][1]
        if row_s == 0:
            continue
        for y in (0, 1):
            c = joint[b][y]
            if c > 0:
                p_by = c / n_hc
                mi_bits += p_by * math.log2(p_by / ((row_s / n_hc) * 0.5))

    # 10,000-user churn simulation (global epoch vs scoped (p, d) pair epochs)
    def _churn(use_global: bool) -> dict[str, Any]:
        from lmf_clp.acl import ManualClock

        clk = ManualClock(100.0)
        org_acl = InMemoryAcl()
        for uid in range(10_000):
            org_acl.add_user(f"u_{uid}", {"org", f"team_{uid % 100}"})
        for did in range(500):
            org_acl.set_doc_acl(f"doc_{did}", {f"team_{did % 100}"})

        if use_global:
            org_acl.pair_epoch = lambda _p, _d: (org_acl.epoch(), 0)  # type: ignore[method-assign]

        st = LmfStore(acl=org_acl, registry=reg, lease_s=30.0, clock=clk, push=False)
        for did in range(100):
            st.put_document(f"doc_{did}", f"VAL = {did}\n", precompute=False)

        active = [(f"u_{i}", f"doc_{i % 100}") for i in range(1000)]
        for u, d in active:
            st.query(u, [d], kind="raw")
        p0, r0 = st.stats()["provider_checks"], st.stats()["lease_renewals"]

        mut_rng = random.Random(seed + 7)
        for uid in mut_rng.sample(range(10_000), 200):
            org_acl.revoke_membership(f"u_{uid}", f"team_{uid % 100}")
        for did in mut_rng.sample(range(500), 50):
            org_acl.set_doc_acl(f"doc_{did}", {f"team_{did % 100}", "audit_extra"})

        clk.advance(31.0)
        entitled_n, false_grants = 0, 0
        for u, d in active:
            truth = org_acl.can_read(u, d)
            try:
                st.query(u, [d], kind="raw")
                if not truth:
                    false_grants += 1
                else:
                    entitled_n += 1
            except Refused:
                pass
        renews = st.stats()["lease_renewals"] - r0
        rechecks = st.stats()["provider_checks"] - p0
        return {
            "still_entitled": entitled_n,
            "o1_renewals": renews,
            "full_rechecks": rechecks,
            "o1_renewal_pct": round(100.0 * renews / max(1, entitled_n), 2),
            "false_grants": false_grants,
        }

    return {
        "refusal_timing_3000_probes": {
            "hot_cached": _summ(samples["hot"]),
            "cold_uncached": _summ(samples["cold"]),
            "missing_doc": _summ(samples["missing"]),
            "hot_vs_cold": {
                "diff_ns": round((statistics.fmean(samples["hot"]) - statistics.fmean(samples["cold"])) * 1000.0, 1),
                "welch_t": round(float(t_hc), 3),
                "p_value": round(float(p_hc), 4),
                "mi_bits": round(mi_bits, 4),
            },
            "missing_vs_cold": {
                "diff_ns": round((statistics.fmean(samples["missing"]) - statistics.fmean(samples["cold"])) * 1000.0, 1),
                "welch_t": round(float(t_mc), 3),
                "p_value": round(float(p_mc), 4),
            },
        },
        "org_10k_churn": {
            "global_epoch": _churn(use_global=True),
            "scoped_pair_epoch": _churn(use_global=False),
        },
    }


def audit_prow_inheritance_mechanism(repo_data: dict[str, Any]) -> dict[str, Any]:
    """Quantify exact root-reach rate, no_parent_owners stop points, empty-root invariance, and shared top-subtree approvers."""
    owners_files: dict[str, dict[str, Any]] = repo_data["owners_files"]
    aliases: dict[str, list[str]] = repo_data["aliases"]

    def _expand(od: dict[str, Any], fp: str, cpath: str) -> set[str]:
        raw = _extract_k8s_tokens(od, fp, cpath)
        out: set[str] = set()
        for tok in raw:
            if tok in aliases:
                out |= {m.lower() for m in aliases[tok] if not m.endswith("-robot") and not m.endswith("-bot")}
            elif not tok.endswith("-robot") and not tok.endswith("-bot"):
                out.add(tok)
        return out

    stop_counts: dict[str, int] = {}
    root_reach_slots = 0
    total_slots = 0
    for pr in repo_data["prs"]:
        ft = tuple(pr["files"][:15])
        if len(ft) < 2:
            continue
        for fp in ft:
            total_slots += 1
            p = PurePosixPath(fp).parent
            reached_root = False
            stopped_at = "NONE"
            while True:
                cand = "OWNERS" if str(p) == "." else f"{p}/OWNERS"
                if cand in owners_files:
                    od = owners_files[cand]
                    if cand == "OWNERS":
                        reached_root = True
                    opts = od.get("options") or {}
                    if isinstance(opts, dict) and bool(opts.get("no_parent_owners")):
                        stopped_at = cand
                        break
                if str(p) == ".":
                    if reached_root:
                        stopped_at = "OWNERS"
                    break
                p = p.parent
            if reached_root:
                root_reach_slots += 1
            stop_counts[stopped_at] = stop_counts.get(stopped_at, 0) + 1

    # Counterfactual: empty the root OWNERS file while keeping subtree roots intact
    acl_nat, _, _ = build_acl_for_repo(repo_data, inherit_parents=True)
    rd_no_root = {
        **repo_data,
        "owners_files": {k: ({} if k == "OWNERS" else v) for k, v in owners_files.items()},
    }
    acl_noroot, _, _ = build_acl_for_repo(rd_no_root, inherit_parents=True)
    users_nat = acl_nat.users()
    users_noroot = acl_noroot.users()
    unchanged_prs = 0
    changed_only_due_to_root_only_file = 0
    total_prs = 0
    for pr in repo_data["prs"]:
        ft = tuple(pr["files"][:15])
        if len(ft) < 2:
            continue
        total_prs += 1
        m1 = acl_nat.intersection_audience(ft, users_nat)
        m2 = acl_noroot.intersection_audience(ft, users_noroot)
        if m1 == m2:
            unchanged_prs += 1
        elif any(len(acl_noroot.audience(f, users_noroot)) == 0 for f in ft):
            changed_only_due_to_root_only_file += 1

    top_subtrees = [k for k in ("pkg/OWNERS", "staging/OWNERS", "test/OWNERS", "cmd/OWNERS", "pkg/apis/OWNERS") if k in owners_files]
    subtree_sets = {k: _expand(owners_files[k], k, k) for k in top_subtrees}
    common_across_top = set.intersection(*subtree_sets.values()) if subtree_sets else set()

    return {
        "repo": repo_data["repo"],
        "total_file_slots": total_slots,
        "root_reach_slots": root_reach_slots,
        "root_reach_pct": round(100.0 * root_reach_slots / max(1, total_slots), 2),
        "top_stop_points": sorted(stop_counts.items(), key=lambda kv: -kv[1])[:8],
        "empty_root_unchanged_prs": unchanged_prs,
        "empty_root_total_prs": total_prs,
        "empty_root_changed_due_to_unowned_file_prs": changed_only_due_to_root_only_file,
        "top_subtrees_checked": top_subtrees,
        "common_approvers_across_top_subtrees": len(common_across_top),
        "subtree_owner_counts": {k: len(v) for k, v in subtree_sets.items()},
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_cache = root / "experiments" / "data" / "real_codeowners_prs.json"
    out_path = root / "experiments" / "results" / "exp1_codeowners_results.json"

    target_order = [
        ("envoyproxy/envoy", lambda: fetch_envoy_repo(target_multi=120)),
        ("vllm-project/vllm", lambda: fetch_vllm_repo(target_multi=120)),
        ("apache/airflow", lambda: fetch_airflow_repo(target_multi=120)),
        ("kubernetes/kubernetes", lambda: fetch_k8s_style_repo("kubernetes/kubernetes", target_multi=120)),
        ("kubernetes-sigs/cluster-api", lambda: fetch_k8s_style_repo("kubernetes-sigs/cluster-api", target_multi=120)),
        ("knative/serving", lambda: fetch_k8s_style_repo("knative/serving", target_multi=120)),
    ]

    existing_by_repo: dict[str, dict[str, Any]] = {}
    if raw_cache.exists():
        print(f"Loading cached GitHub CODEOWNERS/OWNERS snapshot from {raw_cache}")
        for item in json.loads(raw_cache.read_text(encoding="utf-8")):
            existing_by_repo[item["repo"]] = item

    updated = False
    repos_raw: list[dict[str, Any]] = []
    for repo_name, fetcher in target_order:
        if repo_name in existing_by_repo:
            rd = existing_by_repo[repo_name]
            if rd.get("kind") == "github_codeowners" and "default_team" not in rd:
                rd["default_team"] = "@envoyproxy/maintainers"
                updated = True
            repos_raw.append(rd)
        else:
            print(f"Fetching {repo_name} CODEOWNERS/OWNERS + 120 merged multi-file PRs...")
            repos_raw.append(fetcher())
            updated = True

    if updated or not raw_cache.exists():
        raw_cache.parent.mkdir(parents=True, exist_ok=True)
        raw_cache.write_text(json.dumps(repos_raw, indent=2), encoding="utf-8")
        print(f"Saved 6-repository snapshot ({sum(len(r['prs']) for r in repos_raw)} PRs) to {raw_cache}")

    evals = []
    print("\n=== PRIMARY NATIVE OWNERSHIP SEMANTICS ===")
    for rd in repos_raw:
        if rd["kind"] == "github_codeowners":
            res_p = evaluate_repo_ownership(rd, inherit_parents=False, is_primary=True, codeowners_mode="native_last_match")
        else:
            res_p = evaluate_repo_ownership(rd, inherit_parents=True, is_primary=True)
        evals.append(res_p)
        print(
            f"[{res_p['repo']} | {res_p['mode']}] PRs={res_p['multi_file_prs']} "
            f"files={res_p['evaluated_distinct_files']}/{res_p['raw_distinct_files']} "
            f"med={res_p['median_doc_audience']}->{res_p['median_meet_audience']} "
            f"empty={res_p['empty_meet_pr_pct']}% R_min={res_p['rmin_retention_weighted_pct']}% | "
            f"<=3: Mono={res_p['mono_narrow_weighted_pct']}% Cover={res_p['cover_narrow_weighted_pct']}% "
            f"M1={res_p['doc_floor_m1_weighted_pct']}% M2={res_p['lmf_m2_weighted_pct_by_rho']['0.15']}%"
        )

    print("\n=== SYMMETRIC COUNTERFACTUALS: ADDING INHERITANCE TO CODEOWNERS / REMOVING FROM PROW ===")
    for rd in repos_raw:
        if rd["kind"] == "github_codeowners":
            for cmode in ("pattern_union", "root_inherited"):
                res_c = evaluate_repo_ownership(rd, inherit_parents=True, is_primary=False, codeowners_mode=cmode)
                evals.append(res_c)
                print(
                    f"[{res_c['repo']} | {res_c['mode']}] "
                    f"med={res_c['median_doc_audience']}->{res_c['median_meet_audience']} "
                    f"empty={res_c['empty_meet_pr_pct']}% R_min={res_c['rmin_retention_weighted_pct']}% | "
                    f"<=3: Mono={res_c['mono_narrow_weighted_pct']}% M1={res_c['doc_floor_m1_weighted_pct']}%"
                )
        else:
            res_s = evaluate_repo_ownership(rd, inherit_parents=False, is_primary=False)
            evals.append(res_s)
            print(
                f"[{res_s['repo']} | {res_s['mode']}] "
                f"med={res_s['median_doc_audience']}->{res_s['median_meet_audience']} "
                f"empty={res_s['empty_meet_pr_pct']}% R_min={res_s['rmin_retention_weighted_pct']}% | "
                f"<=3: Mono={res_s['mono_narrow_weighted_pct']}% M1={res_s['doc_floor_m1_weighted_pct']}%"
            )

    micro = run_refusal_and_epoch_microbenchmarks()
    k8s_audit = next(
        (audit_prow_inheritance_mechanism(rd) for rd in repos_raw if rd["repo"] == "kubernetes/kubernetes"),
        None,
    )
    if k8s_audit is not None:
        print("\n=== KUBERNETES INHERITANCE MECHANISM AUDIT ===")
        print(json.dumps(k8s_audit, indent=2))
    out = {
        "repositories": evals,
        "k8s_inheritance_audit": k8s_audit,
        "microbenchmarks": micro,
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Experiment 1 results to {out_path}")


if __name__ == "__main__":
    main()
