"""Permission-factored and baseline stores with pre-cache non-interference gates and epoch leases."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from typing import Callable, Iterable, NamedTuple, Sequence

from .acl import AclChange, AclProvider, Clock, MonotonicClock

SOURCE_COMPONENT_HIT = "component-cache"
SOURCE_COMPUTED = "computed"
SOURCE_JOIN_HIT = "join-cache"
SOURCE_JOINED = "joined"
SOURCE_MONO_HIT = "mono-cache"
SOURCE_MONO_COMPUTED = "mono-computed"

_STRIPES = 64


class Refused(PermissionError):
    """Constant-shape refusal raised for unauthorized, unknown, or deleted documents."""

    def __init__(self) -> None:
        super().__init__("refused")


@dataclass(frozen=True)
class CostRecord:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Part(NamedTuple):
    doc_id: str
    version: int
    payload: bytes


ComputeOut = bytes | tuple[bytes, CostRecord]
JoinOut = bytes | tuple[bytes, CostRecord]

ComputeFn = Callable[[str, str, int, str], ComputeOut]
JoinFn = Callable[[str, Sequence[Part]], JoinOut]


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def composite_key(kind: str, spec_version: str, pairs: Sequence[tuple[str, int]]) -> str:
    return hashlib.sha256(canonical_json([kind, spec_version, [[d, v] for d, v in pairs]])).hexdigest()


@dataclass(frozen=True)
class ArtifactSpec:
    kind: str
    compute: ComputeFn
    join: JoinFn
    version: str = "1"


class ArtifactRegistry:
    def __init__(self, specs: Sequence[ArtifactSpec] = ()) -> None:
        self._specs: dict[str, ArtifactSpec] = {}
        for s in specs:
            self.register(s)

    def register(self, spec: ArtifactSpec) -> None:
        self._specs[spec.kind] = spec

    def get(self, kind: str) -> ArtifactSpec:
        try:
            return self._specs[kind]
        except KeyError:
            raise ValueError(f"unknown artifact kind: {kind!r}") from None


@dataclass(frozen=True)
class Result:
    payload: bytes
    kind: str
    versions: tuple[tuple[str, int], ...]
    source: str | None

    def json(self):
        return json.loads(self.payload.decode("utf-8"))


@dataclass
class _DocMeta:
    version: int
    deleted: bool
    sha: str


@dataclass
class _Lease:
    expires: float
    pair_epoch: tuple[int, int]


@dataclass
class _CompositeRow:
    kind: str
    prov: tuple[tuple[str, int], ...]
    payload: bytes


def _unpack_out(out: bytes | tuple[bytes, CostRecord]) -> tuple[bytes, CostRecord]:
    if isinstance(out, tuple):
        raw, cost = out
    else:
        raw, cost = out, CostRecord()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return bytes(raw), cost


class LmfStore:
    """Lazy-Meet Factoring store with constant-shape pre-cache gate and epoch-bounded leases."""

    def __init__(
        self,
        acl: AclProvider,
        registry: ArtifactRegistry,
        clock: Clock | None = None,
        lease_s: float = 30.0,
        push: bool = True,
        eager_kinds: Iterable[str] = (),
        expose_cache_status: bool = False,
        per_principal_isolation: bool = False,
    ) -> None:
        if lease_s <= 0:
            raise ValueError("lease_s must be positive")
        self.acl = acl
        self.registry = registry
        self.clock = clock if clock is not None else MonotonicClock()
        self.lease_s = float(lease_s)
        self.push = push
        self.expose_cache_status = expose_cache_status
        self.per_principal_isolation = per_principal_isolation
        self.eager_kinds = tuple(eager_kinds)
        for k in self.eager_kinds:
            self.registry.get(k)

        self._mu = threading.RLock()
        self._stripes = [threading.Lock() for _ in range(_STRIPES)]
        self._join_stripes = [threading.Lock() for _ in range(_STRIPES)]
        self._meta: dict[str, _DocMeta] = {}
        self._docs: dict[tuple[str, int], str] = {}
        self._components: dict[tuple[str, str, int, str, str], bytes] = {}
        self._composites: dict[str, _CompositeRow] = {}
        self._leases: dict[tuple[str, str], _Lease] = {}
        self._drop_gen = 0
        self._served: set[tuple[str, str, int, str]] = set()
        self._stats: dict[str, float | int] = dict(
            requests=0,
            refusals=0,
            cache_lookups=0,
            component_hits=0,
            component_computes=0,
            join_hits=0,
            join_computes=0,
            lease_hits=0,
            lease_renewals=0,
            provider_checks=0,
            lease_grants=0,
            leases_dropped=0,
            component_prompt_tokens=0,
            component_completion_tokens=0,
            component_wall_ms=0.0,
            join_prompt_tokens=0,
            join_completion_tokens=0,
            join_wall_ms=0.0,
            join_doc_arity_sum=0,
        )
        self._unsubscribe = self.acl.subscribe(self._on_acl_change) if push else (lambda: None)

    def close(self) -> None:
        self._unsubscribe()

    def put_document(self, doc_id: str, text: str, precompute: bool = True) -> int:
        if not doc_id:
            raise ValueError("doc_id must be non-empty")
        sha = _sha256(text)
        with self._mu:
            m = self._meta.get(doc_id)
            if m is not None and not m.deleted and m.sha == sha:
                return m.version
            version = (m.version if m is not None else 0) + 1
            self._docs[(doc_id, version)] = text
            self._meta[doc_id] = _DocMeta(version=version, deleted=False, sha=sha)
            if m is not None:
                self._purge_artifacts_locked(doc_id, keep_version=version)
        if precompute and not self.per_principal_isolation:
            for kind in self.eager_kinds:
                self._component("", doc_id, version, self.registry.get(kind))
        return version

    def delete_document(self, doc_id: str) -> bool:
        with self._mu:
            m = self._meta.get(doc_id)
            if m is None or m.deleted:
                return False
            m.deleted = True
            self._purge_artifacts_locked(doc_id, keep_version=None)
            self._drop_leases_locked(frozenset({doc_id}), None)
            return True

    def _purge_artifacts_locked(self, doc_id: str, keep_version: int | None) -> None:
        for k in [k for k in self._components if k[1] == doc_id and k[2] != keep_version]:
            del self._components[k]
        for ck, row in list(self._composites.items()):
            if any(d == doc_id and v != keep_version for d, v in row.prov):
                del self._composites[ck]

    def _on_acl_change(self, change: AclChange) -> None:
        with self._mu:
            self._drop_leases_locked(change.docs, change.principals)

    def _drop_leases_locked(self, docs: frozenset[str] | None, principals: frozenset[str] | None) -> None:
        self._drop_gen += 1
        to_del = [
            k
            for k in self._leases
            if (docs is None or k[1] in docs) and (principals is None or k[0] in principals)
        ]
        for k in to_del:
            del self._leases[k]
        self._stats["leases_dropped"] = int(self._stats["leases_dropped"]) + len(to_del)

    def _entitled(self, principal: str, doc_id: str) -> bool:
        now = self.clock.now()
        lkey = (principal, doc_id)
        with self._mu:
            lease = self._leases.get(lkey)
            if lease is not None and now < lease.expires:
                self._stats["lease_hits"] = int(self._stats["lease_hits"]) + 1
                return True
            gen = self._drop_gen
            if lease is not None:
                del self._leases[lkey]
        try:
            pair_ep = self.acl.pair_epoch(principal, doc_id)
            if lease is not None and lease.pair_epoch == pair_ep:
                allowed, renewed = True, True
            else:
                allowed, renewed = bool(self.acl.can_read(principal, doc_id)), False
        except Exception:
            pair_ep, allowed, renewed = (-1, -1), False, False
        with self._mu:
            key = "lease_renewals" if renewed else "provider_checks"
            self._stats[key] = int(self._stats[key]) + 1
            if allowed and gen == self._drop_gen:
                self._leases[lkey] = _Lease(now + self.lease_s, pair_ep)
                self._stats["lease_grants"] = int(self._stats["lease_grants"]) + 1
        return allowed

    def _gate(self, principal: str, doc_ids: Sequence[str]) -> dict[str, int]:
        with self._mu:
            self._stats["requests"] = int(self._stats["requests"]) + 1
        verdicts = [self._entitled(principal, d) for d in doc_ids]  # constant loop count, no early exit
        with self._mu:
            metas = [self._meta.get(d) for d in doc_ids]
            ok = all(verdicts) and all(m is not None and not m.deleted for m in metas)
            if not ok:
                self._stats["refusals"] = int(self._stats["refusals"]) + 1
                raise Refused()
            return {d: m.version for d, m in zip(doc_ids, metas) if m is not None}

    def read_document(self, principal: str, doc_id: str) -> tuple[int, str]:
        versions = self._gate(principal, [doc_id])
        v = versions[doc_id]
        with self._mu:
            text = self._docs.get((doc_id, v))
        if text is None:
            raise Refused()
        return v, text

    def query(self, principal: str, doc_ids: Iterable[str], kind: str) -> Result:
        spec = self.registry.get(kind)
        ids = sorted(set(doc_ids))
        if not ids:
            raise ValueError("doc_ids must be non-empty")
        versions = self._gate(principal, ids)
        pairs = tuple((d, versions[d]) for d in ids)
        with self._mu:
            for d, v in pairs:
                self._served.add((principal, d, v, kind))

        scope = principal if self.per_principal_isolation else ""
        if len(ids) == 1:
            payload, computed = self._component(scope, ids[0], pairs[0][1], spec)
            src = SOURCE_COMPUTED if computed else SOURCE_COMPONENT_HIT
            return Result(payload, kind, pairs, src if self.expose_cache_status else None)

        ck = composite_key(f"{scope}:{kind}" if scope else kind, spec.version, pairs)
        with self._mu:
            self._stats["cache_lookups"] = int(self._stats["cache_lookups"]) + 1
            row = self._composites.get(ck)
            if row is not None and row.prov == pairs:
                self._stats["join_hits"] = int(self._stats["join_hits"]) + 1
                return Result(row.payload, kind, pairs, SOURCE_JOIN_HIT if self.expose_cache_status else None)

        with self._join_stripes[int(ck[:8], 16) % _STRIPES]:
            with self._mu:
                row = self._composites.get(ck)
                if row is not None and row.prov == pairs:
                    self._stats["join_hits"] = int(self._stats["join_hits"]) + 1
                    return Result(row.payload, kind, pairs, SOURCE_JOIN_HIT if self.expose_cache_status else None)
            parts = [Part(d, v, self._component(scope, d, v, spec)[0]) for d, v in pairs]
            payload, cost = _unpack_out(spec.join(kind, parts))
            with self._mu:
                self._stats["join_computes"] = int(self._stats["join_computes"]) + 1
                self._stats["join_prompt_tokens"] = int(self._stats["join_prompt_tokens"]) + cost.prompt_tokens
                self._stats["join_completion_tokens"] = int(self._stats["join_completion_tokens"]) + cost.completion_tokens
                self._stats["join_wall_ms"] = float(self._stats["join_wall_ms"]) + cost.wall_ms
                self._stats["join_doc_arity_sum"] = int(self._stats["join_doc_arity_sum"]) + len(pairs)
                if self._all_current_locked(pairs):
                    self._composites[ck] = _CompositeRow(kind=kind, prov=pairs, payload=payload)
            return Result(payload, kind, pairs, SOURCE_JOINED if self.expose_cache_status else None)

    def _all_current_locked(self, pairs: Sequence[tuple[str, int]]) -> bool:
        return all((m := self._meta.get(d)) is not None and not m.deleted and m.version == v for d, v in pairs)

    def _component(self, scope: str, doc_id: str, version: int, spec: ArtifactSpec) -> tuple[bytes, bool]:
        comp_key = (scope, doc_id, version, spec.kind, spec.version)
        with self._mu:
            self._stats["cache_lookups"] = int(self._stats["cache_lookups"]) + 1
            cached = self._components.get(comp_key)
            if cached is not None:
                self._stats["component_hits"] = int(self._stats["component_hits"]) + 1
                return cached, False
        stripe_idx = int(hashlib.sha256(f"{scope}\x00{doc_id}\x00{version}\x00{spec.kind}".encode()).hexdigest()[:8], 16) % _STRIPES
        with self._stripes[stripe_idx]:
            with self._mu:
                cached = self._components.get(comp_key)
                if cached is not None:
                    self._stats["component_hits"] = int(self._stats["component_hits"]) + 1
                    return cached, False
                text = self._docs.get((doc_id, version))
            if text is None:
                raise Refused()
            payload, cost = _unpack_out(spec.compute(spec.kind, doc_id, version, text))
            with self._mu:
                self._stats["component_computes"] = int(self._stats["component_computes"]) + 1
                self._stats["component_prompt_tokens"] = int(self._stats["component_prompt_tokens"]) + cost.prompt_tokens
                self._stats["component_completion_tokens"] = int(self._stats["component_completion_tokens"]) + cost.completion_tokens
                self._stats["component_wall_ms"] = float(self._stats["component_wall_ms"]) + cost.wall_ms
                if self._all_current_locked([(doc_id, version)]):
                    self._components[comp_key] = payload
            return payload, True

    def stats(self) -> dict[str, float | int | None]:
        with self._mu:
            s: dict[str, float | int | None] = dict(self._stats)
            per_user_units = len(self._served)
            s["per_user_doc_units"] = per_user_units
            s["stored_components"] = len(self._components)
            s["stored_composites"] = len(self._composites)
            comp_n = int(self._stats["component_computes"])
            comp_tok = int(self._stats["component_prompt_tokens"]) + int(self._stats["component_completion_tokens"])
            join_tok = int(self._stats["join_prompt_tokens"]) + int(self._stats["join_completion_tokens"])
            arity_sum = int(self._stats["join_doc_arity_sum"])
            s["total_tokens"] = comp_tok + join_tok
            s["compute_vs_per_user"] = round(comp_n / per_user_units, 4) if per_user_units else None
            if comp_n > 0 and arity_sum > 0 and comp_tok > 0:
                avg_comp_tok = comp_tok / comp_n
                s["measured_rho"] = round(join_tok / (arity_sum * avg_comp_tok), 4)
            else:
                s["measured_rho"] = 0.0
        return s


class MonolithicLatticeStore:
    """Monolithic intersection-lattice baseline: gates identically, caches whole k-doc tuples only."""

    def __init__(
        self,
        acl: AclProvider,
        mono_compute: Callable[[Sequence[tuple[str, int, str]]], ComputeOut],
        clock: Clock | None = None,
        lease_s: float = 30.0,
        push: bool = True,
    ) -> None:
        self._inner = LmfStore(acl=acl, registry=ArtifactRegistry(), clock=clock, lease_s=lease_s, push=push)
        self._mono_compute = mono_compute
        self._cache: dict[str, tuple[tuple[tuple[str, int], ...], bytes]] = {}
        self.computes = 0
        self.hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.wall_ms = 0.0

    def put_document(self, doc_id: str, text: str) -> int:
        v = self._inner.put_document(doc_id, text, precompute=False)
        for k, (prov, _) in list(self._cache.items()):
            if any(d == doc_id and ver != v for d, ver in prov):
                del self._cache[k]
        return v

    def query(self, principal: str, doc_ids: Iterable[str]) -> Result:
        ids = sorted(set(doc_ids))
        versions = self._inner._gate(principal, ids)
        pairs = tuple((d, versions[d]) for d in ids)
        ck = composite_key("mono", "1", pairs)
        cached = self._cache.get(ck)
        if cached is not None and cached[0] == pairs:
            self.hits += 1
            return Result(cached[1], "mono", pairs, SOURCE_MONO_HIT)
        docs = [(d, v, self._inner._docs[(d, v)]) for d, v in pairs]
        payload, cost = _unpack_out(self._mono_compute(docs))
        self.computes += 1
        self.prompt_tokens += cost.prompt_tokens
        self.completion_tokens += cost.completion_tokens
        self.wall_ms += cost.wall_ms
        self._cache[ck] = (pairs, payload)
        return Result(payload, "mono", pairs, SOURCE_MONO_COMPUTED)


class IsolatedPerUserStore:
    """Per-principal isolated cache baseline: zero cross-principal sharing."""

    def __init__(
        self,
        acl: AclProvider,
        user_compute: Callable[[Sequence[tuple[str, int, str]]], ComputeOut],
        clock: Clock | None = None,
        lease_s: float = 30.0,
        push: bool = True,
    ) -> None:
        self._inner = LmfStore(acl=acl, registry=ArtifactRegistry(), clock=clock, lease_s=lease_s, push=push)
        self._user_compute = user_compute
        self._cache: dict[tuple[str, str], tuple[tuple[tuple[str, int], ...], bytes]] = {}
        self.computes = 0
        self.hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.wall_ms = 0.0

    def put_document(self, doc_id: str, text: str) -> int:
        v = self._inner.put_document(doc_id, text, precompute=False)
        for k, (prov, _) in list(self._cache.items()):
            if any(d == doc_id and ver != v for d, ver in prov):
                del self._cache[k]
        return v

    def query(self, principal: str, doc_ids: Iterable[str]) -> Result:
        ids = sorted(set(doc_ids))
        versions = self._inner._gate(principal, ids)
        pairs = tuple((d, versions[d]) for d in ids)
        ck = (principal, composite_key("isolated", "1", pairs))
        cached = self._cache.get(ck)
        if cached is not None and cached[0] == pairs:
            self.hits += 1
            return Result(cached[1], "isolated", pairs, "user-cache")
        docs = [(d, v, self._inner._docs[(d, v)]) for d, v in pairs]
        payload, cost = _unpack_out(self._user_compute(docs))
        self.computes += 1
        self.prompt_tokens += cost.prompt_tokens
        self.completion_tokens += cost.completion_tokens
        self.wall_ms += cost.wall_ms
        self._cache[ck] = (pairs, payload)
        return Result(payload, "isolated", pairs, "user-computed")
