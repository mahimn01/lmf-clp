"""Access-control providers, clocks, and lattice-audience utilities."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Iterable


class Clock(ABC):
    @abstractmethod
    def now(self) -> float:
        """Current monotonic timestamp in seconds."""


class MonotonicClock(Clock):
    def now(self) -> float:
        return time.monotonic()


class ManualClock(Clock):
    """Deterministic controllable clock for lease and revocation tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self._t = float(start)

    def now(self) -> float:
        return self._t

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("cannot advance clock backwards")
        self._t += float(seconds)
        return self._t


@dataclass(frozen=True)
class AclChange:
    """Notification emitted after an ACL mutation."""

    docs: frozenset[str] | None
    principals: frozenset[str] | None
    epoch: int


ChangeCallback = Callable[[AclChange], None]


class AclProvider(ABC):
    @abstractmethod
    def can_read(self, principal: str, doc_id: str) -> bool:
        """Return True iff principal is currently authorized to read doc_id."""

    @abstractmethod
    def epoch(self) -> int:
        """Monotonically non-decreasing ACL version counter."""

    def subscribe(self, callback: ChangeCallback) -> Callable[[], None]:
        return lambda: None


class InMemoryAcl(AclProvider):
    """Thread-safe group-based ACL provider with monotonic epochs and push callbacks."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._members: dict[str, set[str]] = {}
        self._doc_acl: dict[str, set[str]] = {}
        self._epoch = 0
        self._listeners: list[ChangeCallback] = []

    def can_read(self, principal: str, doc_id: str) -> bool:
        with self._lock:
            return bool(self._members.get(principal, set()) & self._doc_acl.get(doc_id, set()))

    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def users(self) -> list[str]:
        with self._lock:
            return sorted(self._members)

    def groups(self) -> dict[str, frozenset[str]]:
        """Map each group name to its current member set."""
        with self._lock:
            out: dict[str, set[str]] = {}
            for u, gs in self._members.items():
                for g in gs:
                    out.setdefault(g, set()).add(u)
            return {g: frozenset(ms) for g, ms in out.items()}

    def audience(self, doc_id: str, principals: Iterable[str] | None = None) -> frozenset[str]:
        with self._lock:
            pool = list(principals) if principals is not None else list(self._members)
            return frozenset(p for p in pool if self.can_read(p, doc_id))

    def intersection_audience(self, doc_ids: Iterable[str], principals: Iterable[str] | None = None) -> frozenset[str]:
        """Exact lattice-meet audience: principals authorized for EVERY document in doc_ids."""
        docs = list(doc_ids)
        with self._lock:
            pool = frozenset(principals) if principals is not None else frozenset(self._members)
            if not docs:
                return pool
            aud = pool
            for d in docs:
                aud = aud & self.audience(d, aud)
            return aud

    def group_cover_audience(self, doc_ids: Iterable[str]) -> frozenset[str]:
        """Largest union of whole named groups fully contained inside the meet audience (Arm B).

        Proposition 1: group_cover_audience(D) is always a subset of intersection_audience(D).
        """
        meet = self.intersection_audience(doc_ids)
        grp_map = self.groups()
        covered: set[str] = set()
        for members in grp_map.values():
            if members and members <= meet:
                covered |= members
        return frozenset(covered)

    def add_user(self, principal: str, groups: Iterable[str] = ()) -> None:
        with self._lock:
            self._members[principal] = set(groups)
            change = self._bump(None, frozenset({principal}))
        self._notify(change)

    def grant_membership(self, principal: str, group: str) -> None:
        with self._lock:
            self._members.setdefault(principal, set()).add(group)
            change = self._bump(frozenset(), frozenset({principal}))
        self._notify(change)

    def revoke_membership(self, principal: str, group: str) -> None:
        with self._lock:
            self._members.setdefault(principal, set()).discard(group)
            affected = frozenset(d for d, acl in self._doc_acl.items() if group in acl)
            change = self._bump(affected, frozenset({principal}))
        self._notify(change)

    def set_doc_acl(self, doc_id: str, groups: Iterable[str]) -> None:
        with self._lock:
            self._doc_acl[doc_id] = set(groups)
            change = self._bump(frozenset({doc_id}), None)
        self._notify(change)

    def subscribe(self, callback: ChangeCallback) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                if callback in self._listeners:
                    self._listeners.remove(callback)

        return unsubscribe

    def _bump(self, docs: frozenset[str] | None, principals: frozenset[str] | None) -> AclChange:
        self._epoch += 1
        return AclChange(docs=docs, principals=principals, epoch=self._epoch)

    def _notify(self, change: AclChange) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            cb(change)
