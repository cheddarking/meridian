"""Explicit-state BFS safety, deadlock, and liveness model checker for Oracle #3."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


class StateMachine(Protocol):
    """Protocol implemented by every formal state machine checked by Oracle #3."""

    name: str

    def initial_states(self) -> list[Any]: ...

    def transitions(self, state: Any) -> list[tuple[str, Any]]: ...

    def safety_invariants(self) -> dict[str, Callable[[Any], bool]]: ...

    def is_terminal(self, state: Any) -> bool: ...

    def liveness_precondition(self, state: Any) -> bool: ...

    def is_goal_state(self, state: Any) -> bool: ...


@dataclass(frozen=True)
class ModelCheckResult:
    """Exhaustive model-checking outcome with shortest counterexample trace."""

    machine_name: str
    states_explored: int
    transitions_explored: int
    max_depth: int
    state_space_complete: bool
    safety_passed: bool
    deadlock_free: bool
    liveness_passed: bool
    all_passed: bool
    violated_invariants: list[str]
    counterexample_trace: list[dict[str, str]]
    elapsed_ms: float


def _reconstruct_trace(
    target_state: Any,
    parent: dict[Any, tuple[Any | None, str]],
) -> list[dict[str, str]]:
    chain: list[tuple[str, Any]] = []
    cur: Any = target_state
    while cur is not None:
        prev_state, action = parent[cur]
        chain.append((action, cur))
        cur = prev_state
    chain.reverse()
    return [
        {"step": str(idx), "action": act, "state": repr(st)}
        for idx, (act, st) in enumerate(chain)
    ]


def check_state_machine(
    machine: StateMachine,
    *,
    max_states: int = 100_000,
) -> ModelCheckResult:
    """Exhaustively explore reachable states via BFS and verify safety, deadlock, and liveness."""
    t0 = time.perf_counter()

    invariants = machine.safety_invariants()
    parent: dict[Any, tuple[Any | None, str]] = {}
    depth: dict[Any, int] = {}
    bfs_order: list[Any] = []
    queue: deque[Any] = deque()
    rev_adj: dict[Any, list[Any]] = defaultdict(list)

    for init_s in machine.initial_states():
        if init_s not in parent:
            parent[init_s] = (None, "INIT")
            depth[init_s] = 0
            bfs_order.append(init_s)
            queue.append(init_s)

    transitions_explored = 0
    max_depth = 0
    truncated = False
    deadlock_state: Any = None
    first_safety_state: Any = None
    violated_set: set[str] = set()
    violated_ordered: list[str] = []

    while queue:
        cur = queue.popleft()
        cur_d = depth[cur]
        if cur_d > max_depth:
            max_depth = cur_d

        for inv_name, inv_fn in invariants.items():
            if not inv_fn(cur):
                if inv_name not in violated_set:
                    violated_set.add(inv_name)
                    violated_ordered.append(inv_name)
                if first_safety_state is None:
                    first_safety_state = cur

        outs = machine.transitions(cur)
        if not outs and not machine.is_terminal(cur) and deadlock_state is None:
            deadlock_state = cur

        for action, nxt in outs:
            transitions_explored += 1
            rev_adj[nxt].append(cur)
            if nxt not in parent:
                if len(parent) >= max_states:
                    truncated = True
                    continue
                parent[nxt] = (cur, action)
                depth[nxt] = cur_d + 1
                bfs_order.append(nxt)
                queue.append(nxt)

    # Reverse-BFS liveness check: every liveness_precondition state must reach a goal state
    goal_reachable: set[Any] = set()
    rev_q: deque[Any] = deque()
    for st in bfs_order:
        if machine.is_goal_state(st):
            goal_reachable.add(st)
            rev_q.append(st)

    while rev_q:
        node = rev_q.popleft()
        for prev in rev_adj.get(node, ()):
            if prev not in goal_reachable:
                goal_reachable.add(prev)
                rev_q.append(prev)

    liveness_trap_state: Any = None
    for st in bfs_order:
        if machine.liveness_precondition(st) and st not in goal_reachable:
            liveness_trap_state = st
            break

    safety_passed = len(violated_ordered) == 0
    deadlock_free = deadlock_state is None
    liveness_passed = liveness_trap_state is None

    if not deadlock_free and "DEADLOCK" not in violated_set:
        violated_ordered.append("DEADLOCK")
    if not liveness_passed and "LIVENESS_TRAP" not in violated_set:
        violated_ordered.append("LIVENESS_TRAP")

    trace: list[dict[str, str]] = []
    if first_safety_state is not None:
        trace = _reconstruct_trace(first_safety_state, parent)
    elif deadlock_state is not None:
        trace = _reconstruct_trace(deadlock_state, parent)
    elif liveness_trap_state is not None:
        trace = _reconstruct_trace(liveness_trap_state, parent)

    state_space_complete = not truncated
    all_passed = bool(
        state_space_complete and safety_passed and deadlock_free and liveness_passed
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return ModelCheckResult(
        machine_name=machine.name,
        states_explored=len(bfs_order),
        transitions_explored=transitions_explored,
        max_depth=max_depth,
        state_space_complete=state_space_complete,
        safety_passed=safety_passed,
        deadlock_free=deadlock_free,
        liveness_passed=liveness_passed,
        all_passed=all_passed,
        violated_invariants=violated_ordered,
        counterexample_trace=trace,
        elapsed_ms=round(elapsed_ms, 2),
    )
