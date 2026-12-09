"""Stage-0 Oracle #3: Formal Protocol Checker, TLA+ Specs & Chaos Fault Injection."""

from oracle3.checker import ModelCheckResult, StateMachine, check_state_machine

__all__ = [
    "ModelCheckResult",
    "StateMachine",
    "check_state_machine",
]
