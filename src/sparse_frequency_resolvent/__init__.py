"""Goal-oriented adaptive sparse frequency-dependent resolvent tools."""

from .adaptive_resolvent import (
    OnlineAdaptiveResolvent,
    ShiftedSystemSolver,
    gershgorin_resolvent_lower_bound,
    relative_gain_error_bound,
)

__all__ = [
    "OnlineAdaptiveResolvent",
    "ShiftedSystemSolver",
    "gershgorin_resolvent_lower_bound",
    "relative_gain_error_bound",
]
