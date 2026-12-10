"""Adapters: convert each tool's output into the common ClipData format."""

from .gmr import convert as convert_gmr
from .omniretarget import convert as convert_omni

_FAMILIES = (("gmr", convert_gmr), ("omni", convert_omni))


def convert_for_method(method: str, **kw):
    """Pick the adapter from the method directory name ('gmr_partner' -> GMR, 'omni_sticking-off'
    -> Omni)."""
    for prefix, fn in _FAMILIES:
        if method.startswith(prefix):
            return fn(method=method, **kw)
    raise ValueError(
        f"no adapter for method {method!r}; known prefixes: {[p for p, _ in _FAMILIES]}"
    )
