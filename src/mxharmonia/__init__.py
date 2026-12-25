"""MxHarmonia: deterministic, clean-room batch integration.

The algorithm idea follows Harmony (Korsunsky et al., Nature Methods 2019);
this is an independent implementation (Apache-2.0) with a native C++/OpenMP
kernel and a pure-Python fallback.  It is not affiliated with or endorsed by
the original Harmony project.
"""

from ._version import __version__
from .backend import (
    HarmoniaBackend,
    ReferenceModel,
    fit_reference,
    harmonize,
    harmonize_multi,
    verify,
)
from .interfaces import IntegrationBackend, IntegrationOutput

__all__ = [
    "HarmoniaBackend",
    "IntegrationBackend",
    "IntegrationOutput",
    "ReferenceModel",
    "fit_reference",
    "harmonize",
    "harmonize_multi",
    "verify",
    "__version__",
]
