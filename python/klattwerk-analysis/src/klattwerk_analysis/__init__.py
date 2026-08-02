"""klattwerk-analysis: target-blind acoustic analyzer.

This package must never import from the renderer distribution (``klattwerk``).
The boundary is enforced by ``tests/test_independence.py``.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
