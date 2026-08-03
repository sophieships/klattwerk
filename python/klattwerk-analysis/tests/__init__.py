"""Analyzer test package.

The package marker exists so pytest imports these modules under a unique package name:
the renderer suite at the repository root also has ``test_analyze.py`` and
``test_cli.py``, and without distinct package paths the shared basenames collide when
both suites run in one session.
"""
