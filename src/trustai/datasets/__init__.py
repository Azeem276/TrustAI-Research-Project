"""Benchmark dataset construction, splitting, validation and persistence.

This package intentionally exposes no eager re-exports.  ``corpus`` is imported
by every attack generator, while ``generators`` imports every attack generator,
so a re-exporting ``__init__`` would create an import cycle.  Import the
submodules directly::

    from trustai.datasets.generators import build_dataset
    from trustai.datasets.loader import load_or_build
"""
