"""Shared utilities for the Steam recommender project.

Heavy, boring plumbing lives here (path discovery, raw-file parsing, the frozen
evaluation protocol). All *model* code (MF-BPR, two-tower, ranker) is defined
inline in the notebooks so it can be read, narrated, and defended.
"""

__version__ = "0.1.0"
