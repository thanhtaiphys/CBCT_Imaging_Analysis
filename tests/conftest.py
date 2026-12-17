"""Pytest session configuration ensuring headless Matplotlib backend."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
