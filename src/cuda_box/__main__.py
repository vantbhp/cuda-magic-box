# SPDX-License-Identifier: Apache-2.0
"""Module entrypoint (`python -m cuda_box`)."""

from __future__ import annotations

from cuda_box.cli import app

if __name__ == "__main__":
    app()
