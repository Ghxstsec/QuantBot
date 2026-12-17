"""Entry point for `python3 -m quantbot`."""

from __future__ import annotations

import sys

from quantbot.cli import main

if __name__ == "__main__":
    sys.exit(main())
