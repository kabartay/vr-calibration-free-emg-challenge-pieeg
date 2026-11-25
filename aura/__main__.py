"""Entry point for ``python -m aura``; see :mod:`aura.interfaces.cli`."""

import sys

from aura.interfaces.cli import main

if __name__ == "__main__":
    sys.exit(main())
