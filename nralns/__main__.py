"""``python -m nralns <command>``: the same as the ``nralns`` command."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
