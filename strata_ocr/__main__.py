"""Allow running `python -m strata_ocr`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
