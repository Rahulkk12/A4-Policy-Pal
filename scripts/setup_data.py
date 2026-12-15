"""One-command corpus setup: download -> extract -> chunk -> index -> validate.

    python -m scripts.setup_data

Steps can be skipped with ``--skip-download`` / ``--skip-index``.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the Policy Pal corpus")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    t0 = time.time()

    if not args.skip_download:
        from src.ingestion.document_downloader import download_all

        print("==> Step 1/4: downloading official PDFs")
        download_all(force=args.force_download)
    else:
        print("==> Step 1/4: download skipped")

    print("==> Step 2/4: extracting text, tables and chunks")
    from scripts.build_corpus import build_corpus

    build_corpus(download=False)

    if not args.skip_index:
        print("==> Step 3/4: building the dense indexes")
        from scripts.build_index import build_index

        # Both indexes are required: hybrid uses the structure-aware chunks,
        # the two baselines use the fixed-size chunks.
        build_index(variant="hybrid")
        build_index(variant="baseline")
    else:
        print("==> Step 3/4: index build skipped")

    print("==> Step 4/4: validating the corpus")
    from scripts.validate_corpus import main as validate_main

    rc = validate_main()
    print(f"\nSetup finished in {time.time() - t0:.1f}s")
    print("Next: streamlit run app.py")
    return rc


if __name__ == "__main__":
    sys.exit(main())
