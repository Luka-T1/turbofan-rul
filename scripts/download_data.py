"""Download the public NASA C-MAPSS turbofan dataset into data/CMAPSS.

Source: NASA Prognostics Data Repository, "Turbofan Engine Degradation Simulation Data
Set" (item 6 on the repository page). The repository asks users to acknowledge the
repository and the data donators:

    A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set",
    NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
    https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

The repository page states no separate licence; it only requests the acknowledgement above.
The data are not redistributed by this project (data/ is git-ignored).

Only the txt files are extracted, one by one, by exact name (no archive paths are trusted).
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URLS = (
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
)
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
WANTED = tuple(f"{kind}_{s}.txt" for s in SUBSETS for kind in ("train", "test", "RUL"))
CITATION = (
    'A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", '
    "NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA."
)


def fetch(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "turbofan-rul-downloader"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https urls)
        return resp.read()


def extract(payload: bytes, dest: Path) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        by_name = {Path(n).name: n for n in zf.namelist()}
        for name in WANTED:
            if name not in by_name:
                raise FileNotFoundError(f"{name} missing from archive")
            (dest / name).write_bytes(zf.read(by_name[name]))
            written.append(name)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", default="data/CMAPSS", type=Path)
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = ap.parse_args(argv)

    if not args.force and all((args.dest / n).is_file() for n in WANTED):
        print(f"{args.dest} already complete; use --force to refresh.")
        return 0
    last_err: Exception | None = None
    for url in URLS:
        try:
            print(f"downloading {url}")
            written = extract(fetch(url), args.dest)
            break
        except Exception as exc:  # try the next mirror
            last_err = exc
            print(f"  failed: {exc}", file=sys.stderr)
    else:
        print(
            "Download failed. Offline? Use `turbofan-rul train --synthetic` for generated data.",
            file=sys.stderr,
        )
        raise SystemExit(f"last error: {last_err}")
    print(f"wrote {len(written)} files to {args.dest}")
    print("Please cite:", CITATION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
