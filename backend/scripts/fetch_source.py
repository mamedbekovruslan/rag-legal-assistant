"""Download a source document again and compare it with the copy stored in the repository.

Ingestion reads the stored file in data/raw/<code>/; this script only shows where it came from.

    cd backend
    uv run python scripts/fetch_source.py tk_rf           # download and compare SHA-256
    uv run python scripts/fetch_source.py tk_rf --write   # replace stored file, update manifest

The official portal may be unreachable from outside Russia; ingestion does not need it.
"""

import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TIMEOUT_S = 300
USER_AGENT = "rag-legal-assistant source fetcher"


def download(url: str) -> bytes:
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310 - scheme checked above
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:  # noqa: S310 - scheme checked above
        data: bytes = response.read()
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("code", help="document code, the folder name in data/raw/ (e.g. tk_rf)")
    parser.add_argument(
        "--write", action="store_true", help="replace the stored file and update the manifest"
    )
    args = parser.parse_args()

    doc_dir = RAW_DIR / args.code
    manifest_path = doc_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_path = doc_dir / "source.mhtml"

    print(f"Downloading {manifest['url']}")
    data = download(manifest["url"])
    sha256 = hashlib.sha256(data).hexdigest()
    print(f"Downloaded {len(data):,} bytes, SHA-256 {sha256}")

    if sha256 == manifest["sha256"]:
        print("Same as the stored file and manifest.")
        return 0

    print(f"Differs from the manifest: {manifest['sha256']}")
    if not args.write:
        print("Nothing written. Run with --write to replace the stored file.")
        return 1

    source_path.write_bytes(data)
    manifest["sha256"] = sha256
    manifest["downloaded_at"] = dt.date.today().isoformat()
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {source_path.name} and updated manifest.json.")
    print("Update latest_amendment_in_text in the manifest by hand.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
