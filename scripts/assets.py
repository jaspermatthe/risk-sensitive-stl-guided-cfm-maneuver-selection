"""Fetch the three released CFM assets or import a local copy. Verify every digest."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1] / "assets"


def valid(path, item):
    return (
        path.is_file()
        and path.stat().st_size == item["bytes"]
        and hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-dir", type=Path, help="Import a copy of the original assets."
    )
    args = parser.parse_args()
    for name, item in json.loads((ROOT / "sources.json").read_text())["files"].items():
        dest = ROOT / name
        if not valid(dest, item):
            dest.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dest.parent) as temp:
                path = Path(temp) / dest.name
                if args.from_dir:
                    shutil.copyfile(args.from_dir / name, path)
                elif urlparse(item["source"]).hostname == "drive.google.com":
                    import gdown

                    gdown.download(
                        id=parse_qs(urlparse(item["source"]).query)["id"][0],
                        output=str(path),
                    )
                else:
                    urlretrieve(item["source"], path)
                if not valid(path, item):
                    raise SystemExit(
                        f"Could not verify {name}. Download it from {item['source']} and use --from-dir."
                    )
                path.replace(dest)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
