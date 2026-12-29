#!/usr/bin/env python3
"""Download the trained models of the paper and put them in place.

Source: https://doi.org/10.5281/zenodo.25761483 (244 MB, CC BY 4.0).
The archive is checked against its published checksum. Existing files are kept.
"""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/records/25761483/files/kneesae_models.zip?download=1"
MD5 = "a22fbf931e93c763829ae83e3d7ef2e5"
FOLDERS = ("kneexrai-fork/", "outputs/")


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, help="use an archive that is already downloaded")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        archive = args.archive
        if archive is None:
            archive = Path(folder) / "kneesae_models.zip"
            print(f"downloading {URL}")
            with urllib.request.urlopen(URL, timeout=60) as response, archive.open("wb") as file:
                shutil.copyfileobj(response, file)
        if md5(archive) != MD5:
            print("checksum mismatch: the archive is damaged or incomplete, please try again")
            return 1
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                if name.endswith("/") or not name.startswith(FOLDERS):
                    continue
                if (ROOT / name).exists():
                    print(f"kept existing {name}")
                else:
                    bundle.extract(name, ROOT)
                    print(f"added {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
