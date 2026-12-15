"""Check the official release and optionally compare each CSV with the mirror."""
import hashlib
from pathlib import Path
import zipfile

data = Path(__file__).resolve().parent / "data"
official = data / "MachineLearningCSV.zip"
expected = (data / "MachineLearningCSV.md5").read_text().split()[0].lower()
with official.open("rb") as f:
    actual = hashlib.file_digest(f, "md5").hexdigest()
if actual != expected:
    raise SystemExit(f"Archive check failed. Expected {expected}, got {actual}.")
print("CIC archive MD5 OK", actual)


def csv_hashes(path):
    files = {}
    with zipfile.ZipFile(path) as z:
        for filename in z.namelist():
            name = Path(filename).name
            if name.endswith("ISCX.csv") and not name.startswith("."):
                with z.open(filename) as f:
                    files[name] = hashlib.file_digest(f, "sha256").hexdigest()
    if len(files) != 8:
        raise ValueError("Expected eight CSV files")
    return files


mirror = data / "mirror.zip"
if mirror.exists():
    source = csv_hashes(official)
    copy = csv_hashes(mirror)
    for name in sorted(source):
        if source[name] != copy.get(name):
            raise SystemExit(f"CSV mismatch for {name}")
        print("Identical", name)
