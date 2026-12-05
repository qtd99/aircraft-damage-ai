"""Download the course dataset into a NEW destination; never delete existing data."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import urllib.request

URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/ZjXM4RKxlBK9__ZjHBLl5A/aircraft-damage-dataset-v1.tar"


def extract_dataset(archive, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}. Choose a new directory.")
    # Preflight rejects links and special files as well as traversal.
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported archive member: {member.name}")
            target = (destination / member.name).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError(f"Unsafe archive member: {member.name}")
        destination.mkdir(parents=True)
        tar.extractall(destination, members=members, filter="data")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Destination exists. Choose a new directory; existing data is never removed.")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "dataset.tar"
        urllib.request.urlretrieve(URL, archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        extract_dataset(archive, args.destination)
    (args.destination / "download.json").write_text(json.dumps({
        "url": URL, "sha256": digest,
        "note": "Recorded download hash, not verified against a publisher checksum."
    }, indent=2) + "\n")
    print(f"Extracted to {args.destination}. Locate the train/valid/test parent for --data.")


if __name__ == "__main__":
    main()
