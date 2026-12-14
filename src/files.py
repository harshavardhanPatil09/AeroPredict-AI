"""Download only missing files. Reject changes to the pinned mirror snapshot."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/"


def prepare_files(manifest="configs/checksums.json"):
    folder = Path("data/raw")
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in json.loads(Path(manifest).read_text()).items():
        path = folder / name
        if path.exists():
            content = path.read_bytes()
        else:
            with urlopen(SOURCE + name, timeout=240) as response:
                content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}. Check source before proceeding.")
        if not path.exists():
            path.write_bytes(content)
    return folder
