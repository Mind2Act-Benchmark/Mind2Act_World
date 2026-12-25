"""Verify the server's selected instance and all compiled scene inputs before loading."""

import hashlib
import json
from pathlib import Path


def checked_model(root, instance, spec_file):
    root = Path(root).resolve()
    row = json.loads((root / "index.json").read_bytes())[instance]
    if hashlib.sha256(Path(spec_file).read_bytes()).hexdigest() != row["spec_sha256"]:
        raise ValueError("Layout hash does not match the prepared model")
    folder = (root / row["key"]).resolve()
    files = row["files"]
    if folder.parent != root or "model.xml" not in files:
        raise ValueError("Invalid model index")
    for relative, digest in files.items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Model asset mismatch")
    return folder / "model.xml"
