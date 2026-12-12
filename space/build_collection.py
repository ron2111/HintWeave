"""Prepare the default passage vectors for the browser demo with the reference encoder."""
import json
from pathlib import Path

from app import PASSAGES, load

if __name__ == "__main__":
    _, _, vectors = load()
    path = Path(__file__).with_name("collection.json")
    path.write_text(json.dumps(dict(zip(PASSAGES, vectors.tolist())), separators=(",", ":")))
