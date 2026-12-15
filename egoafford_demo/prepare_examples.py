"""Extract only three examples from the official EgoAfford v2 synthetic test archive."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "cache/test.jsonl"
ARCHIVE = ROOT / "cache/synthetic_test_part01.zip"
OUTPUT = ROOT / "demo"
CASES = {18: "Pick up a spray bottle.", 2: "Place the spoon into the bowl.",
         23: "Place the lettuce on a plate with a tong."}


def main():
    rows = [json.loads(line) for line in INDEX.read_text().splitlines() if line.strip()]
    entries = []
    with ZipFile(ARCHIVE) as z:
        for i, action in CASES.items():
            row = rows[i]
            if row["action"] != action or row["split"] != "test":
                raise ValueError(f"Check dataset version at index {i}")
            for k in ("image", "mask"):
                dest = (OUTPUT / row[k]).resolve()
                if not dest.is_relative_to(OUTPUT.resolve()):
                    raise ValueError("Unexpected dataset asset path")
                data = z.read("synthetic/" + row[k])
                if hashlib.sha256(data).hexdigest() != row[k + "_sha256"]:
                    raise ValueError(f"Corrupt {k} in case {i}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            entries.append(json.dumps(row, ensure_ascii=False))
    (OUTPUT / "examples.jsonl").write_text("\n".join(entries) + "\n")
    print(f"Verified {len(entries)} image and ground-truth pairs in {OUTPUT}")


if __name__ == "__main__":
    main()
