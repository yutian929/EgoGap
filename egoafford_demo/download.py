"""Fetch pinned public inputs. Use --check to verify a pre-populated working directory."""
import argparse
import hashlib
from pathlib import Path

from prepare_examples import main as prepare_examples

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "pretrained"
CACHE = ROOT / "cache"
TEACHER = "Pantheonmonilaum/EgoAfford-Sa2VA-finetuned"
BACKBONE = "OpenGVLab/InternVL3-8B"
SAM = "facebook/sam2-hiera-large"
DATA = "Pantheonmonilaum/EgoAfford"
CHECKSUMS = {
    PRE / "model.safetensors": "121b9d0fe858281852953acbda3931c1405ef4b38d9e103c81c64a23aaaffc30",
    PRE / "sam2_hiera_large.pt": "7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b",
    CACHE / "synthetic_test_part01.zip": "204e2da11ba93a1c3279a08c3b63e35d7f657ca425145e77e06e2569865d55f7",
}
for i, sha in enumerate((
    "7ea1f92eaae35cb927e7c7b0f87568ccc046a2446aa68066dfdccb7ebbe0c7f0",
    "05f9f1bf63d946d2963bd68c9d1ee7f93bdc5fc05a9b39a3fb91734d5ef4362d",
    "904aa0f2fbdbf504cd7bce1a8ec5633ee4e3e1769b48c5b3e08369a23875aaa1",
    "50e048a88254db95e0aa397a4e4012a353eaf650a18d7b291e1522d16e83d389",
), 1):
    CHECKSUMS[PRE / "InternVL3-8B" / f"model-{i:05d}-of-00004.safetensors"] = sha


def fetch():
    from huggingface_hub import hf_hub_download, snapshot_download
    from shutil import copyfile

    snapshot_download(BACKBONE, revision="853e3a797a661694b1b8ece0cb72dc2b23e3dac9",
                      local_dir=PRE / "InternVL3-8B", ignore_patterns=["examples/*"])
    hf_hub_download(SAM, "sam2_hiera_large.pt", local_dir=PRE,
                    revision="e6a8e8809b8f1bfa2238b6d080f3d05cc76bd251")
    hf_hub_download(TEACHER, "model.safetensors", local_dir=PRE,
                    revision="1c419548379ffac55e0dceb98e04482408fa4d82")
    for filename in ("v2/synthetic/test.jsonl", "v2/synthetic_test_part01.zip"):
        path = hf_hub_download(DATA, filename, repo_type="dataset", local_dir=CACHE,
                               revision="9f4a7211ae318e4ae71220a91726a6733461c1f9")
        copyfile(path, CACHE / Path(filename).name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify existing assets without downloading")
    if not ap.parse_args().check:
        fetch()
    for path, expected in CHECKSUMS.items():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {path}")
        print("SHA-256 OK", path.name, flush=True)
    prepare_examples()
