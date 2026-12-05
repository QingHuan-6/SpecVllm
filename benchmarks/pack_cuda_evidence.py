"""打包原始实验、图表和复现记录，并生成 SHA-256 清单。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


RUNS = (
    "2026-12-04-qwen3-1.7b-cuda-upstream-fa2",
    "2026-12-04-structured-json",
    "2026-12-04-tree-reference",
    "2026-12-04-kv-quantization",
    "2026-12-04-qwen3-4b-awq",
    "2026-12-04-cuda-w8a8-and-sparse",
    "2026-12-04-cuda-fusion-and-verifier",
    "2026-12-04-cuda-quality-online",
    "2026-12-05-cuda-followup",
    "2026-12-05-cuda-ablation",
    "2026-12-05-cuda-final-sweep",
    "cuda-summary",
)
EXTENSIONS = {".csv", ".json", ".jsonl", ".log", ".png", ".sh", ".stderr", ".svg", ".txt"}


def checksum(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--ascend-repo", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    files = {}
    for name in RUNS:
        for path in sorted((args.experiments / name).glob("*")):
            if path.is_file() and not path.is_symlink() and path.suffix in EXTENSIONS:
                files[f"experiments/{name}/{path.name}"] = path
    for path in [source / "plan.md", *sorted((source / "docs").glob("*.md"))]:
        files[path.relative_to(source).as_posix()] = path
    if args.ascend_repo:
        files["docs/ascend.md"] = args.ascend_repo / "docs" / "ascend.md"
    current = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "source_checkout": current,
        "upstream_baseline": "bb823b3e06983d71485a8e1f23715ebd87d98ef8",
        "datasets_not_included": {
            path.name: checksum(path) for path in sorted((args.experiments / "datasets").glob("mmlu-*.parquet"))
        },
        "files": {name: {"bytes": path.stat().st_size, "sha256": checksum(path)} for name, path in files.items()},
    }
    if args.ascend_repo:
        manifest["ascend_checkout"] = subprocess.check_output(
            ["git", "-C", str(args.ascend_repo), "rev-parse", "HEAD"], text=True,
        ).strip()
    with ZipFile(args.archive, "x", ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in files.items():
            archive.write(path, name)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    with ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive integrity check failed")
    print(f"{len(files)} files archived in {args.archive}")


if __name__ == "__main__":
    main()
