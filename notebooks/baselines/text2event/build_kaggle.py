"""Package the local Text2Event Curated-v3 runtime and private Kaggle notebooks."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

REPO = Path(__file__).resolve().parents[3]
DATASETS = ("VHE", "GENEVA", "BKEE", "PHEE")
MANIFEST = "text2event-runtime-manifest.json"

SETUP = '''
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

inputs = Path("/kaggle/input")
root = Path("/kaggle/working/text2event-runtime")
archives = list(inputs.rglob(ARCHIVE))
manifests = list(inputs.rglob(MANIFEST))
if len(archives) == 1:
    archive = zipfile.ZipFile(archives[0])
    read_file = archive.read
elif len(manifests) == 1:
    archive = None
    read_file = lambda name: (manifests[0].parent / name).read_bytes()
else:
    raise FileNotFoundError(f"Attach {OWNER}/{BUNDLE_SLUG}")
try:
    raw = read_file(MANIFEST)
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected Text2Event runtime manifest")
    for name, expected in json.loads(raw)["files"].items():
        target = root / name
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Unsafe runtime path: {name}")
        payload = read_file(name)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Runtime checksum mismatch: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
finally:
    if archive is not None:
        archive.close()
print("DATA_PREFLIGHT verified", DATASET, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.14.1",
                "sentencepiece==0.2.1", "protobuf"], check=True)
'''

RUN = '''
working = Path("/kaggle/working")
bundle = root / "bundle"
smoke_bundle = working / "text2event-smoke-input"
smoke_dataset = smoke_bundle / DATASET
smoke_dataset.mkdir(parents=True, exist_ok=False)
shutil.copytree(bundle / "tokenizer", smoke_bundle / "tokenizer")
source = bundle / DATASET
shutil.copy2(source / "event.schema", smoke_dataset / "event.schema")
for split, count in (("train", 8), ("dev", 4)):
    for suffix in ("json", "gold.jsonl"):
        name = f"{split}.{suffix}"
        rows = (source / name).read_text().splitlines()
        assert len(rows) >= count
        (smoke_dataset / name).write_text("\\n".join(rows[:count]) + "\\n")
env = dict(os.environ, TOKENIZERS_PARALLELISM="false", PYTHONHASHSEED="42")
base = [sys.executable, "-u", "-m", "scripts.train_text2event", "--dataset", DATASET,
        "--config", str(root / "configs/text2event/curated-v3-fair.json"),
        "--gradient-checkpointing", "--prune-completed-state", "--progress-every", "64",
        "--device", "cuda:0"]
smoke_output = working / f"{DATASET}-smoke"
subprocess.run(base + ["--bundle", str(smoke_bundle), "--output", str(smoke_output),
                       "--epochs", "1", "--substructure-epochs", "1"], cwd=root, env=env, check=True)
assert (smoke_output / "completion.json").is_file()
for checkpoint in smoke_output.glob("*/*.pt"):
    checkpoint.unlink()
print("SMOKE_COMPLETE", DATASET, flush=True)
subprocess.run(base + ["--bundle", str(bundle), "--output", str(working / f"{DATASET}-full"),
                       "--final-evaluation"], cwd=root, env=env, check=True)
'''


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def code_cell(source):
    compile(source, "<Text2Event Kaggle cell>", "exec")
    return dict(cell_type="code", metadata={}, source=source.splitlines(keepends=True),
                outputs=[], execution_count=None)


def build(output, bundle, owner, datasets=DATASETS):
    scope = "-".join(name.lower() for name in datasets)
    slug = f"text2event-curated-v3-{scope}"
    archive_name = f"{slug}.zip"
    input_dir = output / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    files = {
        str(path.relative_to(REPO)): path
        for folder in ("src/baselines/text2event", "src/data", "src/unified_format", "src/metrics")
        for path in sorted((REPO / folder).glob("*.py"))
    }
    for name in ("scripts/train_text2event.py", "configs/text2event/curated-v3-fair.json"):
        files[name] = REPO / name
    files.update({f"bundle/{path.relative_to(bundle)}": path
                  for folder in (*datasets, "tokenizer")
                  for path in sorted((bundle / folder).rglob("*")) if path.is_file()})

    audit = json.loads((bundle / "report.json").read_text())
    for name in datasets:
        for split in ("train", "dev", "test"):
            key = f"bundle/{name}/{split}.gold.jsonl"
            if hashlib.sha256(files[key].read_bytes()).hexdigest() != audit[name][split]["gold_sha256"]:
                raise ValueError(f"Gold changed after preparation: {key}")
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    manifest = json.dumps({"files": hashes}, sort_keys=True).encode()
    with zipfile.ZipFile(input_dir / archive_name, "w", zipfile.ZIP_DEFLATED) as z:
        for name, path in files.items():
            z.write(path, name)
        z.writestr(MANIFEST, manifest)
    write_json(input_dir / "dataset-metadata.json", {
        "id": f"{owner}/{slug}", "title": f"Text2Event Curatedv3 {' '.join(datasets)}",
        "licenses": [{"name": "other"}],
    })
    for dataset in datasets:
        path = output / dataset
        path.mkdir(exist_ok=True)
        title = f"Baseline Text2Event {dataset} Curatedv3"
        filename = f"{title}.ipynb"
        options = {"DATASET": dataset, "OWNER": owner, "BUNDLE_SLUG": slug, "ARCHIVE": archive_name,
                   "MANIFEST": MANIFEST, "MANIFEST_SHA": hashlib.sha256(manifest).hexdigest()}
        header = "".join(f"{key} = {value!r}\n" for key, value in options.items())
        intro = (f"# {title}\n\n"
                 "Train Text2Event on the shared Curated-v3 splits. Full DEV average F1 selects the "
                 "checkpoint. DEV and TEST use generation batch size 4 and a 512-token generation cap.")
        write_json(path / filename, dict(
            nbformat=4, nbformat_minor=4,
            metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            cells=[dict(cell_type="markdown", metadata={}, source=intro.splitlines(keepends=True)),
                   code_cell(header + SETUP), code_cell(RUN)],
        ))
        write_json(path / "kernel-metadata.json", {
            "id": f"{owner}/baseline-text2event-{dataset.lower()}-curatedv3", "title": title,
            "code_file": filename, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{owner}/{slug}"], "machine_shape": "NvidiaTeslaT4",
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--bundle", type=Path, default=REPO / "data/processed/text2event-curated-v3")
    args = parser.parse_args()
    build(args.output, args.bundle, args.owner, tuple(dict.fromkeys(args.datasets)))
