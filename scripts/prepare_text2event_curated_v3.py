"""Build a full-data Text2Event bundle from the gold used by the other baselines."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from src.baselines.text2event.convert import convert, convert_substructure, parse, records, write_schema
from src.data.unified import read_rows
from src.unified_format.event_schema import EventSchema
from src.unified_format.schema import Schema

SPLITS = ("train", "dev", "test")
COUNTS = {
    "BKEE": (12601, 4675, 4042),
    "GENEVA": (1968, 783, 933),
    "PHEE": (2898, 961, 968),
    "VHE": (3293, 412, 406),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lengths(tokenizer, texts):
    return [len(tokens) for tokens in tokenizer(texts, truncation=False)["input_ids"]]


def build_dataset(stage, name, source, tokenizer, config):
    paths = {split: source / f"{split}.jsonl" for split in SPLITS}
    gold = {split: read_rows(path) for split, path in paths.items()}
    if tuple(len(rows) for rows in gold.values()) != COUNTS[name]:
        raise ValueError(f"{name}: split counts differ from the shared Curated-v3 gold")
    ids = [row["id"] for rows in gold.values() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name}: duplicate IDs across the shared splits")
    train_events = [event for row in gold["train"] for event in row["events"]]
    types = sorted({event["event_type"] for event in train_events})
    roles = sorted({arg["role"] for event in train_events for arg in event["arguments"]})
    folder = stage / name
    folder.mkdir()
    write_schema(Schema([EventSchema(name, roles) for name in types]), folder / "event.schema")

    report = {}
    for split, rows in gold.items():
        trees = [convert(row, original_text=True) for row in rows]
        leaves = [convert_substructure(row, original_text=True) for row in rows]
        for row, tree in zip(rows, trees):
            if parse(tree["event"]) != records(row, original_text=True):
                raise ValueError(f"{name}: tree roundtrip changed {row['id']}")
        source_lengths = lengths(tokenizer, [config["full_source_prefix"] + row["text"] for row in trees])
        short_source_lengths = lengths(tokenizer, [config["substructure_source_prefix"] + row["text"] for row in trees])
        tree_lengths = lengths(tokenizer, [row["event"] for row in trees])
        leaf_lengths = lengths(tokenizer, [row["event"] for row in leaves])
        generation_cap = config["generation_max_new_tokens"]
        samples_over_budget = {str(generation_cap): sum(length > generation_cap for length in tree_lengths)}
        if max(max(source_lengths), max(short_source_lengths)) > config["max_source_length"]:
            raise ValueError(f"{name}/{split}: update the input cap to preserve all samples")
        target_cap = config["max_target_length"]
        if split == "train" and target_cap is not None and max(max(tree_lengths), max(leaf_lengths)) > target_cap:
            raise ValueError(f"{name}/{split}: update the training target cap to preserve all labels")
        unknown_types = set()
        unknown_roles = set()
        for row in rows:
            for event in row["events"]:
                if event["event_type"] not in types:
                    unknown_types.add(event["event_type"])
                unknown_roles.update(arg["role"] for arg in event["arguments"] if arg["role"] not in roles)
        with (folder / f"{split}.json").open("w", encoding="utf-8") as stream:
            for row in trees:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        (folder / f"{split}.gold.jsonl").write_bytes(paths[split].read_bytes())
        report[split] = dict(
            samples=len(rows), gold_sha256=digest(paths[split]),
            max_source=max(max(source_lengths), max(short_source_lengths)),
            max_full_target=max(tree_lengths), max_substructure_target=max(leaf_lengths),
            gold_full_targets_over_generation_cap=samples_over_budget,
            event_types_absent_from_train=sorted(unknown_types),
            roles_absent_from_train=sorted(unknown_roles),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oneie-vhe-geneva", type=Path, required=True,
                        help="Directory containing VHE/gold and GENEVA/gold")
    parser.add_argument("--oneie-bkee-phee", type=Path, required=True,
                        help="Directory containing BKEE/gold and PHEE/gold")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Pinned Text2Event tokenizer directory")
    parser.add_argument("--config", type=Path, default=Path("configs/text2event/curated-v3-fair.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    config = json.loads(args.config.read_text())
    if not config.get("original_text"):
        parser.error("This bundle requires original_text=true.")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        shutil.copytree(args.tokenizer, stage / "tokenizer")
        report = {}
        for name in COUNTS:
            prepared = args.oneie_vhe_geneva if name in ("VHE", "GENEVA") else args.oneie_bkee_phee
            report[name] = build_dataset(stage, name, prepared / name / "gold", tokenizer, config)
        (stage / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        stage.rename(args.output)
    print(args.output / "report.json")


if __name__ == "__main__":
    main()
