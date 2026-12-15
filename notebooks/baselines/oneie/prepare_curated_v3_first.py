"""Prepare curated-v3 for OneIE without dropping source IDs."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from transformers import BertTokenizer

from src.adapter.token_spans import (
    char_to_token_span, tokenize_characters_with_offsets, tokenize_with_offsets,
)
from src.data.unified import read_rows, validate


def mentions(row):
    for event in row["events"]:
        yield from event["trigger"]
        for argument in event["arguments"]:
            yield from argument["mentions"]


def repair_geneva(row):
    tokens = row["tokens"]
    for mention in mentions(row):
        start, end = mention["span"]
        if "".join(tokens[start:end]) == "".join(mention["text"].split()):
            continue
        shifted = [start + 1, end + 1]
        if "".join(tokens[shifted[0]:shifted[1]]) != "".join(mention["text"].split()):
            raise ValueError(f"Unexpected misalignment for {row['id']}")
        mention["span"] = shifted


def retokenize_long_row(row, tokenizer):
    if sum(len(tokenizer.tokenize(token)) or 1 for token in row["tokens"]) <= 510:
        return False
    text = row["text"]
    char_offsets = [i for i, char in enumerate(text) if not char.isspace()]
    tokens, offsets = tokenize_with_offsets(text)
    for mention in mentions(row):
        start, end = mention["span"]
        mention["span"] = list(char_to_token_span(
            text, offsets, (char_offsets[start], char_offsets[end - 1] + 1)
        ))
    row["tokens"] = tokens
    return True


def bkee_line(source, document):
    row = dict(id=source["id"], text=source["text"], tokens=[], events=[])
    if not row["text"].strip():
        if source["document_events"]:
            raise ValueError(f"Blank line has events: {row['id']}")
        row.update(text="[UNK]", tokens=["[UNK]"])
        return row, "encoded whitespace-only source line with an empty-event sentinel"
    text = document["text"]
    offsets = [i for i, char in enumerate(text) if not char.isspace()]
    start, end = source["char_span"]
    row["events"] = [copy.deepcopy(item["annotation"]) for item in source["document_events"]]
    spans = []
    for mention in mentions(row):
        left, right = mention["span"]
        spans.append((mention, mention.get("char_span", (offsets[left], offsets[right - 1] + 1))))
    context_start = min([start] + [span[0] for _, span in spans])
    context_end = max([end] + [span[1] for _, span in spans])
    row["text"] = text[context_start:context_end]
    row["tokens"], local = tokenize_characters_with_offsets(row["text"])
    for mention, (left, right) in spans:
        span = (left - context_start, right - context_start)
        mention["span"] = list(char_to_token_span(row["text"], local, span))
        if "char_span" in mention:
            mention["char_span"] = list(span)
    return row, ("expanded context to preserve cross-line annotation"
                 if (context_start, context_end) != (start, end) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=("VHE", "GENEVA", "BKEE", "PHEE"),
                        default=("VHE", "GENEVA"))
    args = parser.parse_args()
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-multilingual-cased", revision="3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
        local_files_only=True,
    )
    files = {}
    changes = {}
    for dataset in args.datasets:
        folder = args.output / dataset
        folder.mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev", "test"):
            relative = f"{dataset}/{split}.jsonl"
            source_path = args.source / relative
            if dataset == "BKEE":
                source_path = args.source / "BKEE-source-lines" / f"{split}.jsonl"
                documents = {row["id"]: row for row in read_rows(args.source / relative)}
            with source_path.open() as source, (args.output / relative).open("w") as dest:
                for line in source:
                    row = json.loads(line)
                    notes = []
                    if dataset == "BKEE":
                        row, note = bkee_line(row, documents[row["document_id"]])
                        if note:
                            notes.append(note)
                    if dataset in ("VHE", "BKEE") and retokenize_long_row(row, tokenizer):
                        notes.append("retokenized without truncation")
                    if dataset == "GENEVA" and row["id"] == "195_23771_4106156":
                        repair_geneva(row)
                        notes.append("aligned mention offsets to the source surfaces")
                    if notes:
                        changes[row["id"]] = notes
                    validate(row)
                    dest.write(json.dumps(row, ensure_ascii=False) + "\n")
            files[relative] = hashlib.sha256((args.output / relative).read_bytes()).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps(dict(outputs=files, changes=changes), indent=2)+"\n")


if __name__ == "__main__":
    main()
