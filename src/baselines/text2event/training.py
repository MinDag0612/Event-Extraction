"""Basic training components. No generation/evaluation or best-checkpoint claim."""
import json
import math
from pathlib import Path
import struct
import torch
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer, PreTrainedConfig
from src.baselines.text2event.convert import convert, convert_substructure


def load_model_config(model_name, revision=None):
    # Read the explicit upstream value: transformers 5.14.1 can overwrite the
    # serialized mT5 tie_word_embeddings=False with its class default True.
    raw, _ = PreTrainedConfig.get_config_dict(model_name, revision=revision)
    model_config = AutoConfig.from_pretrained(model_name, revision=revision)
    if 'tie_word_embeddings' in raw:
        model_config.tie_word_embeddings = raw['tie_word_embeddings']
    return model_config


def embedding_report(model):
    inp = model.get_input_embeddings().weight
    out = model.get_output_embeddings().weight
    tied = inp.data_ptr() == out.data_ptr()
    if tied != bool(model.config.tie_word_embeddings):
        raise ValueError('Embedding sharing differs from explicit pretrained configuration')
    if not torch.isfinite(inp).all() or not torch.isfinite(out).all():
        raise ValueError('Nonfinite pretrained embedding weights')
    return {'tie_word_embeddings': model.config.tie_word_embeddings,
            'actually_tied': tied, 'input_vocab': inp.shape[0],
            'output_vocab': out.shape[0]}


def equivalent_tokenizer_backends(saved, reference):
    left, right = [json.loads(tokenizer.backend_tokenizer.to_str())
                   for tokenizer in (saved, reference)]
    if left == right:
        return True
    if any(payload.get('model', {}).get('type') != 'Unigram' for payload in (left, right)):
        return False
    # JSON round trips can emit a different decimal spelling of the same
    # SentencePiece float32 score. Keep every other tokenizer field exact.
    for payload in (left, right):
        payload['model']['vocab'] = [
            (piece, struct.pack('!f', score)) for piece, score in payload['model']['vocab']
        ]
    return left == right


def load_components(config, tokenizer_path):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    reference = AutoTokenizer.from_pretrained(config['model_name'], revision=config['model_revision'])
    reference.add_special_tokens({'additional_special_tokens': config['additional_special_tokens']})
    if tokenizer.get_vocab() != reference.get_vocab():
        raise ValueError('Saved tokenizer vocabulary differs from pinned revision plus markers')
    if not equivalent_tokenizer_backends(tokenizer, reference):
        raise ValueError('Tokenizer settings or SentencePiece scores differ from pinned tokenizer')
    for marker in config['additional_special_tokens']:
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
            raise ValueError(f'Invalid marker: {marker}')
    model_config = load_model_config(config['model_name'], config['model_revision'])
    model = AutoModelForSeq2SeqLM.from_pretrained(config['model_name'], revision=config['model_revision'], config=model_config)
    before = embedding_report(model)
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
    model.text2event_load_report = {'before_resize': before, 'after_resize': embedding_report(model)}
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        raise ValueError('Input embedding vocabulary mismatch')
    if model.get_output_embeddings().weight.shape[0] != len(tokenizer):
        raise ValueError('Output embedding vocabulary mismatch')
    return model, tokenizer


class BundleDataset(Dataset):
    def __init__(self, folder, split, tokenizer, max_source_length, max_target_length, stage="full",
                 source_prefix="", original_text=False):
        if stage not in {"full", "trigger", "substructure"}: raise ValueError("Unknown curriculum stage")
        folder = Path(folder)
        rows = [json.loads(line) for line in (folder / f'{split}.json').read_text().splitlines()]
        gold = [json.loads(line) for line in (folder / f'{split}.gold.jsonl').read_text().splitlines()]
        if len(rows) != len(gold) or not rows:
            raise ValueError('Empty or misaligned bundle')
        self.examples = []
        seen = set()
        for row, sample in zip(rows, gold):
            if sample['id'] in seen or convert(sample, original_text) != row:
                raise ValueError(f'Bundle alignment/content mismatch: {sample["id"]}')
            seen.add(sample['id'])
            source = tokenizer(source_prefix + row['text'], truncation=False)
            target_text = row['event']
            if stage == "trigger":
                import copy
                simplified = copy.deepcopy(sample)
                for event in simplified['events']: event['arguments'] = []
                target_text = convert(simplified, original_text)['event']
            if stage == 'substructure':
                target_text = convert_substructure(sample, original_text)['event']
            target = tokenizer(target_text, truncation=False)['input_ids']
            target_overflow = max_target_length is not None and len(target) > max_target_length
            if len(source['input_ids']) > max_source_length or target_overflow:
                raise ValueError(f'Length overflow (no truncation): {sample["id"]}')
            self.examples.append({'id': sample['id'], 'input_ids': source['input_ids'],
                                  'attention_mask': source['attention_mask'], 'labels': target})

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class BatchCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, rows):
        batch = self.tokenizer.pad([{k: r[k] for k in ['input_ids', 'attention_mask']} for r in rows],
                                   padding=True, return_tensors='pt')
        labels = torch.full((len(rows), max(len(r['labels']) for r in rows)), -100, dtype=torch.long)
        for i, row in enumerate(rows):
            labels[i, :len(row['labels'])] = torch.tensor(row['labels'])
        batch['labels'] = labels
        batch['ids'] = [r['id'] for r in rows]
        return batch


def train_epoch(model, loader, optimizer, scheduler, device, accumulation=1, max_grad_norm=1.0, progress_every=0, step_observer=None):
    if accumulation < 1 or len(loader) == 0:
        raise ValueError('Require positive accumulation and nonempty loader')
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.; count = 0; updates = 0
    for index, batch in enumerate(loader):
        values = {k: v.to(device) for k, v in batch.items() if k != 'ids'}
        # Count actual microbatches in the final accumulation window.
        window_start = (index // accumulation) * accumulation
        window_size = min(accumulation, len(loader) - window_start)
        loss = model(**values).loss
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f'Nonfinite loss at batch {index}')
        (loss / window_size).backward()
        total += loss.item(); count += 1
        if progress_every and (index+1)%progress_every==0:
            print(json.dumps({'batch':index+1,'batches':len(loader),'loss':loss.item()}),flush=True)
        if (index + 1) % accumulation == 0 or index + 1 == len(loader):
            gradient_norm=torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
            if step_observer is not None:step_observer.before_step(model,optimizer,gradient_norm)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            if step_observer is not None:step_observer.after_step(model)
            updates += 1
    return {'mean_microbatch_loss': total / count, 'optimizer_updates': updates}
