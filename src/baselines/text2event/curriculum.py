"""Flat substructure evaluation used to select the stage-1 checkpoint."""
import torch
from src.baselines.text2event.convert import convert_substructure, parse
from src.baselines.text2event.upstream_decoding import UpstreamConstraint
from src.baselines.text2event.batch_generation import generate_batches
from src.baselines.text2event.decoding import TreeConstraint


def leaf_set(sequence, normalize):
    records = parse(sequence)
    if any(record['roles'] for record in records):
        raise ValueError('Substructure must be flat')
    return {(record['type'], normalize(record['trigger'])) for record in records}


@torch.no_grad()
def evaluate_substructure(model, tokenizer, samples, schema_path, config, device):
    model.eval(); tp = fp = fn = 0; issues = []
    normalize = tokenizer.backend_tokenizer.normalizer.normalize_str
    prefix = config.get('substructure_source_prefix', 'span: ')
    original_text = config.get('original_text', False)
    limits = config.get('constraint_repetition_limits', {}).get(schema_path.parent.name, {})

    def make_constraint(sample, input_ids, source_ids):
        if config.get('substructure_constraint_decoder') == 'project-constrained':
            return TreeConstraint(tokenizer, schema_path, input_ids, original_tokens=sample['tokens'],
                                  flat=True, flat_repeat_limit=limits.get('flat_repeat_limit', 1),
                                  max_new_tokens=config['generation_max_new_tokens'])
        return UpstreamConstraint(tokenizer, schema_path, source_ids, flat=True)

    for sample, _, issue in generate_batches(model, tokenizer, samples, prefix, config, device, make_constraint):
        predicted = set()
        if issue['status'] == 'ok':
            try:
                predicted = leaf_set(issue['generated'], normalize)
            except (ValueError, KeyError) as exc:
                issue.update(status='invalid_prediction', reason=str(exc))
        # Gold is used only for scoring, never to select legal next tokens.
        gold = leaf_set(convert_substructure(sample, original_text)['event'], normalize)
        tp += len(predicted & gold); fp += len(predicted-gold); fn += len(gold-predicted)
        issues.append(issue)
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    return {'precision':precision,'recall':recall,'f1':f1}, issues
