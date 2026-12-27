import json
import torch
from types import SimpleNamespace
from src.baselines.text2event.upstream_decoding import UpstreamConstraint
from src.baselines.text2event.convert import to_unified
from src.baselines.text2event.decoding import TreeConstraint, ConstraintDeadEnd
from src.metrics.evaluator import Evaluator
from src.baselines.text2event.batch_generation import generate_batches


def score_by_id(predictions, golds):
    def index(rows):
        result={}
        for row in rows:
            if row['id'] in result: raise ValueError('Duplicate evaluation ID')
            result[row['id']]=row
        return result
    pred=index(predictions); gold=index(golds)
    if pred.keys()!=gold.keys(): raise ValueError('Prediction/gold IDs differ')
    ids=sorted(gold)
    return Evaluator().evaluate_on_all_sample(
        [json.dumps({'events': pred[i]['events']}, ensure_ascii=False) for i in ids],
        [gold[i] for i in ids],
    )


@torch.no_grad()
def evaluate_model(model, tokenizer, golds, schema_path, config, device):
    model.eval();predictions=[];diagnostics=[]
    decoder = config.get('constraint_decoder', 'project-constrained')
    original_text = config.get('original_text', False)
    limits = config.get('constraint_repetition_limits', {}).get(schema_path.parent.name, {})

    def make_constraint(sample, input_ids, source_ids):
        if decoder == 'unconstrained':
            return SimpleNamespace(repetition_policy='unconstrained', event_repeat_limit=None,
                                   argument_repeat_limit=None, budget_constrained=False)
        if decoder in {'upstream', 'upstream-compatible', 'upstream-exact'}:
            return UpstreamConstraint(tokenizer, schema_path, source_ids,
                                      resolve_label_prefixes=decoder != 'upstream-exact')
        return TreeConstraint(tokenizer, schema_path, input_ids, original_tokens=sample['tokens'],
                              max_new_tokens=config['generation_max_new_tokens'],
                              repetition_policy=config.get('constraint_repetition_policy', 'source-occurrence'),
                              event_repeat_limit=limits.get('event_repeat_limit', 1),
                              argument_repeat_limit=limits.get('argument_repeat_limit', 1))

    for sample, constraint, issue in generate_batches(
        model, tokenizer, golds, config.get('full_source_prefix', ''), config, device, make_constraint
    ):
        issue.update(ambiguities=[], constraint_policy=constraint.repetition_policy, decoder=decoder,
                     event_repeat_limit=constraint.event_repeat_limit,
                     argument_repeat_limit=constraint.argument_repeat_limit)
        pred = dict(id=sample['id'], text=sample['text'], tokens=sample['tokens'], events=[])
        if issue['status'] == 'ok':
            try:
                pred = to_unified(
                    issue['generated'], sample['id'], sample['text'], sample['tokens'],
                    ambiguity_policy=config['span_policy'], diagnostics=issue['ambiguities'],
                    surface_normalizer=tokenizer.backend_tokenizer.normalizer.normalize_str,
                    original_text=original_text,
                )
            except (ValueError, KeyError, ConstraintDeadEnd) as exc:
                issue.update(status='invalid_prediction', reason=str(exc))
        predictions.append(pred)
        diagnostics.append(issue)
    return score_by_id(predictions,golds),predictions,diagnostics
