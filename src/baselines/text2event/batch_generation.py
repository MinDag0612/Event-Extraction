"""Greedy batched generation with one independent tree constraint per sample."""

from src.baselines.text2event.decoding import ConstraintDeadEnd
from src.baselines.text2event.logit_rules import EmptyRootPenalty


def generate_batches(model, tokenizer, samples, prefix, config, device, make_constraint):
    batch_size = config.get('generation_batch_size', 1)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('generation_batch_size must be a positive integer')
    eos = tokenizer.eos_token_id
    original_text = config.get('original_text', False)
    prefix_length = 0 if original_text else len(tokenizer.encode(prefix, add_special_tokens=False))
    penalty = EmptyRootPenalty(
        tokenizer.convert_tokens_to_ids('<extra_id_0>'),
        tokenizer.convert_tokens_to_ids('<extra_id_1>'),
        tokenizer.pad_token_id,
        config.get('empty_root_penalty', 0.),
    )

    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        inputs = []
        constraints = []
        for sample in batch:
            text = sample['text'] if original_text else ' '.join(sample['tokens'])
            feature = tokenizer(prefix + text, truncation=False)
            input_ids = feature['input_ids']
            if len(input_ids) > config['max_source_length']:
                raise ValueError(f'Evaluation input overflow: {sample["id"]}')
            source_ids = (tokenizer.encode(text, add_special_tokens=False)
                          if original_text else input_ids[prefix_length:])
            constraints.append(make_constraint(sample, input_ids, source_ids))
            inputs.append(feature)

        errors = {}

        def allowed_tokens(batch_id, prefix_ids):
            # Finished sequences may still participate while other rows decode.
            if eos in prefix_ids[1:].tolist():
                return [eos]
            try:
                allowed = constraints[batch_id](batch_id, prefix_ids)
                if allowed:
                    return allowed
                raise ConstraintDeadEnd('No valid next token')
            except (ConstraintDeadEnd, ValueError, KeyError) as exc:
                errors[batch_id] = str(exc)
                return [eos]

        encoded = tokenizer.pad(inputs, padding=True, return_tensors='pt')
        callback = allowed_tokens if callable(constraints[0]) else None
        generated = model.generate(
            **{key: value.to(device) for key, value in encoded.items()},
            max_new_tokens=config['generation_max_new_tokens'],
            num_beams=1,
            do_sample=False,
            use_cache=True,
            prefix_allowed_tokens_fn=callback,
            logits_processor=[penalty],
        )
        if len(generated) != len(batch):
            raise ValueError('Generation returned the wrong number of predictions')
        for index, (sample, constraint, sequence) in enumerate(zip(batch, constraints, generated)):
            tokens = sequence.tolist()[1:]
            stopped = eos in tokens
            if stopped:
                tokens = tokens[:tokens.index(eos) + 1]
            decoded = tokenizer.decode(
                [token for token in tokens if token not in {tokenizer.pad_token_id, eos}],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            issue = dict(
                id=sample['id'], status='ok', generated=decoded, generated_tokens=len(tokens),
                budget_constrained=constraint.budget_constrained, empty_root_penalty=penalty.penalty,
            )
            if index in errors or not stopped:
                issue.update(status='invalid_prediction',
                             reason=errors.get(index, 'generation_limit_without_eos'))
            yield sample, constraint, issue
