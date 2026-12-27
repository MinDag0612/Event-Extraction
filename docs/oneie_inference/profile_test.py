"""Measure OneIE full TEST inference in a fresh process."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from time import monotonic
from src.data.unified import read_rows, validate
from src.baselines.oneie.shared import PROTOCOL, graph_to_unified, dump_json, dump_rows
from scripts.prepare_oneie import sha
from scripts.setup_oneie import REVISION, verify_source
from src.metrics.evaluator import Evaluator


def preflight(prepared, source):
    report=json.loads((prepared/'preparation_report.json').read_text())
    for name,expected in report['files'].items():
        if sha(prepared/name)!=expected:raise ValueError(f'Prepared artifact changed: {name}')
    verify_source(source)
    if (source/'.git').exists():
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
        if revision!=REVISION:raise ValueError('Wrong external revision')
    vocab=json.loads((prepared/'vocabs.json').read_text())
    result={};all_ids=set()
    for split in ('train','dev','test'):
        data=read_rows(prepared/f'{split}.jsonl');gold=read_rows(prepared/'gold'/f'{split}.jsonl')
        if [r['sent_id'] for r in data]!=[r['id'] for r in gold]:raise ValueError('Gold coverage mismatch')
        if not data:raise ValueError('Empty split')
        for row,g in zip(data,gold):
            validate(g)
            if row['sent_id'] in all_ids:raise ValueError('Duplicate split ID')
            all_ids.add(row['sent_id'])
            if row['tokens']!=g['tokens'] or row['sentence']!=g['text']:raise ValueError('Input mismatch')
            if len(row['pieces'])!=sum(row['token_lens']) or len(row['token_lens'])!=len(row['tokens']):raise ValueError('Piece alignment mismatch')
            if not all(n>0 for n in row['token_lens']) or len(row['pieces'])+2>report['max_length']:raise ValueError('Invalid encoder length')
            occupied=set();entities={e['id']:e for e in row['entity_mentions']}
            if len(entities)!=len(row['entity_mentions']):raise ValueError('Duplicate entities')
            for e in entities.values():
                positions=set(range(e['start'],e['end']))
                if not positions or not 0<=e['start']<e['end']<=len(row['tokens']) or positions&occupied:raise ValueError('Invalid projected entity')
                occupied.update(positions)
            occupied=set()
            for e in row['event_mentions']:
                if e['event_type'] not in vocab['event_type']:raise ValueError('Unknown event label')
                t=e['trigger'];positions=set(range(t['start'],t['end']))
                if not positions or not 0<=t['start']<t['end']<=len(row['tokens']) or positions&occupied:raise ValueError('Invalid projected trigger')
                occupied.update(positions);seen=set()
                for a in e['arguments']:
                    if a['entity_id'] not in entities or a['role'] not in vocab['role_type'] or a['entity_id'] in seen:raise ValueError('Invalid projected argument')
                    seen.add(a['entity_id'])
        result[split]=len(data)
    return dict(dataset=report['dataset'],splits=result,prepared_sha256=sha(prepared/'preparation_report.json'),
                protocol=PROTOCOL,source_manifest_sha256=sha(source/'.curated-patch.json'),
                runner_sha256=sha(Path(__file__)),
                scorer_sha256=sha(Path(sys.modules[Evaluator.__module__].__file__)),
                ready_for_smoke=True,training_started=False)


def require_smoke(smoke_run, receipt):
    if smoke_run is None:
        raise ValueError('Full training requires --smoke-run pointing to a completed smoke run')
    completed=json.loads((smoke_run/'completed.json').read_text())
    previous=json.loads((smoke_run/'run.json').read_text())
    if not completed.get('smoke') or not previous.get('smoke') or not completed.get('checkpoint_reloaded'):
        raise ValueError('Not a completed smoke test')
    for key in ('dataset','prepared_sha256','source_manifest_sha256','runner_sha256','scorer_sha256','protocol','global_features'):
        if previous.get(key)!=receipt.get(key):raise ValueError(f'Smoke run mismatch: {key}')
    required={'run.json','config.json','best.pt','scores.json','epochs.jsonl','predictions.dev.jsonl'}
    if not required.issubset(completed.get('files',{})):raise ValueError('Incomplete smoke artifacts')
    for name,expected in completed['files'].items():
        if Path(name).name!=name:raise ValueError('Unsafe smoke artifact path')
        if sha(smoke_run/name)!=expected:raise ValueError(f'Smoke artifact changed: {name}')


def execute(args, receipt):
    # Imports and model allocation happen only after explicit execution.
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import BertTokenizer, BertModel, BertConfig, get_linear_schedule_with_warmup
    if not args.cpu and not torch.cuda.is_available():raise RuntimeError('No CUDA; use --cpu only for an intentional CPU test')
    if args.output.exists():raise FileExistsError('Run output already exists; choose a new directory')

    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    sys.path.insert(0,str(args.oneie.resolve()))
    from config import Config
    from data import IEDataset
    from model import OneIE
    from util import load_valid_patterns
    args.output.mkdir(parents=True)
    prep=json.loads((args.prepared/'preparation_report.json').read_text())
    vocab=json.loads((args.prepared/'vocabs.json').read_text())
    tokenizer=BertTokenizer.from_pretrained(prep['tokenizer_name'],revision=prep['tokenizer_revision'],do_lower_case=False)
    actual=hashlib.sha256(json.dumps(tokenizer.get_vocab(),sort_keys=True).encode()).hexdigest()
    if actual!=prep['tokenizer_vocab_sha256']:raise ValueError('Tokenizer differs from preparation')
    class RuntimeConfig(Config):
        @property
        def bert_config(self):
            return BertConfig.from_pretrained(prep['tokenizer_name'],revision=prep['tokenizer_revision'])
    config=RuntimeConfig(bert_model_name=prep['tokenizer_name'],use_gpu=not args.cpu,
                         symmetric_relations=[],use_global_features=args.global_features,coref=False)
    config.beam_size=args.beam_size
    device=torch.device('cpu' if args.cpu else 'cuda:0')
    source=args.prepared
    splits = ('test',)
    datasets={};gold={}
    for split in splits:
        ds=IEDataset(str(source/f'{split}.jsonl'),gpu=not args.cpu,max_length=prep['max_length'],ignore_title=False,
                     relation_directional=False,symmetric_relations=[],coref=False)
        expected=[r['sent_id'] for r in ds.data]
        ds.numberize(tokenizer,vocab)
        if len(ds)!=len(expected):raise ValueError('Numberization lost records')
        datasets[split]=ds
        full={r['id']:r for r in read_rows(args.prepared/'gold'/f'{split}.jsonl')}
        gold[split]=[full[rid] for rid in expected]
    valid=load_valid_patterns(str(args.prepared/'patterns'),vocab)
    model=OneIE(config,vocab,valid)

    info=json.loads(Path('origin.json').read_text())
    path=Path(info['path'])
    assert sha(path)==info['sha256']
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['epoch']==info['epoch'] and state['vocabs']==vocab
    assert state['prepared_sha256']==receipt['prepared_sha256']
    assert state['config']['beam_size']==args.beam_size and not state['config']['use_global_features']
    model.load_state_dict(state['model'],strict=True)
    del state
    model.to(device)
    def evaluate(split):
        predictions=[];lookup={r['id']:r for r in gold[split]}
        model.eval()
        torch.cuda.synchronize(device)
        loaded=torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start=monotonic()
        with torch.no_grad():
            for batch in DataLoader(datasets[split], batch_size=args.eval_batch_size,
                                    shuffle=False, collate_fn=datasets[split].collate_fn):
                graphs=model.predict(batch)
                for graph,rid in zip(graphs,batch.sent_ids):
                    graph.clean(relation_directional=False,symmetric_relations=[])
                    predictions.append(graph_to_unified(graph,lookup[rid],vocab))
        if [row['id'] for row in predictions] != [row['id'] for row in gold[split]]:
            raise ValueError('Prediction and gold IDs differ')

        torch.cuda.synchronize(device)
        elapsed=monotonic()-start
        peak=torch.cuda.max_memory_allocated(device)
        assert len(predictions)==info['samples']
        pred_file=args.output/'predictions.test.jsonl'
        dump_rows(pred_file,predictions)
        scores=Evaluator().evaluate_on_all_sample([json.dumps({'events':r['events']},ensure_ascii=False) for r in predictions],gold[split])
        info.pop('path')
        info.update(gpu=torch.cuda.get_device_name(device),torch_version=str(torch.__version__),cuda=torch.version.cuda,
                    batch=args.eval_batch_size,beam=args.beam_size,seconds=elapsed,
                    loaded_bytes=loaded,peak_bytes=peak,peak_gib=peak/2**30,extra_bytes=peak-loaded,
                    predictions_match=sha(pred_file)==info['expected_predictions'],prediction_sha256=sha(pred_file),scores=scores)
        dump_json(args.output/'memory.json',info)
        print('MEASURED',json.dumps(info),flush=True)
    evaluate('test')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--oneie',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--smoke-run',type=Path)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--micro-batch',type=int,default=1)
    p.add_argument('--accumulate',type=int,default=8)
    p.add_argument('--eval-batch-size', type=int, default=4)
    p.add_argument('--beam-size',type=int,default=5)
    p.add_argument('--global-features', action='store_true')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--resume-from', type=Path)
    p.add_argument('--threshold', type=float, default=0.001)
    p.add_argument('--grace-epochs', type=int, default=2)
    args=p.parse_args()
    if args.patience < 0 or args.grace_epochs < 0 or not 0 <= args.threshold < 1:
        p.error('Invalid early stopping settings')
    if min(args.epochs, args.micro_batch, args.accumulate, args.eval_batch_size, args.beam_size) < 1:
        p.error('Epochs, batch sizes, accumulation and beam size must be positive')
    receipt=preflight(args.prepared,args.oneie)
    receipt['global_features']=args.global_features
    print(json.dumps(receipt,indent=2))
    if args.execute:execute(args,receipt)
    else:print('Preflight only. No model loaded or training started. Review before adding --execute.')

if __name__=='__main__':main()
