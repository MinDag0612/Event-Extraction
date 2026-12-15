"""Build the four Kaggle notebooks from the shared OneIE runner."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATASETS = ('VHE', 'BKEE', 'PHEE', 'GENEVA')
METRICS = (
    'evaluator', 'base_metrics', 'trigger_ident', 'trigger_class',
    'argument_ident', 'argument_class',
)

SETUP = """
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

inputs = Path('/kaggle/input')
root = Path('/kaggle/working/oneie-runtime')
manifest_hash = '4636f8bf90f9da242333a4872251cce88e5e9f8f33f759c69f2045f6b56c8809'
manifests = list(inputs.rglob('bundle-manifest.json'))
bundles = list(inputs.rglob(BUNDLE_NAME + '.zip'))
assert not root.exists(), 'Start a fresh session before running again'
if len(manifests) == 1:
    shutil.copytree(manifests[0].parent, root)
elif len(bundles) == 1:
    with zipfile.ZipFile(bundles[0]) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert all((root / name).resolve().is_relative_to(root.resolve()) for name in names)
        archive.extractall(root)
else:
    raise RuntimeError(f'Attach the {BUNDLE_NAME} runtime bundle')
manifest_path = root / 'bundle-manifest.json'
assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == manifest_hash
for name, expected in json.loads(manifest_path.read_text())['files'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r',
                str(root / 'configs/oneie/requirements.txt')], check=True)
"""

RUN = """
working = Path('/kaggle/working')
smoke = working / (DATASET + '-smoke')
output = working / (DATASET + '-full')
env = dict(os.environ, PYTHONHASHSEED='42', TOKENIZERS_PARALLELISM='false')
base = [sys.executable, '-u', '-m', 'scripts.run_curated_v2',
        '--prepared', str(root / 'prepared' / DATASET), '--oneie', str(root / 'OneIE')]
if GLOBAL_FEATURES:
    base.append('--global-features')

subprocess.run(base + ['--output', str(smoke), '--execute', '--smoke'],
               cwd=root, env=env, check=True)
subprocess.run(base + ['--output', str(output), '--execute', '--smoke-run', str(smoke)],
               cwd=root, env=env, check=True)
"""


def cell(kind, source):
    result = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == 'code':
        result.update(outputs=[], execution_count=None)
    return result


def build(output, owner, version='v2', manifest_sha256=None, bundle_name=None):
    is_v3 = version == 'v3'
    bundle_name = bundle_name or f'oneie-curated-{version}'
    sources = {'scripts/run_curated_v2.py': (HERE / 'run_curated_v2.py').read_text()}
    for name in METRICS:
        path = f'src/metrics/{name}.py'
        sources[path] = (REPO / path).read_text()
    overlay = 'sources = ' + repr(sources) + '\n' + '''
for relative_path, source in sources.items():
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')
'''
    for dataset in ('VHE', 'GENEVA', 'BKEE', 'PHEE') if is_v3 else DATASETS:
        stage = output / dataset
        stage.mkdir(parents=True, exist_ok=True)
        title = f'OneIE {dataset} Curated V2 Fair Evaluation'
        notebook_title = f'OneIE Baseline {dataset}'
        if is_v3:
            title = notebook_title = f'Baseline OneIE {dataset} Curatedv3'
        notebook_filename = f'{notebook_title}.ipynb'
        notebook = {
            'nbformat': 4,
            'nbformat_minor': 4,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
            'cells': [
                cell('markdown', f'# {notebook_title}\n\n'
                     'Train from mBERT with global features disabled. '
                     'Evaluate the full DEV split each epoch, '
                     'select by average F1, and score TEST once after selection.'
                     + ('\n\nGlobal features are disabled across the four datasets to use the same '
                        'OneIE configuration. The current GENEVA role inventory and unconstrained '
                        'event–role patterns would make the dense global feature map too large '
                        'to initialize on the target runtime.' if is_v3 else '')
                     + ('\n\nBKEE retains all 21,318 source IDs. Whitespace-only rows are encoded '
                        'as empty-event examples with an [UNK] token. Cross-line annotations '
                        'retain their required context.' if is_v3 and dataset == 'BKEE' else '')),
                cell('code', f'DATASET = {dataset!r}\nBUNDLE_NAME = {bundle_name!r}\n'
                     'GLOBAL_FEATURES = False\n' + (
                         SETUP.replace('4636f8bf90f9da242333a4872251cce88e5e9f8f33f759c69f2045f6b56c8809',
                                       manifest_sha256)
                         if manifest_sha256 else SETUP)),
                cell('code', overlay),
                cell('code', RUN),
            ],
        }
        metadata = dict(
            id=(f'{owner}/baseline-oneie-{dataset.lower()}-curatedv3' if is_v3
                else f'{owner}/oneie-{dataset.lower()}-curated-v2-fair-evaluation'), title=title,
            code_file=notebook_filename, language='python', kernel_type='notebook',
            is_private=True, enable_gpu=True, enable_internet=True,
            dataset_sources=[f'{owner}/{bundle_name}'], competition_sources=[],
            kernel_sources=[], machine_shape='NvidiaTeslaT4', docker_image_pinning_type='latest',
        )
        for filename, payload in [(notebook_filename, notebook), ('kernel-metadata.json', metadata)]:
            (stage / filename).write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--owner', default='vietquan299')
    parser.add_argument('--version', choices=('v2', 'v3'), default='v2')
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--bundle-name')
    options = parser.parse_args()
    if options.version == 'v3' and not options.manifest_sha256:
        parser.error('--version v3 requires the SHA-256 of its prepared bundle manifest')
    build(options.output, options.owner, options.version, options.manifest_sha256, options.bundle_name)
