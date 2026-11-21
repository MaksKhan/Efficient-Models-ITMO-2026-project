"""Bundle task 2 checks for a private offline, competition-attached L4 run."""

import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = sorted((ROOT / 'src').rglob('*.py')) + sorted((ROOT / 'tests').glob('*.py'))
    paths += [ROOT / 'scripts/run_task1.py', ROOT / 'scripts/run_task2.py', ROOT / 'pyproject.toml']
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            info = zipfile.ZipInfo(str(path.relative_to(ROOT)), date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    raw = data.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    code = f'''"""Generated task 2 validation; native BF16 Tensor Cores on sm80+."""
import base64, hashlib, importlib.metadata, io, json, subprocess, sys, zipfile
from pathlib import Path
ARCHIVE_SHA256 = {digest!r}
ARCHIVE_BASE64 = {base64.b64encode(raw).decode('ascii')!r}
raw = base64.b64decode(ARCHIVE_BASE64)
assert hashlib.sha256(raw).hexdigest() == ARCHIVE_SHA256
root = Path('/kaggle/working/task2_source')
root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
    for name in archive.namelist():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('unsafe archive path')
    archive.extractall(root)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is required; no CPU fallback')
print('GPU:', torch.cuda.get_device_name(), 'CC:', torch.cuda.get_device_capability(), flush=True)
python = sys.executable
if torch.cuda.get_device_capability()[0] < 8:
    raise RuntimeError('Task 2 requires native BF16 Tensor Cores (sm80+)')
# This L4 environment must remain offline. Use its preinstalled test tooling.
import pytest
hardware = {{'gpu_names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            'compute_capability': list(torch.cuda.get_device_capability()),
            'torch': torch.__version__, 'triton': importlib.metadata.version('triton'),
            'python': sys.version, 'pytest': pytest.__version__}}
print('HARDWARE:', json.dumps(hardware), flush=True)
Path('/kaggle/working/task2_hardware.json').write_text(json.dumps(hardware, indent=2)+'\\n')
Path('/kaggle/working/task2_bundle.json').write_text(json.dumps({{'archive_sha256': ARCHIVE_SHA256}}, indent=2)+'\\n')
subprocess.run([python, '-m', 'pytest', '-q', '--junitxml=/kaggle/working/task2_pytest.xml'], cwd=root, check=True)
subprocess.run([python, 'scripts/run_task2.py', '--device', 'cuda', '--large', '--output',
                '/kaggle/working/task2_gpu_validation.json'], cwd=root, check=True)
print('TASK2_GPU_VALIDATION_COMPLETE', flush=True)
'''
    folder = ROOT / 'kaggle/task2'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'run.py').write_text(code)
    meta = dict(id='makskhan/llm-int4-project-task2-validation', title='LLM INT4 Project Task2 Validation',
                code_file='run.py', language='python', kernel_type='script', is_private=True,
                enable_gpu=True, enable_tpu=False, enable_internet=False, machine_shape='NvidiaL4',
                dataset_sources=[], competition_sources=['gemma-4-developer-agent'],
                kernel_sources=[], model_sources=[],
                docker_image='gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461',
                docker_image_pinning_type='original')
    (folder / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(f'Built {len(paths)} files; archive SHA256 {digest}')


if __name__ == '__main__':
    main()
