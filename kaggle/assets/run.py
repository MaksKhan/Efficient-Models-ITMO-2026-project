"""Prepare immutable, private offline inputs on Kaggle CPU (no GPU hours).

Only public files are downloaded. Model weights stay on Kaggle; the GPU jobs
attach this notebook's output rather than accessing the Internet.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path('/kaggle/working/llm_int4_assets')
ROOT.mkdir(parents=True, exist_ok=True)
WHEELS = ROOT / 'wheels'
WHEELS.mkdir(exist_ok=True)
# Keep torch/triton from the proven Kaggle image. Transformers has no required
# torch dependency, so downloading its wheels does not fetch a second CUDA stack.
subprocess.run([sys.executable, '-m', 'pip', 'download', '--only-binary=:all:',
                '--dest', str(WHEELS), 'transformers==4.57.6'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index',
                '--find-links', str(WHEELS), 'transformers==4.57.6'], check=True)

from huggingface_hub import snapshot_download
MODEL_REVISION = '5a8abab4a5d6f164389b1079fb721cfab8d7126c'
DATA_REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
snapshot_download('unsloth/Llama-3.2-1B-Instruct', revision=MODEL_REVISION,
                  local_dir=ROOT/'model', allow_patterns=[
                      '*.json', '*.safetensors', '*.jinja', 'README.md'])
url = ('https://huggingface.co/datasets/Salesforce/wikitext/resolve/' + DATA_REVISION +
       '/wikitext-2-raw-v1/test-00000-of-00001.parquet')
parquet = ROOT / 'wikitext2_test.parquet'
with urllib.request.urlopen(url, timeout=120) as source, parquet.open('wb') as target:
    import shutil
    shutil.copyfileobj(source, target)
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaConfig
texts = pd.read_parquet(parquet)['text'].tolist()
text = '\n\n'.join(texts)
(ROOT/'wikitext2_test.txt').write_text(text, encoding='utf-8')
tokenizer = AutoTokenizer.from_pretrained(ROOT/'model', local_files_only=True)
tokens = tokenizer(text, return_tensors='pt', add_special_tokens=True)['input_ids']
torch.save(tokens, ROOT/'wikitext2_test_tokens.pt')
# An actual import + forward catches incompatible optional packages early,
# before reserving an offline L4 session.
config = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
model = AutoModelForCausalLM.from_config(config).eval()
with torch.inference_mode():
    assert model(torch.tensor([[1,2,3]])).logits.shape == (1,3,32)
del model
files = {}
for path in sorted(ROOT.rglob('*')):
    if path.is_file() and '.cache' not in path.parts:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b''):
                digest.update(block)
        files[str(path.relative_to(ROOT))] = {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
manifest = dict(model_id='unsloth/Llama-3.2-1B-Instruct', model_revision=MODEL_REVISION,
                dataset_id='Salesforce/wikitext', dataset_revision=DATA_REVISION,
                dataset_config='wikitext-2-raw-v1', split='test', text_rows=len(texts),
                text_join='\\n\\n', add_special_tokens=True, chat_template=False,
                token_count=tokens.numel(), transformers=importlib.metadata.version('transformers'),
                torch=torch.__version__, files=files)
(ROOT/'asset_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print('ASSETS_READY', json.dumps({k:v for k,v in manifest.items() if k!='files'}), flush=True)
