"""Self-contained offline runners. Only assets preparation has Internet access."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["benchmark", "smoke", "evaluate"])
    args = p.parse_args()
    paths = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    paths += sorted((ROOT / "scripts").glob("run_*.py"))
    paths += [ROOT / "pyproject.toml"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in paths:
            info = zipfile.ZipInfo(
                str(path.relative_to(ROOT)), date_time=(2026, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, path.read_bytes())
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    code = f"""import base64,hashlib,io,json,subprocess,sys,zipfile
from pathlib import Path
ARCHIVE_SHA256={sha!r}
ARCHIVE_BASE64={base64.b64encode(raw).decode()!r}
raw=base64.b64decode(ARCHIVE_BASE64);assert hashlib.sha256(raw).hexdigest()==ARCHIVE_SHA256
root=Path('/kaggle/working/project');root.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(raw)) as z:z.extractall(root)
import torch
assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0]>=8
print('GPU',torch.cuda.get_device_name(),'CC',torch.cuda.get_device_capability(),flush=True)
Path('/kaggle/working/bundle.json').write_text(json.dumps({{'sha256':ARCHIVE_SHA256}}))
"""
    if args.stage == "benchmark":
        code += "subprocess.run([sys.executable,'-m','pytest','-q','--junitxml=/kaggle/working/pytest.xml'],cwd=root,check=True)\n"
        code += "subprocess.run([sys.executable,'scripts/run_task3.py','--output','/kaggle/working/task3_benchmark.json'],cwd=root,check=True)\n"
    else:
        code += """assets=next(Path('/kaggle/input').rglob('asset_manifest.json')).parent
subprocess.run([sys.executable,'-m','pip','install','--no-index','--find-links',str(assets/'wheels'),'transformers==4.57.6'],check=True)
subprocess.run([sys.executable,'-m','pytest','-q','--junitxml=/kaggle/working/pytest.xml'],cwd=root,check=True)
"""
        code += f"subprocess.run([sys.executable,'scripts/run_task45.py','--mode',{args.stage!r},'--assets',str(assets),'--output-dir','/kaggle/working/results'],cwd=root,check=True)\n"
    code += "print('STAGE_COMPLETE',flush=True)\n"
    folder = ROOT / "kaggle" / args.stage
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.py").write_text(code)
    sources = (
        []
        if args.stage == "benchmark"
        else ["makskhan/llm-int4-project-assets", "makskhan/llm-int4-project-benchmark"]
    )
    meta = dict(
        id="makskhan/llm-int4-project-" + args.stage,
        title="LLM INT4 Project " + args.stage.title(),
        code_file="run.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=True,
        enable_tpu=False,
        enable_internet=False,
        machine_shape="NvidiaL4",
        competition_sources=["gemma-4-developer-agent"],
        dataset_sources=[],
        model_sources=[],
        kernel_sources=sources,
        docker_image=IMAGE,
        docker_image_pinning_type="original",
    )
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Built", folder, "archive", sha)


if __name__ == "__main__":
    main()
