#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python3.11 -m venv --system-site-packages .venv
.venv/bin/python - <<'PYPINS'
import json,pathlib,subprocess
for name,record in json.loads(pathlib.Path('dependencies.json').read_text()).items():
 path=pathlib.Path('vendor')/name
 if not path.exists():subprocess.run(['git','clone',record['url'],str(path)],check=True)
 head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()
 if head!=record['sha']:
  if subprocess.check_output(['git','status','--porcelain'],cwd=path,text=True).strip():raise RuntimeError('Preserve local dependency changes first')
  subprocess.run(['git','fetch','origin',record['sha']],cwd=path,check=True)
  subprocess.run(['git','checkout','--detach',record['sha']],cwd=path,check=True)
PYPINS
.venv/bin/python -m pip install -r requirements.txt -e vendor/genesis-maniladder -e vendor/ManiLadder-Benchmark
