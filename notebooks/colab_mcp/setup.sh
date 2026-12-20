#!/bin/bash
# Prepara repo (e3fe7af) + venv + datos Hard-100k verificados por md5 y lanza orq.py. Todo desacoplado.
set -e
exec > /content/setup.log 2>&1
echo "START $(date -u +%FT%TZ)"
# Red de seguridad: si algo muere, la máquina se apaga igual a las 13 h.
setsid bash -c 'sleep ${FAILSAFE_S:-46800};python3 -c "from google.colab import runtime; runtime.unassign()"' > /content/failsafe.log 2>&1 < /dev/null &
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /content
if [ ! -d symmetry-detection-pct ]; then git clone -q --branch paper https://github.com/Vicentendistes/PCT_Symmetria.git symmetry-detection-pct; fi
cd symmetry-detection-pct; git checkout -q e3fe7af; git log -1 --oneline
cp /content/extra/*.yaml configs/paper/ablations/
python3 - <<'EOF'
from pathlib import Path
raw = Path("requirements.txt").read_bytes()
t = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
Path("/content/req.txt").write_text("\n".join(l.strip() for l in t.splitlines()) + "\n")
EOF
pip install -q uv huggingface_hub
[ -x /content/venv/bin/python ] || uv venv -q --python 3.11 /content/venv
uv pip install -q --python /content/venv/bin/python -r /content/req.txt --index-strategy unsafe-best-match
echo "ENV_OK $(date -u +%FT%TZ)"
python3 -c "from huggingface_hub import snapshot_download as s; s(repo_id='vicentenedor/symmetria-hdf5-1024', repo_type='dataset', local_dir='/content/data', allow_patterns=['Symmetria-Hard-100k-preproc/*.h5'])"
cd /content/data/Symmetria-Hard-100k-preproc
md5sum -c /content/extra/hard100k.md5
echo "DATA_OK $(date -u +%FT%TZ)"
cd /content
python3 /content/extra/orq.py
echo "ORQ_EXIT $? $(date -u +%FT%TZ)"
