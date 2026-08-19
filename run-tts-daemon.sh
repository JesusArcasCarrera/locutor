#!/usr/bin/env bash
# Lanzador del daemon TTS: libs CUDA + provider GPU.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"

# Config persistente (motor/voz). Editable con `voz engine ...`
CFG="${XDG_CONFIG_HOME:-$HOME/.config}/dictado/voz.env"
[ -f "$CFG" ] && set -a && . "$CFG" && set +a

# XTTS/F5 (torch) viven en venvs propios (cuDNN cu13) para no chocar con CTranslate2 (cu12).
[ "${HABLAR_ENGINE:-piper}" = "xtts" ] && PY="$HERE/.venv-xtts/bin/python"
# el venv de F5 vive en el proyecto f5 (hermano), junto al resto del pipeline
[ "${HABLAR_ENGINE:-piper}" = "f5" ]   && PY="${LOCUTOR_F5_PY:-$HERE/../f5/.venv-f5/bin/python}"
[ -x "$PY" ] || { echo "falta el intérprete de '${HABLAR_ENGINE:-piper}': $PY" >&2; exit 1; }

# Kokoro (onnxruntime/CTranslate2) necesita las cuDNN/cuBLAS del pip nvidia.
# Los motores torch (xtts/f5) traen las suyas: inyectarlas provoca VERSION_MISMATCH.
case "${HABLAR_ENGINE:-piper}" in xtts|f5) _skipnv=1;; *) _skipnv=0;; esac
if [ "$_skipnv" = "0" ]; then
  NVLIBS="$("$PY" - <<'PY'
import glob, os
try:
    import nvidia; bases = list(nvidia.__path__)
except Exception:
    bases = []
dirs = {os.path.dirname(so) for b in bases for so in glob.glob(b + "/*/lib/*.so*")}
print(":".join(sorted(dirs)))
PY
)"
  [ -n "$NVLIBS" ] && export LD_LIBRARY_PATH="${NVLIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export ONNX_PROVIDER="${ONNX_PROVIDER:-CUDAExecutionProvider}"
export HABLAR_MODELDIR="${HABLAR_MODELDIR:-$HERE/models}"

exec "$PY" "$HERE/tts_daemon.py"
