#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/4] Instalando dependencias Python (CPU) ==="
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "=== [2/4] Descargando modelo MediaPipe Hand Landmarker ==="
mkdir -p models
if [ ! -f models/hand_landmarker.task ]; then
  wget -q --show-progress -O models/hand_landmarker.task \
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
fi

echo "=== [3/4] Preparando dex-ycb-toolkit (opcional para evaluación DexYCB) ==="
if [ ! -d external/dex-ycb-toolkit ]; then
  mkdir -p external
  git clone --depth 1 https://github.com/NVlabs/dex-ycb-toolkit.git external/dex-ycb-toolkit
  pip install -q -e external/dex-ycb-toolkit || true
fi

echo "=== [4/4] Verificando entorno ==="
python -c "import cv2, mediapipe, numpy, scipy, sklearn, pandas; print('OK:', cv2.__version__, mediapipe.__version__)"
echo "Configuración lista. Ejecuta: python correr.py --entrada <video> --salida <carpeta>"
