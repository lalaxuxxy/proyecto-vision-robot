#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/3] Instalando dependencias Python sin romper NumPy de Colab ==="
# En Colab (Python 3.13) ya vienen numpy>=2, opencv, scipy, sklearn, pandas y matplotlib.
# Instalamos mediapipe y paquetes ligeros sin degradar numpy.
pip install -q --upgrade-strategy only-if-needed mediapipe pyyaml tqdm gdown

echo "=== [2/3] Descargando modelo MediaPipe Hand Landmarker ==="
mkdir -p models
if [ ! -f models/hand_landmarker.task ]; then
  wget -q --show-progress -O models/hand_landmarker.task \
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
fi

echo "=== [3/3] Verificando entorno ==="
python -c "import cv2, mediapipe, numpy, scipy, sklearn, pandas; print('OK:', cv2.__version__, mediapipe.__version__, 'numpy:', numpy.__version__)"
echo "Configuración lista. Ejecuta: python correr.py --entrada <video> --salida <carpeta>"
