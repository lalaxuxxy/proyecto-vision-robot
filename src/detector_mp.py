"""Wrapper unificado para MediaPipe Hand Landmarker (Tasks API y Solutions fallback)."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODELO_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def asegurar_modelo_mediapipe(ruta_modelo: str | Path | None = None) -> Path:
    """Descarga el archivo hand_landmarker.task si no existe localmente."""
    if ruta_modelo is None:
        ruta_modelo = Path("models") / "hand_landmarker.task"
    else:
        ruta_modelo = Path(ruta_modelo)

    if not ruta_modelo.exists():
        ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODELO_URL, str(ruta_modelo))
    return ruta_modelo


class MediaPipeHandWrapper:
    """Interfaz uniforme en CPU para detectar los 21 puntos de la mano."""

    def __init__(
        self,
        ruta_modelo: str | None = None,
        min_confianza: float = 0.4,
    ) -> None:
        self.min_confianza = min_confianza
        self._modo = None
        self._detector = None
        self._mp = None

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            self._mp = mp
            modelo_path = asegurar_modelo_mediapipe(ruta_modelo)
            base_options = mp_python.BaseOptions(
                model_asset_path=str(modelo_path),
                delegate=mp_python.BaseOptions.Delegate.CPU,
            )
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=min_confianza,
                min_hand_presence_confidence=min_confianza,
                min_tracking_confidence=min_confianza,
            )
            self._detector = mp_vision.HandLandmarker.create_from_options(options)
            self._modo = "tasks"
        except Exception:
            import mediapipe as mp

            self._mp = mp
            self._detector = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=min_confianza,
                min_tracking_confidence=min_confianza,
            )
            self._modo = "solutions"

    def detectar(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, float]:
        """Detecta 21 puntos (x, y) en píxeles. Retorna (None, 0.0) si no hay mano."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self._modo == "tasks":
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=rgb
            )
            res = self._detector.detect(mp_image)
            if not res.hand_landmarks:
                return None, 0.0
            landmarks = res.hand_landmarks[0]
            conf = (
                float(res.handedness[0][0].score)
                if res.handedness and res.handedness[0]
                else 0.8
            )
            pts = np.array(
                [[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32
            )
            return pts, conf

        res = self._detector.process(rgb)
        if not res.multi_hand_landmarks:
            return None, 0.0
        landmarks = res.multi_hand_landmarks[0].landmark
        conf = (
            float(res.multi_handedness[0].classification[0].score)
            if res.multi_handedness
            else 0.8
        )
        pts = np.array(
            [[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32
        )
        return pts, conf

    def cerrar(self) -> None:
        if self._detector is not None:
            self._detector.close()
