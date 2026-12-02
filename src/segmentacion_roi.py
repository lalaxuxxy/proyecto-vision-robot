"""Etapa 2: Segmentación de piel, limpieza morfológica y extracción de ROI."""

from __future__ import annotations

import cv2
import numpy as np


def segmentar_piel_morfologia(frame_bgr: np.ndarray) -> np.ndarray:
    """Genera una máscara binaria limpia de regiones candidatas a piel/mano."""
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Rangos clásicos YCrCb + HSV tolerantes a variaciones de iluminación.
    mask_ycrcb = cv2.inRange(ycrcb, (0, 130, 75), (255, 178, 132))
    mask_hsv_1 = cv2.inRange(hsv, (0, 20, 30), (26, 255, 255))
    mask_hsv_2 = cv2.inRange(hsv, (165, 20, 30), (180, 255, 255))
    mask_hsv = cv2.bitwise_or(mask_hsv_1, mask_hsv_2)

    mascara = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    # Umbral adaptativo en luminancia para separar mano de fondo oscuro/uniforme.
    gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    adap = cv2.adaptiveThreshold(
        gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, -2
    )
    mascara = cv2.bitwise_or(mascara, cv2.bitwise_and(mask_ycrcb, adap))

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel_open)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel_close)
    mascara = cv2.dilate(mascara, kernel_open, iterations=1)
    return mascara


def _bbox_cuadrada_con_margen(
    x: int,
    y: int,
    w: int,
    h: int,
    img_w: int,
    img_h: int,
    margen: float,
) -> tuple[int, int, int, int]:
    """Expande un rectángulo a un cuadrado centrado con margen, acotado a la imagen."""
    lado = int(max(w, h) * margen)
    lado = max(lado, 96)
    cx = x + w // 2
    cy = y + h // 2
    x1 = max(0, cx - lado // 2)
    y1 = max(0, cy - lado // 2)
    x2 = min(img_w, x1 + lado)
    y2 = min(img_h, y1 + lado)
    # Reajustar inicio si tocó borde derecho/inferior.
    x1 = max(0, x2 - lado)
    y1 = max(0, y2 - lado)
    return x1, y1, x2, y2


def extraer_roi_mano(
    frame_bgr: np.ndarray,
    puntos_previos: np.ndarray | None = None,
    margen: float = 1.8,
    tamano_objetivo: int = 384,
) -> tuple[np.ndarray | None, tuple[int, int, float, float] | None]:
    """Recorta y amplía la región de interés (ROI) de la mano.

    Retorna (roi_bgr, (x1, y1, scale_x, scale_y)) o (None, None) si no hay candidata.
    """
    img_h, img_w = frame_bgr.shape[:2]

    if puntos_previos is not None and not np.isnan(puntos_previos).any():
        xs = puntos_previos[:, 0]
        ys = puntos_previos[:, 1]
        x_min, y_min = int(np.min(xs)), int(np.min(ys))
        w = int(np.max(xs) - x_min)
        h = int(np.max(ys) - y_min)
        x1, y1, x2, y2 = _bbox_cuadrada_con_margen(
            x_min, y_min, max(w, 40), max(h, 40), img_w, img_h, margen
        )
    else:
        mascara = segmentar_piel_morfologia(frame_bgr)
        contornos, _ = cv2.findContours(
            mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        area_min = (img_w * img_h) * 0.004
        candidatos = [c for c in contornos if cv2.contourArea(c) >= area_min]
        if not candidatos:
            return None, None
        mejor = max(candidatos, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(mejor)
        x1, y1, x2, y2 = _bbox_cuadrada_con_margen(
            x, y, w, h, img_w, img_h, margen
        )

    recorte = frame_bgr[y1:y2, x1:x2]
    if recorte.size == 0:
        return None, None

    rec_h, rec_w = recorte.shape[:2]
    interp = cv2.INTER_CUBIC if rec_w < tamano_objetivo else cv2.INTER_LINEAR
    roi_redim = cv2.resize(
        recorte, (tamano_objetivo, tamano_objetivo), interpolation=interp
    )
    scale_x = rec_w / float(tamano_objetivo)
    scale_y = rec_h / float(tamano_objetivo)
    return roi_redim, (x1, y1, scale_x, scale_y)


def mapear_puntos_desde_roi(
    puntos_roi: np.ndarray,
    transform: tuple[int, int, float, float],
) -> np.ndarray:
    """Convierte puntos (21, 2) en píxeles de la ROI al espacio del cuadro original."""
    x1, y1, scale_x, scale_y = transform
    puntos = puntos_roi.copy().astype(np.float32)
    puntos[:, 0] = x1 + puntos[:, 0] * scale_x
    puntos[:, 1] = y1 + puntos[:, 1] * scale_y
    return puntos
