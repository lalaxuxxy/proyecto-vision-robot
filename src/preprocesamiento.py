"""Etapa 1: Preprocesamiento adaptativo de iluminación, ruido y desenfoque de movimiento."""

from __future__ import annotations

import cv2
import numpy as np


def estimar_metricas_imagen(frame_bgr: np.ndarray) -> tuple[float, float]:
    """Calcula luminancia media (canal L en CIE LAB) y nitidez (varianza del Laplaciano)."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    luminancia = float(np.mean(lab[:, :, 0]))
    gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    nitidez = float(cv2.Laplacian(gris, cv2.CV_64F).var())
    return luminancia, nitidez


def correccion_gamma(frame_bgr: np.ndarray, gamma: float) -> np.ndarray:
    """Aplica corrección gamma usando una tabla de búsqueda (LUT) eficiente en CPU."""
    if abs(gamma - 1.0) < 1e-3:
        return frame_bgr
    inv_gamma = 1.0 / max(gamma, 1e-3)
    tabla = np.array(
        [((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(frame_bgr, tabla)


def aplicar_clahe(
    frame_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Aplica CLAHE sobre el canal de luminancia L en espacio CIE LAB."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_chan)
    lab_eq = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def realzar_nitidez_y_reducir_ruido(
    frame_bgr: np.ndarray,
    nitidez: float,
    umbral_desenfoque: float = 85.0,
) -> np.ndarray:
    """Mitiga ruido preservando bordes y aplica realce unsharp si hay desenfoque."""
    limpio = cv2.bilateralFilter(frame_bgr, d=5, sigmaColor=35, sigmaSpace=35)
    if nitidez < umbral_desenfoque:
        suavizado = cv2.GaussianBlur(limpio, (0, 0), sigmaX=1.5)
        limpio = cv2.addWeighted(limpio, 1.45, suavizado, -0.45, 0)
    return limpio


def preprocesar_cuadro(
    frame_bgr: np.ndarray,
    habilitado: bool = True,
) -> np.ndarray:
    """Ejecuta el pipeline adaptativo de preprocesamiento sobre un cuadro BGR."""
    if not habilitado:
        return frame_bgr

    luminancia, nitidez = estimar_metricas_imagen(frame_bgr)
    salida = frame_bgr

    # Ajuste gamma + CLAHE adaptativo solo cuando la escena es oscura, sobreexpuesta o de bajo contraste.
    if luminancia < 95.0:
        gamma = float(np.clip(1.0 + (95.0 - luminancia) / 70.0, 1.15, 2.2))
        salida = correccion_gamma(salida, gamma)
        salida = aplicar_clahe(salida, clip_limit=2.5)
    elif luminancia > 205.0:
        gamma = float(np.clip(1.0 - (luminancia - 205.0) / 140.0, 0.65, 0.9))
        salida = correccion_gamma(salida, gamma)
        salida = aplicar_clahe(salida, clip_limit=1.8)
    else:
        contraste = float(np.std(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]))
        if contraste < 38.0:
            salida = aplicar_clahe(salida, clip_limit=1.6)

    if nitidez < 80.0:
        salida = realzar_nitidez_y_reducir_ruido(salida, nitidez)

    return salida
