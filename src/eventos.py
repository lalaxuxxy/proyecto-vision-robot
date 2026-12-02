"""Etapa 4: Extracción de características y clasificación de eventos agarrar/soltar."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def extraer_caracteristicas(
    puntos: np.ndarray,
    puntos_prev: np.ndarray | None = None,
    vel_prev: float = 0.0,
) -> dict[str, float]:
    """Extrae descriptores geométricos y cinemáticos invariantes a escala."""
    muneca = puntos[0]
    mcp_medio = puntos[9]
    escala_palma = max(_dist(muneca, mcp_medio), 15.0)

    centro_palma = np.mean(puntos[[0, 5, 9, 13, 17]], axis=0)
    pulgar_punta = puntos[4]
    puntas = [8, 12, 16, 20]

    dist_pulgar_indice = _dist(pulgar_punta, puntos[8]) / escala_palma
    apertura_media = float(
        np.mean([_dist(pulgar_punta, puntos[i]) for i in puntas]) / escala_palma
    )
    curl_palma = float(
        np.mean([_dist(centro_palma, puntos[i]) for i in puntas]) / escala_palma
    )

    hull = cv2.convexHull(puntos.astype(np.float32))
    area_norm = float(cv2.contourArea(hull) / (escala_palma**2))

    if puntos_prev is not None:
        centro_prev = np.mean(puntos_prev[[0, 5, 9, 13, 17]], axis=0)
        velocidad = _dist(centro_palma, centro_prev) / escala_palma
        pulgar_prev = puntos_prev[4]
        escala_prev = max(_dist(puntos_prev[0], puntos_prev[9]), 15.0)
        apertura_prev = float(
            np.mean([_dist(pulgar_prev, puntos_prev[i]) for i in puntas])
            / escala_prev
        )
        vel_apertura = apertura_media - apertura_prev
    else:
        velocidad = 0.0
        vel_apertura = 0.0

    aceleracion = abs(velocidad - vel_prev)
    return {
        "dist_pulgar_indice": dist_pulgar_indice,
        "apertura_media": apertura_media,
        "curl_palma": curl_palma,
        "area_norm": area_norm,
        "velocidad": velocidad,
        "aceleracion": aceleracion,
        "vel_apertura": vel_apertura,
    }


def _membresia_trapezoidal_baja(x: float, a: float, b: float) -> float:
    """1.0 si x <= a, 0.0 si x >= b, lineal en medio."""
    if x <= a:
        return 1.0
    if x >= b:
        return 0.0
    return (b - x) / (b - a)


class DetectorEventosAgarre:
    """Máquina de estados con lógica difusa e histéresis para agarrar/soltar."""

    def __init__(
        self,
        ventana_suavizado: int = 5,
        umbral_agarrar: float = 0.58,
        umbral_soltar: float = 0.38,
        min_cuadros_estado: int = 7,
    ) -> None:
        self.umbral_agarrar = umbral_agarrar
        self.umbral_soltar = umbral_soltar
        self.min_cuadros_estado = min_cuadros_estado

        self.historial_score: deque[float] = deque(maxlen=ventana_suavizado)
        self.estado = "abierta"
        self.cuadros_en_estado = 0
        self.puntos_prev: np.ndarray | None = None
        self.vel_prev = 0.0
        self.eventos: list[tuple[int, str]] = []

    def _puntaje_difuso_agarre(self, feat: dict[str, float]) -> float:
        """Combina membresías difusas de apertura, encogimiento y quietud."""
        mu_pinza = _membresia_trapezoidal_baja(feat["dist_pulgar_indice"], 0.45, 0.95)
        mu_apertura = _membresia_trapezoidal_baja(feat["apertura_media"], 0.65, 1.25)
        mu_curl = _membresia_trapezoidal_baja(feat["curl_palma"], 0.85, 1.45)
        mu_quietud = _membresia_trapezoidal_baja(feat["velocidad"], 0.06, 0.25)

        score = (
            0.35 * mu_pinza
            + 0.30 * mu_apertura
            + 0.20 * mu_curl
            + 0.15 * mu_quietud
        )
        return float(np.clip(score, 0.0, 1.0))

    def procesar_cuadro(
        self, cuadro_idx: int, puntos: np.ndarray | None
    ) -> str | None:
        """Actualiza el clasificador en el cuadro actual y retorna evento si ocurre."""
        if puntos is None:
            self.cuadros_en_estado += 1
            return None

        feat = extraer_caracteristicas(puntos, self.puntos_prev, self.vel_prev)
        self.puntos_prev = puntos.copy()
        self.vel_prev = feat["velocidad"]

        score = self._puntaje_difuso_agarre(feat)
        self.historial_score.append(score)
        score_suave = float(np.mean(self.historial_score))
        self.cuadros_en_estado += 1

        evento_emitido = None
        if (
            self.estado == "abierta"
            and score_suave >= self.umbral_agarrar
            and self.cuadros_en_estado >= self.min_cuadros_estado
        ):
            self.estado = "sujetando"
            self.cuadros_en_estado = 0
            evento_emitido = "agarrar"
            self.eventos.append((cuadro_idx, evento_emitido))
        elif (
            self.estado == "sujetando"
            and score_suave <= self.umbral_soltar
            and self.cuadros_en_estado >= self.min_cuadros_estado
        ):
            self.estado = "abierta"
            self.cuadros_en_estado = 0
            evento_emitido = "soltar"
            self.eventos.append((cuadro_idx, evento_emitido))

        return evento_emitido
