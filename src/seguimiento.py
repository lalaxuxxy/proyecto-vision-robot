"""Etapa 3: Seguimiento y estabilización con Flujo Óptico Lucas-Kanade y Filtro de Kalman."""

from __future__ import annotations

import cv2
import numpy as np


class EstabilizadorMano:
    """Combina Flujo Óptico (para cuadros perdidos) y Kalman 2D adaptativo (anti-temblor)."""

    def __init__(
        self,
        num_puntos: int = 21,
        max_cuadros_perdidos: int = 10,
        q_base: float = 0.35,
        r_mp: float = 3.5,
        r_of: float = 9.0,
    ) -> None:
        self.num_puntos = num_puntos
        self.max_cuadros_perdidos = max_cuadros_perdidos
        self.q_base = q_base
        self.r_mp = r_mp
        self.r_of = r_of

        # Matrices de Kalman 2D con velocidad constante por punto: [x, y, vx, vy]
        self.F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 0.85, 0.0],  # Amortiguamiento leve de velocidad
                [0.0, 0.0, 0.0, 0.85],
            ],
            dtype=np.float64,
        )
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.I4 = np.eye(4, dtype=np.float64)

        self.inicializado = False
        self.cuadros_perdidos = 0
        self.estados = np.zeros((num_puntos, 4, 1), dtype=np.float64)
        self.covs = np.zeros((num_puntos, 4, 4), dtype=np.float64)
        self.prev_gray: np.ndarray | None = None
        self.ultimos_puntos: np.ndarray | None = None

    def reiniciar(self) -> None:
        self.inicializado = False
        self.cuadros_perdidos = 0
        self.ultimos_puntos = None

    def _iniciar_kalman(self, puntos: np.ndarray) -> None:
        self.estados[:, 0, 0] = puntos[:, 0]
        self.estados[:, 1, 0] = puntos[:, 1]
        self.estados[:, 2:, 0] = 0.0
        for i in range(self.num_puntos):
            self.covs[i] = np.eye(4, dtype=np.float64) * 10.0
        self.inicializado = True
        self.cuadros_perdidos = 0
        self.ultimos_puntos = puntos.copy()

    def _seguir_flujo_optico(
        self, curr_gray: np.ndarray
    ) -> np.ndarray | None:
        """Rastrea los 21 puntos con Lucas-Kanade y chequeo forward-backward."""
        if self.prev_gray is None or self.ultimos_puntos is None:
            return None

        p0 = self.ultimos_puntos.reshape(-1, 1, 2).astype(np.float32)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            curr_gray,
            p0,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if p1 is None or st1 is None:
            return None

        p0_rec, st2, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray,
            self.prev_gray,
            p1,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if p0_rec is None or st2 is None:
            return None

        fb_err = np.linalg.norm(
            p0.reshape(-1, 2) - p0_rec.reshape(-1, 2), axis=1
        )
        h, w = curr_gray.shape[:2]
        p1_flat = p1.reshape(-1, 2)
        dentro = (
            (p1_flat[:, 0] >= 0)
            & (p1_flat[:, 0] < w)
            & (p1_flat[:, 1] >= 0)
            & (p1_flat[:, 1] < h)
        )
        validos = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err < 4.5) & dentro

        if int(np.sum(validos)) < 11:
            return None

        # Si faltan algunos puntos, interpolar su desplazamiento desde la mediana global.
        desplazamiento_mediano = np.median(
            p1_flat[validos] - p0.reshape(-1, 2)[validos], axis=0
        )
        resultado = p1_flat.copy()
        resultado[~validos] = p0.reshape(-1, 2)[~validos] + desplazamiento_mediano
        return resultado.astype(np.float32)

    def _kalman_paso(
        self, observacion: np.ndarray | None, r_var: float
    ) -> np.ndarray:
        """Ejecuta predicción y (si hay observación) actualización Kalman adaptativa."""
        salida = np.zeros((self.num_puntos, 2), dtype=np.float32)
        R = np.eye(2, dtype=np.float64) * r_var

        for i in range(self.num_puntos):
            x_pred = self.F @ self.estados[i]
            # Ruido de proceso adaptativo según magnitud del movimiento.
            if observacion is not None:
                z = observacion[i].reshape(2, 1).astype(np.float64)
                innov = z - (self.H @ x_pred)
                dist = float(np.linalg.norm(innov))
                q_scale = self.q_base * (1.0 + 0.15 * min(dist, 25.0))
            else:
                q_scale = self.q_base

            Q = np.diag([q_scale * 0.25, q_scale * 0.25, q_scale, q_scale])
            P_pred = self.F @ self.covs[i] @ self.F.T + Q

            if observacion is not None:
                S = self.H @ P_pred @ self.H.T + R
                K = P_pred @ self.H.T @ np.linalg.inv(S)
                self.estados[i] = x_pred + K @ (z - self.H @ x_pred)
                self.covs[i] = (self.I4 - K @ self.H) @ P_pred
            else:
                self.estados[i] = x_pred
                self.covs[i] = P_pred

            salida[i, 0] = self.estados[i, 0, 0]
            salida[i, 1] = self.estados[i, 1, 0]

        return salida

    def actualizar(
        self,
        frame_bgr: np.ndarray,
        puntos_detectados: np.ndarray | None,
        confianza: float = 0.8,
        habilitado: bool = True,
    ) -> tuple[np.ndarray | None, str]:
        """Actualiza el seguimiento en el cuadro actual.

        Retorna (puntos_estabilizados, fuente) donde fuente es 'mediapipe',
        'flujo_optico', 'kalman' o 'ninguna'.
        """
        if not habilitado:
            if puntos_detectados is not None:
                self.ultimos_puntos = puntos_detectados.copy()
                return puntos_detectados, "mediapipe"
            return None, "ninguna"

        curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if puntos_detectados is not None:
            if not self.inicializado:
                self._iniciar_kalman(puntos_detectados)
                self.prev_gray = curr_gray
                return puntos_detectados.copy(), "mediapipe"

            self.cuadros_perdidos = 0
            r_adapt = self.r_mp / max(confianza, 0.35)
            estabilizados = self._kalman_paso(puntos_detectados, r_adapt)
            self.ultimos_puntos = estabilizados.copy()
            self.prev_gray = curr_gray
            return estabilizados, "mediapipe"

        # No hubo detección directa: intentar Flujo Óptico o predicción Kalman corta.
        if self.inicializado and self.cuadros_perdidos < self.max_cuadros_perdidos:
            self.cuadros_perdidos += 1
            pts_of = self._seguir_flujo_optico(curr_gray)
            if pts_of is not None:
                estabilizados = self._kalman_paso(pts_of, self.r_of)
                self.ultimos_puntos = estabilizados.copy()
                self.prev_gray = curr_gray
                return estabilizados, "flujo_optico"

            if self.cuadros_perdidos <= 4:
                estabilizados = self._kalman_paso(None, self.r_of)
                self.ultimos_puntos = estabilizados.copy()
                self.prev_gray = curr_gray
                return estabilizados, "kalman"

        self.reiniciar()
        self.prev_gray = curr_gray
        return None, "ninguna"
