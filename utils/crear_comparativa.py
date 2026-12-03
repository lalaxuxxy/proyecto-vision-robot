"""Genera un video comparativo lado a lado: MediaPipe puro (izq.) vs Sistema mejorado (der.)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from evaluar import cargar_eventos_csv, cargar_puntos_csv
from src.pipeline import iterar_cuadros

CONEXIONES_MANO = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def _dibujar_esqueleto(
    frame: np.ndarray,
    puntos: np.ndarray | None,
    titulo: str,
    cuadro_idx: int,
    evento_activo: str | None,
    color_linea: tuple[int, int, int],
) -> np.ndarray:
    lienzo = frame.copy()
    h, w = lienzo.shape[:2]

    if puntos is not None:
        for i, j in CONEXIONES_MANO:
            p1 = (int(puntos[i, 0]), int(puntos[i, 1]))
            p2 = (int(puntos[j, 0]), int(puntos[j, 1]))
            cv2.line(lienzo, p1, p2, color_linea, 2, cv2.LINE_AA)
        for x, y in puntos:
            cv2.circle(lienzo, (int(x), int(y)), 3, (255, 255, 255), -1, cv2.LINE_AA)
    else:
        cv2.putText(
            lienzo,
            "MANO NO DETECTADA",
            (20, h - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

    cv2.rectangle(lienzo, (0, 0), (w, 42), (20, 20, 20), -1)
    cv2.putText(
        lienzo,
        f"{titulo} | Cuadro {cuadro_idx}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
    )

    if evento_activo:
        color_ev = (0, 165, 255) if evento_activo == "agarrar" else (255, 180, 0)
        cv2.rectangle(lienzo, (w - 175, 50), (w - 12, 90), color_ev, -1)
        cv2.putText(
            lienzo,
            evento_activo.upper(),
            (w - 160, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (15, 15, 15),
            2,
        )

    return lienzo


def crear_video_comparativa(
    entrada: str | Path,
    dir_mp: str | Path,
    dir_sys: str | Path,
    salida_video: str | Path,
    fps: float = 30.0,
) -> Path:
    """Combina horizontalmente los resultados de MediaPipe puro y el sistema mejorado."""
    pts_mp = cargar_puntos_csv(Path(dir_mp) / "puntos.csv")
    evs_mp = dict(cargar_eventos_csv(Path(dir_mp) / "eventos.csv"))
    pts_sys = cargar_puntos_csv(Path(dir_sys) / "puntos.csv")
    evs_sys = dict(cargar_eventos_csv(Path(dir_sys) / "eventos.csv"))

    salida = Path(salida_video)
    salida.parent.mkdir(parents=True, exist_ok=True)
    writer = None

    ultimo_ev_mp: tuple[int, str] | None = None
    ultimo_ev_sys: tuple[int, str] | None = None

    try:
        for idx, frame in iterar_cuadros(entrada):
            if idx in evs_mp:
                ultimo_ev_mp = (idx, evs_mp[idx])
            if idx in evs_sys:
                ultimo_ev_sys = (idx, evs_sys[idx])

            ev_mp_vis = (
                ultimo_ev_mp[1]
                if ultimo_ev_mp and (idx - ultimo_ev_mp[0]) <= 15
                else None
            )
            ev_sys_vis = (
                ultimo_ev_sys[1]
                if ultimo_ev_sys and (idx - ultimo_ev_sys[0]) <= 15
                else None
            )

            p_mp = pts_mp[idx] if idx < len(pts_mp) else None
            p_sys = pts_sys[idx] if idx < len(pts_sys) else None

            izq = _dibujar_esqueleto(
                frame, p_mp, "MediaPipe Puro", idx, ev_mp_vis, (0, 120, 255)
            )
            der = _dibujar_esqueleto(
                frame, p_sys, "Sistema Mejorado", idx, ev_sys_vis, (0, 220, 100)
            )
            combinado = cv2.hconcat([izq, der])

            if writer is None:
                ch, cw = combinado.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(salida), fourcc, fps, (cw, ch))
            writer.write(combinado)
    finally:
        if writer is not None:
            writer.release()

    return salida


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera video lado a lado.")
    parser.add_argument("--entrada", required=True, help="Video o carpeta de imágenes.")
    parser.add_argument("--mp", required=True, help="Carpeta salida MediaPipe puro.")
    parser.add_argument("--sys", required=True, help="Carpeta salida sistema mejorado.")
    parser.add_argument("--salida", required=True, help="Ruta del video MP4 de salida.")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    out = crear_video_comparativa(args.entrada, args.mp, args.sys, args.salida, args.fps)
    print(f"Video comparativo generado en: {out}")


if __name__ == "__main__":
    main()
