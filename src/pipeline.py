"""Orquestación del pipeline completo: Preprocesamiento -> ROI -> MediaPipe -> Kalman/OF -> Eventos."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .detector_mp import MediaPipeHandWrapper
from .eventos import DetectorEventosAgarre
from .preprocesamiento import preprocesar_cuadro
from .segmentacion_roi import extraer_roi_mano, mapear_puntos_desde_roi
from .seguimiento import EstabilizadorMano

EXTENSIONES_IMAGEN = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class ConfigPipeline:
    usar_preproc: bool = True
    usar_roi: bool = True
    usar_kalman_of: bool = True
    min_confianza: float = 0.4
    ruta_modelo: str | None = None


def iterar_cuadros(entrada: str | Path) -> Iterator[tuple[int, np.ndarray]]:
    """Itera (indice_cuadro, frame_bgr) desde un video o una carpeta de imágenes."""
    ruta = Path(entrada)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe la entrada: {ruta}")

    if ruta.is_dir():
        color_imgs = sorted(
            p
            for p in ruta.iterdir()
            if p.name.startswith("color_") and p.suffix.lower() in EXTENSIONES_IMAGEN
        )
        if color_imgs:
            imagenes = color_imgs
        else:
            imagenes = sorted(
                p
                for p in ruta.iterdir()
                if p.suffix.lower() in EXTENSIONES_IMAGEN
                and "depth" not in p.name.lower()
            )
        if not imagenes:
            raise ValueError(f"No se encontraron imágenes en {ruta}")
        for idx, img_path in enumerate(imagenes):
            frame = cv2.imread(str(img_path))
            if frame is not None:
                yield idx, frame
        return

    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {ruta}")
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


def _encabezado_puntos() -> list[str]:
    cols = ["cuadro"]
    for i in range(21):
        cols.extend([f"x{i}", f"y{i}"])
    return cols


def guardar_resultados_csv(
    carpeta_salida: str | Path,
    trayectoria: list[tuple[int, np.ndarray | None]],
    eventos: list[tuple[int, str]],
) -> tuple[Path, Path]:
    """Escribe puntos.csv y eventos.csv en el formato obligatorio."""
    salida = Path(carpeta_salida)
    salida.mkdir(parents=True, exist_ok=True)

    ruta_puntos = salida / "puntos.csv"
    with open(ruta_puntos, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(_encabezado_puntos())
        for idx, pts in trayectoria:
            if pts is None:
                writer.writerow([idx] + [""] * 42)
            else:
                fila = [idx]
                for x, y in pts:
                    fila.extend([f"{float(x):.2f}", f"{float(y):.2f}"])
                writer.writerow(fila)

    ruta_eventos = salida / "eventos.csv"
    with open(ruta_eventos, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["cuadro", "evento"])
        for idx, ev in eventos:
            writer.writerow([idx, ev])

    return ruta_puntos, ruta_eventos


def ejecutar_pipeline(
    entrada: str | Path,
    salida: str | Path,
    config: ConfigPipeline | None = None,
) -> dict[str, object]:
    """Ejecuta el sistema completo sobre un video o carpeta de imágenes."""
    cfg = config or ConfigPipeline()
    detector = MediaPipeHandWrapper(
        ruta_modelo=cfg.ruta_modelo, min_confianza=cfg.min_confianza
    )
    estabilizador = EstabilizadorMano()
    clasificador = DetectorEventosAgarre()

    trayectoria: list[tuple[int, np.ndarray | None]] = []
    conteo_fuentes = {"mediapipe": 0, "flujo_optico": 0, "kalman": 0, "ninguna": 0}

    try:
        for idx, frame in iterar_cuadros(entrada):
            frame_proc = preprocesar_cuadro(frame, habilitado=cfg.usar_preproc)

            # Paso A: detección en cuadro completo
            pts_det, conf = detector.detectar(frame_proc)

            # Paso B: respaldo con ROI ampliada si falló en cuadro completo
            if pts_det is None and cfg.usar_roi:
                roi_img, transform = extraer_roi_mano(
                    frame_proc, puntos_previos=estabilizador.ultimos_puntos
                )
                if roi_img is not None and transform is not None:
                    pts_roi, conf_roi = detector.detectar(roi_img)
                    if pts_roi is not None:
                        pts_det = mapear_puntos_desde_roi(pts_roi, transform)
                        conf = conf_roi

            # Paso C: seguimiento (Flujo Óptico + Kalman)
            pts_est, fuente = estabilizador.actualizar(
                frame_proc, pts_det, conf, habilitado=cfg.usar_kalman_of
            )
            conteo_fuentes[fuente] = conteo_fuentes.get(fuente, 0) + 1

            # Paso D: clasificación de eventos agarrar/soltar
            clasificador.procesar_cuadro(idx, pts_est)
            trayectoria.append((idx, pts_est))
    finally:
        detector.cerrar()

    ruta_puntos, ruta_eventos = guardar_resultados_csv(
        salida, trayectoria, clasificador.eventos
    )
    return {
        "cuadros_totales": len(trayectoria),
        "conteo_fuentes": conteo_fuentes,
        "num_eventos": len(clasificador.eventos),
        "ruta_puntos": str(ruta_puntos),
        "ruta_eventos": str(ruta_eventos),
    }
