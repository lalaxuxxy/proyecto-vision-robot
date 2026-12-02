"""Punto de entrada CLI obligatorio:
python correr.py --entrada <video o carpeta de imágenes> --salida <carpeta>
"""

from __future__ import annotations

import argparse
import json

from src.pipeline import ConfigPipeline, ejecutar_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seguimiento mejorado de mano y detección de agarrar/soltar (CPU)."
    )
    parser.add_argument(
        "--entrada",
        required=True,
        help="Ruta a un archivo de video o carpeta de imágenes.",
    )
    parser.add_argument(
        "--salida",
        required=True,
        help="Carpeta donde se guardarán puntos.csv y eventos.csv.",
    )
    parser.add_argument(
        "--sin-preproc",
        action="store_true",
        help="Desactiva el preprocesamiento (para estudios de ablación).",
    )
    parser.add_argument(
        "--sin-roi",
        action="store_true",
        help="Desactiva la segmentación y recorte ROI (para ablación).",
    )
    parser.add_argument(
        "--sin-kalman",
        action="store_true",
        help="Desactiva Kalman y Flujo Óptico (para ablación).",
    )
    parser.add_argument(
        "--modelo-mp",
        default=None,
        help="Ruta opcional al archivo hand_landmarker.task.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ConfigPipeline(
        usar_preproc=not args.sin_preproc,
        usar_roi=not args.sin_roi,
        usar_kalman_of=not args.sin_kalman,
        ruta_modelo=args.modelo_mp,
    )
    resumen = ejecutar_pipeline(args.entrada, args.salida, cfg)
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
