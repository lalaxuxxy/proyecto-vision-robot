"""Procesa automáticamente todos los videos propios en data/videos_propios/."""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluar import evaluar_video_o_carpeta
from utils.crear_comparativa import crear_video_comparativa


def main() -> None:
    carpeta = Path("data/videos_propios")
    carpeta.mkdir(parents=True, exist_ok=True)
    videos = sorted(
        glob.glob(str(carpeta / "*.mp4"))
        + glob.glob(str(carpeta / "*.mov"))
        + glob.glob(str(carpeta / "*.avi"))
        + glob.glob(str(carpeta / "*.mkv"))
    )
    if not videos:
        print("No se encontraron videos en data/videos_propios/.")
        return

    print("Videos encontrados:", videos)
    for ruta in videos:
        nombre = os.path.splitext(os.path.basename(ruta))[0]
        gt_csv = carpeta / f"{nombre}_gt.csv"
        gt_arg = gt_csv if gt_csv.exists() else None
        salida_dir = Path("resultados") / nombre

        print(f"\n=== Procesando {nombre} ===")
        df = evaluar_video_o_carpeta(ruta, salida_dir, gt_arg)
        print(df.to_string(index=False))

        comp_path = Path("resultados") / f"comparativa_{nombre}.mp4"
        crear_video_comparativa(
            ruta,
            salida_dir / "1_mediapipe_puro",
            salida_dir / "4_sistema_completo",
            comp_path,
        )
        print(f"Comparativa guardada en: {comp_path}")


if __name__ == "__main__":
    main()
