"""Evaluación cuantitativa y tabla de ablación (DexYCB subject-01 y videos propios)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline import ConfigPipeline, ejecutar_pipeline


def cargar_puntos_csv(ruta_csv: str | Path) -> list[np.ndarray | None]:
    """Carga puntos.csv en una lista de arreglos (21, 2) o None por cuadro."""
    df = pd.read_csv(ruta_csv)
    df.columns = [c.strip() for c in df.columns]
    trayectoria: list[np.ndarray | None] = []
    for _, row in df.iterrows():
        if pd.isna(row["x0"]):
            trayectoria.append(None)
        else:
            pts = np.array(
                [[float(row[f"x{i}"]), float(row[f"y{i}"])] for i in range(21)],
                dtype=np.float32,
            )
            trayectoria.append(pts)
    return trayectoria


def cargar_eventos_csv(ruta_csv: str | Path) -> list[tuple[int, str]]:
    """Carga eventos.csv como lista de (cuadro, evento)."""
    eventos: list[tuple[int, str]] = []
    with open(ruta_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_limpia = {k.strip(): v.strip() for k, v in row.items()}
            eventos.append((int(row_limpia["cuadro"]), row_limpia["evento"].lower()))
    return eventos


def calcular_temblor(trayectoria: list[np.ndarray | None]) -> float:
    """Calcula la aceleración media ||p_{t+1} - 2 p_t + p_{t-1}||_2 en px/cuadro^2."""
    aceleraciones: list[float] = []
    for t in range(1, len(trayectoria) - 1):
        p_prev, p_curr, p_next = trayectoria[t - 1], trayectoria[t], trayectoria[t + 1]
        if p_prev is not None and p_curr is not None and p_next is not None:
            acc = p_next - 2.0 * p_curr + p_prev
            normas = np.linalg.norm(acc, axis=1)
            aceleraciones.append(float(np.mean(normas)))
    return float(np.mean(aceleraciones)) if aceleraciones else 0.0


def calcular_tasa_deteccion(
    pred: list[np.ndarray | None],
    gt: list[np.ndarray | None] | None = None,
) -> float:
    """Porcentaje de cuadros con mano visible en que el sistema la detectó."""
    if gt is None:
        detectados = sum(1 for p in pred if p is not None)
        return 100.0 * detectados / max(len(pred), 1)

    visibles = 0
    aciertos = 0
    for p, g in zip(pred, gt):
        if g is not None and not np.isnan(g).any():
            visibles += 1
            if p is not None:
                aciertos += 1
    return 100.0 * aciertos / max(visibles, 1)


def calcular_pck_10px(
    pred: list[np.ndarray | None],
    gt: list[np.ndarray | None],
    umbral_px: float = 10.0,
) -> float:
    """Porcentaje de puntos (21 por cuadro visible) a <= 10 px de la verdad de terreno."""
    total_puntos = 0
    dentro = 0
    for p, g in zip(pred, gt):
        if g is None or np.isnan(g).any():
            continue
        total_puntos += 21
        if p is not None:
            dists = np.linalg.norm(p - g, axis=1)
            dentro += int(np.sum(dists <= umbral_px))
    return 100.0 * dentro / max(total_puntos, 1)


def calcular_f1_eventos(
    pred: list[tuple[int, str]],
    gt: list[tuple[int, str]],
    tolerancia: int = 5,
) -> dict[str, float]:
    """Calcula Precision, Recall y F1 (%) con tolerancia de ±5 cuadros."""
    if not gt and not pred:
        return {"precision": 100.0, "recall": 100.0, "f1": 100.0}
    if not gt or not pred:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    usados_gt: set[int] = set()
    tp = 0
    for c_pred, ev_pred in pred:
        mejor_idx = -1
        mejor_dist = tolerancia + 1
        for i, (c_gt, ev_gt) in enumerate(gt):
            if i in usados_gt or ev_pred != ev_gt:
                continue
            d = abs(c_pred - c_gt)
            if d <= tolerancia and d < mejor_dist:
                mejor_dist = d
                mejor_idx = i
        if mejor_idx >= 0:
            usados_gt.add(mejor_idx)
            tp += 1

    precision = tp / len(pred)
    recall = tp / len(gt)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(100.0 * precision, 2),
        "recall": round(100.0 * recall, 2),
        "f1": round(100.0 * f1, 2),
    }


def configuraciones_ablacion() -> dict[str, ConfigPipeline]:
    """Define las configuraciones de la tabla de ablación."""
    return {
        "1_mediapipe_puro": ConfigPipeline(
            usar_preproc=False, usar_roi=False, usar_kalman_of=False, min_confianza=0.5
        ),
        "2_mas_preprocesamiento": ConfigPipeline(
            usar_preproc=True, usar_roi=False, usar_kalman_of=False, min_confianza=0.5
        ),
        "3_mas_segmentacion_roi": ConfigPipeline(
            usar_preproc=True, usar_roi=True, usar_kalman_of=False, min_confianza=0.4
        ),
        "4_sistema_completo": ConfigPipeline(
            usar_preproc=True, usar_roi=True, usar_kalman_of=True, min_confianza=0.4
        ),
    }


def _cargar_gt_dexycb_secuencia(carpeta_camara: Path) -> tuple[list[np.ndarray | None], list[tuple[int, str]]]:
    """Lee joint_2d y detecta el cuadro de agarre desde pose_y en DexYCB."""
    npz_files = sorted(carpeta_camara.glob("labels_*.npz"))
    gt_pts: list[np.ndarray | None] = []
    pos_objetos: list[np.ndarray] = []

    for f in npz_files:
        data = np.load(f)
        j2d = data["joint_2d"]
        if j2d.ndim == 3:
            j2d = j2d[0]
        if np.all(j2d == -1) or np.isnan(j2d).any():
            gt_pts.append(None)
        else:
            gt_pts.append(j2d.astype(np.float32))
        if "pose_y" in data and len(data["pose_y"]) > 0:
            # Traslación del objeto principal (columna 3 de la matriz 3x4)
            pos_objetos.append(data["pose_y"][0, :3, 3].copy())

    gt_eventos: list[tuple[int, str]] = []
    if len(pos_objetos) > 2:
        p0 = pos_objetos[0]
        desplazamientos = [float(np.linalg.norm(p - p0)) for p in pos_objetos]
        for idx, d in enumerate(desplazamientos):
            if d > 0.015:  # 1.5 cm de movimiento inicial del objeto
                gt_eventos.append((idx, "agarrar"))
                break

    return gt_pts, gt_eventos


def evaluar_video_o_carpeta(
    entrada: str | Path,
    salida: str | Path,
    gt_eventos_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Corre estudio de ablación sobre un video o carpeta de imágenes."""
    salida_dir = Path(salida)
    salida_dir.mkdir(parents=True, exist_ok=True)
    gt_eventos = cargar_eventos_csv(gt_eventos_csv) if gt_eventos_csv else None

    filas = []
    for nombre, cfg in configuraciones_ablacion().items():
        sub_dir = salida_dir / nombre
        ejecutar_pipeline(entrada, sub_dir, cfg)
        pts = cargar_puntos_csv(sub_dir / "puntos.csv")
        evs = cargar_eventos_csv(sub_dir / "eventos.csv")

        fila = {
            "etapa": nombre,
            "tasa_deteccion_pct": round(calcular_tasa_deteccion(pts), 2),
            "temblor_px_cuadro2": round(calcular_temblor(pts), 3),
            "eventos_detectados": len(evs),
        }
        if gt_eventos is not None:
            f1_res = calcular_f1_eventos(evs, gt_eventos)
            fila["f1_eventos_pct"] = f1_res["f1"]
        filas.append(fila)

    df = pd.DataFrame(filas)
    df.to_csv(salida_dir / "tabla_ablacion.csv", index=False)
    return df


def evaluar_dexycb(
    ruta_dexycb: str | Path,
    salida: str | Path,
    max_secuencias: int = 5,
) -> pd.DataFrame:
    """Evalúa ablación sobre secuencias de subject-01 en DexYCB."""
    raiz = Path(ruta_dexycb)
    sujeto_dir = raiz / "20200709-subject-01"
    if not sujeto_dir.exists():
        sujeto_dir = raiz / "subject-01"
    if not sujeto_dir.exists():
        raise FileNotFoundError(f"No se encontró subject-01 en {raiz}")

    # Buscar carpetas de cámara con color_*.jpg y labels_*.npz
    camaras = sorted(p.parent for p in sujeto_dir.rglob("labels_000000.npz"))[:max_secuencias]
    if not camaras:
        raise RuntimeError(f"No se encontraron secuencias con labels_*.npz en {sujeto_dir}")

    salida_dir = Path(salida)
    salida_dir.mkdir(parents=True, exist_ok=True)
    acumulados: dict[str, dict[str, list[float]]] = {
        k: {"det": [], "pck": [], "temblor": [], "f1": []}
        for k in configuraciones_ablacion()
    }

    for seq_idx, cam_dir in enumerate(camaras):
        gt_pts, gt_evs = _cargar_gt_dexycb_secuencia(cam_dir)
        for nombre, cfg in configuraciones_ablacion().items():
            sub_dir = salida_dir / f"seq_{seq_idx:02d}" / nombre
            ejecutar_pipeline(cam_dir, sub_dir, cfg)
            pts = cargar_puntos_csv(sub_dir / "puntos.csv")
            evs = cargar_eventos_csv(sub_dir / "eventos.csv")
            # En DexYCB solo se evalúa 'agarrar'
            evs_agarrar = [e for e in evs if e[1] == "agarrar"]

            acumulados[nombre]["det"].append(calcular_tasa_deteccion(pts, gt_pts))
            acumulados[nombre]["pck"].append(calcular_pck_10px(pts, gt_pts))
            acumulados[nombre]["temblor"].append(calcular_temblor(pts))
            acumulados[nombre]["f1"].append(
                calcular_f1_eventos(evs_agarrar, gt_evs)["f1"]
            )

    filas = []
    for nombre, vals in acumulados.items():
        filas.append(
            {
                "etapa": nombre,
                "tasa_deteccion_pct": round(float(np.mean(vals["det"])), 2),
                "pck_10px_pct": round(float(np.mean(vals["pck"])), 2),
                "temblor_px_cuadro2": round(float(np.mean(vals["temblor"])), 3),
                "f1_eventos_pct": round(float(np.mean(vals["f1"])), 2),
            }
        )

    df = pd.DataFrame(filas)
    df.to_csv(salida_dir / "tabla_ablacion_dexycb.csv", index=False)
    return df


def ejecutar_demo_sintetico() -> dict[str, float]:
    """Prueba rápida de métricas con datos sintéticos (sin requerir MediaPipe)."""
    rng = np.random.default_rng(42)
    t = np.linspace(0, 2 * np.pi, 30)
    base = np.stack([100 + 20 * np.cos(t), 120 + 15 * np.sin(t)], axis=1)
    gt = [np.tile(base[i], (21, 1)).astype(np.float32) for i in range(30)]
    pred_ruido = [g + rng.normal(0, 2.5, size=(21, 2)).astype(np.float32) for g in gt]
    f1 = calcular_f1_eventos([(10, "agarrar"), (24, "soltar")], [(12, "agarrar"), (25, "soltar")])
    return {
        "tasa_deteccion_pct": round(calcular_tasa_deteccion(pred_ruido, gt), 2),
        "pck_10px_pct": round(calcular_pck_10px(pred_ruido, gt), 2),
        "temblor_px_cuadro2": round(calcular_temblor(pred_ruido), 3),
        "f1_eventos_pct": f1["f1"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluación y tabla de ablación.")
    parser.add_argument(
        "--modo",
        choices=["video", "dexycb", "demo-sintetico"],
        default="video",
    )
    parser.add_argument("--entrada", default=None, help="Video, carpeta o ruta DexYCB.")
    parser.add_argument("--salida", default="resultados/evaluacion")
    parser.add_argument("--gt-eventos", default=None, help="CSV de eventos reales.")
    parser.add_argument("--max-secuencias", type=int, default=5)
    args = parser.parse_args()

    if args.modo == "demo-sintetico":
        print(json.dumps(ejecutar_demo_sintetico(), indent=2))
        return
    if not args.entrada:
        parser.error("--entrada es obligatorio para modo video o dexycb.")

    if args.modo == "dexycb":
        df = evaluar_dexycb(args.entrada, args.salida, args.max_secuencias)
    else:
        df = evaluar_video_o_carpeta(args.entrada, args.salida, args.gt_eventos)

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
