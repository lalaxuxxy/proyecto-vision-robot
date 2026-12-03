# Del video de celular a la demostración para robot

**Autoras:** Camila Garcia  y Elizabeth Plata Baca
**Curso:** Visión Artificial — Proyecto Final

Sistema en **CPU** que mejora el seguimiento de mano de MediaPipe Hands (detección, precisión 2D y estabilidad temporal) y detecta automáticamente eventos de `agarrar` y `soltar` para demostraciones robóticas.

## Arquitectura del Sistema

1. **Preprocesamiento adaptativo (`src/preprocesamiento.py`):** Corrección Gamma automática, ecualización local **CLAHE** en espacio CIE LAB, filtrado bilateral y realce *unsharp* ante desenfoque de movimiento.
2. **Segmentación y ROI (`src/segmentacion_roi.py`):** Segmentación de piel (`YCrCb` + `HSV` + umbral adaptativo), limpieza morfológica y recorte ampliado de la región de interés (ROI) cuando MediaPipe falla en cuadro completo.
3. **Seguimiento y Estabilización (`src/seguimiento.py`):** Flujo Óptico disperso Lucas-Kanade con verificación *forward-backward* para recuperar cuadros perdidos y Filtro de Kalman 2D adaptativo para eliminar el temblor.
4. **Detección de Eventos (`src/eventos.py`):** Extracción de descriptores geométricos/cinemáticos (apertura pulgar-índice, curvatura, área normalizada, velocidad) y clasificador con lógica difusa e histéresis temporal.

## Estructura del Repositorio

```text
├── correr.py                  # CLI obligatorio (--entrada, --salida)
├── evaluar.py                 # Métricas oficiales y tabla de ablación
├── setup_colab.sh             # Instalación automática en Google Colab
├── requirements.txt           # Dependencias Python (solo CPU)
├── src/                       # Módulos del pipeline de Visión Artificial
├── utils/crear_comparativa.py # Video comparativo lado a lado
├── notebooks/pipeline_colab.ipynb # Notebook automático para Google Colab
└── reporte/main.tex           # Plantilla IEEE en LaTeX (4-6 páginas)
```

## Uso en Google Colab (Automático)

1. Abre [Google Colab](https://colab.research.google.com/) -> **Archivo -> Abrir cuaderno -> GitHub**.
2. Pega la URL: `https://github.com/lalaxuxxy/proyecto-vision-robot` y abre `notebooks/pipeline_colab.ipynb`.
3. Ejecuta **Entorno de ejecución -> Ejecutar todas** (`Ctrl+F9`).

## Uso por Línea de Comandos (Local / CPU)

```bash
pip install -r requirements.txt
python correr.py --entrada ruta/al/video.mp4 --salida resultados/demo
```

Genera en `resultados/demo/`:
- `puntos.csv`: `cuadro,x0,y0,...,x20,y20`
- `eventos.csv`: `cuadro,evento` (`agarrar` / `soltar`)

### Evaluación y Tabla de Ablación

```bash
# Sobre DexYCB (subject-01)
python evaluar.py --modo dexycb --entrada data/dexycb --salida resultados/dexycb --max-secuencias 10

# Sobre video propio con anotaciones manuales
python evaluar.py --modo video --entrada data/videos_propios/poca_luz.mp4 --gt-eventos data/videos_propios/poca_luz_gt.csv --salida resultados/poca_luz

# Video comparativo lado a lado
python utils/crear_comparativa.py --entrada video.mp4 --mp resultados/mp_puro --sys resultados/sistema_completo --salida comparativa.mp4
```
### Presentación

[Presentación canva ](https://canva.link/d0w19joeughaigb)
https://canva.link/d0w19joeughaigb

