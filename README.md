# RadarDet
Detección de obstáculos estáticos en la vía de un tranvía con un radar frontal haciendo uso de un grid de ocupación.


## Setup

Para reproducir los experimentos y la implementación del pipeline se pueden ejecutar los siguientes programas:

```bash
# Create a python environment
python3 -m venv .venv && source .venv/bin/activate 

# Pipeline execution against dummy data
python3 src/pipeline.py --data data/scenario1 --out output/scenario1 --no-real-time

# Validation against tests
python3 validation/validate.py --data data/scenario1 --out output/scenario1

# Live view
python3 src/viz.py live --data data/scenario1
```

## 1. El problema

| Req. | Enunciado |
|---|---|
| R1 | Detectar objetos estáticos de más de 0,6 × 0,6 × 0,6 m en la vía, a menos de 220 m, con un radar frontal |
| R2 | Usar los datos del radar junto con la velocidad y el giro del tranvía |
| R3 | Entregar los objetos (posición, tamaño, confianza) en menos de 128 ms |
| R4 | Pasar a modo degradado o declarar error ante fallos del sensor |


## 2. Viabilidad: conclusiones

| Req. | Resultado | Por qué |
|---|---|---|
| R1 | **Parcial** | Un coche (10 m²) se ve a unos 300 m, pero una persona (0,2–0,25 m²) solo a unos 115–145 m con un radar tipo ARS 548. Para detectar una persona a 220 m harían falta unos +11 dB. Un objeto necesita ≥ 2,7 m² de RCS para verse a 220 m. |
| R2 | **Con límites** | Para ver 220 m de vía en curva hace falta un radio R ≥ 126 m con ±50° de campo de visión. Estimar el corredor solo con el giro (κ = ω/v) falla al entrar en las curvas y es sensible al sesgo del giróscopo. Lo robusto sería un mapa de la vía más localización. |
| R3 | **Viable** | Si "128 ms" es el periodo de publicación, se cumple procesando cada 128 ms todos los frames recibidos. La latencia en el peor caso, del eco al objeto confirmado con k = 3 frames, es 288 ms. Con 220 m de detección el tranvía puede frenar a tiempo hasta unos 74 km/h (aviso al conductor) o 78 km/h (frenado automático). |
| R4 | **Viable** | Estados OK / DEGRADED / ERROR a partir del número de frames por ciclo, de la llegada de odometría y de la coherencia entre la velocidad Doppler y la odométrica. |

**Veredicto:** el sistema es viable dependiendo de los objetos a detectar y del recorrido de la vía.

## 3. Diseño (un ciclo de 128 ms)

- **Estado del arte.** Los girds dinámicos (BOF, DOGMa con partículas) estiman la velocidad de cada celda utilizando filtros de partículas (simular movimiento de objetos). Por simplicidad y determinismo se ha optado por un grid estático (sin modelos predictor-corrector).
- **Grid fijo en el sistema de coordenadas de la odometría.** Un objeto estático se registra siempre en la misma celda. Se define una ventana (buffer circular) que sigue al tranvía.
- **Actualización de cada celda (log-odds).** En cada ciclo todas las celdas se multiplican por `DECAY = 0,95` (olvidar detecciones pasadas) y se limitan a `L_MAX = 5`. Una detección del radar suma `HIT = 0,85`. Una celda está ocupada si `L > 2,2` (confianza 0,90), lo que exige 3 detecciones del radar. La confianza es una medida de consistencia, no una probabilidad calibrada.
- **Trayectoria del tranvía.** Arco de curvatura κ = ω/v desde el tranvía, de ±1,75 m de ancho y 220 m de largo.
- **Detección de objetos.** Las celdas ocupadas dentro del corredor se agrupan por su distancia a lo largo de la vía (se podría usar *connected components*).


## 4. Implementación

Escrita en **Python + NumPy**. Se ha elegido para obtener el producto mínimo viable (MVP). Permite iterar rápido y detectar errores de concepto o limitaciones antes de tener una implementación muy compleja. Un producto final iría en C++, por determinismo, por la plataforma embebida y por la certificación. 

| Fichero | Qué hace |
|---|---|
| `src/pipeline.py` | Lectura de datos, buffers, reproducción en tiempo real, ego-motion, grid, corredor, objetos y escritura de `objects.csv` / `status.csv` |
| `src/viz.py` | Vista en directo (grid + vista desde el tranvía) y figura de pose estimada frente a la real |
| `validation/validate.py` | Comprueba una ejecución contra el groundtruth, requisito a requisito |
| `tools/scenario_*.py` | Generan o convierten los datos de entrada |
| `tools/graph_*.py` | Figuras de la presentación |
| `bin/download_data.sh` | Descarga y regenera los datos de ejemplo (en principio no es necesario ejecutarlo, los escenarios están en el repositorio) |

**Pendiente en el código** (diseñado, no implementado): el filtro estático por Doppler y el monitor de salud. La columna `status` sale vacía de momento.

Pseudocódigo:
```text
every 128 ms:

   0) Input buffer reading
      frames ← frame buffer      (all radar frames since the last cycle; the buffer is emptied)
      odo    ← odometry buffer   (new samples since the last cycle)

   1) Ego position updating
      ego.update(odo)            integrate v and yaw rate → pose
      now ← ego pose at the newest frame

   2) Grid decay and shifting
      grid.decay()               every cell × 0.95
      grid.follow(now)           move the window to stay ahead of the tram

   for each frame f:
       p ← ego pose at f.time

       3) Static filter
          pts ← points of f with Doppler ≈ −p.v · x / r      (static points only)

       4) Points to grid cs transform
          P ← pts moved from the sensor cs to the odometry cs with pose p

       5) Grid hits update
          grid.add_hits(P)       +hit_val per hit cell (once per frame), capped at 5

   6) Corridor estimation
      corridor ← arc of curvature κ = ω / v from the tram

   7) Object detection
      cells   ← grid cells with value > 2.2 inside the corridor
      objects ← cells grouped by distance along the corridor (gap > 1 m → new object)

   output: objects (position, size, confidence) + status
```


## 7. Limitaciones y siguientes pasos

1. **Datos reales del cliente.** La detección depende del radar, del objeto y de las condiciones, así que hay que medir con su tranvía.
2. **Mejorar la estimación de la trayectoria**: ¿Estimación con el pointlcoud del radar? ¿Fusión con otros sensores? ¿Uso de un mapa?
3. **Completar el filtro Doppler y el monitor de salud**. ¿Se podría limitar la velocidad en el modo degradado?
4. **Calibrar la confianza** con datos etiquetados (Platt scaling).


## 8. Propuesta: desarrollo por hitos

| Hito | Plazo | Esfuerzo | Entrega |
|---|---|---|---|
| H1 Viabilidad con datos reales | 6 semanas | 3 PM (precio cerrado) | Datos medidos, especificación operativa acordada, radar recomendado |
| H2 Prototipo validado offline | 3 meses | 6,5 PM ±20 % | Algoritmo validado sobre el dataset de H1 |
| H3 Integración en tiempo real | 2 meses | 4,5 PM ±20 % | Sistema en el hardware objetivo (HIL) |
| H4 Validación en vía | 2 meses | 4,5 PM ±20 % | Pruebas en la línea del cliente |
| **Total** | **8,5 meses** | **18,5 PM** | El cliente decide tras cada hito |

> NOTA: Sería necesario realizar certificaciones del sistema. Esto no está contemplado en esta propuesta


