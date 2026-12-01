# DermaMNIST: regresión logística One-vs-Rest con LBP y HOG (desde cero)

Clasificación de lesiones de piel (7 clases) del conjunto DermaMNIST.
Todo el código está en **un solo archivo, `unificar.py`**: carga de datos, LBP uniforme, HOG, regresión logística OvR, métricas, experimentos y evaluación final. No importa ningún otro archivo del proyecto.

**Reglas respetadas:** sin `sklearn` ni `skimage`. Solo NumPy, matplotlib y `medmnist` (únicamente para descargar y cargar los datos). Semilla fija (`SEMILLA = 42`).

---

## 1. Requisitos

- Windows 10/11
- Python 3.9 o superior (verifica con `python --version`)
- VS Code (opcional; también funciona desde cualquier terminal)
- Conexión a internet la primera vez (medmnist descarga DermaMNIST)

## 2. Estructura de la carpeta

```
mi_proyecto/
├── unificar.py            <- el único script que se ejecuta
├── README.md
└── resultados_dermamnist/ <- se crea solo al ejecutar
```

Al ejecutar por primera vez también aparecerá `dermamnist.npz` (los datos descargados, usa los splits oficiales: 7007 train, 1003 val, 2005 test). No hay que subir datos.

## 3. Instalación (una sola vez)

1. Abre la carpeta del proyecto en VS Code (**Archivo > Abrir carpeta**).
2. Abre la terminal integrada (**Ctrl + ñ**, o menú **Terminal > Nueva terminal**).
3. Crea y activa un entorno virtual:

   ```
   python -m venv venv
   venv\Scripts\activate
   ```

   Si PowerShell bloquea el `activate` con un error de políticas de ejecución, corre antes:

   ```
   Set-ExecutionPolicy -Scope Process Bypass
   ```

   (solo afecta a esa terminal). Verás `(venv)` al inicio de la línea cuando esté activo.

4. Instala las dependencias:

   ```
   pip install numpy matplotlib medmnist
   ```

   > `medmnist` instala otras librerías como dependencias, pero este código **no las importa**.

5. (Opcional, VS Code) Selecciona el intérprete: **Ctrl+Shift+P > "Python: Select Interpreter" > elige el que está en `venv`**.

## 4. Ejecución

Con el entorno activado, desde la carpeta del proyecto:

```
python unificar.py
```

También puedes abrir `unificar.py` en VS Code y pulsar el botón ▶ (Run Python File).

## 5. Configuración (inicio de `unificar.py`)

| Variable | Valor por defecto | Qué hace |
|---|---|---|
| `SEMILLA` | `42` | Semilla fija. El entrenamiento parte de θ = 0, por lo que los resultados son idénticos en cada ejecución. |
| `REPETIR_EXPERIMENTOS` | `True` | `True`: repite la búsqueda de hiperparámetros con validación (Tablas IV-A y IV-B). `False`: la salta y usa `CONFIG_FIJA`. |
| `MOSTRAR` | `False` | `False`: las figuras solo se guardan como PNG. `True`: además se muestran en pantalla (el script se detiene hasta cerrar cada ventana). |
| `CONFIG_FIJA` | `hog_lbp`, lr 0.1, 400 épocas, λ = 10 | Configuración elegida con validación. Se usa si `REPETIR_EXPERIMENTOS = False`. |
| `PROTOCOLO` | ver el código | Tasas, épocas y lambdas que recorre la búsqueda. |

### Dos modos de uso

- **Prueba rápida (recomendado la primera vez):** pon `REPETIR_EXPERIMENTOS = False`. Entrena un solo modelo y evalúa en test. Tarda poco.
- **Reproducir todas las tablas:** deja `REPETIR_EXPERIMENTOS = True`. Entrena 4 representaciones y varias tasas de aprendizaje a 500 épocas. Puede tardar **varios minutos** (los píxeles, con 785 columnas, son lo más lento).

> **Importante:** los valores de `PROTOCOLO` son un supuesto. Para reproducir exactamente la búsqueda original, reemplázalos por el protocolo real usado en la selección de hiperparámetros. Con otro protocolo, la configuración elegida podría ser distinta de `CONFIG_FIJA`.

## 6. Qué hace el script (por secciones)

| Sección | Contenido |
|---|---|
| 0 | Configuración, semilla, carpeta de salida |
| 1 | Carga de train y val, escala de grises (promedio de canales / 255), distribución de clases |
| 2 | Regresión logística binaria (descenso de gradiente, L2 sin penalizar el intercepto, pesos por clase) y clasificador OvR |
| 3 | LBP uniforme (236 características), HOG (324), HOG+LBP (560), estandarización con media y desviación del entrenamiento |
| 4 | Matriz de confusión, precisión, exhaustividad, F1, exactitud balanceada (todo desde cero) |
| 5 | Pruebas de corrección: gradient check, sigmoide sin nan/inf, métricas contra un ejemplo a mano, LBP en parches 3×3, imagen constante |
| 6 | Experimentos con validación: Tablas IV-A (representaciones) y IV-B (tasa, épocas, λ) y curvas |
| 7 | Evaluación final en **test, una sola vez**, con la configuración ya fijada: Tablas VI a IX y matriz de confusión |

El conjunto de test solo se carga en la sección 7, después de fijar la configuración.

## 7. Salidas (carpeta `resultados_dermamnist/`)

| Archivo | Contenido |
|---|---|
| `tabla_IVA.csv`, `tabla_IVB.csv` | Búsqueda de hiperparámetros en validación (solo si `REPETIR_EXPERIMENTOS = True`) |
| `tabla_VI_test_por_clase.csv` | Precisión, exhaustividad, F1 y soporte por clase en test |
| `tabla_VII_conjuntos.csv` | Entrenamiento vs validación vs prueba |
| `tabla_VIII_confusiones.csv` | Confusiones más frecuentes |
| `tabla_IX_soporte_vs_predicho.csv` | % real vs % predicho por clase |
| `matriz_confusion_test.csv` | Matriz de confusión (filas = real, columnas = predicha) |
| `configuracion_final.json` | Configuración usada |
| `fig_distribucion_clases.png` | Distribución de clases en entrenamiento |
| `fig_curvas_costo_f1.png` | Costo por tasa y F1 macro train/val (solo con búsqueda) |
| `fig4_matriz_confusion.png`, `fig4b_matriz_normalizada.png` | Matriz de confusión en test |

Las tablas VI a IX también se imprimen en la terminal en formato Markdown.

## 8. Resultados esperados (verificación)

Con la configuración fija (`hog_lbp`, lr 0.1, 400 épocas, λ = 10, pesos balanceados) debes obtener:

| Conjunto | Exactitud | F1 macro | Exactitud balanceada |
|---|---|---|---|
| Validación | 0.5364 | 0.2730 | 0.3204 |
| Prueba | 0.5267 | 0.2490 | 0.2751 |

Otros números de control en test: exhaustividad de melanoma = 0.426; confusión más frecuente: nevus melanocítico → melanoma (159 casos). Además, el script imprime `OK: la validación coincide con la reportada por B1` si todo está correcto.

Si tus números no coinciden, revisa que no hayas modificado las funciones de las secciones 1 a 4 y que uses la semilla 42.

## 9. Solución de problemas

| Problema | Solución |
|---|---|
| `ModuleNotFoundError: No module named 'medmnist'` | El entorno no está activo o falta instalar: `venv\Scripts\activate` y luego `pip install numpy matplotlib medmnist`. |
| `python` no se reconoce como comando | Instala Python desde python.org marcando **"Add Python to PATH"**, o prueba con `py` en lugar de `python`. |
| Error al descargar los datos | Revisa tu conexión a internet y vuelve a ejecutar. Si quedó un `dermamnist.npz` incompleto, bórralo y reintenta. |
| Las figuras no aparecen en pantalla | Es lo normal: se guardan en `resultados_dermamnist/`. Pon `MOSTRAR = True` si quieres verlas. |
| Tarda demasiado | Usa `REPETIR_EXPERIMENTOS = False`. |
| Resultados distintos a los esperados | Verifica la semilla (42) y que `CONFIG_FIJA` no haya sido modificada. |

## 10. Reproducibilidad

- Semilla fija (`np.random.seed(42)`) y entrenamiento con θ inicial = 0.
- Hilos de BLAS limitados a 1 (variables de entorno al inicio del script) para que las operaciones matriciales den resultados estables entre ejecuciones.
- Estandarización con la media y desviación del **entrenamiento**, aplicada igual a validación y prueba.
- Test se evalúa una sola vez, con la configuración elegida únicamente con validación.
