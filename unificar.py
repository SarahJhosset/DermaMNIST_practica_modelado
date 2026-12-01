# =====================================================================
# DermaMNIST - Clasificación de lesiones de piel (7 clases)
# Regresión logística One-vs-Rest + LBP + HOG, todo desde cero (NumPy)
#
# Un solo archivo. Orden:
#   0. Configuración y semillas
#   1. Carga y preprocesamiento de datos
#   2. Regresión logística binaria y OvR (desde cero)
#   3. Extractores LBP uniforme y HOG (desde cero)
#   4. Métricas y matriz de confusión (desde cero)
#   5. Pruebas de corrección (gradient check, métricas a mano, LBP)
#   6. Experimentos con validación (Tablas IV-A y IV-B, curvas)
#   7. Evaluación final en test, UNA sola vez (Tablas VI-IX, Fig. 4)
# Reglas: sin sklearn/skimage. Solo NumPy, medmnist (cargar datos), matplotlib.
# =====================================================================
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"   # un solo hilo -> resultados reproducibles
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from medmnist import DermaMNIST

# ---------------------------------------------------------------------
# 0. CONFIGURACIÓN
# ---------------------------------------------------------------------
SEMILLA = 42
np.random.seed(SEMILLA)                    # semilla fija (el entrenamiento parte de theta = 0)
K = 7                                      # número de clases
NOMBRES = ["Queratosis actínica", "Carcinoma basocelular", "Queratosis benigna",
           "Dermatofibroma", "Melanoma", "Nevus melanocítico", "Lesión vascular"]
REPRESENTACIONES = ["pixeles", "lbp", "hog", "hog_lbp"]

REPETIR_EXPERIMENTOS = True   # True: repite la búsqueda de hiperparámetros (tablas IV-A/IV-B)
                              # False: salta la búsqueda y usa CONFIG_FIJA
MOSTRAR = False               # True: muestra las figuras en pantalla (bloquea hasta cerrarlas)

# Configuración elegida por B1 con validación (se usa si REPETIR_EXPERIMENTOS = False)
CONFIG_FIJA = {"representacion": "hog_lbp", "lr": 0.1, "epocas": 400, "lambda": 10.0}

# Protocolo de búsqueda. IMPORTANTE: reemplaza por el PROTOCOLO original de B1 si lo tienes;
# estos valores son un supuesto y deben incluir los de la configuración fija.
PROTOCOLO = {
    "comparacion_inicial": {"lr": 0.1, "lam": 0.1, "epocas": 500},   # Tabla IV-A
    "tasas": [0.001, 0.01, 0.03, 0.1],                                # Tabla IV-B
    "epocas": [100, 200, 300, 400, 500],                              # puntos de control
    "lambdas": [0.0, 0.1, 1.0, 10.0],
}

SALIDA = Path("resultados_dermamnist")
SALIDA.mkdir(exist_ok=True)


def guardar_fig(fig, nombre):
    fig.savefig(SALIDA / nombre, dpi=200, bbox_inches="tight")
    if MOSTRAR:
        plt.show()
    plt.close(fig)


def guardar_csv(nombre, cabecera, filas):
    with open(SALIDA / nombre, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(filas)


# ---------------------------------------------------------------------
# 1. CARGA Y PREPROCESAMIENTO (train y val; test se abre solo en la sección 7)
# ---------------------------------------------------------------------
def a_grises(imgs):
    """Escala de grises = promedio de los 3 canales, normalizado a [0, 1]."""
    return imgs.mean(axis=3) / 255.0


entrenamiento = DermaMNIST(split="train", download=True, root=".")
validacion = DermaMNIST(split="val", download=True, root=".")
y_train = entrenamiento.labels.reshape(-1)          # (n,1) -> (n,)
y_val = validacion.labels.reshape(-1)
assert entrenamiento.imgs.shape[0] == 7007 and validacion.imgs.shape[0] == 1003
G_train, G_val = a_grises(entrenamiento.imgs), a_grises(validacion.imgs)

# Desbalance de clases (entrenamiento)
conteo = np.bincount(y_train, minlength=K)
print("Clase | Imágenes | %")
for k in range(K):
    print(f"{k} {NOMBRES[k]:<24} {conteo[k]:>5}  ({conteo[k] / len(y_train):.1%})")
print("Razón clase mayor / menor:", round(conteo.max() / conteo.min(), 1))
fig = plt.figure(figsize=(8, 4))
plt.bar(range(K), conteo, color="gray")
plt.xlabel("Clase"); plt.ylabel("Imágenes de entrenamiento")
plt.title("Distribución de clases (entrenamiento)")
guardar_fig(fig, "fig_distribucion_clases.png")


# ---------------------------------------------------------------------
# 2. REGRESIÓN LOGÍSTICA (desde cero)
# ---------------------------------------------------------------------
class RegresionLogisticaBinaria:
    """Regresión logística binaria, descenso de gradiente por lotes,
    regularización L2 (sin penalizar theta_0) y pesos por clase."""

    def __init__(self, lam=0.0, peso_pos=1.0, peso_neg=1.0):
        self.lam = lam              # parámetro de regularización L2
        self.peso_pos = peso_pos    # peso de los ejemplos con y = 1
        self.peso_neg = peso_neg    # peso de los ejemplos con y = 0
        self.theta = None
        self.historial = []
        self.puntos = {}            # {época: theta tras esa cantidad de actualizaciones}

    def sigmoide(self, z):
        z = np.clip(z, -500, 500)   # evita desbordamiento en exp
        return 1 / (1 + np.exp(-z))

    def pesos(self, y):
        return np.where(y == 1, self.peso_pos, self.peso_neg)

    def costo(self, X, y, theta):
        m, n = X.shape
        theta = theta.reshape(-1, 1)
        y = y.reshape(-1, 1)
        h = self.sigmoide(X @ theta)
        eps = 1e-12                 # evita log(0)
        w = self.pesos(y)
        perdida = -1 / m * np.sum(w * (y * np.log(h + eps) + (1 - y) * np.log(1 - h + eps)))
        regularizacion = self.lam / (2 * m) * np.sum(theta[1:] ** 2)
        return perdida + regularizacion

    def gradiente(self, X, y, theta):
        m, n = X.shape
        theta = theta.reshape(-1, 1)
        y = y.reshape(-1, 1)
        h = self.sigmoide(X @ theta)
        w = self.pesos(y)
        grad = 1 / m * X.T @ (w * (h - y))
        termino_reg = self.lam / m * theta
        termino_reg[0] = 0          # no se penaliza el intercepto
        return (grad + termino_reg).flatten()

    def entrenar(self, X, y, lr=0.1, epocas=500, puntos=()):
        """puntos: épocas en las que se guarda una copia de theta (para evaluar sin reentrenar)."""
        m, n = X.shape
        theta = np.zeros(n)
        self.historial, self.puntos = [], {}
        for epoca in range(epocas):
            self.historial.append(self.costo(X, y, theta))
            if epoca in puntos:
                self.puntos[epoca] = theta.copy()
            theta = theta - lr * self.gradiente(X, y, theta)
        self.historial.append(self.costo(X, y, theta))
        if epocas in puntos:
            self.puntos[epocas] = theta.copy()
        self.theta = theta
        return self

    def predecir_proba(self, X):
        return self.sigmoide(X @ self.theta)

    def predecir(self, X, umbral=0.5):
        return (self.predecir_proba(X) >= umbral).astype(int)


class ClasificadorOvR:
    """Uno contra el resto: un clasificador binario por clase; predicción = argmax."""

    def __init__(self, K=7, lam=0.0, ponderar=True):
        self.K, self.lam, self.ponderar = K, lam, ponderar
        self.clasificadores = []

    def entrenar(self, X, y, lr=0.1, epocas=500, puntos=()):
        m = X.shape[0]
        y = y.reshape(-1)
        self.clasificadores = []
        for k in range(self.K):
            y_k = (y == k).astype(float)              # clase k = 1, el resto = 0
            n_pos = y_k.sum()
            n_neg = m - n_pos
            if self.ponderar and n_pos > 0 and n_neg > 0:
                peso_pos = m / (2 * n_pos)            # pesos balanceados por clase
                peso_neg = m / (2 * n_neg)
            else:
                peso_pos, peso_neg = 1.0, 1.0
            clf = RegresionLogisticaBinaria(self.lam, peso_pos, peso_neg)
            clf.entrenar(X, y_k, lr, epocas, puntos)
            self.clasificadores.append(clf)
        return self

    @property
    def theta(self):
        return np.array([c.theta for c in self.clasificadores])         # K x (n+1)

    @property
    def historiales(self):
        return [c.historial for c in self.clasificadores]

    def theta_en(self, epoca):
        """theta (K x (n+1)) guardado en una época de 'puntos'."""
        return np.array([c.puntos[epoca] for c in self.clasificadores])

    @staticmethod
    def predecir_con(X, theta):
        """Predicción con un theta dado (K x (n+1)): argmax de las probabilidades."""
        z = np.clip(X @ theta.T, -500, 500)
        return np.argmax(1 / (1 + np.exp(-z)), axis=1)

    def predecir_proba(self, X):
        return np.column_stack([c.predecir_proba(X) for c in self.clasificadores])

    def predecir(self, X):
        return np.argmax(self.predecir_proba(X), axis=1)


# ---------------------------------------------------------------------
# 3. EXTRACTORES DE CARACTERÍSTICAS (desde cero)
# ---------------------------------------------------------------------
def es_uniforme(codigo):
    """Patrón uniforme: a lo más 2 transiciones 0<->1 recorriendo los 8 bits en círculo."""
    bits = [(codigo >> p) & 1 for p in range(8)]
    return sum(bits[p] != bits[(p + 1) % 8] for p in range(8)) <= 2


# código de 8 bits (0..255) -> etiqueta uniforme (0..57) o 58 = "no uniforme"
TABLA_UNIFORME = np.full(256, 58, dtype=int)
_e = 0
for _c in range(256):
    if es_uniforme(_c):
        TABLA_UNIFORME[_c] = _e
        _e += 1
N_BINS_LBP = 59

# 8 vecinos en sentido horario empezando arriba a la izquierda: (fila, columna)
VECINOS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_codigos(imgs):
    """imgs (n,H,W) -> códigos de 8 bits de los píxeles interiores (n,H-2,W-2).
    El vecino p aporta 2^p si vecino >= centro."""
    n, H, W = imgs.shape
    centro = imgs[:, 1:H - 1, 1:W - 1]
    codigos = np.zeros(centro.shape, dtype=int)
    for p, (df, dc) in enumerate(VECINOS):
        vecino = imgs[:, 1 + df:H - 1 + df, 1 + dc:W - 1 + dc]
        codigos += (vecino >= centro).astype(int) << p
    return codigos


def lbp_uniforme(imgs):
    return TABLA_UNIFORME[lbp_codigos(imgs)]


def extraer_lbp(imgs, regiones=2):
    """Histograma LBP uniforme (59 bins) por región 2x2, normalizado: 4*59 = 236 características."""
    etiquetas = lbp_uniforme(imgs)
    n, h, w = etiquetas.shape
    paso_h, paso_w = h // regiones, w // regiones
    histogramas = []
    for i in range(regiones):
        for j in range(regiones):
            bloque = etiquetas[:, i * paso_h:(i + 1) * paso_h, j * paso_w:(j + 1) * paso_w].reshape(n, -1)
            indices = bloque + N_BINS_LBP * np.arange(n)[:, None]
            hist = np.bincount(indices.ravel(), minlength=N_BINS_LBP * n).reshape(n, N_BINS_LBP)
            histogramas.append(hist / hist.sum(axis=1, keepdims=True))
    return np.hstack(histogramas)


def extraer_hog(imgs, tam_celda=7, n_bins=9, normalizar_bloques=True):
    """HOG: celdas de 7x7, 9 bins (0..180°), bloques 2x2 con norma L2 -> 324 características."""
    n, H, W = imgs.shape
    # 1. gradientes con diferencias centrales (bordes = 0)
    gx = np.zeros_like(imgs)
    gy = np.zeros_like(imgs)
    gx[:, :, 1:-1] = imgs[:, :, 2:] - imgs[:, :, :-2]
    gy[:, 1:-1, :] = imgs[:, 2:, :] - imgs[:, :-2, :]
    # 2. magnitud y orientación sin signo (0..pi)
    magnitud = np.sqrt(gx ** 2 + gy ** 2)
    orientacion = np.arctan2(gy, gx) % np.pi
    # 3. cada píxel vota en un bin con su magnitud
    bins = np.minimum((orientacion / (np.pi / n_bins)).astype(int), n_bins - 1)
    cel_f, cel_c = H // tam_celda, W // tam_celda
    hist = np.zeros((n, cel_f, cel_c, n_bins))
    for b in range(n_bins):
        votos = (magnitud * (bins == b))[:, :cel_f * tam_celda, :cel_c * tam_celda]
        hist[:, :, :, b] = votos.reshape(n, cel_f, tam_celda, cel_c, tam_celda).sum(axis=(2, 4))
    if not normalizar_bloques:
        return hist.reshape(n, -1)
    # 4. normalización L2 por bloques de 2x2 celdas (paso de 1 celda)
    eps = 1e-6
    bloques = []
    for i in range(cel_f - 1):
        for j in range(cel_c - 1):
            v = hist[:, i:i + 2, j:j + 2, :].reshape(n, -1)
            bloques.append(v / np.sqrt(np.sum(v ** 2, axis=1, keepdims=True) + eps ** 2))
    return np.hstack(bloques)


def caracteristicas(G):
    """Las 4 representaciones (sin estandarizar) de un conjunto de imágenes en grises."""
    pix = G.reshape(len(G), -1)                   # 784
    lbp, hog = extraer_lbp(G), extraer_hog(G)     # 236, 324
    return {"pixeles": pix, "lbp": lbp, "hog": hog, "hog_lbp": np.hstack([hog, lbp])}   # 560


def aplicar_est(X, media, desv):
    """Estandariza con media/desv del ENTRENAMIENTO y agrega la columna de unos."""
    return np.column_stack([np.ones(len(X)), (X - media) / desv])


crudas_tr, crudas_va = caracteristicas(G_train), caracteristicas(G_val)
estadisticas, representaciones = {}, {}
dim_esperada = {"pixeles": 785, "lbp": 237, "hog": 325, "hog_lbp": 561}   # con la columna de unos
for nombre in REPRESENTACIONES:
    media = crudas_tr[nombre].mean(axis=0)
    desv = crudas_tr[nombre].std(axis=0)
    desv[desv == 0] = 1
    estadisticas[nombre] = (media, desv)
    A, B = aplicar_est(crudas_tr[nombre], media, desv), aplicar_est(crudas_va[nombre], media, desv)
    assert A.shape[1] == dim_esperada[nombre] and np.isfinite(A).all() and np.isfinite(B).all()
    representaciones[nombre] = (A, B)
    print(f"{nombre:<8} train {A.shape}  val {B.shape}")


# ---------------------------------------------------------------------
# 4. MÉTRICAS (desde cero). Filas = clase real, columnas = clase predicha
# ---------------------------------------------------------------------
def matriz_confusion(y, y_pred, K=7):
    M = np.zeros((K, K), dtype=int)
    np.add.at(M, (np.asarray(y).reshape(-1), np.asarray(y_pred).reshape(-1)), 1)
    return M


def dividir(a, b):
    """División que devuelve 0 cuando el denominador es 0."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    res = np.zeros_like(a)
    np.divide(a, b, out=res, where=b != 0)
    return res


def metricas(M):
    TP = np.diag(M)
    FP = M.sum(axis=0) - TP
    FN = M.sum(axis=1) - TP
    soporte = M.sum(axis=1)
    precision = dividir(TP, TP + FP)
    recall = dividir(TP, TP + FN)
    f1 = dividir(2 * precision * recall, precision + recall)
    total = M.sum()
    return {
        "exactitud": np.trace(M) / total,
        "precision": precision, "recall": recall, "f1": f1, "soporte": soporte,
        "precision_macro": precision.mean(), "recall_macro": recall.mean(), "f1_macro": f1.mean(),
        "precision_ponderada": np.sum(precision * soporte) / total,
        "recall_ponderado": np.sum(recall * soporte) / total,
        "f1_ponderado": np.sum(f1 * soporte) / total,
        "exactitud_balanceada": recall.mean(),
    }


def imprimir_reporte(M, nombres):
    r = metricas(M)
    print(f"{'Clase':<34}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Soporte':>9}")
    for k in range(M.shape[0]):
        print(f"{str(k) + ' ' + nombres[k][:30]:<34}{r['precision'][k]:>10.4f}{r['recall'][k]:>10.4f}"
              f"{r['f1'][k]:>10.4f}{r['soporte'][k]:>9}")
    print(f"{'Promedio macro':<34}{r['precision_macro']:>10.4f}{r['recall_macro']:>10.4f}{r['f1_macro']:>10.4f}")
    print(f"{'Promedio ponderado':<34}{r['precision_ponderada']:>10.4f}{r['recall_ponderado']:>10.4f}{r['f1_ponderado']:>10.4f}")
    print(f"Exactitud global = {r['exactitud']:.4f} | Exactitud balanceada = {r['exactitud_balanceada']:.4f}")
    return r


def dibujar_matriz(M, titulo, normalizada=False):
    datos = M / M.sum(axis=1, keepdims=True) if normalizada else M
    fig = plt.figure(figsize=(7, 6))
    plt.imshow(datos, cmap="Blues")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            txt = f"{datos[i, j]:.2f}" if normalizada else f"{M[i, j]}"
            plt.text(j, i, txt, ha="center", va="center", fontsize=9,
                     color="white" if datos[i, j] > datos.max() / 2 else "black")
    plt.xticks(range(M.shape[0])); plt.yticks(range(M.shape[0]))
    plt.xlabel("Clase predicha"); plt.ylabel("Clase real"); plt.title(titulo); plt.colorbar()
    return fig


# ---------------------------------------------------------------------
# 5. PRUEBAS DE CORRECCIÓN
# ---------------------------------------------------------------------
# 5.1 Gradient check: gradiente analítico vs numérico
rng = np.random.RandomState(SEMILLA)
X_chk = np.column_stack([np.ones(20), rng.randn(20, 4)])
y_chk = (rng.rand(20) > 0.5).astype(float)
th_chk = rng.randn(5)
c_chk = RegresionLogisticaBinaria(lam=0.7, peso_pos=2.0, peso_neg=0.6)
g_an = c_chk.gradiente(X_chk, y_chk, th_chk)
g_num = np.zeros(5)
for j in range(5):
    e = np.zeros(5); e[j] = 1e-5
    g_num[j] = (c_chk.costo(X_chk, y_chk, th_chk + e) - c_chk.costo(X_chk, y_chk, th_chk - e)) / 2e-5
dif = np.linalg.norm(g_an - g_num) / np.linalg.norm(g_an + g_num)
assert dif < 1e-7, "El gradiente NO coincide"
print("OK: gradient check, diferencia relativa =", dif)

# 5.2 Estabilidad numérica: sin nan/inf
assert np.all(np.isfinite(c_chk.sigmoide(np.array([-1e6, -1000, 0, 1000, 1e6]))))
assert np.isfinite(c_chk.costo(X_chk, y_chk, th_chk * 1e4))
print("OK: sigmoide y costo sin nan/inf")

# 5.3 Métricas contra un ejemplo calculado a mano
M_mano = matriz_confusion([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], K=3)
r_mano = metricas(M_mano)
assert np.array_equal(M_mano, [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
assert np.isclose(r_mano["exactitud"], 4 / 6)
assert np.allclose(r_mano["f1"], [0.5, 0.8, 2 / 3])
assert np.isclose(r_mano["f1_macro"], (0.5 + 0.8 + 2 / 3) / 3)
assert np.isclose(r_mano["exactitud_balanceada"], 2 / 3)
assert np.all(np.isfinite(metricas(matriz_confusion([0, 1, 2], [0, 0, 0], K=3))["precision"]))
print("OK: métricas coinciden con el cálculo a mano")

# 5.4 LBP en parches de 3x3
p1 = np.array([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]], dtype=float)
p2 = np.array([[[5, 9, 1], [4, 6, 7], [2, 3, 8]]], dtype=float)
c1, c2 = lbp_codigos(p1)[0, 0, 0], lbp_codigos(p2)[0, 0, 0]
assert c1 == 120 and es_uniforme(c1)
assert c2 == 26 and not es_uniforme(c2) and TABLA_UNIFORME[c2] == 58
assert int(np.sum(TABLA_UNIFORME < 58)) == 58
print("OK: LBP da los códigos esperados (58 patrones uniformes + 1 no uniforme)")

# 5.5 Imagen constante: HOG = 0, histogramas LBP suman 1
cte = np.zeros((2, 28, 28))
assert extraer_hog(cte).shape == (2, 324) and np.all(extraer_hog(cte) == 0)
assert extraer_lbp(cte).shape == (2, 236)
assert np.allclose(extraer_lbp(cte).reshape(2, 4, 59).sum(axis=2), 1)
print("OK: HOG y LBP con dimensión y valores esperados")


# ---------------------------------------------------------------------
# 6. EXPERIMENTOS CON VALIDACIÓN (selección de hiperparámetros)
#    Criterio de selección: F1 macro de validación (desempates en clave_seleccion)
# ---------------------------------------------------------------------
def clave_seleccion(f):
    return (f["val_f1_macro"], f["val_exactitud_balanceada"], f["val_exactitud"],
            -f["epocas"], -f["lr"], -f["lambda"])


def resumen(y, pred):
    m = metricas(matriz_confusion(y, pred, K=K))
    return {k: float(m[k]) for k in ["exactitud", "f1_macro", "exactitud_balanceada", "f1_ponderado"]}


def entrenar_con_puntos(X_tr, y_tr, X_va, y_va, representacion, lr, lam, max_epocas, puntos, fase):
    """Entrena UNA vez hasta max_epocas y evalúa en cada época de 'puntos' (train y val)."""
    modelo = ClasificadorOvR(K=K, lam=lam, ponderar=True)
    modelo.entrenar(X_tr, y_tr, lr=lr, epocas=max_epocas, puntos=puntos)
    filas = []
    for ep in puntos:
        theta = modelo.theta_en(ep)
        met_va = resumen(y_va, ClasificadorOvR.predecir_con(X_va, theta))
        met_tr = resumen(y_tr, ClasificadorOvR.predecir_con(X_tr, theta))
        filas.append({"fase": fase, "representacion": representacion, "lr": lr, "lambda": lam,
                      "epocas": ep, "semilla": SEMILLA,
                      **{"val_" + k: v for k, v in met_va.items()},
                      **{"train_" + k: v for k, v in met_tr.items()}})
    return filas, np.mean(modelo.historiales, axis=0)     # costo medio de los K clasificadores


def mostrar_tabla(filas):
    print("Tasa | Lambda | Épocas | Exactitud | F1 macro | Balanceada")
    for f in filas:
        print(f"{f['lr']:5g} | {f['lambda']:6g} | {f['epocas']:6d} | {f['val_exactitud']:.4f} | "
              f"{f['val_f1_macro']:.4f} | {f['val_exactitud_balanceada']:.4f}")


def ejecutar_estudio():
    np.random.seed(SEMILLA)
    base = PROTOCOLO["comparacion_inicial"]
    # Tabla IV-A: comparación de las 4 representaciones con la misma configuración
    tabla_IVA = []
    for nombre in REPRESENTACIONES:
        X_tr, X_va = representaciones[nombre]
        f, _ = entrenar_con_puntos(X_tr, y_train, X_va, y_val, nombre, base["lr"], base["lam"],
                                   base["epocas"], [base["epocas"]], "IVA")
        tabla_IVA += f
        print(f"IV-A {nombre:<8} F1 macro val = {f[0]['val_f1_macro']:.4f}")
    ganadora = max(tabla_IVA, key=clave_seleccion)["representacion"]
    X_tr, X_va = representaciones[ganadora]
    # Tabla IV-B (1): tasa de aprendizaje x épocas, con lambda base
    tabla_IVB, costos_tasas = [], {}
    for lr in PROTOCOLO["tasas"]:
        f, costo = entrenar_con_puntos(X_tr, y_train, X_va, y_val, ganadora, lr, base["lam"],
                                       max(PROTOCOLO["epocas"]), PROTOCOLO["epocas"], "IVB")
        tabla_IVB += f
        costos_tasas[lr] = costo
        print("IV-B tasa terminada:", lr)
    mejor = max(tabla_IVB, key=clave_seleccion)
    # Tabla IV-B (2): regularización, con la mejor tasa y época
    candidatas = [mejor]
    for lam in PROTOCOLO["lambdas"]:
        if lam == base["lam"]:
            continue
        f, _ = entrenar_con_puntos(X_tr, y_train, X_va, y_val, ganadora, mejor["lr"], lam,
                                   mejor["epocas"], [mejor["epocas"]], "IVB")
        tabla_IVB += f
        candidatas += f
    e = max(candidatas, key=clave_seleccion)
    config = {"representacion": ganadora, "lr": e["lr"], "epocas": e["epocas"], "lambda": e["lambda"]}
    return tabla_IVA, tabla_IVB, config, costos_tasas


if REPETIR_EXPERIMENTOS:
    tabla_IVA, tabla_IVB, CONFIG, costos_tasas = ejecutar_estudio()

    print("\n--- Tabla IV-A: representaciones (validación) ---")
    mostrar_tabla(tabla_IVA)
    print("\n--- Tabla IV-B: tasas a la época máxima, lambda base ---")
    lam_base = PROTOCOLO["comparacion_inicial"]["lam"]
    mostrar_tabla([f for f in tabla_IVB if f["lambda"] == lam_base and f["epocas"] == max(PROTOCOLO["epocas"])])
    print("\n--- Tabla IV-B: regularización con la tasa y época elegidas ---")
    mostrar_tabla(sorted([f for f in tabla_IVB if f["lr"] == CONFIG["lr"] and f["epocas"] == CONFIG["epocas"]],
                         key=lambda f: f["lambda"]))
    for nombre, filas in [("tabla_IVA.csv", tabla_IVA), ("tabla_IVB.csv", tabla_IVB)]:
        guardar_csv(nombre, list(filas[0]), [list(f.values()) for f in filas])

    # Curvas: costo vs época por tasa, y F1 macro train/val vs época con la tasa elegida
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
    for lr, costo in costos_tasas.items():
        ejes[0].plot(costo, label=f"tasa = {lr}")
    ejes[0].set_xlabel("Épocas"); ejes[0].set_ylabel("Costo medio"); ejes[0].legend(); ejes[0].grid(alpha=0.3)
    pts = sorted([f for f in tabla_IVB if f["lr"] == CONFIG["lr"] and f["lambda"] == lam_base],
                 key=lambda f: f["epocas"])
    ejes[1].plot([f["epocas"] for f in pts], [f["train_f1_macro"] for f in pts], label="Entrenamiento")
    ejes[1].plot([f["epocas"] for f in pts], [f["val_f1_macro"] for f in pts], label="Validación")
    ejes[1].axvline(CONFIG["epocas"], color="black", linestyle="--")
    ejes[1].set_xlabel("Épocas"); ejes[1].set_ylabel("F1 macro"); ejes[1].legend(); ejes[1].grid(alpha=0.3)
    plt.tight_layout()
    guardar_fig(fig, "fig_curvas_costo_f1.png")
else:
    CONFIG = dict(CONFIG_FIJA)

print("\nConfiguración final (fijada ANTES de abrir test):", CONFIG)
json.dump({**CONFIG, "semilla": SEMILLA, "ponderar": True, "K": K},
          open(SALIDA / "configuracion_final.json", "w"), indent=2)


# ---------------------------------------------------------------------
# 7. EVALUACIÓN FINAL EN TEST (una sola vez; la configuración ya no se toca)
# ---------------------------------------------------------------------
REPR, LR, EPOCAS, LAM = CONFIG["representacion"], CONFIG["lr"], CONFIG["epocas"], CONFIG["lambda"]

prueba = DermaMNIST(split="test", download=True, root=".")
y_test = prueba.labels.reshape(-1)
G_test = a_grises(prueba.imgs)
media, desv = estadisticas[REPR]                         # media/desv del ENTRENAMIENTO
X_tr, X_va = representaciones[REPR]
X_te = aplicar_est(caracteristicas(G_test)[REPR], media, desv)
assert X_te.shape == (2005, X_tr.shape[1])

modelo = ClasificadorOvR(K=K, lam=LAM, ponderar=True)
modelo.entrenar(X_tr, y_train, lr=LR, epocas=EPOCAS)    # theta parte de 0 -> resultado reproducible


def evaluar(X, y):
    M = matriz_confusion(y, modelo.predecir(X), K=K)
    return M, metricas(M)


M_tr, r_tr = evaluar(X_tr, y_train)
M_va, r_va = evaluar(X_va, y_val)
M_te, r_te = evaluar(X_te, y_test)

if CONFIG == CONFIG_FIJA:     # con la config de B1 la validación debe reproducirse exactamente
    assert abs(r_va["f1_macro"] - 0.272967146000711) < 1e-6, "No reproduce la validación de B1"
    print("OK: la validación coincide con la reportada por B1")

print("\n=== RESULTADOS EN TEST ===")
imprimir_reporte(M_te, NOMBRES)

# Tabla VI: métricas por clase en test
print("\n**Tabla VI.** Métricas por clase (prueba)\n| Clase | Precisión | Exhaustividad | F1 | Soporte |\n|---|---|---|---|---|")
filas_VI = []
for k in range(K):
    print(f"| {k} {NOMBRES[k]} | {r_te['precision'][k]:.4f} | {r_te['recall'][k]:.4f} | {r_te['f1'][k]:.4f} | {r_te['soporte'][k]} |")
    filas_VI.append([f"{k} {NOMBRES[k]}", r_te["precision"][k], r_te["recall"][k], r_te["f1"][k], int(r_te["soporte"][k])])
print(f"| Promedio macro | {r_te['precision_macro']:.4f} | {r_te['recall_macro']:.4f} | {r_te['f1_macro']:.4f} | |")
print(f"| Promedio ponderado | {r_te['precision_ponderada']:.4f} | {r_te['recall_ponderado']:.4f} | {r_te['f1_ponderado']:.4f} | |")

# Tabla VII: entrenamiento / validación / prueba
print("\n**Tabla VII.** Entrenamiento, validación y prueba\n| Conjunto | Exactitud | F1 macro | F1 ponderado | Exact. balanceada |\n|---|---|---|---|---|")
filas_VII = []
for n, r in [("entrenamiento", r_tr), ("validación", r_va), ("prueba", r_te)]:
    print(f"| {n} | {r['exactitud']:.4f} | {r['f1_macro']:.4f} | {r['f1_ponderado']:.4f} | {r['exactitud_balanceada']:.4f} |")
    filas_VII.append([n, r["exactitud"], r["f1_macro"], r["f1_ponderado"], r["exactitud_balanceada"]])

# Tabla VIII: confusiones más frecuentes
errores = sorted(((int(M_te[i, j]), i, j) for i in range(K) for j in range(K) if i != j), reverse=True)
print("\n**Tabla VIII.** Confusiones más frecuentes (prueba)\n| Real -> Predicha | Casos | % de la clase real |\n|---|---|---|")
filas_VIII = []
for n, i, j in errores[:6]:
    print(f"| {i} {NOMBRES[i]} -> {j} {NOMBRES[j]} | {n} | {n / M_te[i].sum():.1%} |")
    filas_VIII.append([f"{i} {NOMBRES[i]} -> {j} {NOMBRES[j]}", n, n / M_te[i].sum()])

# Tabla IX: soporte real vs predicciones (efecto del desbalance)
print("\n**Tabla IX.** Soporte real vs predicciones (prueba)\n| Clase | % real | % predichas | Precisión | Exhaustividad |\n|---|---|---|---|---|")
filas_IX = []
total = M_te.sum()
for k in range(K):
    print(f"| {k} {NOMBRES[k]} | {M_te[k].sum() / total:.1%} | {M_te[:, k].sum() / total:.1%} | "
          f"{r_te['precision'][k]:.3f} | {r_te['recall'][k]:.3f} |")
    filas_IX.append([f"{k} {NOMBRES[k]}", M_te[k].sum() / total, M_te[:, k].sum() / total,
                     r_te["precision"][k], r_te["recall"][k]])

mejor = int(np.argmax(r_te["recall"]))
peor = int(np.argmin(r_te["recall"]))
print(f"\nMayor exhaustividad: {mejor} {NOMBRES[mejor]} ({r_te['recall'][mejor]:.3f})")
print(f"Menor exhaustividad: {peor} {NOMBRES[peor]} ({r_te['recall'][peor]:.3f})")
print(f"Exhaustividad del melanoma (clase 4): {r_te['recall'][4]:.3f}")

# Guardar tablas, matrices y figuras
guardar_csv("tabla_VI_test_por_clase.csv", ["clase", "precision", "recall", "f1", "soporte"], filas_VI)
guardar_csv("tabla_VII_conjuntos.csv", ["conjunto", "exactitud", "f1_macro", "f1_ponderado", "exactitud_balanceada"], filas_VII)
guardar_csv("tabla_VIII_confusiones.csv", ["real_a_predicha", "casos", "porcentaje_clase_real"], filas_VIII)
guardar_csv("tabla_IX_soporte_vs_predicho.csv", ["clase", "pct_real", "pct_predicho", "precision", "recall"], filas_IX)
np.savetxt(SALIDA / "matriz_confusion_test.csv", M_te, fmt="%d", delimiter=",")
guardar_fig(dibujar_matriz(M_te, "Matriz de confusión (prueba)"), "fig4_matriz_confusion.png")
guardar_fig(dibujar_matriz(M_te, "Matriz de confusión normalizada (prueba)", True), "fig4b_matriz_normalizada.png")

print("\nListo. Todo guardado en:", SALIDA.resolve())