import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import preprocessing

# Antes de iniciar poner el dataset en archivos

# Aqui empieza el codigo

# Carga del dataAL

triplaris = pd.read_excel(
    "/content/sample_data/df_recoleccionDatosAl.ods",
    engine="odf",
    skiprows= 0,
    header =None,
)

# Seccion donde se acomoda el DataFrame
triplaris.columns = triplaris.iloc[0]
triplaris = triplaris.drop(0)
triplaris = triplaris.reset_index(drop=True)
triplaris = triplaris.replace(",", ".", regex=True) # Cambio de datos que poseen "," a "." para que no existan errores en Numpy
df_numerico = triplaris.apply(pd.to_numeric, errors="coerce") # Se encarga de convertir todo los datos a numericos
df_numerico = df_numerico.dropna()

print(f"Numero de filas: {triplaris.shape[0]} y columnas: {triplaris.shape[1]} \n ")
print(f"Se visualizan las primeros 5 filas: \n {triplaris.head(5)} \n")
print(f"Algunas estadisticas básicas del cojunto de datos: \n {triplaris.describe()} \n")


# Aplicacion de la SVD del dataset Recoleccion
X = df_numerico.to_numpy(dtype=float)
U_Triplaris, S_Triplaris, Vt_Triplaris = np.linalg.svd(X, full_matrices=False)

# Matriz U
print(f"Matriz U tiene {U_Triplaris.shape[0]} filas y {U_Triplaris.shape[1]} columnas\n")
r = U_Triplaris.shape[1]
componentes = [f"PC{i+1}" for i in range(r)]
print("Se visualizan las primgeras 5 filas de U: ")
print(f"{pd.DataFrame(U_Triplaris,columns=componentes).head(5)}\n")


# Matriz Vt
columnasTripalis =[
    "a_mm",
    "s_mm",
    "t_mm",
    "r1_mm",
    "r2_mm",
    "r3_mm",
    "theta1",
    "theta2",
    "theta3",
    "w1_mm",
    "w2_mm",
    "w3_mm"
]


print(f"La matriz Vt tiene {Vt_Triplaris.shape[0]} filas y {Vt_Triplaris.shape[1]} columnas \n")
print(f"{pd.DataFrame(Vt_Triplaris, columns = columnasTripalis)}\n")



# Determinación de la varianza
num_sv_triplaris = np.arange(1,S_Triplaris.size + 1)
cum_var_explained_triplaris = [
    np.sum(np.square(S_Triplaris[0:n]))/
    np.sum(np.square(S_Triplaris))
    for n in num_sv_triplaris
]



# Recorta los PCA que se mostrara, ya que del PC4 en adelante son irrelevantes
k = 4
num_sv_triplaris = num_sv_triplaris[:k]
cum_var_explained_triplaris = cum_var_explained_triplaris[:k]
S_Triplaris = S_Triplaris[:k]

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111)

# Línea: Varianza acumulada explicada
ax.plot(
    num_sv_triplaris,
    cum_var_explained_triplaris,
    color="#2171b5",
    label="Varianza explicada (acumulada)",
    alpha=0.8,
    linewidth=2,
    zorder=1000
)

# Puntos: valores singulares normalizados
ax.scatter(
    num_sv_triplaris,
    preprocessing.normalize(S_Triplaris.reshape((1, -1))).flatten(),
    color="#fc4e2a",
    label="Valores singulares (normalizados)",
    alpha=0.8,
    s=80,
    edgecolors="black",
    zorder=1001
)

# Línea discontinua: Scree Plot (valores singulares no normalizados)
ax.plot(
    num_sv_triplaris,
    S_Triplaris / S_Triplaris.max(),  # Escalado para compatibilidad visual
    color="#33a02c",
    linestyle="--",
    marker="o",
    linewidth=1.5,
    label="Scree plot (valores singulares)",
    zorder=999
)

# Etiquetas en puntos singulares para indicar componente
for i, (x, y) in enumerate(
    zip(
        num_sv_triplaris,
        preprocessing.normalize(S_Triplaris.reshape((1, -1))).flatten()
    )
):
    ax.text(
        x,
        y + 0.03,
        f"PC{i+1}",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold"
    )

# Etiquetas de ejes y título
ax.set_xticks(num_sv_triplaris)
ax.set_yticks([0.0, 0.2, 0.5, 0.7, 0.97, 1.0, 1.1])
ax.set_xlim(0.8, 4.2)
ax.set_ylim(0.0, 1.1)
ax.set_xlabel("Número de valores singulares utilizados", fontsize=11)
ax.set_ylabel("Varianza explicada en los datos", fontsize=11)
ax.set_title(
    "Conjunto de datos Triplaris: varianza acumulada, valores singulares y scree plot",
    fontsize=14,
    y=1.03
)

# Fondo, leyenda y grilla
ax.set_facecolor("0.98")
ax.legend(loc="center right", scatterpoints=1, fontsize=9)
ax.grid(alpha=0.6, linestyle="--", zorder=1)

plt.tight_layout()
plt.show()


# Nombres (los mismos que ya usas)
vars_ = columnasTripalis  # lista de 12 nombres

# Vector de pesos de PC1 (loadings)
pc1 = Vt_Triplaris[0, :]

# Ecuación en una sola línea (aprox)
ecuacion = " + ".join([f"({w:+.4f})*{v}" for v, w in zip(vars_, pc1)])
print("Ecuacion que representa a PC1: \n")
print("PC1 = " + ecuacion)


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# 1. Cargar tus datos (usa el CSV que procesé de tu .ods)
df = pd.read_excel(
    "/content/sample_data/df_recoleccionDatosAl.ods",
    engine="odf",
    skiprows= 0,
    header =None,
)
df.columns = df.iloc[0]
df = df.drop(0)
df = df.reset_index(drop=True)
df = df.replace(",", ".", regex=True) # Cambio de datos que poseen "," a "." para que no existan errores en Numpy

# 2. PROBAR SUPUESTO DE ESCALAMIENTO
plt.figure(figsize=(10,5))
sns.boxplot(data=df)
plt.title("Validación de Escalas: ¿Necesitan normalización?")
plt.show()

# 3. PROBAR SUPUESTO DE CORRELACIÓN (Linealidad)
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Matriz de Correlación: ¿Hay redundancia para reducir?")
plt.show()

# 4. APLICAR ESTANDARIZACIÓN (Requisito para SVD/PCA)
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)