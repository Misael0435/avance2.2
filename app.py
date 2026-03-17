import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.title("PCA  Reducción de Dimensionalidad")
st.write("Reduce múltiples variables de clientes a solo 2 componentes principales para visualizarlos.")

st.divider()

st.sidebar.header(" Parámetros")

n_clientes  = st.sidebar.slider(" Número de clientes",  50, 500, 200)
n_variables = st.sidebar.slider(" Número de variables",  3,   8,   5)
semilla     = st.sidebar.number_input(" Semilla aleatoria", 0, 999, 42)

st.sidebar.divider()
st.sidebar.markdown(""" **¿Qué hace PCA?**  
Toma N variables y las transforma en 2 componentes que
resumen la mayor cantidad de información posible. """)

np.random.seed(int(semilla))

nombres = ["Edad", "Ingreso", "Gasto", "Frecuencia",
           "Ticket", "Antigüedad", "Productos", "Satisfacción"]
cols = nombres[:n_variables]

grupo_A = np.random.randn(n_clientes // 3, n_variables) + [+2] * n_variables
grupo_B = np.random.randn(n_clientes // 3, n_variables) + [-2] * n_variables
grupo_C = np.random.randn(n_clientes - 2*(n_clientes//3), n_variables)

X      = np.vstack([grupo_A, grupo_B, grupo_C])
grupos = (["Grupo A"] * (n_clientes//3) +
          ["Grupo B"] * (n_clientes//3) +
          ["Grupo C"] * (n_clientes - 2*(n_clientes//3)))

df = pd.DataFrame(X, columns=cols)
df["Grupo"] = grupos

st.subheader("Dataset original")
st.write(f"**{n_clientes} clientes** con **{n_variables} variables** cada uno:")
st.dataframe(df.head(8).style.format({c: "{:.2f}" for c in cols}), use_container_width=True)

st.divider()

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df[cols])

pca    = PCA(n_components=2)
X_pca  = pca.fit_transform(X_scaled)

var_pc1 = pca.explained_variance_ratio_[0] * 100
var_pc2 = pca.explained_variance_ratio_[1] * 100
var_total = var_pc1 + var_pc2

st.subheader("Resultado del PCA")

col1, col2, col3 = st.columns(3)
col1.metric("Variables originales", n_variables)
col2.metric("Componentes resultado", 2)
col3.metric("Varianza conservada", f"{var_total:.1f}%")

st.divider()

st.subheader("Clientes en el espacio 2D (PCA)")

colores = {"Grupo A": "#3b82f6", "Grupo B": "#ef4444", "Grupo C": "#22c55e"}

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.patch.set_facecolor("#0f172a")

ax = axes[0]
ax.set_facecolor("#1e293b")

for grupo, color in colores.items():
    mask = [g == grupo for g in grupos]
    ax.scatter(
        X_pca[mask, 0], X_pca[mask, 1],
        c=color, label=grupo, alpha=0.75, s=40, edgecolors="white", linewidths=0.3
    )

ax.set_xlabel(f"PC1  ({var_pc1:.1f}% varianza)", color="white", fontsize=11)
ax.set_ylabel(f"PC2  ({var_pc2:.1f}% varianza)", color="white", fontsize=11)
ax.set_title("Clientes reducidos a 2D", color="white", fontsize=13, pad=12)
ax.tick_params(colors="gray")
ax.spines[:].set_color("#334155")
ax.grid(color="#334155", linestyle="--", alpha=0.5)
ax.legend(facecolor="#1e293b", labelcolor="white", fontsize=9)

ax2 = axes[1]
ax2.set_facecolor("#1e293b")

varianzas = pca.explained_variance_ratio_ * 100
barras    = ax2.bar(["PC1", "PC2"], varianzas,
                    color=["#3b82f6", "#818cf8"], width=0.5, edgecolor="none")

for bar, val in zip(barras, varianzas):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.1f}%", ha="center", color="white", fontsize=12, fontweight="bold")

ax2.set_title("Varianza explicada por componente", color="white", fontsize=13, pad=12)
ax2.set_ylabel("Varianza (%)", color="white", fontsize=11)
ax2.tick_params(colors="gray")
ax2.spines[:].set_color("#334155")
ax2.grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
ax2.set_ylim(0, max(varianzas) * 1.2)

plt.tight_layout()
st.pyplot(fig)
plt.close()

st.divider()

st.subheader("¿Qué variable influye más en cada componente?")
st.write("Las **cargas (loadings)** muestran cuánto aporta cada variable original a cada componente principal:")

loadings = pd.DataFrame(
    pca.components_.T,
    index=cols,
    columns=["PC1", "PC2"]
).round(3)

st.dataframe(
    loadings.style
        .background_gradient(cmap="coolwarm", axis=None, vmin=-1, vmax=1)
        .format("{:.3f}"),
    use_container_width=True
)

st.caption("Azul = carga positiva alta · Rojo = carga negativa alta · Blanco = poca influencia")

st.divider()

df_resultado = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
df_resultado["Grupo"] = grupos

st.download_button(
    label="Descargar resultados PCA (.csv)",
    data=df_resultado.to_csv(index=False).encode("utf-8"),
    file_name="resultado_pca.csv",
    mime="text/csv"
)


