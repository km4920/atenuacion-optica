"""Atenuación óptica en trazados de R³: cálculo de una variable y álgebra lineal."""
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ======================================================================
# Parámetros del modelo
# ======================================================================
S0, ALPHA, SCRIT = 4.0, 0.25, -24.0    # dBm, dB/km, dBm
R_TIERRA = 6_371_000.0                 # m
VERDE, AZUL, NARANJA, ROJO = "#0f766e", "#1e3a8a", "#f97316", "#dc2626"

# Coordenadas de diseño (m) del caso Yumbo
YUMBO = np.array([[0, 0, 6], [600, 800, 6],
                  [1800, 300, 5], [3300, 1100, 7]], float)

PLANTILLA_CSV = "lat,lon,alt\n3.4516,-76.5320,1000\n3.5847,-76.4955,1000\n3.5394,-76.3036,1001\n"


def casos():
    reg = np.array([[24000 * i, 18000 * i, z] for i, z in
                    enumerate([995, 1002, 1010, 1005, 1015])], float)
    tro = np.array([[30000 * i, 0, 100] for i in range(11)], float)
    return {"Yumbo (urbano, 4 km)": (YUMBO, ALPHA),
            "Regional (120 km)": (reg, ALPHA),
            "Troncal (300 km)": (tro, 0.30)}


# ======================================================================
# Lectura de datos
# ======================================================================
def leer_nodos(fuente):
    """CSV con columnas x,y,z (m) o lat,lon,alt (grados, grados, m).

    Acepta CSV separado por comas o por punto y coma con coma decimal
    (formato que genera Excel en español)."""
    texto = fuente.read().decode("utf-8-sig")
    encabezado = texto.splitlines()[0] if texto.strip() else ""
    excel = encabezado.count(";") > encabezado.count(",")
    df = pd.read_csv(io.StringIO(texto), sep=";" if excel else ",",
                     decimal="," if excel else ".")
    df.columns = df.columns.str.strip().str.lower()

    if {"lat", "lon", "alt"} <= set(df.columns):
        df = df[["lat", "lon", "alt"]].apply(pd.to_numeric, errors="coerce").dropna()
        if df.empty:
            raise ValueError("El archivo no tiene filas numéricas válidas.")
        lat, lon = np.radians(df.lat.to_numpy()), np.radians(df.lon.to_numpy())
        x = R_TIERRA * np.cos(lat[0]) * (lon - lon[0])   # proyección local
        y = R_TIERRA * (lat - lat[0])
        M = np.column_stack([x, y, df.alt.to_numpy()])
    elif {"x", "y", "z"} <= set(df.columns):
        M = df[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
    else:
        raise ValueError("El CSV debe tener las columnas x,y,z (en metros) "
                         "o lat,lon,alt (grados, grados, metros).")

    # Un nodo repetido seguido no aporta tramo: se elimina
    if len(M) > 1:
        M = M[np.r_[True, np.any(np.diff(M, axis=0) != 0, axis=1)]]
    return M


# ======================================================================
# Álgebra lineal
# ======================================================================
def gauss(A, b):
    """Eliminación gaussiana con pivoteo parcial."""
    A, b = np.array(A, float), np.array(b, float)
    n = len(b)
    for k in range(n):
        p = k + np.argmax(np.abs(A[k:, k]))
        if abs(A[p, k]) < 1e-12:
            raise ValueError("Matriz singular")
        A[[k, p]], b[[k, p]] = A[[p, k]], b[[p, k]]
        for i in range(k + 1, n):
            f = A[i, k] / A[k, k]
            A[i, k:] -= f * A[k, k:]
            b[i] -= f * b[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


def gram_schmidt(V, tol=1e-9):
    """Base ortonormal del espacio generado por las filas de V."""
    escala = max(np.linalg.norm(V, axis=1).max(), 1.0)
    base = []
    for v in V:
        w = v.astype(float).copy()
        for q in base:
            w -= (w @ q) * q
        if np.linalg.norm(w) > tol * escala:
            base.append(w / np.linalg.norm(w))
    return np.array(base).reshape(-1, 3)


def analisis_matricial(M):
    A = M - M[0]                       # desplazamientos respecto a P0
    C = A.T @ A
    val, vec = np.linalg.eigh(C)       # C simétrica: C = V D Vᵀ
    orden = np.argsort(val)[::-1]
    rango = int(np.linalg.matrix_rank(A))
    return {"A": A, "C": C, "rango": rango, "nulidad": 3 - rango,
            "valores": np.clip(val[orden], 0, None), "vectores": vec[:, orden],
            "base": gram_schmidt(A)}


# ======================================================================
# Cálculo de una variable
# ======================================================================
def distancias_km(M):
    """Distancia acumulada en cada nodo (empieza en 0)."""
    tramos = np.linalg.norm(np.diff(M, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(tramos)]) / 1000.0


def x_critico(s0, alpha, scrit, margen=0.0):
    """Distancia a la que S(x) = S0 - αx alcanza el umbral de diseño."""
    if alpha <= 0 or s0 - scrit - margen <= 0:
        raise ValueError("Con estos valores no hay solución: la potencia inicial "
                         "debe ser mayor que el umbral más el margen.")
    return (s0 - scrit - margen) / alpha


def amplificadores(M, xc):
    """Resuelve d1 = xc, d_k - d_(k-1) = xc y ubica cada d_k sobre el trazado."""
    d = distancias_km(M)
    n = max(int(np.ceil(d[-1] / xc - 1e-9)) - 1, 0)
    if n == 0:
        return np.empty(0), np.empty((0, 3))
    B = np.eye(n) - np.eye(n, k=-1)
    pos = gauss(B, np.full(n, xc))
    P = np.column_stack([np.interp(pos, d, M[:, j]) for j in range(3)])
    return pos, P


def potencia(x, pos, s0, alpha):
    """S(x) a trozos: cada amplificador ideal restituye S0."""
    x = np.asarray(x, float)
    inicios = np.concatenate([[0.0], pos])
    k = np.searchsorted(pos, x, side="left")
    return s0 - alpha * (x - inicios[k])


# ======================================================================
# Gráficas
# ======================================================================
def grafica_trazado(M, P):
    fig = go.Figure(go.Scatter3d(
        x=M[:, 0], y=M[:, 1], z=M[:, 2], mode="lines+markers+text",
        text=[f"N{i}" for i in range(len(M))], textposition="top center",
        line=dict(color=VERDE, width=7), marker=dict(size=5, color=AZUL),
        name="Fibra", hovertemplate="x=%{x:.0f} m<br>y=%{y:.0f} m<br>z=%{z:.0f} m"))
    if len(P):
        fig.add_trace(go.Scatter3d(
            x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers",
            marker=dict(size=9, color=NARANJA, symbol="diamond",
                        line=dict(color="white", width=1)),
            name="Amplificador"))
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0),
                      template="plotly_white", legend=dict(orientation="h", y=1.02),
                      scene=dict(xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="z (m)",
                                 camera=dict(eye=dict(x=-1.5, y=-1.6, z=0.8))))
    return fig


def grafica_potencia(d, pos, s0, alpha, scrit, margen):
    x = np.unique(np.concatenate([np.linspace(0, d[-1], 800), pos, pos + 1e-6]))
    x = x[x <= d[-1]]
    S = potencia(x, pos, s0, alpha)
    piso = min(S.min(), scrit) - 3

    fig = go.Figure()
    fig.add_hrect(y0=piso, y1=scrit, fillcolor=ROJO, opacity=0.08, line_width=0)
    fig.add_trace(go.Scatter(x=x, y=S, name="S(x)", line=dict(color=VERDE, width=3),
                             hovertemplate="x=%{x:.2f} km<br>S=%{y:.2f} dBm<extra></extra>"))
    fig.add_hline(y=scrit, line_dash="dash", line_color=ROJO,
                  annotation_text=f"Umbral {scrit:g} dBm", annotation_position="bottom right")
    if margen > 0:
        fig.add_hline(y=scrit + margen, line_dash="dot", line_color=NARANJA,
                      annotation_text=f"Umbral + margen ({scrit + margen:g} dBm)",
                      annotation_position="top right")
    for p in pos:
        fig.add_vline(x=p, line_color=NARANJA, line_width=1.5, opacity=0.7)
    if len(pos):
        fig.add_trace(go.Scatter(x=pos, y=np.full(len(pos), s0), mode="markers",
                                 marker=dict(color=NARANJA, size=11, symbol="diamond"),
                                 name="Amplificador",
                                 hovertemplate="Amplificador en %{x:.2f} km<extra></extra>"))
    fig.update_layout(height=430, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Distancia recorrida x (km)", yaxis_title="Potencia (dBm)",
                      yaxis_range=[piso, s0 + 3], legend=dict(orientation="h", y=1.08))
    return fig


# ======================================================================
# Interfaz
# ======================================================================
st.set_page_config(page_title="Atenuación óptica", page_icon="📡", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #0f766e 0%, #0e7490 50%, #1e3a8a 100%);
       color: #fff; padding: 1.6rem 2rem; border-radius: 18px; margin-bottom: 1.2rem;
       box-shadow: 0 10px 30px rgba(15,118,110,.25);}
.hero h1 {color: #fff; margin: 0; font-size: 2.1rem; padding: 0;}
.hero p {margin: .4rem 0 0; opacity: .92; font-size: 1.02rem;}
div[data-testid="stMetric"] {background: rgba(15,118,110,.07); border-left: 5px solid #0f766e;
       border-radius: 14px; padding: .9rem 1.1rem;}
div[data-testid="stMetricValue"] {font-weight: 700;}
.stTabs [data-baseweb="tab"] {font-size: 1.02rem; font-weight: 600;}
.nota {background: rgba(30,58,138,.06); border-radius: 12px; padding: .8rem 1rem;}
</style>
<div class="hero">
  <h1>📡 Atenuación óptica en trazados de R³</h1>
  <p>Ubicación de amplificadores a lo largo de una fibra óptica: modelo continuo
  S(x) = S₀ − αx y análisis matricial del trazado.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Barra lateral ----------
CASOS = casos()
with st.sidebar:
    st.header("Escenario")
    opcion = st.selectbox("Trazado", list(CASOS) + ["Personalizado (CSV)"])
    if opcion in CASOS:
        M, alpha0 = CASOS[opcion]
    else:
        archivo = st.file_uploader("Archivo de nodos", type="csv",
                                   help="Columnas x,y,z en metros, o lat,lon,alt "
                                        "(grados decimales y metros).")
        st.download_button("Descargar plantilla", PLANTILLA_CSV,
                           "plantilla_nodos.csv", "text/csv")
        alpha0 = ALPHA

    st.header("Parámetros del enlace")
    s0 = st.slider("Potencia del transmisor S₀ (dBm)", -10.0, 20.0, S0, 0.5)
    alpha = st.slider("Atenuación α (dB/km)", 0.05, 1.0, alpha0, 0.01)
    scrit = st.slider("Sensibilidad del receptor (dBm)", -40.0, 0.0, SCRIT, 0.5)
    margen = st.slider("Margen de seguridad (dB)", 0.0, 6.0, 0.0, 0.5)

if opcion not in CASOS:
    if archivo is None:
        st.info("Suba un CSV con los nodos del trazado, en orden de recorrido. "
                "Puede descargar la plantilla en la barra lateral.")
        st.stop()
    try:
        M = leer_nodos(archivo)
    except Exception as e:
        st.error(f"No se pudo leer el archivo: {e}")
        st.stop()

if len(M) < 2:
    st.error("Se necesitan al menos dos nodos distintos.")
    st.stop()
try:
    xc = x_critico(s0, alpha, scrit, margen)
except ValueError as e:
    st.error(str(e))
    st.stop()

# ---------- Cálculos ----------
d = distancias_km(M)
pos, P = amplificadores(M, xc)
r = analisis_matricial(M)
S_nodos = potencia(d, pos, s0, alpha)
S_min = potencia(np.concatenate([pos, [d[-1]]]), pos, s0, alpha).min()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Longitud del trazado", f"{d[-1]:,.2f} km")
c2.metric("Alcance sin amplificar", f"{xc:,.1f} km")
c3.metric("Amplificadores", len(pos))
c4.metric("Potencia mínima", f"{S_min:.1f} dBm",
          delta=f"{S_min - scrit:+.1f} dB sobre el umbral")

tab1, tab2, tab3 = st.tabs(["🗺️ Trazado 3D", "📉 Perfil de potencia", "🧮 Análisis matricial"])

with tab1:
    st.plotly_chart(grafica_trazado(M, P), width="stretch")
    if len(pos):
        st.subheader("Ubicación de los amplificadores")
        st.dataframe(pd.DataFrame({
            "Amplificador": [f"A{i + 1}" for i in range(len(pos))],
            "Distancia (km)": pos.round(2), "x (m)": P[:, 0].round(1),
            "y (m)": P[:, 1].round(1), "z (m)": P[:, 2].round(1)}),
            hide_index=True, width="stretch")
    else:
        st.success("La señal llega al final del trazado sin necesidad de amplificadores.")

with tab2:
    st.plotly_chart(grafica_potencia(d, pos, s0, alpha, scrit, margen), width="stretch")
    izq, der = st.columns([1, 1])
    with izq:
        st.subheader("Potencia en cada nodo")
        st.dataframe(pd.DataFrame({
            "Nodo": [f"N{i}" for i in range(len(M))], "Distancia (km)": d.round(3),
            "Potencia (dBm)": S_nodos.round(2)}), hide_index=True, width="stretch")
    with der:
        st.subheader("Modelo")
        st.latex(r"S(x) = S_0 - \alpha\,x")
        st.latex(r"x_d = \frac{S_0 - S_{crit} - m}{\alpha}")
        st.latex(f"x_d = \\frac{{{s0:g} - ({scrit:g}) - {margen:g}}}{{{alpha:g}}} = {xc:.2f}\\ \\text{{km}}")
        st.markdown("Los amplificadores se ubican en $d_k = k\\,x_d$, solución del sistema "
                    "bidiagonal $d_1 = x_d,\\ d_k - d_{k-1} = x_d$ resuelto por "
                    "eliminación gaussiana.")

with tab3:
    forma = {1: "una <b>recta</b>: todos los nodos están alineados",
             2: "un <b>plano</b>: el trazado no sale de una superficie plana",
             3: "todo <b>R³</b>: el trazado es genuinamente tridimensional"}
    pct = 100 * r["valores"] / r["valores"].sum()
    st.markdown(f"<div class='nota'>Rango(A) = <b>{r['rango']}</b> y nulidad = "
                f"<b>{r['nulidad']}</b>. Los desplazamientos desde N0 generan "
                f"{forma.get(r['rango'], 'solo el origen')}.</div>", unsafe_allow_html=True)
    st.write("")

    a, b = st.columns(2)
    with a:
        st.subheader("Matriz de desplazamientos A")
        st.caption("Fila i: vector Pᵢ − P₀ (m)")
        st.dataframe(pd.DataFrame(r["A"].round(1), columns=["x", "y", "z"],
                                  index=[f"N{i}" for i in range(len(M))]), width="stretch")
    with b:
        st.subheader("Matriz C = AᵀA")
        st.caption("Simétrica, por lo tanto diagonalizable: C = V D Vᵀ")
        st.dataframe(pd.DataFrame(r["C"], columns=["x", "y", "z"], index=["x", "y", "z"])
                     .style.format("{:.3e}"), width="stretch")

    st.subheader("Valores y vectores propios de C")
    st.dataframe(pd.DataFrame({
        "λ": [f"{v:.4e}" for v in r["valores"]],
        "% del total": pct.round(4),
        "Vector propio (x, y, z)": [np.array2string(v, precision=4, suppress_small=True)
                                    for v in r["vectores"].T]},
        index=["λ₁", "λ₂", "λ₃"]), width="stretch")
    st.caption("El vector propio de λ₁ es la dirección principal del trazado; "
               "un λ cercano a 0 indica una dirección en la que el trazado casi no se mueve.")

    st.subheader("Base ortonormal (Gram-Schmidt)")
    st.dataframe(pd.DataFrame(r["base"].round(4), columns=["x", "y", "z"],
                              index=[f"q{i + 1}" for i in range(len(r["base"]))]),
                 width="stretch")
