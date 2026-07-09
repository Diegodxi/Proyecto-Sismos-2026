# 1. Librerías principales
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 2. Configuración inicial de la app
st.set_page_config(page_title="Dashboard Sísmico Perú", page_icon="🌎", layout="wide")

st.markdown("""
<style>
.stApp { background: #ffffff; color: #1f2933; }
.block-container { padding-top: 1.3rem; padding-left: 2rem; padding-right: 2rem; max-width: 1500px; }
.hero { background: linear-gradient(135deg, #063f2f 0%, #0b6b45 48%, #178f5b 100%); padding: 28px 34px; border-radius: 22px; color: white; margin-bottom: 22px; box-shadow: 0 12px 32px rgba(6,63,47,.18); }
.hero h1 { color: white; font-size: 2.35rem; margin: 0; font-weight: 850; letter-spacing: -0.5px; }
.hero p { color: #eafaf1; font-size: 1.02rem; margin: 8px 0 0 0; }
.section-title { color: #063f2f; font-size: 1.35rem; font-weight: 820; margin-top: 24px; margin-bottom: 12px; display: flex; align-items: center; gap: 10px; }
.section-title::before { content: ""; width: 9px; height: 32px; background: #178f5b; border-radius: 20px; display: inline-block; }
.metric-card { background: #f5fbf7; border: 1px solid #d7eee2; border-radius: 18px; padding: 18px 20px; box-shadow: 0 8px 24px rgba(15,23,42,.05); }
.metric-label { color: #64748b; font-size: .88rem; font-weight: 700; text-transform: uppercase; letter-spacing: .4px; }
.metric-value { color: #063f2f; font-size: 1.85rem; font-weight: 850; line-height: 1.1; margin-top: 6px; }
.shape-pill { display: inline-block; background: #e9f7ef; color: #0b6b45; border: 1px solid #c9ead8; border-radius: 999px; padding: 7px 13px; font-family: monospace; font-weight: 800; margin-bottom: 10px; }
.info-pill { display: inline-block; background: #f5fbf7; color: #063f2f; border: 1px solid #d7eee2; border-radius: 12px; padding: 10px 13px; font-weight: 650; margin-bottom: 10px; }
.stDataFrame { border-radius: 16px; overflow: hidden; }
div[data-testid="stSidebar"] { background: #f5fbf7; border-right: 1px solid #d7eee2; }
div[data-testid="stSidebar"] h2, div[data-testid="stSidebar"] h3 { color: #063f2f; }
hr { border: none; height: 1px; background: #dfeee6; margin: 20px 0; }
</style>
""", unsafe_allow_html=True)

# 3. Ciudades de referencia para asignar una ciudad cercana al epicentro
CIUDADES_PERU = pd.DataFrame([
    {"CIUDAD":"Tumbes","LAT_C":-3.5669,"LON_C":-80.4515},{"CIUDAD":"Piura","LAT_C":-5.1945,"LON_C":-80.6328},
    {"CIUDAD":"Chiclayo","LAT_C":-6.7714,"LON_C":-79.8409},{"CIUDAD":"Cajamarca","LAT_C":-7.1617,"LON_C":-78.5128},
    {"CIUDAD":"Trujillo","LAT_C":-8.1116,"LON_C":-79.0287},{"CIUDAD":"Chimbote","LAT_C":-9.0745,"LON_C":-78.5936},
    {"CIUDAD":"Huaraz","LAT_C":-9.5290,"LON_C":-77.5282},{"CIUDAD":"Lima","LAT_C":-12.0464,"LON_C":-77.0428},
    {"CIUDAD":"Huánuco","LAT_C":-9.9306,"LON_C":-76.2422},{"CIUDAD":"Cerro de Pasco","LAT_C":-10.6864,"LON_C":-76.2567},
    {"CIUDAD":"Huancayo","LAT_C":-12.0651,"LON_C":-75.2049},{"CIUDAD":"Ica","LAT_C":-14.0678,"LON_C":-75.7286},
    {"CIUDAD":"Ayacucho","LAT_C":-13.1631,"LON_C":-74.2236},{"CIUDAD":"Abancay","LAT_C":-13.6339,"LON_C":-72.8814},
    {"CIUDAD":"Cusco","LAT_C":-13.5319,"LON_C":-71.9675},{"CIUDAD":"Arequipa","LAT_C":-16.4090,"LON_C":-71.5375},
    {"CIUDAD":"Moquegua","LAT_C":-17.1939,"LON_C":-70.9356},{"CIUDAD":"Tacna","LAT_C":-18.0146,"LON_C":-70.2536},
    {"CIUDAD":"Puno","LAT_C":-15.8402,"LON_C":-70.0219},{"CIUDAD":"Iquitos","LAT_C":-3.7437,"LON_C":-73.2516},
    {"CIUDAD":"Moyobamba","LAT_C":-6.0342,"LON_C":-76.9717},{"CIUDAD":"Tarapoto","LAT_C":-6.4825,"LON_C":-76.3727},
    {"CIUDAD":"Pucallpa","LAT_C":-8.3791,"LON_C":-74.5539},{"CIUDAD":"Puerto Maldonado","LAT_C":-12.5933,"LON_C":-69.1891},
])

def asignar_ciudad_rapido(latitudes, longitudes):
    """Asigna la ciudad principal más cercana a cada sismo usando latitud y longitud."""
    r = 6371
    lat1 = np.radians(latitudes.to_numpy())[:, None]
    lon1 = np.radians(longitudes.to_numpy())[:, None]
    lat2 = np.radians(CIUDADES_PERU["LAT_C"].to_numpy())[None, :]
    lon2 = np.radians(CIUDADES_PERU["LON_C"].to_numpy())[None, :]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    dist = 2*r*np.arcsin(np.sqrt(a))
    idx = np.argmin(dist, axis=1)
    return CIUDADES_PERU["CIUDAD"].to_numpy()[idx]

def normalizar_actual(df_original):
    """Normaliza el Excel actual del IGP, cambiando nombres de columnas y fechas."""
    df = df_original.copy()
    df = df.rename(columns={
        "fecha UTC":"FECHA_UTC", "hora UTC":"HORA_UTC", "latitud (º)":"LATITUD",
        "longitud (º)":"LONGITUD", "profundidad (km)":"PROFUNDIDAD", "magnitud (M)":"MAGNITUD"
    })
    df.insert(0, "ID", range(len(df)))
    df["FECHA"] = pd.to_datetime(df["FECHA_UTC"], errors="coerce")
    hora_limpia = df["HORA_UTC"].astype(str).str.replace(".00", "", regex=False)
    df["FECHA_HORA"] = pd.to_datetime(df["FECHA"].dt.strftime("%Y-%m-%d") + " " + hora_limpia, errors="coerce")
    return df

def normalizar_catalogo_1960(df_original):
    """Normaliza el catálogo histórico 1960-2021, donde fecha y hora vienen en otro formato."""
    df = df_original.copy()
    if "ID" not in df.columns:
        df.insert(0, "ID", range(len(df)))
    fecha_str = df["FECHA_UTC"].astype(str).str.zfill(8)
    hora_str = df["HORA_UTC"].astype(str).str.zfill(6)
    df["FECHA"] = pd.to_datetime(fecha_str, format="%Y%m%d", errors="coerce")
    df["FECHA_HORA"] = pd.to_datetime(fecha_str + hora_str, format="%Y%m%d%H%M%S", errors="coerce")
    return df

@st.cache_data(show_spinner=False)
def cargar_datos(nombre_archivo):
    df_original = pd.read_excel(nombre_archivo)
    df_original.columns = [c.strip() for c in df_original.columns]
    if {"fecha UTC", "hora UTC", "latitud (º)", "longitud (º)", "profundidad (km)", "magnitud (M)"}.issubset(df_original.columns):
        df = normalizar_actual(df_original)
    else:
        df = normalizar_catalogo_1960(df_original)

    for col in ["LATITUD", "LONGITUD", "PROFUNDIDAD", "MAGNITUD"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    df = df.dropna(subset=["FECHA"]).copy()
    df["FECHA_HORA"] = df["FECHA_HORA"].fillna(df["FECHA"])
    df["AÑO"] = df["FECHA"].dt.year
    df["MES"] = df["FECHA"].dt.month
    df["DIA"] = df["FECHA"].dt.day
    df["DIA_SEMANA"] = df["FECHA"].dt.dayofweek
    df["CIUDAD"] = asignar_ciudad_rapido(df["LATITUD"], df["LONGITUD"])
    df["MAGNITUD_CAT"] = pd.cut(df["MAGNITUD"], bins=[3,4,5,6,7,10], labels=["3-4","4-5","5-6","6-7","7-8"], right=False)
    df["NIVEL_SISMO"] = pd.cut(df["MAGNITUD"], bins=[0,4,5,6,10], labels=["Leve","Moderado","Fuerte","Muy fuerte"], right=False)
    df["PROFUNDIDAD_CAT"] = pd.cut(df["PROFUNDIDAD"], bins=[0,60,300,1000], labels=["Superficial","Intermedia","Profunda"], right=False)
    return df_original, df

@st.cache_data(show_spinner=False)
def preparar_prediccion(df):
    """Agrupa sismos por día, crea la variable ANOMALIA y entrena un Random Forest."""
    diario = (df.groupby("FECHA")
        .agg(TOTAL_SISMOS=("MAGNITUD","size"), MAGNITUD_MAX=("MAGNITUD","max"), MAGNITUD_PROM=("MAGNITUD","mean"),
             PROFUNDIDAD_PROM=("PROFUNDIDAD","mean"), PROFUNDIDAD_MAX=("PROFUNDIDAD","max"))
        .reset_index().sort_values("FECHA"))

    limite_cantidad = diario["TOTAL_SISMOS"].quantile(0.95)
    limite_magnitud = diario["MAGNITUD_MAX"].quantile(0.95)
    diario["ANOMALIA"] = ((diario["TOTAL_SISMOS"] >= limite_cantidad) | (diario["MAGNITUD_MAX"] >= limite_magnitud)).astype(int)
    diario["AÑO"] = diario["FECHA"].dt.year
    diario["MES"] = diario["FECHA"].dt.month
    diario["DIA"] = diario["FECHA"].dt.day
    diario["DIA_SEMANA"] = diario["FECHA"].dt.dayofweek
    diario["TRIMESTRE"] = diario["FECHA"].dt.quarter
    for col in ["TOTAL_SISMOS", "MAGNITUD_MAX", "MAGNITUD_PROM", "PROFUNDIDAD_PROM"]:
        diario[f"{col}_LAG1"] = diario[col].shift(1)
        diario[f"{col}_LAG7"] = diario[col].shift(7)
        diario[f"{col}_ROLL7"] = diario[col].rolling(7).mean()
        diario[f"{col}_ROLL30"] = diario[col].rolling(30).mean()
    diario = diario.dropna().reset_index(drop=True)

    variables = ["AÑO","MES","DIA","DIA_SEMANA","TRIMESTRE", "TOTAL_SISMOS_LAG1","TOTAL_SISMOS_LAG7","TOTAL_SISMOS_ROLL7","TOTAL_SISMOS_ROLL30", "MAGNITUD_MAX_LAG1","MAGNITUD_MAX_LAG7","MAGNITUD_MAX_ROLL7","MAGNITUD_MAX_ROLL30", "MAGNITUD_PROM_LAG1","MAGNITUD_PROM_LAG7","MAGNITUD_PROM_ROLL7","MAGNITUD_PROM_ROLL30", "PROFUNDIDAD_PROM_LAG1","PROFUNDIDAD_PROM_LAG7","PROFUNDIDAD_PROM_ROLL7","PROFUNDIDAD_PROM_ROLL30"]
    X = diario[variables]
    y = diario["ANOMALIA"]
    corte = int(len(diario) * 0.8)
    X_train, X_test = X.iloc[:corte], X.iloc[corte:]
    y_train, y_test = y.iloc[:corte], y.iloc[corte:]

    modelo = RandomForestClassifier(n_estimators=220, max_depth=10, min_samples_leaf=2, random_state=42, class_weight="balanced")
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]
    metricas = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
    }
    comparacion = pd.DataFrame({"FECHA": diario["FECHA"].iloc[corte:].values, "REAL": y_test.values, "PREDICCION": y_pred, "PROBABILIDAD": y_prob})
    comparacion["REAL_TXT"] = comparacion["REAL"].map({0:"Normal", 1:"Anómalo"})
    comparacion["PREDICCION_TXT"] = comparacion["PREDICCION"].map({0:"Normal", 1:"Anómalo"})
    # Nombres más claros para explicar las variables del modelo en el dashboard
    nombres_variables = {
        "TOTAL_SISMOS_ROLL7": "Promedio de sismos últimos 7 días",
        "MAGNITUD_MAX_ROLL7": "Magnitud máxima últimos 7 días",
        "TOTAL_SISMOS_ROLL30": "Promedio de sismos últimos 30 días",
        "MAGNITUD_PROM_ROLL7": "Magnitud promedio últimos 7 días",
        "MAGNITUD_MAX_ROLL30": "Magnitud máxima últimos 30 días",
        "PROFUNDIDAD_PROM_ROLL30": "Profundidad promedio últimos 30 días",
        "PROFUNDIDAD_PROM_ROLL7": "Profundidad promedio últimos 7 días",
        "PROFUNDIDAD_PROM_LAG7": "Profundidad promedio hace 7 días",
        "MAGNITUD_PROM_ROLL30": "Magnitud promedio últimos 30 días",
        "PROFUNDIDAD_PROM_LAG1": "Profundidad promedio día anterior",
        "TOTAL_SISMOS_LAG1": "Sismos del día anterior",
        "TOTAL_SISMOS_LAG7": "Sismos de hace 7 días",
        "MAGNITUD_MAX_LAG1": "Magnitud máxima día anterior",
        "MAGNITUD_MAX_LAG7": "Magnitud máxima hace 7 días",
        "MAGNITUD_PROM_LAG1": "Magnitud promedio día anterior",
        "MAGNITUD_PROM_LAG7": "Magnitud promedio hace 7 días",
    }

    importancia = pd.DataFrame({"VARIABLE":variables, "IMPORTANCIA":modelo.feature_importances_}).sort_values("IMPORTANCIA", ascending=False)
    importancia["VARIABLE_DESCRIPCION"] = importancia["VARIABLE"].map(nombres_variables)
    importancia["VARIABLE_DESCRIPCION"] = importancia["VARIABLE_DESCRIPCION"].fillna(importancia["VARIABLE"])
    return diario, metricas, comparacion, importancia

def fig_base(fig):
    fig.update_layout(template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#1f2933", size=13), title_font=dict(color="#063f2f", size=18), margin=dict(l=30,r=25,t=62,b=35), hoverlabel=dict(bgcolor="white", font_size=13, font_color="#1f2933"))
    return fig

def metric_card(label, value):
    st.markdown(f"""<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>""", unsafe_allow_html=True)

excel_options = {}
if os.path.exists("datos-sismicos_Instrumental_2010-01-01_2026-07-03.xlsx"):
    excel_options["Datos actuales IGP 2010 - 2026"] = "datos-sismicos_Instrumental_2010-01-01_2026-07-03.xlsx"
if os.path.exists("Catalogo1960_2021.xlsx"):
    excel_options["Catálogo completo 1960 - 2021"] = "Catalogo1960_2021.xlsx"
if not excel_options:
    excel_options["Archivo Excel encontrado"] = sorted([f for f in os.listdir(".") if f.endswith(".xlsx")])[0]

# 4. Encabezado principal del dashboard
st.markdown("""<div class="hero"><h1>Predicción de Anomalías Sísmicas en el Perú</h1><p>Exploración del catálogo sísmico · Transformación de datos · Mapa interactivo · Predicción de anomalías</p></div>""", unsafe_allow_html=True)

# 5. Panel lateral: selección de dataset
with st.sidebar:
    st.markdown("## Configuración")
    opcion_dataset = st.selectbox("Dataset", list(excel_options.keys()))

df_original, df = cargar_datos(excel_options[opcion_dataset])
diario, metricas, comparacion, importancia = preparar_prediccion(df)

# 6. Panel lateral: filtros de visualización
with st.sidebar:
    st.markdown("## Filtros")
    rango_anios = st.slider("Rango de años", int(df["AÑO"].min()), int(df["AÑO"].max()), (int(df["AÑO"].min()), int(df["AÑO"].max())))
    magnitud_min = st.slider("Magnitud mínima", float(df["MAGNITUD"].min()), float(df["MAGNITUD"].max()), float(df["MAGNITUD"].min()), 0.1)
    ciudades = st.multiselect("Ciudad", sorted(df["CIUDAD"].unique().tolist()), default=sorted(df["CIUDAD"].unique().tolist()))
    profundidad = st.multiselect("Profundidad", df["PROFUNDIDAD_CAT"].dropna().unique().tolist(), default=df["PROFUNDIDAD_CAT"].dropna().unique().tolist())
    puntos_mapa = st.slider("Puntos máximos en mapa", 1000, 15000, 8000, 1000)

filtrado = df[(df["AÑO"] >= rango_anios[0]) & (df["AÑO"] <= rango_anios[1]) & (df["MAGNITUD"] >= magnitud_min) & (df["CIUDAD"].isin(ciudades)) & (df["PROFUNDIDAD_CAT"].isin(profundidad))].copy()

k1,k2,k3,k4 = st.columns(4)
with k1: metric_card("Total de sismos", f"{len(filtrado):,}")
with k2: metric_card("Rango disponible", f"{df['AÑO'].min()} - {df['AÑO'].max()}")
with k3: metric_card("Mayor magnitud", f"{filtrado['MAGNITUD'].max():.1f}" if len(filtrado) else "0")
with k4: metric_card("Profundidad promedio", f"{filtrado['PROFUNDIDAD'].mean():.1f} km" if len(filtrado) else "0 km")

st.markdown('<div class="section-title">Explorando el conjunto de datos del Catálogo Sísmico</div>', unsafe_allow_html=True)
col_a, col_b = st.columns([1, 1])
with col_a:
    num = st.slider("Mostrar filas", 1, 50, 5)
with col_b:
    anio_tabla = st.selectbox("Año para visualizar en la tabla", ["Todos"] + sorted(df["AÑO"].unique().tolist()), index=0)

tabla_explorar = df.copy() if anio_tabla == "Todos" else df[df["AÑO"] == int(anio_tabla)].copy()
st.markdown(f'<div class="shape-pill">Filas mostradas desde el dataset seleccionado: {tabla_explorar.shape}</div>', unsafe_allow_html=True)
st.dataframe(tabla_explorar[["ID","FECHA_UTC","HORA_UTC","LATITUD","LONGITUD","PROFUNDIDAD","MAGNITUD"]].head(num), use_container_width=True)

st.markdown('<div class="section-title">Transformación de las columnas del Catálogo Sísmico</div>', unsafe_allow_html=True)
columnas_transformadas = ["ID","FECHA_UTC","HORA_UTC","AÑO","MES","CIUDAD","LATITUD","LONGITUD","PROFUNDIDAD","MAGNITUD","NIVEL_SISMO","PROFUNDIDAD_CAT"]
tabla_transformada = df[columnas_transformadas].copy() if anio_tabla == "Todos" else df[df["AÑO"] == int(anio_tabla)][columnas_transformadas].copy()
st.markdown(f'<div class="shape-pill">Dataset transformado: {df[columnas_transformadas].shape}</div>', unsafe_allow_html=True)
st.dataframe(tabla_transformada.head(num), use_container_width=True)

# 7. Gráficos de análisis histórico
st.markdown('<div class="section-title">Análisis histórico</div>', unsafe_allow_html=True)
anual = filtrado.groupby("AÑO").size().reset_index(name="Total")
rango_mag = filtrado["MAGNITUD_CAT"].value_counts().reindex(["3-4","4-5","5-6","6-7","7-8"]).fillna(0).reset_index()
rango_mag.columns = ["Rango", "Total"]
top_ciudades = filtrado["CIUDAD"].value_counts().head(12).reset_index()
top_ciudades.columns = ["Ciudad", "Total"]

c1,c2 = st.columns(2)
with c1:
    fig1 = px.line(anual, x="AÑO", y="Total", markers=True, title="Cantidad de sismos por año")
    fig1.update_traces(line=dict(color="#0b6b45", width=3), marker=dict(size=9, color="#178f5b"))
    st.plotly_chart(fig_base(fig1), use_container_width=True)
with c2:
    fig2 = px.bar(rango_mag, x="Rango", y="Total", text="Total", title="Sismos por rango de magnitud")
    fig2.update_traces(marker_color="#7bc99b", textposition="outside")
    st.plotly_chart(fig_base(fig2), use_container_width=True)

c3,c4 = st.columns(2)
with c3:
    fig3 = px.histogram(filtrado, x="MAGNITUD", nbins=28, title="Distribución de magnitudes")
    fig3.update_traces(marker_color="#0b6b45", opacity=0.85)
    st.plotly_chart(fig_base(fig3), use_container_width=True)
with c4:
    fig4 = px.bar(top_ciudades, x="Total", y="Ciudad", orientation="h", text="Total", title="Ciudades con más registros")
    fig4.update_traces(marker_color="#7bc99b")
    fig4.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(fig_base(fig4), use_container_width=True)

# 8. Mapa interactivo
st.markdown('<div class="section-title">Mapa sísmico del Perú</div>', unsafe_allow_html=True)
st.markdown('<div class="info-pill">Puedes acercar con la rueda del mouse, mover el mapa arrastrando y pasar el cursor sobre un punto para ver ciudad, fecha, magnitud y profundidad.</div>', unsafe_allow_html=True)
mapa = filtrado.rename(columns={"LATITUD":"lat", "LONGITUD":"lon"}).copy()
if len(mapa) > puntos_mapa:
    mapa = mapa.sample(puntos_mapa, random_state=42)

fig_mapa = px.scatter_mapbox(
    mapa, lat="lat", lon="lon", color="MAGNITUD", size="MAGNITUD", color_continuous_scale="YlOrRd", zoom=4.2, height=680,
    hover_name="CIUDAD",
    hover_data={"FECHA_UTC":True, "HORA_UTC":True, "MAGNITUD":":.1f", "PROFUNDIDAD":True, "lat":":.3f", "lon":":.3f"},
    title="Eventos sísmicos georreferenciados"
)
fig_mapa.update_layout(mapbox_style="open-street-map", mapbox_center={"lat":-9.2,"lon":-75.0}, margin=dict(l=5,r=5,t=55,b=5), paper_bgcolor="#ffffff", font=dict(color="#1f2933"), title_font=dict(color="#063f2f", size=18), dragmode="pan")
st.plotly_chart(fig_mapa, use_container_width=True, config={"scrollZoom": True, "displayModeBar": True})


# 9. Resultados del modelo predictivo
st.markdown('<div class="section-title">Predicción de anomalías sísmicas</div>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="info-pill">
    Criterio de alerta: Normal si la probabilidad es menor a 0.50 · Observación si está entre 0.50 y 0.69 · Alerta si es 0.70 o mayor.
    </div>
    """,
    unsafe_allow_html=True
)

comparacion = comparacion.copy()
comparacion["PROBABILIDAD"] = comparacion["PROBABILIDAD"].round(4)

def clasificar_alerta(row):
    if row["PREDICCION"] == 1 or row["PROBABILIDAD"] >= 0.70:
        return "Alerta"
    if row["PROBABILIDAD"] >= 0.50:
        return "Observación"
    return "Normal"

comparacion["NIVEL_ALERTA"] = comparacion.apply(clasificar_alerta, axis=1)


# Conteo general de resultados
total_alertas = int((comparacion["NIVEL_ALERTA"] == "Alerta").sum())
total_observacion = int((comparacion["NIVEL_ALERTA"] == "Observación").sum())
total_normal = int((comparacion["NIVEL_ALERTA"] == "Normal").sum())


# Filtro para elegir qué fechas ver en predicción

st.write("### Elegir rango de fechas para visualizar la predicción")

fecha_min_pred = pd.to_datetime(comparacion["FECHA"]).min().date()
fecha_max_pred = pd.to_datetime(comparacion["FECHA"]).max().date()

col_fecha_1, col_fecha_2, col_fecha_3 = st.columns([1, 1, 1])

with col_fecha_1:
    fecha_inicio_pred = st.date_input(
        "Fecha inicio",
        value=fecha_min_pred,
        min_value=fecha_min_pred,
        max_value=fecha_max_pred
    )

with col_fecha_2:
    fecha_fin_pred = st.date_input(
        "Fecha fin",
        value=fecha_max_pred,
        min_value=fecha_min_pred,
        max_value=fecha_max_pred
    )

with col_fecha_3:
    vista_prediccion = st.selectbox(
        "Vista del gráfico",
        ["Mensual", "Diaria"]
    )

if fecha_inicio_pred > fecha_fin_pred:
    st.warning("La fecha inicio no puede ser mayor que la fecha fin. Se ajustó el rango automáticamente.")
    fecha_inicio_pred, fecha_fin_pred = fecha_fin_pred, fecha_inicio_pred

comparacion_filtrada = comparacion[
    (pd.to_datetime(comparacion["FECHA"]).dt.date >= fecha_inicio_pred)
    & (pd.to_datetime(comparacion["FECHA"]).dt.date <= fecha_fin_pred)
].copy()

if comparacion_filtrada.empty:
    st.warning("No hay fechas evaluadas dentro del rango seleccionado.")
    st.stop()

total_alertas_filtro = int((comparacion_filtrada["NIVEL_ALERTA"] == "Alerta").sum())
total_observacion_filtro = int((comparacion_filtrada["NIVEL_ALERTA"] == "Observación").sum())
total_normal_filtro = int((comparacion_filtrada["NIVEL_ALERTA"] == "Normal").sum())

m1,m2,m3,m4 = st.columns(4)
with m1:
    metric_card("Accuracy", f"{metricas['Accuracy']:.2%}")
with m2:
    metric_card("Alertas en rango", f"{total_alertas_filtro}")
with m3:
    metric_card("Observación en rango", f"{total_observacion_filtro}")
with m4:
    metric_card("Normales en rango", f"{total_normal_filtro}")


# Gráfico de predicción según el rango elegido

if vista_prediccion == "Mensual":
    comparacion_mensual = comparacion_filtrada.copy()
    comparacion_mensual["MES"] = pd.to_datetime(comparacion_mensual["FECHA"]).dt.to_period("M").astype(str)

    mensual = comparacion_mensual.groupby("MES").agg(
        Anomalias_reales=("REAL","sum"),
        Anomalias_predichas=("PREDICCION","sum"),
        Alertas=("NIVEL_ALERTA", lambda x: (x == "Alerta").sum())
    ).reset_index()

    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(
        x=mensual["MES"],
        y=mensual["Anomalias_reales"],
        mode="lines+markers",
        name="Real",
        line=dict(color="#0b6b45", width=3),
        marker=dict(size=7)
    ))
    fig_pred.add_trace(go.Scatter(
        x=mensual["MES"],
        y=mensual["Anomalias_predichas"],
        mode="lines+markers",
        name="Predicción",
        line=dict(color="#f57c00", width=3),
        marker=dict(size=7)
    ))
    fig_pred.add_trace(go.Bar(
        x=mensual["MES"],
        y=mensual["Alertas"],
        name="Alertas",
        marker_color="rgba(220, 38, 38, 0.32)"
    ))
    fig_pred.update_layout(
        title="Comparación mensual: anomalías reales, predichas y alertas",
        xaxis_title="Mes",
        yaxis_title="Cantidad de días"
    )

else:
    diaria = comparacion_filtrada.copy()
    dias_alerta = diaria[diaria["NIVEL_ALERTA"] == "Alerta"]

    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(
        x=diaria["FECHA"],
        y=diaria["REAL"],
        mode="lines+markers",
        name="Real",
        line=dict(color="#0b6b45", width=3),
        marker=dict(size=7)
    ))
    fig_pred.add_trace(go.Scatter(
        x=diaria["FECHA"],
        y=diaria["PREDICCION"],
        mode="lines+markers",
        name="Predicción",
        line=dict(color="#f57c00", width=3),
        marker=dict(size=7)
    ))
    fig_pred.add_trace(go.Scatter(
        x=dias_alerta["FECHA"],
        y=dias_alerta["PREDICCION"],
        mode="markers",
        name="Alertas",
        marker=dict(color="red", size=13, symbol="diamond")
    ))
    fig_pred.update_layout(
        title="Comparación diaria: real vs predicción",
        xaxis_title="Fecha",
        yaxis_title="0 = Normal | 1 = Anómalo"
    )

st.plotly_chart(fig_base(fig_pred), use_container_width=True)


# Consulta puntual de una fecha evaluada dentro del rango

st.write("### Consultar predicción por fecha")
st.markdown(
    '<div class="info-pill">Aquí puedes escoger una fecha desde un calendario. Si la fecha exacta no fue evaluada, se mostrará la fecha evaluada más cercana.</div>',
    unsafe_allow_html=True
)

# Calendario para seleccionar una fecha de forma más ordenada
fechas_evaluadas = pd.to_datetime(comparacion_filtrada["FECHA"]).dt.date

fecha_consulta_calendario = st.date_input(
    "Selecciona una fecha en el calendario",
    value=fechas_evaluadas.max(),
    min_value=fechas_evaluadas.min(),
    max_value=fechas_evaluadas.max()
)

# Busca si la fecha elegida existe dentro de las fechas evaluadas por el modelo
coincidencia_fecha = comparacion_filtrada[
    pd.to_datetime(comparacion_filtrada["FECHA"]).dt.date == fecha_consulta_calendario
]

if coincidencia_fecha.empty:
    # Si el día exacto no está en la base evaluada, se toma la fecha evaluada más cercana
    diferencias = abs(
        pd.to_datetime(comparacion_filtrada["FECHA"]).dt.date.apply(
            lambda fecha: (fecha - fecha_consulta_calendario).days
        )
    )

    indice_cercano = diferencias.idxmin()
    fila_consulta = comparacion_filtrada.loc[indice_cercano]

    fecha_consulta = pd.to_datetime(fila_consulta["FECHA"]).strftime("%Y-%m-%d")

    st.warning(
        f"No hay evaluación exacta para {fecha_consulta_calendario}. "
        f"Se muestra la fecha evaluada más cercana: {fecha_consulta}."
    )
else:
    fila_consulta = coincidencia_fecha.iloc[0]
    fecha_consulta = pd.to_datetime(fila_consulta["FECHA"]).strftime("%Y-%m-%d")

prob_consulta = float(fila_consulta["PROBABILIDAD"])
nivel_consulta = fila_consulta["NIVEL_ALERTA"]
pred_consulta = fila_consulta["PREDICCION_TXT"]
real_consulta = fila_consulta["REAL_TXT"]

c_pred1, c_pred2, c_pred3, c_pred4 = st.columns(4)
with c_pred1:
    metric_card("Fecha consultada", fecha_consulta)
with c_pred2:
    metric_card("Predicción", pred_consulta)
with c_pred3:
    metric_card("Probabilidad", f"{prob_consulta:.2%}")
with c_pred4:
    metric_card("Nivel", nivel_consulta)

st.markdown(
    f'<div class="info-pill">Resultado histórico real de esa fecha: <b>{real_consulta}</b>.</div>',
    unsafe_allow_html=True
)

if nivel_consulta == "Alerta":
    st.error("Resultado: el modelo clasifica este día como ALERTA por actividad sísmica anómala.")
elif nivel_consulta == "Observación":
    st.warning("Resultado: el modelo clasifica este día como OBSERVACIÓN.")
else:
    st.success("Resultado: el modelo clasifica este día como NORMAL.")

p1,p2 = st.columns([1.25,1])

with p1:
    st.write("### Tabla de días evaluados")

    opcion_tabla = st.selectbox(
        "Qué quieres ver en la tabla",
        [
            "Últimos 30 días evaluados",
            "Solo días en alerta",
            "Solo días en observación",
            "Top 30 con mayor probabilidad",
            "Todos los días evaluados"
        ]
    )

    if opcion_tabla == "Solo días en alerta":
        tabla_pred = comparacion_filtrada[comparacion_filtrada["NIVEL_ALERTA"] == "Alerta"].copy()
    elif opcion_tabla == "Solo días en observación":
        tabla_pred = comparacion_filtrada[comparacion_filtrada["NIVEL_ALERTA"] == "Observación"].copy()
    elif opcion_tabla == "Top 30 con mayor probabilidad":
        tabla_pred = comparacion_filtrada.sort_values("PROBABILIDAD", ascending=False).head(30).copy()
    elif opcion_tabla == "Todos los días evaluados":
        tabla_pred = comparacion_filtrada.copy()
    else:
        tabla_pred = comparacion_filtrada.tail(30).copy()

    tabla_pred = tabla_pred[["FECHA", "REAL_TXT", "PREDICCION_TXT", "PROBABILIDAD", "NIVEL_ALERTA"]]
    tabla_pred = tabla_pred.rename(columns={
        "REAL_TXT": "REAL",
        "PREDICCION_TXT": "PREDICCIÓN",
        "PROBABILIDAD": "PROBABILIDAD",
        "NIVEL_ALERTA": "NIVEL"
    })

    st.dataframe(tabla_pred, use_container_width=True, height=410)

with p2:
    st.write("### Factores que más usa el modelo")
    fig_imp = px.bar(
        importancia.head(10),
        x="IMPORTANCIA",
        y="VARIABLE",
        orientation="h",
        text="IMPORTANCIA",
        title="Importancia de variables"
    )
    fig_imp.update_traces(marker_color="#178f5b")
    fig_imp.update_yaxes(categoryorder="total ascending", title="Variable")
    fig_imp.update_xaxes(title="Importancia")
    st.plotly_chart(fig_base(fig_imp), use_container_width=True)
