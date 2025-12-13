# app.py

import streamlit as st
import pandas as pd
import io
from PIL import Image
# from ml_model import  data_preparation, feature_engineering_and_eda, modeling_and_evaluation, save_model, load_and_predict
import database

# ml_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from prophet import Prophet
import joblib
import io
import matplotlib.pyplot as plt

# --- 1. Datos: Comprensión y Preparación ---

def data_preparation(inventory_file_path, sales_file_path):
    """
    Carga, limpia y fusiona los datasets de inventario y ventas.
    Maneja formato regional (miles='.', decimal=',') y fechas dd/mm/aaaa.
    """
    try:
        # 1. Cargar datos con configuración regional específica
        # Argentina/Europa usa ';' como separador, '.' para miles y ',' para decimales
        df_inv = pd.read_csv(inventory_file_path, encoding='latin1', sep=';', thousands='.', decimal=',')
        df_sales = pd.read_csv(sales_file_path, encoding='latin1', sep=';', thousands='.', decimal=',')

        # 2. Renombrar columnas
        df_inv.columns = ['Material', 'Texto breve de material', 'Centro', 'Libre utilización', 'En control calidad', 'Bloqueado', 'Stock en tránsito']
        df_sales.columns = ['Centro', 'Material', 'Texto breve de material', 'Ventas', 'Unidad medida base', 'Clase de movimiento', 'Motivo movimiento', 'Documento material', 'Fecha', 'Referencia']
        
        # 3. Estandarizar clave de cruce (Material) a String
        # Esto evita que '4140060' (int) no cruce con '004140060' (str)
        df_inv['Material'] = df_inv['Material'].astype(str).str.strip()
        df_sales['Material'] = df_sales['Material'].astype(str).str.strip()

        # 4. Limpieza de Fechas
        # dayfirst=True es vital para formatos latinos (6/11 es 6 de Noviembre, no 11 de Junio)
        df_sales['Fecha'] = pd.to_datetime(df_sales['Fecha'], dayfirst=True, errors='coerce')
        
        # Eliminar filas donde la fecha no se pudo leer
        df_sales.dropna(subset=['Fecha'], inplace=True)
        # IMPORTANTE: Resetear índice para evitar error "RangeIndex"
        df_sales.reset_index(drop=True, inplace=True)
        
        # 5. Limpieza de Ventas
        # Convertir a valor absoluto (las ventas suelen venir en negativo)
        df_sales['Ventas Absolutas'] = df_sales['Ventas'].abs()
        
        # Crear columna de Periodo (Mes-Año)
        df_sales['Mes_Anio'] = df_sales['Fecha'].dt.to_period('M')

        # 6. Agregación para Series de Tiempo (Prophet)
        df_monthly_sales = df_sales.groupby(['Material', 'Mes_Anio'])['Ventas Absolutas'].sum().reset_index()

        # Conversión segura para Prophet
        # Al ser 'Mes_Anio' un PeriodIndex válido, usamos .dt.to_timestamp()
        df_monthly_sales['ds'] = df_monthly_sales['Mes_Anio'].dt.to_timestamp()
        df_monthly_sales.rename(columns={'Ventas Absolutas': 'y'}, inplace=True) 

        # 7. Preparación para Regresión (Stock vs Ventas Históricas)
        # Limpieza de Inventario
        df_inv['Libre utilización'] = pd.to_numeric(df_inv['Libre utilización'], errors='coerce').fillna(0)
        df_inv = df_inv[['Material', 'Libre utilización']].rename(columns={'Libre utilización': 'Stock_Actual'})
        
        # Calcular Venta Promedio Histórica por Material
        df_material_sales_avg = df_sales.groupby('Material')['Ventas Absolutas'].mean().reset_index()
        df_material_sales_avg.rename(columns={'Ventas Absolutas': 'Ventas_Promedio_Historico'}, inplace=True)
        
        # Fusión (Merge)
        df_model = pd.merge(df_inv, df_material_sales_avg, on='Material', how='inner')
        
        # Filtrar datos útiles (Materiales con movimiento y stock)
        df_model = df_model[(df_model['Stock_Actual'] > 0) & (df_model['Ventas_Promedio_Historico'] > 0)].reset_index(drop=True)
        
        data_summary = {
            "Filas Inventario": len(df_inv),
            "Filas Ventas (Limpias)": len(df_sales),
            "Filas Modelado (Regresión)": len(df_model),
            "Materiales Únicos": df_model['Material'].nunique(),
            "Columnas": df_model.columns.tolist()
        }

        return df_model, df_monthly_sales, data_summary
    
    except Exception as e:
        # Retorna mensaje de error controlado
        return None, None, {"Error": f"Fallo en preparación de datos: {str(e)}"}

# --- 2A. Modelado y Evaluación de Pronóstico (Prophet) ---

def forecasting_model(df_monthly_sales):
    """
    Entrena modelos Prophet por material.
    """
    material_models = {}
    material_list = df_monthly_sales['Material'].unique()
    
    # Entrenar solo si hay suficientes datos
    for material_id in material_list:
        df_mat = df_monthly_sales[df_monthly_sales['Material'] == material_id].copy()
        
        # Prophet necesita al menos 2 puntos, idealmente >12 para estacionalidad anual
        if len(df_mat) >= 5 and df_mat['y'].sum() > 0:
            try:
                m = Prophet(
                    yearly_seasonality=True if len(df_mat) > 12 else False,
                    weekly_seasonality=False, 
                    daily_seasonality=False,
                    seasonality_mode='multiplicative'
                )
                m.fit(df_mat[['ds', 'y']])
                material_models[material_id] = m
            except Exception:
                continue
    
    return material_models, list(material_models.keys())

# --- 2. Feature Engineering (Encoding) ---

def feature_engineering_and_eda(df_model):
    # One-Hot Encoding
    material_dummies = pd.get_dummies(df_model['Material'], prefix='Material')
    
    X = pd.concat([df_model[['Ventas_Promedio_Historico']], material_dummies], axis=1)
    y = df_model['Stock_Actual']
    
    material_encoder = material_dummies.columns.to_list() 
    
    # Gráfico EDA
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df_model['Ventas_Promedio_Historico'], y, alpha=0.6)
    ax.set_title('Stock Actual vs. Ventas Promedio')
    ax.set_xlabel('Ventas Promedio')
    ax.set_ylabel('Stock Actual')
    ax.grid(True, linestyle='--', alpha=0.7)
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    eda_plot_bytes = buf.getvalue()
    
    return X, y, material_encoder, eda_plot_bytes

# --- 3. Modelado (Regresión) ---

def modeling_and_evaluation(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = []
    best_rmse = float('inf')
    best_model = None
    best_model_name = ""
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        results.append({"Modelo": name, "RMSE": rmse, "R2": r2_score(y_test, y_pred)})
        
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_model_name = name

    # Gráfico resultados
    y_test_pred = best_model.predict(X_test)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_test_pred, alpha=0.6)
    ax.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
    ax.set_title(f'Predicciones vs Real ({best_model_name})')
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    model_plot_bytes = buf.getvalue()
    
    return best_model, pd.DataFrame(results).set_index('Modelo'), model_plot_bytes, best_model_name

# --- 4. Guardado ---

def save_model(model, material_encoder, forecast_models, file_path="best_inv_model.joblib", enc_path="mat_encoder.joblib", fore_path="forecast_models.joblib"):
    joblib.dump(model, file_path)
    joblib.dump(material_encoder, enc_path)
    joblib.dump(forecast_models, fore_path)
    return "Modelos guardados correctamente."

# --- 5. Predicción ---

def load_and_predict(material_id, periods=1, model_path="best_inv_model.joblib", enc_path="mat_encoder.joblib", fore_path="forecast_models.joblib"):
    try:
        model = joblib.load(model_path)
        encoder = joblib.load(enc_path)
        forecast_models = joblib.load(fore_path)
        
        # Etapa 1: Pronóstico de Ventas
        if material_id not in forecast_models:
            return None, f"No hay datos suficientes para pronosticar el material {material_id}."
            
        m = forecast_models[material_id]
        future = m.make_future_dataframe(periods=int(periods), freq='M')
        forecast = m.predict(future)
        forecasted_sales = max(0, forecast['yhat'].iloc[-1]) # Último valor predicho
        
        # Etapa 2: Predicción de Stock
        input_data = pd.DataFrame(0, index=[0], columns=['Ventas_Promedio_Historico'] + encoder)
        input_data['Ventas_Promedio_Historico'] = forecasted_sales
        
        mat_col = f'Material_{material_id}'
        if mat_col in input_data.columns:
            input_data[mat_col] = 1
            
        predicted_stock = max(0, round(model.predict(input_data)[0]))
        
        return predicted_stock, round(forecasted_sales, 2)
        
    except Exception as e:
        return None, f"Error en predicción: {str(e)}"

# Configuración inicial de Streamlit
st.set_page_config(
    page_title="Optimización de Inventario ML", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# --- Funciones de Login y Sesión ---

def check_password():
    """Retorna True si el usuario ingresó un nombre de usuario/contraseña correcto."""
    
    if st.session_state["authentication_status"]:
        return True

    def login_form():
        with st.form("login_form"):
            st.subheader("🔑 Login de Usuario")
            st.session_state["name"] = st.text_input("Usuario")
            st.session_state["username"] = st.session_state["name"]
            st.session_state["password"] = st.text_input("Contraseña", type="password")
            submitted = st.form_submit_button("Ingresar")
            if submitted:
                if database.authenticate_user(st.session_state["username"], st.session_state["password"]):
                    st.session_state["authentication_status"] = True
                    st.success(f"Bienvenido, {st.session_state['username']}!")
                    st.rerun()  # <--- CORRECCIÓN AQUÍ
                else:
                    st.error("Usuario o contraseña incorrectos.")
                    st.session_state["authentication_status"] = None
    
    if not st.session_state.get("authentication_status"):
        st.info("Utilice 'test_user' / 'password' para ingresar.")
        login_form()
        return False
    return True

# --- Inicialización de estado de sesión ---
if "authentication_status" not in st.session_state:
    st.session_state["authentication_status"] = None
if "username" not in st.session_state:
    st.session_state["username"] = None

# Ejecutar el chequeo de login
if check_password():
    
    # --- Sidebar ---
    with st.sidebar:
        st.title("⚙️ Opciones de ML")
        uploaded_inv_file = st.file_uploader(
            "Cargar Inventario CSV (INVENTARIO REP AR...)", 
            type=['csv'], 
            key="inv_file"
        )
        uploaded_sales_file = st.file_uploader(
            "Cargar Ventas CSV (VENTAS REP AR...)", 
            type=['csv'], 
            key="sales_file"
        )
        
        if st.session_state["authentication_status"]:
            st.markdown(f"**Usuario:** {st.session_state['username']}")
            if st.button("Cerrar Sesión"):
                st.session_state["authentication_status"] = None
                st.session_state["username"] = None
                st.rerun() # CORREGIDO: st.experimental_rerun() -> st.rerun()


    st.title("📊 Modelo de Optimización de Inventario")
    st.markdown("---")

    # --- 1. Datos: Comprensión y Preparación ---
    st.header("1. 🛠️ Preparación de Datos")
    
    # Usar los archivos cargados si están disponibles, sino usar los nombres de archivo por defecto
    inv_path = uploaded_inv_file if uploaded_inv_file else "INVENTARIO REP AR 6.11.2025.XLSX - Sheet1.csv"
    sales_path = uploaded_sales_file if uploaded_sales_file else "VENTAS REP AR 2014-2025.XLSX - Sheet1.csv"
    
    if st.button("Ejecutar Preparación de Datos"):
        with st.spinner('Cargando y preparando datos...'):
            df_model, df_monthly_sales, data_summary = data_preparation(inv_path, sales_path)

        if data_summary and "Error" in data_summary:
            st.error(f"{data_summary['Error']}")
            st.session_state['df_model'] = None
        elif df_model is not None and not df_model.empty:
            st.session_state['df_model'] = df_model
            st.session_state['df_monthly_sales'] = df_monthly_sales 
            st.success("Datos preparados y listos para el análisis.")
            st.subheader("Resumen de Carga y Limpieza")
            st.json(data_summary)
            st.dataframe(df_model.head())
        else:
            st.warning("El DataFrame de modelado está vacío o hubo un error. Revise los datos de entrada.")
            st.session_state['df_model'] = None
    
    st.markdown("---")

    # --- 2. Análisis Exploratorio y Features ---
    st.header("2. 🔍 Análisis Exploratorio (EDA) y Features")
    
    if st.session_state.get('df_model') is not None:
        if st.button("Realizar EDA y Definir Features"):
            df_model = st.session_state['df_model']
            X, y, material_encoder, eda_plot_bytes = feature_engineering_and_eda(df_model) 
            
            st.session_state['X'] = X
            st.session_state['y'] = y
            st.session_state['material_encoder'] = material_encoder

            st.success("Features definidas: **Ventas_Promedio_Historico** + **Material ID** (Encoded). Target: **Stock_Actual** (Y).")
            st.subheader("Visualización de la Relación (X vs Y)")
            st.image(Image.open(io.BytesIO(eda_plot_bytes)))
            st.info("El objetivo es modelar la relación entre las ventas promedio históricas y el nivel de stock actual.")
    else:
        st.info("Por favor, prepare los datos primero.")
    
    st.markdown("---")

    # --- NUEVA SECCIÓN: 3. 📈 Pronóstico de Ventas (Prophet) ---
    st.header("3. 📈 Pronóstico de Ventas (Estacionalidad y Tiempo)")

    if st.session_state.get('df_monthly_sales') is not None:
        if st.button("Entrenar Modelos Prophet (Series de Tiempo)"):
            # Verificar si forecasting_model existe en el scope (importado)
            try:
                from ml_model import forecasting_model
                with st.spinner('Entrenando modelos Prophet para cada material. Esto puede tardar...'):
                    df_monthly_sales = st.session_state['df_monthly_sales']
                    
                    forecast_models, material_list = forecasting_model(df_monthly_sales)
                    
                    st.session_state['forecast_models'] = forecast_models
                    
                    st.success(f"Modelos Prophet entrenados para {len(material_list)} materiales únicos.")
                    st.info("Estos modelos capturan la estacionalidad y la tendencia de las ventas.")
            except ImportError:
                 st.error("La función forecasting_model no se pudo importar. Verifique ml_model.py")
    else:
        st.info("Por favor, prepare los datos primero (Paso 1).")

    st.markdown("---")

    # --- 4. Modelado y Evaluación ---
    st.header("4. 🧠 Modelado y Evaluación")
    
    if st.session_state.get('X') is not None:
        if st.button("Entrenar, Evaluar y Seleccionar el Mejor Modelo"):
            with st.spinner('Entrenando y evaluando modelos de regresión...'):
                X = st.session_state['X']
                y = st.session_state['y']
                best_model, results_df, model_plot_bytes, best_model_name = modeling_and_evaluation(X, y)
                st.session_state['best_model'] = best_model
                st.session_state['best_model_name'] = best_model_name

            st.success(f"Modelo seleccionado: **{best_model_name}**")
            
            st.subheader("Resultados de la Evaluación de Modelos")
            st.dataframe(results_df.style.highlight_min(subset=['RMSE'], axis=0, color='lightgreen'))
            st.info("Se selecciona el modelo con el menor **RMSE** (Error Cuadrático Medio Raíz).")
            
            st.subheader(f"Gráfico de Predicciones del Mejor Modelo ({best_model_name})")
            st.image(Image.open(io.BytesIO(model_plot_bytes)))

            # --- 5. Guardado de Modelo (Automático) ---
            st.markdown("### 5. 💾 Guardado de Modelo y Encoder")
            
            if 'forecast_models' in st.session_state:
                material_encoder = st.session_state['material_encoder']
                forecast_models = st.session_state['forecast_models']
                save_message = save_model(best_model, material_encoder, forecast_models) 
                st.success(save_message)
            else:
                st.warning("No se encontraron modelos de pronóstico (Prophet) para guardar. Asegúrese de ejecutar el paso 3.")
    else:
        st.info("Por favor, realice el EDA y defina las features primero.")
        
    st.markdown("---")

    # --- 6. Función de Predicción ---
    st.header("6. 🔮 Predicción de Inventario Requerido")

    if 'best_model' in st.session_state and 'forecast_models' in st.session_state:
        col1, col2 = st.columns(2)
        with col1:
            material_id = st.text_input("ID del Material (Ej: 4140060)", key="pred_material")
        with col2:
            periods = st.number_input(
                "Meses a Pronosticar (Horizonte)", 
                min_value=1, 
                value=1, 
                step=1, 
                key="pred_periods"
            )
            
        if st.button("Calcular Stock Requerido (con Pronóstico Estacional)"):
            if material_id:
                with st.spinner("Realizando Pronóstico de Ventas y Predicción de Stock..."):
                    predicted_stock, forecasted_sales = load_and_predict(material_id, periods)
                
                # Verificar si predicted_stock es un número (éxito) o None (error)
                if predicted_stock is not None and not isinstance(predicted_stock, str):
                    st.success(f"El Stock Requerido para el Material **{material_id}** es: **{predicted_stock} unidades**.")
                    st.info(f"👉 **Venta Promedio Proyectada (con Estacionalidad):** {forecasted_sales} unidades.")
                    
                    database.log_prediction(
                        st.session_state['username'], 
                        material_id, 
                        forecasted_sales, 
                        predicted_stock
                    )
                else:
                    # Si predicted_stock es un string, contiene el mensaje de error
                    st.error(forecasted_sales if predicted_stock is None else predicted_stock) 
            else:
                st.warning("Por favor ingrese un ID de material válido.")
    else:
        st.info("El modelo debe ser entrenado (Paso 3 y 4) antes de realizar predicciones.")

    st.markdown("---")
    
    # --- Reporte de Predicciones ---
    st.header("📄 Reporte de Predicciones Registradas")
    
    col_rep1, col_rep2 = st.columns([1, 2])
    with col_rep1:
        sort_order = st.radio("Ordenar por Fecha y Hora:", ('Descendente', 'Ascendente'))
    
    order_by_sql = 'DESC' if sort_order == 'Descendente' else 'ASC'
    
    report_data = database.get_prediction_report(order_by=order_by_sql)
    
    if report_data:
        df_report = pd.DataFrame(
            report_data,
            columns=['ID', 'Usuario', 'Material ID', 'Fecha y Hora', 'Venta Input', 'Stock Predicho']
        )
        st.dataframe(df_report)
    else:
        st.info("Aún no se han registrado predicciones en la base de datos.")