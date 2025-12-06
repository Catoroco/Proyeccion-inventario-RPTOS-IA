# app.py

import streamlit as st
import pandas as pd
import io
from PIL import Image
from ml_model import (
    data_preparation, 
    feature_engineering_and_eda, 
    modeling_and_evaluation, 
    save_model, 
    load_and_predict
)
import database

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