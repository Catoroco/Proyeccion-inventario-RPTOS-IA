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