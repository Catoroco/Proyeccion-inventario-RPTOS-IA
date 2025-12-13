
**Proyecto Final Bootcamp**

- **Descripción:**: Repositorio de un proyecto final de bootcamp que contiene un pequeño servicio/aplicación de Machine Learning junto con modelos serializados (`.joblib`) y scripts de soporte.

**Estructura**
- **`app.py`**: Punto de entrada de la aplicación (ejecución/servidor).
- **`ml_model.py`**: Código relacionado con el modelo de machine learning (entrenamiento/servicio/inferencia).
- **`database.py`**: Conexiones y funciones para interactuar con la base de datos (si aplica).
- **`best_inv_model.joblib`**: Modelo serializado (mejor modelo para predicción/inferencia).
- **`forecast_models.joblib`**: Modelos de pronóstico serializados.
- **`mat_encoder.joblib`**: Encoder/transformador serializado (p. ej., `LabelEncoder` o `OneHotEncoder`).
- **`forecast_models.joblib`**: Modelos de forecasting agrupados.
- **`readme.md`**: Este documento.

**Requisitos**
- **Python:**: 3.8+ recomendado.
- **Paquetes sugeridos:**: `joblib`, `scikit-learn`, `pandas`, `numpy`. Si `app.py` expone una API web: `Flask` o `FastAPI` según corresponda.

**Instalación (PowerShell, Windows)**
- **Crear y activar entorno virtual:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

- **Instalar dependencias (si tienes `requirements.txt`):**

```powershell
pip install -r requirements.txt
```

- **Instalar dependencias mínimas manualmente:**

```powershell
pip install joblib scikit-learn pandas numpy
# Si la app sirve una API web:
pip install flask
```

**Uso**
- **Ejecutar la aplicación:**

```powershell
python app.py
```

- **Descripción rápida del flujo:**
	- `app.py` — arranca la aplicación / expone endpoints.
	- Los scripts en `ml_model.py` y `database.py` contienen la lógica de inferencia y persistencia.
	- Los archivos `.joblib` contienen modelos y transformadores serializados que `app.py` o `ml_model.py` cargan para realizar predicciones.

**Notas sobre los modelos**
- **`best_inv_model.joblib`**: Modelo que probablemente se utiliza para la predicción principal (mejor encontrado durante experimentación).
- **`forecast_models.joblib`**: Conjunto de modelos para forecasting/series temporales.
- **`mat_encoder.joblib`**: Encoder utilizado para mapear variables categóricas antes de la inferencia.

**Sugerencias de desarrollo**
- Añadir un `requirements.txt` con las dependencias exactas para reproducibilidad.
- Documentar endpoints (si existen) o añadir ejemplos de peticiones `curl` / `requests` para probar los endpoints.
- Añadir un ejemplo de entrada y salida (JSON de ejemplo) para facilitar pruebas manuales.

**Contribuir**
- Para cambios: crea una rama nueva, añade commits claros y abre un pull request.
- Añadir tests y actualizar el README con ejemplos específicos de uso.

**Licencia**
- Indica aquí la licencia del proyecto (si aplica). Si no se ha decidido, puedes usar `MIT`, `Apache-2.0` u otra según prefieras.

---

Si quieres, puedo:
- Generar un `requirements.txt` con dependencias básicas.
- Añadir ejemplos de llamadas a la API (si `app.py` expone endpoints).
- Crear un pequeño `README` en inglés también.

