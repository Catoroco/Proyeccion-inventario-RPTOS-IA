# database.py

import sqlite3
from datetime import datetime

DATABASE_NAME = 'predictions.db'

def create_connection():
    """Crea una conexión a la base de datos SQLite."""
    conn = None
    try:
        conn = sqlite3.connect(DATABASE_NAME)
    except sqlite3.Error as e:
        print(e)
    return conn

def setup_database():
    """Configura las tablas de usuarios y predicciones."""
    conn = create_connection()
    if conn is not None:
        try:
            cursor = conn.cursor()
            
            # Tabla de Usuarios (para el login)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    password TEXT NOT NULL
                );
            """)
            
            # Tabla de Registro de Predicciones
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS predictions_log (
                    id INTEGER PRIMARY KEY,
                    user TEXT NOT NULL,
                    material_id TEXT NOT NULL,
                    date_time TEXT NOT NULL,
                    input_sales REAL,
                    predicted_stock REAL
                );
            """)
            
            # Insertar un usuario de prueba si no existe
            cursor.execute("SELECT * FROM users WHERE username='test_user'")
            if cursor.fetchone() is None:
                # Nota: En una aplicación real, se usaría hashing (ej: bcrypt) para la contraseña.
                # Aquí se usa texto plano solo para simplificar el ejemplo.
                cursor.execute("INSERT INTO users (username, password) VALUES ('test_user', 'password')")

            conn.commit()
        except sqlite3.Error as e:
            print(e)
        finally:
            conn.close()

def authenticate_user(username, password):
    """Verifica las credenciales del usuario."""
    conn = create_connection()
    if conn:
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
            return cursor.fetchone() is not None
        except sqlite3.Error as e:
            print(e)
        finally:
            conn.close()
    return False

def log_prediction(user, material_id, input_sales, predicted_stock):
    """Registra una solicitud de predicción."""
    conn = create_connection()
    if conn:
        try:
            date_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO predictions_log (user, material_id, date_time, input_sales, predicted_stock) 
                VALUES (?, ?, ?, ?, ?)
            """, (user, material_id, date_time, input_sales, predicted_stock))
            conn.commit()
        except sqlite3.Error as e:
            print(e)
        finally:
            conn.close()

def get_prediction_report(order_by='DESC'):
    """Recupera el registro de predicciones ordenado."""
    conn = create_connection()
    if conn:
        try:
            cursor = conn.cursor()
            
            # Asegura que la ordenación sea válida para prevenir inyección SQL simple
            if order_by.upper() not in ['ASC', 'DESC']:
                order_by = 'DESC'
            
            query = f"SELECT * FROM predictions_log ORDER BY date_time {order_by}"
            cursor.execute(query)
            return cursor.fetchall()
        except sqlite3.Error as e:
            print(e)
        finally:
            conn.close()
    return []

# Inicializar la base de datos al importar el módulo
setup_database()