"""
Script para entrenar un modelo de machine learning que predice el precio de casas.
"""

import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import os

def train_model():
    """
    Entrena un modelo de regresión lineal para predecir precios de casas.
    
    Returns:
        model: Modelo entrenado
        X_test: Datos de prueba
        y_test: Precios reales de prueba
    """
    
    # Cargar los datos
    data_path = "../files/input/house_data.csv"
    df = pd.read_csv(data_path)
    
    # Seleccionar las columnas especificadas en el README
    feature_columns = [
        "bedrooms",
        "bathrooms", 
        "sqft_living",
        "sqft_lot",
        "floors",
        "waterfront",
        "condition"
    ]
    
    # Preparar los datos
    X = df[feature_columns]
    y = df["price"]
    
    # Dividir en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Entrenar el modelo
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Hacer predicciones
    y_pred = model.predict(X_test)
    
    # Evaluar el modelo
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Error cuadrático medio: {mse:.2f}")
    print(f"Coeficiente de determinación (R²): {r2:.4f}")
    
    # Guardar el modelo
    model_path = "house_predictor.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"Modelo guardado en: {model_path}")
    
    return model, X_test, y_test

def predict_price(bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront, condition):
    """
    Hace una predicción del precio de una casa.
    
    Args:
        bedrooms: Número de habitaciones
        bathrooms: Número de baños
        sqft_living: Pies cuadrados de área habitable
        sqft_lot: Pies cuadrados del lote
        floors: Número de pisos
        waterfront: Si tiene vista al agua (0 o 1)
        condition: Condición de la casa (1-5)
    
    Returns:
        float: Precio predicho
    """
    
    # Cargar el modelo
    model_path = "house_predictor.pkl"
    if not os.path.exists(model_path):
        print("Modelo no encontrado. Entrenando modelo...")
        train_model()
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Crear el vector de características
    features = [[bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront, condition]]
    
    # Hacer la predicción
    prediction = model.predict(features)[0]
    
    return prediction

if __name__ == "__main__":
    # Entrenar el modelo
    model, X_test, y_test = train_model()
    
    # Ejemplo de predicción
    print("\n--- Ejemplo de predicción ---")
    sample_prediction = predict_price(
        bedrooms=3,
        bathrooms=2,
        sqft_living=1500,
        sqft_lot=5000,
        floors=1,
        waterfront=0,
        condition=3
    )
    print(f"Precio predicho para casa de ejemplo: ${sample_prediction:,.2f}")
