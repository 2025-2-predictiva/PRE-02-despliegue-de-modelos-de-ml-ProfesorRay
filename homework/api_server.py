"""
Servidor API para predecir precios de casas usando Flask.
"""

from flask import Flask, request, jsonify
import pickle
import os
import pandas as pd
from train_model import train_model

app = Flask(__name__)

# Cargar el modelo al iniciar la aplicación
model = None

def load_model():
    """Carga el modelo entrenado o lo entrena si no existe."""
    global model
    model_path = "house_predictor.pkl"
    
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print("Modelo cargado exitosamente")
    else:
        print("Modelo no encontrado. Entrenando nuevo modelo...")
        model, _, _ = train_model()
        print("Modelo entrenado y cargado")

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint para predecir el precio de una casa.
    
    Espera un JSON con las siguientes claves:
    - bedrooms: número de habitaciones
    - bathrooms: número de baños
    - sqft_living: pies cuadrados de área habitable
    - sqft_lot: pies cuadrados del lote
    - floors: número de pisos
    - waterfront: si tiene vista al agua (0 o 1)
    - condition: condición de la casa (1-5)
    """
    
    try:
        # Obtener los datos del request
        data = request.get_json()
        
        # Validar que todos los campos requeridos estén presentes
        required_fields = [
            'bedrooms', 'bathrooms', 'sqft_living', 
            'sqft_lot', 'floors', 'waterfront', 'condition'
        ]
        
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'error': f'Campo requerido faltante: {field}'
                }), 400
        
        # Extraer las características
        features = [
            data['bedrooms'],
            data['bathrooms'],
            data['sqft_living'],
            data['sqft_lot'],
            data['floors'],
            data['waterfront'],
            data['condition']
        ]
        
        # Hacer la predicción
        prediction = model.predict([features])[0]
        
        # Retornar la respuesta
        return jsonify({
            'predicted_price': float(prediction),
            'input_features': data
        })
        
    except Exception as e:
        return jsonify({
            'error': f'Error en la predicción: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint para verificar el estado del servidor."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })

@app.route('/', methods=['GET'])
def home():
    """Página de inicio con información sobre la API."""
    return jsonify({
        'message': 'API de Predicción de Precios de Casas',
        'endpoints': {
            'POST /predict': 'Predice el precio de una casa',
            'GET /health': 'Verifica el estado del servidor',
            'GET /': 'Información de la API'
        },
        'required_fields': [
            'bedrooms', 'bathrooms', 'sqft_living',
            'sqft_lot', 'floors', 'waterfront', 'condition'
        ]
    })

if __name__ == '__main__':
    # Cargar el modelo al iniciar
    load_model()
    
    # Ejecutar la aplicación
    print("Iniciando servidor API...")
    print("API disponible en: http://localhost:5000")
    print("Endpoint de predicción: http://localhost:5000/predict")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
