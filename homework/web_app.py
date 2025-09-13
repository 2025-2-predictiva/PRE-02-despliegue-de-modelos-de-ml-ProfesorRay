"""
Aplicación web Flask para predecir precios de casas.
"""

from flask import Flask, render_template, request, jsonify
import pickle
import os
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

@app.route('/')
def home():
    """Página principal con el formulario para ingresar datos de la casa."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint para procesar el formulario y hacer la predicción.
    """
    try:
        # Obtener los datos del formulario
        bedrooms = int(request.form['bedrooms'])
        bathrooms = float(request.form['bathrooms'])
        sqft_living = int(request.form['sqft_living'])
        sqft_lot = int(request.form['sqft_lot'])
        floors = int(request.form['floors'])
        waterfront = int(request.form['waterfront'])
        condition = int(request.form['condition'])
        
        # Crear el vector de características
        features = [[bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront, condition]]
        
        # Hacer la predicción
        prediction = model.predict(features)[0]
        
        # Preparar los datos para mostrar
        input_data = {
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'sqft_living': sqft_living,
            'sqft_lot': sqft_lot,
            'floors': floors,
            'waterfront': 'Sí' if waterfront == 1 else 'No',
            'condition': condition
        }
        
        return render_template('result.html', 
                             prediction=prediction, 
                             input_data=input_data)
        
    except Exception as e:
        return render_template('error.html', error=str(e))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Endpoint API para hacer predicciones (para uso con AJAX).
    """
    try:
        data = request.get_json()
        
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
        
        return jsonify({
            'predicted_price': float(prediction),
            'input_features': data
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Crear directorio de templates si no existe
    if not os.path.exists('templates'):
        os.makedirs('templates')
    
    # Crear los templates HTML
    create_templates()
    
    # Cargar el modelo al iniciar
    load_model()
    
    print("Iniciando aplicación web...")
    print("Aplicación disponible en: http://localhost:5001")
    
    app.run(debug=True, host='0.0.0.0', port=5001)

def create_templates():
    """Crea los templates HTML necesarios para la aplicación."""
    
    # Template principal
    index_html = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Predictor de Precios de Casas</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #333;
            text-align: center;
            margin-bottom: 30px;
        }
        .form-group {
            margin-bottom: 20px;
        }
        label {
            display: block;
            margin-bottom: 5px;
            font-weight: bold;
            color: #555;
        }
        input, select {
            width: 100%;
            padding: 10px;
            border: 1px solid #ddd;
            border-radius: 5px;
            font-size: 16px;
        }
        button {
            background-color: #007bff;
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 5px;
            font-size: 16px;
            cursor: pointer;
            width: 100%;
        }
        button:hover {
            background-color: #0056b3;
        }
        .form-row {
            display: flex;
            gap: 20px;
        }
        .form-row .form-group {
            flex: 1;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🏠 Predictor de Precios de Casas</h1>
        <p style="text-align: center; color: #666; margin-bottom: 30px;">
            Ingresa las características de la casa para obtener una predicción del precio
        </p>
        
        <form action="/predict" method="POST">
            <div class="form-row">
                <div class="form-group">
                    <label for="bedrooms">Número de Habitaciones:</label>
                    <input type="number" id="bedrooms" name="bedrooms" min="1" max="10" required>
                </div>
                <div class="form-group">
                    <label for="bathrooms">Número de Baños:</label>
                    <input type="number" id="bathrooms" name="bathrooms" min="0.5" max="10" step="0.5" required>
                </div>
            </div>
            
            <div class="form-row">
                <div class="form-group">
                    <label for="sqft_living">Área Habitable (sqft):</label>
                    <input type="number" id="sqft_living" name="sqft_living" min="100" max="20000" required>
                </div>
                <div class="form-group">
                    <label for="sqft_lot">Área del Lote (sqft):</label>
                    <input type="number" id="sqft_lot" name="sqft_lot" min="100" max="100000" required>
                </div>
            </div>
            
            <div class="form-row">
                <div class="form-group">
                    <label for="floors">Número de Pisos:</label>
                    <input type="number" id="floors" name="floors" min="1" max="5" required>
                </div>
                <div class="form-group">
                    <label for="waterfront">Vista al Agua:</label>
                    <select id="waterfront" name="waterfront" required>
                        <option value="0">No</option>
                        <option value="1">Sí</option>
                    </select>
                </div>
            </div>
            
            <div class="form-group">
                <label for="condition">Condición de la Casa:</label>
                <select id="condition" name="condition" required>
                    <option value="1">1 - Muy malo</option>
                    <option value="2">2 - Malo</option>
                    <option value="3" selected>3 - Regular</option>
                    <option value="4">4 - Bueno</option>
                    <option value="5">5 - Excelente</option>
                </select>
            </div>
            
            <button type="submit">🔮 Predecir Precio</button>
        </form>
    </div>
</body>
</html>
    """
    
    # Template de resultado
    result_html = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Resultado - Predictor de Precios</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #28a745;
            text-align: center;
            margin-bottom: 30px;
        }
        .prediction {
            background-color: #e8f5e8;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            margin-bottom: 30px;
        }
        .prediction h2 {
            color: #28a745;
            margin: 0;
            font-size: 2.5em;
        }
        .input-data {
            background-color: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        .input-data h3 {
            color: #333;
            margin-top: 0;
        }
        .data-row {
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid #eee;
        }
        .data-row:last-child {
            border-bottom: none;
        }
        .data-label {
            font-weight: bold;
            color: #555;
        }
        .data-value {
            color: #333;
        }
        .back-button {
            background-color: #007bff;
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 5px;
            font-size: 16px;
            cursor: pointer;
            text-decoration: none;
            display: inline-block;
            text-align: center;
        }
        .back-button:hover {
            background-color: #0056b3;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎯 Resultado de la Predicción</h1>
        
        <div class="prediction">
            <h2>${{ "{:,.2f}".format(prediction) }}</h2>
            <p>Precio estimado de la casa</p>
        </div>
        
        <div class="input-data">
            <h3>📋 Características Ingresadas:</h3>
            <div class="data-row">
                <span class="data-label">Habitaciones:</span>
                <span class="data-value">{{ input_data.bedrooms }}</span>
            </div>
            <div class="data-row">
                <span class="data-label">Baños:</span>
                <span class="data-value">{{ input_data.bathrooms }}</span>
            </div>
            <div class="data-row">
                <span class="data-label">Área Habitable:</span>
                <span class="data-value">{{ "{:,}".format(input_data.sqft_living) }} sqft</span>
            </div>
            <div class="data-row">
                <span class="data-label">Área del Lote:</span>
                <span class="data-value">{{ "{:,}".format(input_data.sqft_lot) }} sqft</span>
            </div>
            <div class="data-row">
                <span class="data-label">Pisos:</span>
                <span class="data-value">{{ input_data.floors }}</span>
            </div>
            <div class="data-row">
                <span class="data-label">Vista al Agua:</span>
                <span class="data-value">{{ input_data.waterfront }}</span>
            </div>
            <div class="data-row">
                <span class="data-label">Condición:</span>
                <span class="data-value">{{ input_data.condition }}</span>
            </div>
        </div>
        
        <div style="text-align: center;">
            <a href="/" class="back-button">🔄 Hacer Otra Predicción</a>
        </div>
    </div>
</body>
</html>
    """
    
    # Template de error
    error_html = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Error - Predictor de Precios</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #dc3545;
            text-align: center;
            margin-bottom: 30px;
        }
        .error-message {
            background-color: #f8d7da;
            color: #721c24;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        .back-button {
            background-color: #007bff;
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 5px;
            font-size: 16px;
            cursor: pointer;
            text-decoration: none;
            display: inline-block;
            text-align: center;
        }
        .back-button:hover {
            background-color: #0056b3;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>❌ Error en la Predicción</h1>
        
        <div class="error-message">
            <strong>Error:</strong> {{ error }}
        </div>
        
        <div style="text-align: center;">
            <a href="/" class="back-button">🔄 Intentar de Nuevo</a>
        </div>
    </div>
</body>
</html>
    """
    
    # Escribir los archivos
    with open('templates/index.html', 'w', encoding='utf-8') as f:
        f.write(index_html)
    
    with open('templates/result.html', 'w', encoding='utf-8') as f:
        f.write(result_html)
    
    with open('templates/error.html', 'w', encoding='utf-8') as f:
        f.write(error_html)
