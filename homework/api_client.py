"""
Cliente para consultar el servicio API de predicción de precios de casas.
"""

import requests
import json

class HousePriceAPIClient:
    """Cliente para interactuar con la API de predicción de precios de casas."""
    
    def __init__(self, base_url="http://localhost:5000"):
        """
        Inicializa el cliente API.
        
        Args:
            base_url (str): URL base del servidor API
        """
        self.base_url = base_url
        self.predict_url = f"{base_url}/predict"
        self.health_url = f"{base_url}/health"
    
    def health_check(self):
        """
        Verifica el estado del servidor API.
        
        Returns:
            dict: Respuesta del servidor con el estado
        """
        try:
            response = requests.get(self.health_url)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": f"Error conectando al servidor: {str(e)}"}
    
    def predict_price(self, bedrooms, bathrooms, sqft_living, sqft_lot, 
                     floors, waterfront, condition):
        """
        Predice el precio de una casa usando la API.
        
        Args:
            bedrooms (int): Número de habitaciones
            bathrooms (float): Número de baños
            sqft_living (int): Pies cuadrados de área habitable
            sqft_lot (int): Pies cuadrados del lote
            floors (int): Número de pisos
            waterfront (int): Si tiene vista al agua (0 o 1)
            condition (int): Condición de la casa (1-5)
        
        Returns:
            dict: Respuesta de la API con la predicción
        """
        
        # Preparar los datos
        data = {
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft_living": sqft_living,
            "sqft_lot": sqft_lot,
            "floors": floors,
            "waterfront": waterfront,
            "condition": condition
        }
        
        try:
            # Hacer la petición POST
            response = requests.post(
                self.predict_url,
                json=data,
                headers={'Content-Type': 'application/json'}
            )
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            return {"error": f"Error en la petición: {str(e)}"}

def main():
    """Función principal para demostrar el uso del cliente API."""
    
    # Crear el cliente
    client = HousePriceAPIClient()
    
    # Verificar el estado del servidor
    print("Verificando estado del servidor...")
    health = client.health_check()
    print(f"Estado del servidor: {health}")
    
    if "error" in health:
        print("No se puede conectar al servidor. Asegúrate de que api_server.py esté ejecutándose.")
        return
    
    # Ejemplos de predicciones
    examples = [
        {
            "name": "Casa pequeña",
            "bedrooms": 2,
            "bathrooms": 1,
            "sqft_living": 1000,
            "sqft_lot": 4000,
            "floors": 1,
            "waterfront": 0,
            "condition": 3
        },
        {
            "name": "Casa mediana",
            "bedrooms": 3,
            "bathrooms": 2,
            "sqft_living": 1500,
            "sqft_lot": 5000,
            "floors": 1,
            "waterfront": 0,
            "condition": 4
        },
        {
            "name": "Casa grande con vista al agua",
            "bedrooms": 4,
            "bathrooms": 3,
            "sqft_living": 2500,
            "sqft_lot": 8000,
            "floors": 2,
            "waterfront": 1,
            "condition": 5
        }
    ]
    
    print("\n--- Ejemplos de predicciones ---")
    
    for example in examples:
        print(f"\n{example['name']}:")
        print(f"Características: {example['bedrooms']} hab, {example['bathrooms']} baños, "
              f"{example['sqft_living']} sqft, {example['sqft_lot']} sqft lote, "
              f"{example['floors']} pisos, waterfront: {example['waterfront']}, "
              f"condición: {example['condition']}")
        
        # Hacer la predicción
        result = client.predict_price(
            example['bedrooms'],
            example['bathrooms'],
            example['sqft_living'],
            example['sqft_lot'],
            example['floors'],
            example['waterfront'],
            example['condition']
        )
        
        if "error" in result:
            print(f"Error: {result['error']}")
        else:
            predicted_price = result['predicted_price']
            print(f"Precio predicho: ${predicted_price:,.2f}")

if __name__ == "__main__":
    main()
