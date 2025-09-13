"""
Taller 2: Despliegue de Modelos de Machine Learning
==================================================

Este script integra todas las funcionalidades del taller:
1. Entrenamiento del modelo
2. Pruebas del modelo
3. Demostración de la API
4. Demostración de la aplicación web

Autor: [Tu nombre]
Fecha: [Fecha actual]
"""

import os
import sys
import time
import subprocess
import threading
from train_model import train_model, predict_price
from api_client import HousePriceAPIClient

def print_header(title):
    """Imprime un encabezado formateado."""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def print_section(title):
    """Imprime un título de sección."""
    print(f"\n--- {title} ---")

def test_model_training():
    """Prueba el entrenamiento del modelo."""
    print_section("1. Entrenamiento del Modelo")
    
    try:
        print("Entrenando modelo de predicción de precios...")
        model, X_test, y_test = train_model()
        print("✅ Modelo entrenado exitosamente!")
        
        # Verificar que el archivo del modelo existe
        if os.path.exists("house_predictor.pkl"):
            print("✅ Archivo del modelo guardado correctamente")
        else:
            print("❌ Error: Archivo del modelo no encontrado")
            return False
            
        return True
        
    except Exception as e:
        print(f"❌ Error entrenando el modelo: {e}")
        return False

def test_direct_predictions():
    """Prueba las predicciones directas del modelo."""
    print_section("2. Pruebas de Predicción Directa")
    
    # Casos de prueba
    test_cases = [
        {
            "name": "Casa pequeña básica",
            "params": (2, 1, 1000, 4000, 1, 0, 3)
        },
        {
            "name": "Casa mediana estándar", 
            "params": (3, 2, 1500, 5000, 1, 0, 4)
        },
        {
            "name": "Casa grande con vista al agua",
            "params": (4, 3, 2500, 8000, 2, 1, 5)
        },
        {
            "name": "Casa de lujo",
            "params": (5, 4, 3500, 12000, 3, 1, 5)
        }
    ]
    
    for case in test_cases:
        try:
            print(f"\n{case['name']}:")
            bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront, condition = case['params']
            
            print(f"  Características: {bedrooms} hab, {bathrooms} baños, "
                  f"{sqft_living} sqft, {sqft_lot} sqft lote, "
                  f"{floors} pisos, waterfront: {waterfront}, condición: {condition}")
            
            prediction = predict_price(bedrooms, bathrooms, sqft_living, 
                                     sqft_lot, floors, waterfront, condition)
            
            print(f"  💰 Precio predicho: ${prediction:,.2f}")
            
        except Exception as e:
            print(f"  ❌ Error en predicción: {e}")
            return False
    
    print("\n✅ Todas las predicciones directas funcionaron correctamente!")
    return True

def start_api_server():
    """Inicia el servidor API en un hilo separado."""
    def run_server():
        try:
            from api_server import app
            app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)
        except Exception as e:
            print(f"Error iniciando servidor API: {e}")
    
    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()
    
    # Esperar un poco para que el servidor se inicie
    time.sleep(3)
    return server_thread

def test_api_client():
    """Prueba el cliente API."""
    print_section("3. Pruebas del Cliente API")
    
    # Iniciar el servidor API
    print("Iniciando servidor API...")
    server_thread = start_api_server()
    
    # Esperar un poco más para asegurar que el servidor esté listo
    time.sleep(2)
    
    try:
        # Crear el cliente
        client = HousePriceAPIClient()
        
        # Verificar estado del servidor
        print("Verificando estado del servidor...")
        health = client.health_check()
        
        if "error" in health:
            print(f"❌ Error conectando al servidor: {health['error']}")
            return False
        
        print("✅ Servidor API funcionando correctamente")
        
        # Pruebas de predicción via API
        test_cases = [
            {
                "name": "Casa económica",
                "bedrooms": 2, "bathrooms": 1, "sqft_living": 1200,
                "sqft_lot": 5000, "floors": 1, "waterfront": 0, "condition": 3
            },
            {
                "name": "Casa premium",
                "bedrooms": 4, "bathrooms": 3, "sqft_living": 2800,
                "sqft_lot": 10000, "floors": 2, "waterfront": 1, "condition": 5
            }
        ]
        
        for case in test_cases:
            print(f"\n{case['name']}:")
            result = client.predict_price(
                case['bedrooms'], case['bathrooms'], case['sqft_living'],
                case['sqft_lot'], case['floors'], case['waterfront'], case['condition']
            )
            
            if "error" in result:
                print(f"  ❌ Error: {result['error']}")
                return False
            else:
                price = result['predicted_price']
                print(f"  💰 Precio predicho via API: ${price:,.2f}")
        
        print("\n✅ Cliente API funcionando correctamente!")
        return True
        
    except Exception as e:
        print(f"❌ Error en pruebas de API: {e}")
        return False

def demonstrate_curl_example():
    """Demuestra el uso del modelo con curl."""
    print_section("4. Ejemplo con cURL")
    
    print("Para probar la API con cURL, usa el siguiente comando:")
    print("\ncurl -X POST http://localhost:5000/predict \\")
    print("  -H \"Content-Type: application/json\" \\")
    print("  -d '{")
    print("    \"bedrooms\": 3,")
    print("    \"bathrooms\": 2,")
    print("    \"sqft_living\": 1500,")
    print("    \"sqft_lot\": 5000,")
    print("    \"floors\": 1,")
    print("    \"waterfront\": 0,")
    print("    \"condition\": 4")
    print("  }'")
    
    print("\n📝 Nota: Asegúrate de que el servidor API esté ejecutándose")
    print("   ejecutando: python api_server.py")

def run_all_tests():
    """Ejecuta todas las pruebas del taller."""
    print_header("TALLER 2: DESPLIEGUE DE MODELOS DE ML")
    print("Este script demuestra todas las funcionalidades implementadas")
    
    success_count = 0
    total_tests = 3
    
    # Test 1: Entrenamiento del modelo
    if test_model_training():
        success_count += 1
    
    # Test 2: Predicciones directas
    if test_direct_predictions():
        success_count += 1
    
    # Test 3: Cliente API
    if test_api_client():
        success_count += 1
    
    # Demostración de cURL
    demonstrate_curl_example()
    
    # Resumen final
    print_header("RESUMEN DE PRUEBAS")
    print(f"Pruebas exitosas: {success_count}/{total_tests}")
    
    if success_count == total_tests:
        print("🎉 ¡Todas las pruebas pasaron exitosamente!")
        print("\n📋 Archivos creados:")
        print("  ✅ homework/train_model.py - Entrenamiento del modelo")
        print("  ✅ homework/api_server.py - Servidor API")
        print("  ✅ homework/api_client.py - Cliente API")
        print("  ✅ homework/web_app.py - Aplicación web Flask")
        print("  ✅ homework/house_predictor.pkl - Modelo entrenado")
        
        print("\n🚀 Para usar la aplicación web:")
        print("   python web_app.py")
        print("   Luego visita: http://localhost:5001")
        
        print("\n🌐 Para usar la API:")
        print("   python api_server.py")
        print("   Luego usa el cliente: python api_client.py")
        
    else:
        print("❌ Algunas pruebas fallaron. Revisa los errores arriba.")
    
    return success_count == total_tests

if __name__ == "__main__":
    try:
        # Cambiar al directorio homework si no estamos ahí
        if not os.path.exists("train_model.py"):
            if os.path.exists("homework"):
                os.chdir("homework")
            else:
                print("❌ Error: No se encontró el directorio homework")
                sys.exit(1)
        
        # Ejecutar todas las pruebas
        success = run_all_tests()
        
        if success:
            print("\n✨ ¡Taller completado exitosamente!")
        else:
            print("\n⚠️  Taller completado con algunos errores")
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Ejecución interrumpida por el usuario")
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")
        sys.exit(1)
