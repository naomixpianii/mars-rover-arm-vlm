from google import genai
from google.genai import types
from PIL import Image

# 1. Configurar cliente
API_KEY = "AQ.Ab8RN6I52Tf-Gt_hqqIv7lN1KS-lMMHJT-yIq2ZM2EoIzFPkuQ"  
client = genai.Client(api_key=API_KEY)

# 2. Cargar y optimizar la imagen
ruta_imagen = "escritorio.jpeg"
imagen = Image.open(ruta_imagen)
imagen.thumbnail((1024, 1024))

# 3. Prompt de visión para bounding box
prompt = """
Analiza esta imagen y localiza la pluma (o el objeto principal sobre la mesa).
Devuélveme el objeto detectado y su 'bounding box' (caja delimitadora) 
en un formato JSON estricto con la siguiente estructura:

{
  "objeto": "nombre_del_objeto",
  "box_2d": [ymin, xmin, ymax, xmax]
}

Nota: Los valores de box_2d deben estar normalizados de 0 a 1000.
"""

print("Enviando imagen a Gemini...")

try:
    # 4. Hacer la petición con la versión correcta del modelo y sin advertencias AFC
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
    )

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=[imagen, prompt],
        config=config
    )

    # 5. Imprimir la respuesta
    print("\n--- Respuesta de la IA ---")
    print(response.text)

except Exception as e:
    print(f"\nOcurrió un error en la llamada: {e}")
    
