# -*- coding: utf-8 -*-
"""
Created on Thu Sep 17 13:14:49 2026

@author: naomi
"""

import cv2
import ollama

def tomar_y_analizar():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara.")
        return

    print("==================================================")
    print(" Presiona ESPACIO para tomar foto y analizar.")
    print(" Presiona 'q' para salir.")
    print("==================================================\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mostrar video en vivo
        cv2.imshow("Camara Mars Rover - Presiona ESPACIO", frame)
        key = cv2.waitKey(1) & 0xFF

        # Presionar 'q' para salir
        if key == ord('q'):
            break

        # Presionar ESPACIO para capturar
        elif key == 32:  # 32 es el código ASCII de la barra espaciadora
            # Guardar la imagen localmente
            nombre_foto = "captura.jpg"
            cv2.imwrite(nombre_foto, frame)
            print(f"\n[+] Foto guardada como '{nombre_foto}'. Enviando a Ollama...")

            try:
                # Enviar la foto guardada al modelo multimodal de Ollama
                # Nota: gemma2 es solo texto. Si usas llava o llama3.2-vision responderá sobre la imagen.
                respuesta = ollama.chat(
                    model='gemma4',
                    messages=[{
                        'role': 'user',
                        'content': 'Detecté una muestra frente al brazo robótico. Dime qué instrucciones debo dar para tomarla.',
                        'images': [nombre_foto]
                    }]
                )
                print(f"\nRespuesta del modelo:\n{respuesta['message']['content']}\n")
            except Exception as e:
                print(f"\nError al comunicar con Ollama: {e}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    tomar_y_analizar()