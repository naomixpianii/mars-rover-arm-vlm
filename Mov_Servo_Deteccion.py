# -*- Movimiento Servo detección color rosa -*-
"""
Created on Tue Sep 29 11:12:04 2026

@author: naomi
"""

import cv2
import ollama
import os
import serial
import time
from datetime import datetime

PUERTO_COM = 'COM7'  
BAUD_RATE = 9600

try:
    arduino = serial.Serial(PUERTO_COM, BAUD_RATE, timeout=1)
    time.sleep(3)  
    print(f"[+] Conectado exitosamente al Arduino en {PUERTO_COM}")
except Exception as e:
    print(f"[!] No se pudo conectar al Arduino en {PUERTO_COM}: {e}")
    arduino = None

def controlar_servo(comando):
    if arduino and arduino.is_open:
        arduino.write(f"{comando}\n".encode('utf-8'))
        print(f"[SERVO] Comando enviado al microcontrolador: {comando}")

def detectar_y_mover():
    carpeta = "capturas"
    if not os.path.exists(carpeta):
        os.makedirs(carpeta)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: No se pudo acceder a la cámara.")
        return

    print("   Deteccion color Rosa  cotrol de servo  \n")
    print(" -> Presiona ESPACIO para tomar foto y evaluar.")
    print(" -> Presiona 'q' para salir.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Camara - Presiona ESPACIO", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == 32:  # BARRA ESPACIADORA
            ahora = datetime.now()
            nombre_foto = ahora.strftime("foto_%Y%m%d_%H%M%S.jpg")
            ruta_foto = os.path.join(carpeta, nombre_foto)

            cv2.imwrite(ruta_foto, frame)
            print(f"\n[+] Foto guardada en: {ruta_foto}")
            print("Analizando imagen con LLaVA...")

            # Prompt enfocado en detección de color / objeto específico
            prompt = (
                "¿Hay algún objeto de color rosa claramente visible en la imagen?\n"
                "Responde únicamente con 'SI' o 'NO'."
            )

            try:
                respuesta = ollama.chat(
                    model='llava',
                    messages=[{
                        'role': 'user',
                        'content': prompt,
                        'images': [ruta_foto]
                    }],
                    options={
                        'temperature': 0.1,
                        'top_p': 0.3
                    }
                )
                
                texto_respuesta = respuesta['message']['content'].strip().upper()
                print(f"\n--- Respuesta: {texto_respuesta} ---")

                # activacion servo
                if "SÍ" in texto_respuesta or "SI" in texto_respuesta:
                    print("[!] Objeto rosa detectado. Moviendo servo +90°...")
                    controlar_servo("ROSA")
                else:
                    print("[-] No se detectó color rosa. Regresando a neutro...")
                    controlar_servo("NEUTRO")


            except Exception as e:
                print(f"\n[!] Error en el análisis: {e}")

    cap.release()
    cv2.destroyAllWindows()
    if arduino and arduino.is_open:
        arduino.close()

if __name__ == "__main__":
    detectar_y_mover()
