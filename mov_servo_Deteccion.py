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

# --- CONFIGURACIÓN DE PUERTO SERIE (VERSIÓN ESTABLE) ---
PUERTO_COM = 'COM7'  # Cambia por tu puerto real
BAUD_RATE = 115200

try:
    # Abrir puerto de forma estándar sin manipular DTR/RTS manualmente
    arduino = serial.Serial(PUERTO_COM, BAUD_RATE, timeout=1)
    time.sleep(3)  # Espera esencial de 3 segundos para sincronizar la ESP32
    print(f"[+] Conectado exitosamente al ESP32 en {PUERTO_COM}")
except Exception as e:
    print(f"[!] No se pudo conectar al ESP32 en {PUERTO_COM}: {e}")
    arduino = None

def controlar_servo(comando):
    if arduino and arduino.is_open:
        try:
            if comando == "ROSA":
                arduino.write(b'1') # Envía '1' como byte directo
            else:
                arduino.write(b'0') # Envía '0' como byte directo
            
            arduino.flush()
            print(f"[SERVO] Comando enviado al microcontrolador: {comando}")
        except Exception as e:
            print(f"[!] Error enviando por Serial: {e}")

def detectar_y_mover():
    carpeta = "capturas"
    if not os.path.exists(carpeta):
        os.makedirs(carpeta)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: No se pudo acceder a la cámara.")
        return

    print("\n-----------------------------------------------------")
    print("   Detección de color Rosa & Control de Servo ESP32")
    print(" -> Presiona ESPACIO para tomar foto y evaluar.")
    print(" -> Presiona 'q' para salir.")
    print("-----------------------------------------------------\n")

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

            prompt = (
                "Is there a pink, magenta, or rose-colored object or fabric present in this image? "
                "Answer strictly with 'YES' or 'NO'."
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
                print(f"--- Respuesta de LLaVA: {texto_respuesta} ---")

                # Evaluación de respuesta y activación continua del servo
                if "YES" in texto_respuesta:
                    print("[!] Objeto rosa detectado. Enviando orden ROSA (180°)...")
                    controlar_servo("ROSA")
                else:
                    print("[-] No se detectó color rosa. Enviando orden NEUTRO (90°)...")
                    controlar_servo("NEUTRO")

            except Exception as e:
                print(f"\n[!] Error en el análisis con LLaVA: {e}")

    # Liberar recursos al cerrar
    cap.release()
    cv2.destroyAllWindows()
    if arduino and arduino.is_open:
        arduino.close()
        print("[+] Puerto serie cerrado correctamente.")

if __name__ == "__main__":
    detectar_y_mover()
