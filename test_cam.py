# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 09:43:50 2026

@author: naomi
"""

import cv2

print("Intentando abrir cámara...")
# cv2.CAP_DSHOW fuerza el backend de DirectShow en Windows para evitar bloqueos
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: No se pudo acceder a la cámara (Índice 0).")
else:
    print("¡Cámara detectada! Presiona 'q' en la ventana para salir.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error al leer fotograma.")
            break
        cv2.imshow("Prueba Camara Rover", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Prueba finalizada.") 
