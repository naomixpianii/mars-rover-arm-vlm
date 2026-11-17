# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 10:52:35 2026

@author: naomi
"""
import csv
import os
from datetime import datetime

CARPETA_ACTUAL = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_CSV = os.path.join(CARPETA_ACTUAL, "registro_detecciones.csv")

def guardar_deteccion_csv(frame_num, objeto, x1, y1, x2, y2):
    archivo_nuevo = not os.path.isfile(ARCHIVO_CSV)
    ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    centro_x = int((x1 + x2) / 2)
    centro_y = int((y1 + y2) / 2)

    with open(ARCHIVO_CSV, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if archivo_nuevo:
            writer.writerow([
                "Fecha_Hora", "Frame", "Objeto",
                "X1", "Y1", "X2", "Y2", "Centro_X", "Centro_Y"
            ])
        writer.writerow([
            ahora, frame_num, objeto,
            x1, y1, x2, y2, centro_x, centro_y
        ])
