# -*- coding: utf-8 -*-
"""
Created on Thu Oct 15 11:09:36 2026
Modified on Tue Nov 24 11:09:20 2026

@author: naomi
"""

import csv
import json
import os
import re
import threading
import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
from logger import guardar_deteccion_csv

# ==============================================================================
# RUTAS Y CONFIGURACIÓN DEL ROVER
# ==============================================================================
MODEL_PATH = r"C:\qwen-rover\model"
RUTA_CSV_ETIQUETAS = r"C:\qwen-rover\dataset_rocas\etiquetas\labels_V1.csv"
CARPETA_IMAGENES_REF = r"C:\qwen-rover\dataset_rocas\dataset_aumentado"
CARPETA_IMAGENES_ALT = r"C:\qwen-rover\dataset_rocas\imagenes_listas"

INDICE_CAMARA_USB = 1
MAX_THUMBNAIL_SIZE = 448
MAX_EJEMPLOS_FEW_SHOT = 2
# ==============================================================================

# Variables globales para comunicación asíncrona entre hilos
latest_detections = []
latest_inference_size = (448, 252)
is_processing = False
current_command = "Detecta todos los orificios de perforacion en la superficie"
lock = threading.Lock()


def load_model():
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.float16,
        local_files_only=True
    )

    return processor, model


def cargar_ejemplos_few_shot(ruta_csv, max_ejemplos=2):
    """Lee labels_V1.csv de MakeSense.ai y prepara ejemplos visuales escalados."""
    if not os.path.isfile(ruta_csv):
        print(f"[AVISO] No se encontró '{ruta_csv}'. Ejecutando sin ejemplos Few-Shot.")
        return []

    agrupado = {}
    with open(ruta_csv, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for fila in reader:
            if not fila or len(fila) < 6:
                continue
            if fila[1].strip().lower() in ("bbox_x", "x"):
                continue

            etiqueta = fila[0].strip()
            bx = float(fila[1])
            by = float(fila[2])
            bw = float(fila[3])
            bh = float(fila[4])
            img_nombre = fila[5].strip()

            img_w = float(fila[6]) if len(fila) > 6 and fila[6].strip() else 1280.0
            img_h = float(fila[7]) if len(fila) > 7 and fila[7].strip() else 720.0

            agrupado.setdefault(img_nombre, []).append({
                "label": etiqueta,
                "raw_box": (bx, by, bw, bh, img_w, img_h)
            })

    ejemplos = []
    for img_nombre, items in agrupado.items():
        ruta_img = os.path.join(CARPETA_IMAGENES_REF, img_nombre)
        if not os.path.isfile(ruta_img):
            ruta_img = os.path.join(CARPETA_IMAGENES_ALT, img_nombre)

        if os.path.isfile(ruta_img):
            pil_ref = Image.open(ruta_img).convert("RGB")
            pil_ref.thumbnail((MAX_THUMBNAIL_SIZE, MAX_THUMBNAIL_SIZE))
            inf_w, inf_h = pil_ref.size

            cajas_escaladas = []
            for item in items:
                bx, by, bw, bh, orig_w, orig_h = item["raw_box"]
                sx = inf_w / orig_w
                sy = inf_h / orig_h
                cajas_escaladas.append({
                    "label": item["label"],
                    "bbox_2d": [
                        int(round(bx * sx)),
                        int(round(by * sy)),
                        int(round((bx + bw) * sx)),
                        int(round((by + bh) * sy))
                    ]
                })

            ejemplos.append({
                "image": pil_ref,
                "json_respuesta": json.dumps(cajas_escaladas, ensure_ascii=False)
            })

            if len(ejemplos) >= max_ejemplos:
                break

    print(f"--> Dataset cargado: {len(ejemplos)} imágenes de referencia inyectadas en Qwen2.5-VL.")
    return ejemplos


def command_listener_thread():
    """Escucha órdenes en lenguaje natural en la terminal CMD sin congelar el video."""
    global current_command
    while True:
        try:
            nueva_orden = input("\n[OPERADOR ROVER] Escribe instruccion (Enter para enviar): ").strip()
            if nueva_orden:
                with lock:
                    current_command = nueva_orden
                print(f"--> Mision actualizada: '{nueva_orden}'")
        except EOFError:
            break


def detect_object(processor, model, image, comando, ejemplos_few_shot):
    messages = []

    # 1. Inyectar ejemplos reales del dataset de orificios (Few-Shot)
    for ej in ejemplos_few_shot:
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": ej["image"]},
                {
                    "type": "text",
                    "text": (
                        "Instrucción del operador: 'Detecta todos los orificios de perforacion en la superficie'. "
                        "Devuelve únicamente un arreglo JSON con 'label' y 'bbox_2d' en formato [x1,y1,x2,y2]. "
                        "No normalices las coordenadas."
                    ),
                },
            ],
        })
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": ej["json_respuesta"]}],
        })

    # 2. Agregar el fotograma en vivo de la cámara USB y el comando actual
    messages.append({
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {
                "type": "text",
                "text": (
                    f"Instrucción del operador: '{comando}'. "
                    "Basándote en los ejemplos anteriores de orificios de perforación, localiza únicamente lo que solicita la instrucción. "
                    "Devuelve únicamente un arreglo JSON. "
                    "Cada objeto debe contener 'label' y 'bbox_2d' con cuatro coordenadas en formato [x1,y1,x2,y2]. "
                    "No normalices las coordenadas. "
                    "El origen está en la esquina superior izquierda. "
                    "Si no hay objetivos claros que cumplan la orden, devuelve []."
                ),
            },
        ],
    })

    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    imagenes_entrada = [ej["image"] for ej in ejemplos_few_shot] + [image]

    inputs = processor(
        text=[prompt_text],
        images=imagenes_entrada,
        padding=True,
        return_tensors="pt",
    )

    inputs = inputs.to(model.get_input_embeddings().weight.device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
        )

    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
    )[0]

    try:
        match = re.search(r"\[.*\]", response, re.DOTALL)
        if not match:
            return []

        detections = json.loads(match.group(0))
        if not isinstance(detections, list):
            return []

        valid_detections = []
        for item in detections:
            bbox = item.get("bbox_2d")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            try:
                x1, y1, x2, y2 = map(float, bbox)
            except (TypeError, ValueError):
                continue

            if not all(0 <= value <= 1000 for value in (x1, y1, x2, y2)):
                continue

            if x1 >= x2 or y1 >= y2:
                continue

            valid_detections.append({
                "label": str(item.get("label", "orificio_perforacion")),
                "bbox_2d": [x1, y1, x2, y2],
            })

        return valid_detections

    except (ValueError, json.JSONDecodeError):
        return []


def run_inference_thread(processor, model, pil_image, frame_num, cam_size, comando, ejemplos_few_shot):
    """Ejecuta la detección en segundo plano y guarda coordenadas en metros en SQLite/CSV."""
    global latest_detections, latest_inference_size, is_processing
    try:
        inference_image = pil_image.copy()
        inference_image.thumbnail((MAX_THUMBNAIL_SIZE, MAX_THUMBNAIL_SIZE))
        inf_w, inf_h = inference_image.size
        w_cam, h_cam = cam_size

        detections = detect_object(processor, model, inference_image, comando, ejemplos_few_shot)

        for det in detections:
            x1, y1, x2, y2 = det["bbox_2d"]
            px1 = int(max(0, min(w_cam - 1, round(x1 * w_cam / inf_w))))
            py1 = int(max(0, min(h_cam - 1, round(y1 * h_cam / inf_h))))
            px2 = int(max(0, min(w_cam - 1, round(x2 * w_cam / inf_w))))
            py2 = int(max(0, min(h_cam - 1, round(y2 * h_cam / inf_h))))

            if px1 < px2 and py1 < py2:
                guardar_deteccion_csv(frame_num, det["label"], px1, py1, px2, py2, comando=comando)
                print(f"[DB/CSV] Frame {frame_num} | {det['label']} -> ({px1}, {py1}) a ({px2}, {py2})")

        with lock:
            latest_detections = detections
            latest_inference_size = (inf_w, inf_h)
    except Exception as e:
        print(f"[ERROR INFERENCIA] {e}")
    finally:
        is_processing = False


def draw_cv2_detections(frame, detections, inference_size, active_cmd):
    """Dibuja recuadros verdes, punto central rojo, mira óptica y HUD de comando."""
    h_frame, w_frame = frame.shape[:2]
    inf_w, inf_h = inference_size

    # Cruz central de referencia óptica (centro de la cámara a 0.70 m)
    cx_cam, cy_cam = w_frame // 2, h_frame // 2
    cv2.line(frame, (cx_cam - 15, cy_cam), (cx_cam + 15, cy_cam), (255, 255, 0), 1)
    cv2.line(frame, (cx_cam, cy_cam - 15), (cx_cam, cy_cam + 15), (255, 255, 0), 1)

    for det in detections:
        x1, y1, x2, y2 = det["bbox_2d"]

        px1 = int(max(0, min(w_frame - 1, round(x1 * w_frame / inf_w))))
        py1 = int(max(0, min(h_frame - 1, round(y1 * h_frame / inf_h))))
        px2 = int(max(0, min(w_frame - 1, round(x2 * w_frame / inf_w))))
        py2 = int(max(0, min(h_frame - 1, round(y2 * h_frame / inf_h))))

        if px1 >= px2 or py1 >= py2:
            continue

        label = det["label"]
        centro_x = int((px1 + px2) / 2)
        centro_y = int((py1 + py2) / 2)

        cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 0), 2)
        cv2.circle(frame, (centro_x, centro_y), 5, (0, 0, 255), -1)

        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        label_y1 = max(36, py1 - text_h - 8)
        cv2.rectangle(
            frame, (px1, label_y1), (px1 + text_w + 6, max(36 + text_h + 8, py1)), (0, 255, 0), -1
        )
        cv2.putText(
            frame,
            label,
            (px1 + 3, max(36 + text_h + 4, py1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    # Barra superior HUD con la instrucción activa en lenguaje natural
    cv2.rectangle(frame, (0, 0), (w_frame, 35), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"MISION: {active_cmd}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible.")

    processor, model = load_model()
    print("--> Modelo local cargado en VRAM.")

    ejemplos_few_shot = cargar_ejemplos_few_shot(RUTA_CSV_ETIQUETAS, max_ejemplos=MAX_EJEMPLOS_FEW_SHOT)

    print(f"--> Iniciando cámara USB (índice {INDICE_CAMARA_USB})...")
    cap = cv2.VideoCapture(INDICE_CAMARA_USB, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(
            f"No se pudo acceder a la cámara USB en índice {INDICE_CAMARA_USB}. Prueba cambiar a 0 o 2."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    threading.Thread(target=command_listener_thread, daemon=True).start()
    print("\n--- Presiona 'q' en la ventana de video para salir ---\n")

    global is_processing
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("No se pudo capturar imagen de la cámara.")
            break

        frame_count += 1
        h_cam, w_cam = frame.shape[:2]

        with lock:
            active_cmd = current_command
            current_detections = list(latest_detections)
            current_inf_size = latest_inference_size

        if not is_processing:
            is_processing = True
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            thread = threading.Thread(
                target=run_inference_thread,
                args=(processor, model, pil_image, frame_count, (w_cam, h_cam), active_cmd, ejemplos_few_shot),
                daemon=True,
            )
            thread.start()

        draw_cv2_detections(frame, current_detections, current_inf_size, active_cmd)
        cv2.imshow("Qwen2.5-VL Rover - Deteccion de Perforaciones", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
