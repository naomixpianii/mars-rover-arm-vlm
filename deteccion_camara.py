# -*- coding: utf-8 -*-
"""
Created on Thu Oct 15 11:09:36 2026

@author: naomi
"""

import json
import re
import cv2
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
import threading
from PIL import Image
from logger import guardar_deteccion_csv


MODEL_PATH = r"C:\qwen-rover\model"

# Variables globales para comunicación asíncrona entre hilos
latest_detections = []
latest_inference_size = (448, 448)
is_processing = False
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


def detect_object(processor, model, image):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": (
                        "Detecta los objetos principales en la imagen (como botellas de agua, tazas, celulares, etc.). "
                        "Devuelve únicamente un arreglo JSON. "
                        "Cada objeto debe contener label y bbox_2d. "
                        "bbox_2d debe tener cuatro coordenadas en formato [x1,y1,x2,y2]. "
                        "No normalices las coordenadas. "
                        "El origen está en la esquina superior izquierda. "
                        "x1,y1 es la esquina superior izquierda de la caja y x2,y2 la esquina inferior derecha. "
                        "Si no hay objetos claros, devuelve []."
                    ),
                },
            ],
        }
    ]

    # Indispensable para que Qwen2.5-VL vincule la imagen con el texto
    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        text=[prompt_text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )

    inputs = inputs.to(model.get_input_embeddings().weight.device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=150,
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
                "label": str(item.get("label", "objeto")),
                "bbox_2d": [x1, y1, x2, y2],
            })

        return valid_detections

    except (ValueError, json.JSONDecodeError):
        return []


def run_inference_thread(processor, model, pil_image, frame_num, cam_size):
    """Ejecuta la detección en segundo plano y guarda en CSV sin bloquear el video."""
    global latest_detections, latest_inference_size, is_processing
    try:
        inference_image = pil_image.copy()
        inference_image.thumbnail((448, 448))
        inf_w, inf_h = inference_image.size
        w_cam, h_cam = cam_size

        detections = detect_object(processor, model, inference_image)

        # Guardar cada detección escalada a la resolución real de la cámara en el CSV
        for det in detections:
            x1, y1, x2, y2 = det["bbox_2d"]
            px1 = int(max(0, min(w_cam - 1, round(x1 * w_cam / inf_w))))
            py1 = int(max(0, min(h_cam - 1, round(y1 * h_cam / inf_h))))
            px2 = int(max(0, min(w_cam - 1, round(x2 * w_cam / inf_w))))
            py2 = int(max(0, min(h_cam - 1, round(y2 * h_cam / inf_h))))

            if px1 < px2 and py1 < py2:
                guardar_deteccion_csv(frame_num, det["label"], px1, py1, px2, py2)
                print(f"[CSV] Frame {frame_num} | {det['label']} -> ({px1}, {py1}) a ({px2}, {py2})")

        with lock:
            latest_detections = detections
            latest_inference_size = (inf_w, inf_h)
    finally:
        is_processing = False


def draw_cv2_detections(frame, detections, inference_size):
    """Dibuja los recuadros verdes y el punto central rojo sobre el frame de OpenCV."""
    h_frame, w_frame = frame.shape[:2]
    inf_w, inf_h = inference_size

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

        # Rectángulo verde y punto central rojo
        cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 0), 2)
        cv2.circle(frame, (centro_x, centro_y), 4, (0, 0, 255), -1)

        # Fondo verde y etiqueta en negro
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        label_y1 = max(0, py1 - text_h - 8)
        cv2.rectangle(
            frame, (px1, label_y1), (px1 + text_w + 6, py1), (0, 255, 0), -1
        )
        cv2.putText(
            frame,
            label,
            (px1 + 3, py1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible.")

    processor, model = load_model()
    print("--> Modelo cargado en VRAM. Iniciando cámara...")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(
            "No se pudo acceder a la cámara web. Verifica el índice o los permisos."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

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

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        # Lanza la inferencia en segundo plano si el hilo anterior ya terminó
        if not is_processing:
            is_processing = True
            thread = threading.Thread(
                target=run_inference_thread,
                args=(processor, model, pil_image, frame_count, (w_cam, h_cam)),
                daemon=True,
            )
            thread.start()

        with lock:
            current_detections = list(latest_detections)
            current_inf_size = latest_inference_size

        draw_cv2_detections(frame, current_detections, current_inf_size)
        cv2.imshow("Qwen2.5-VL - Deteccion en Tiempo Real", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
