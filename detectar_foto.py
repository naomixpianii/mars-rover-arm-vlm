# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 10:28:18 2026

@author: naomi
"""

import json
import re
import torch

from PIL import Image, ImageDraw, ImageFont
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    BitsAndBytesConfig,
)

# Rutas de los archivos
MODEL_PATH = r"C:\qwen-rover\model"
IMAGE_PATH = r"C:\qwen-rover\model\prueba.jpg.png"
OUTPUT_PATH = r"C:\qwen-rover\resultado_deteccion.jpg"


def load_model():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "VRAM libre:",
        round(torch.cuda.mem_get_info(0)[0] / 1024**3, 2),
        "GB",
    )

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        quantization_config=quant_config,
        torch_dtype=torch.float16,
        device_map="auto",
        max_memory={0: "7GiB", "cpu": "14GiB"},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )

    model.eval()
    print("Modelo cargado correctamente.")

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
                        "Localiza la botella de agua en la imagen. "
                        "Devuelve únicamente un arreglo JSON. "
                        "Cada objeto debe contener label y bbox_2d. "
                        "bbox_2d debe tener cuatro coordenadas "
                        "Devuelve las coordenadas bbox_2d en píxeles de la "
                        "imagen que recibes, con formato [x1,y1,x2,y2]. "
                        "No normalices las coordenadas. "
                        "El origen está en la esquina superior izquierda. "
                        "x1,y1 es la esquina superior izquierda de la caja "
                        "y x2,y2 la esquina inferior derecha. "
                        "La caja debe abarcar toda la botella, "
                        "incluyendo tapa y base, sin incluir la mesa. "
                        "Si no aparece una botella, devuelve []."
                    ),
                },
            ],
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[prompt],
        images=[image],
        padding=True,
        return_tensors="pt",
    )

    inputs = inputs.to(model.get_input_embeddings().weight.device)

    print("Ejecutando inferencia...")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
        )

    new_tokens = output[:, inputs["input_ids"].shape[1] :]

    response = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
    )[0]

    print("\nRespuesta original del modelo:\n", response)

    try:
        match = re.search(r"\[.*\]", response, re.DOTALL)

        if not match:
            raise ValueError("No se encontró un arreglo JSON.")

        detections = json.loads(match.group(0))

        if not isinstance(detections, list):
            raise ValueError("La respuesta no es una lista.")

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

    except (ValueError, json.JSONDecodeError) as error:
        print("No se pudo interpretar el JSON:", error)
        return []


def draw_detections(image, detections, inference_size):
    result = image.copy()
    draw = ImageDraw.Draw(result)

    width, height = result.size
    inference_width, inference_height = inference_size

    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default()

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_2d"]

        px1 = round(x1 * width / inference_width)
        py1 = round(y1 * height / inference_height)
        px2 = round(x2 * width / inference_width)
        py2 = round(y2 * height / inference_height)

        px1 = max(0, min(width - 1, px1))
        px2 = max(0, min(width - 1, px2))
        py1 = max(0, min(height - 1, py1))
        py2 = max(0, min(height - 1, py2))

        if px1 >= px2 or py1 >= py2:
            continue

        label = detection["label"]

        draw.rectangle(
            (px1, py1, px2, py2),
            outline="lime",
            width=max(3, width // 250),
        )

        text_box = draw.textbbox((px1, py1), label, font=font)
        text_height = text_box[3] - text_box[1]
        label_y = max(0, py1 - text_height - 8)

        draw.rectangle(
            (px1, label_y, text_box[2] + 8, py1),
            fill="lime",
        )

        draw.text(
            (px1 + 4, label_y),
            label,
            fill="black",
            font=font,
        )

    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible.")

    image = Image.open(IMAGE_PATH).convert("RGB")
    print("Resolución original:", image.size)

    inference_image = image.copy()
    inference_image.thumbnail((448, 448))

    processor, model = load_model()

    detections = detect_object(
        processor,
        model,
        inference_image,
    )

    print("\nDetecciones válidas:")
    print(json.dumps(detections, ensure_ascii=False, indent=2))

    result = draw_detections(
        image,
        detections,
        inference_image.size,
    )
    result.save(OUTPUT_PATH, quality=95)

    print("\nImagen guardada en:")
    print(OUTPUT_PATH)

    print(
        "\nVRAM utilizada:",
        round(torch.cuda.memory_allocated(0) / 1024**3, 2),
        "GB",
    )


if __name__ == "__main__":
    main()
