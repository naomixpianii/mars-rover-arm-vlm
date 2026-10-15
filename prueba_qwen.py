
import torch
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    BitsAndBytesConfig,
)
from PIL import Image

MODEL_PATH = r"C:\qwen-rover\model"
IMAGE_PATH = r"C:\qwen-rover\model\prueba.jpg.png"

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM libre antes de cargar:",
          round(torch.cuda.mem_get_info(0)[0] / 1024**3, 2), "GB")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print("Cargando procesador...")
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
    )

    print("Cargando modelo en 4 bits...")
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
    print("Modelo cargado.")

    image = Image.open(IMAGE_PATH).convert("RGB")
    image.thumbnail((448, 448))

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {
                "type": "text",
                "text": (
			"Localiza la botella de agua en la imagen. "
    			"Devuelve únicamente un arreglo JSON con un objeto "
 			"que contenga la etiqueta y su caja delimitadora. "
    			"Usa este formato: "
    			'[{"label":"botella de agua",'
    			'"bbox_2d":[x1,y1,x2,y2]}]. '
    			"Las coordenadas deben estar normalizadas de 0 a 1000, "
    			"con el formato [x1,y1,x2,y2], donde (x1,y1) es "
    			"la esquina superior izquierda y (x2,y2) la inferior derecha. "
    			"Si no encuentras la botella, devuelve []."
                ),
            },
        ],
    }]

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

    device = model.get_input_embeddings().weight.device
    inputs = inputs.to(device)

    print("Ejecutando inferencia...")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
        )

    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    answer = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
    )[0]

    print("\nRespuesta del modelo:\n", answer)
    print("\nVRAM utilizada:",
          round(torch.cuda.memory_allocated(0) / 1024**3, 2), "GB")

if __name__ == "__main__":
    main()
