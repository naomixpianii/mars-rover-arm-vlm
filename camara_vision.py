import cv2
import ollama

def describir_entorno():
    # Inicializar la cámara web (0 es la cámara predeterminada)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: No se pudo acceder a la cámara web.")
        return

    print("==================================================")
    print("      MÓDULO DE PERCEPCIÓN VISUAL - MARS ROVER    ")
    print("==================================================")
    print(" -> Presiona ESPACIO para capturar y describir la escena.")
    print(" -> Presiona 'q' para salir de la aplicación.")
    print("==================================================\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error al recibir el fotograma de la cámara.")
            break

        # Mostrar la transmisión en vivo de la cámara
        cv2.imshow("Camara Mars Rover - Vista Previa", frame)
        key = cv2.waitKey(1) & 0xFF

        # Salir con la tecla 'q'
        if key == ord('q'):
            print("\nCerrando módulo de visión...")
            break

        # Capturar e interpretar con la barra espaciadora (ASCII 32)
        elif key == 32:
            nombre_foto = "captura.jpg"
            cv2.imwrite(nombre_foto, frame)
            print(f"\n[+] Fotograma guardado como '{nombre_foto}'. Analizando escena con Gemma 4...")

            # Prompt enfocado estrictamente en PERCEPCIÓN VISUAL
            prompt_descripcion = """
            Observa atentamente la imagen capturada por la cámara del brazo robótico.
            Describe de forma clara, detallada y concisa:
            1. ¿Qué objetos o muestras principales ves en la escena?
            2. ¿En qué posición respecto a la imagen se encuentran (izquierda, derecha, centro, fondo, primer plano)?
            3. Características físicas visibles (color, forma, textura o estado general).

            Responde ÚNICAMENTE con la descripción del entorno visual. No incluyas comandos de movimiento, ángulos ni código.
            """

            try:
                # Enviar la imagen y el prompt a Ollama
                respuesta = ollama.chat(
                    model='gemma4',
                    messages=[{
                        'role': 'user',
                        'content': prompt_descripcion,
                        'images': [nombre_foto]
                    }]
                )
                
                print("\n" + "="*50)
                print("DESCRIPCIÓN DEL ENTORNO (GEMMA 4):")
                print("="*50)
                print(respuesta['message']['content'])
                print("="*50 + "\n")
                
            except Exception as e:
                print(f"\n[!] Error al comunicar con Ollama: {e}")

    # Liberar la cámara y cerrar las ventanas de OpenCV
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    describir_entorno()