import ollama

def charlar_con_gemma_w():
    print("==================================================")
    print("  ¡Asistente Gemma Activo! (Escribe 'salir' para terminar)")
    print("==================================================\n")
    
    # Mantendremos un historial simple de conversación
    historial = [
    {"role": "system", "content": "Responde de forma clara y directa."}
    ]
    
    while True:
        # 1. Leer lo que escribes en la consola de Spyder
        entrada_usuario = input("\nTú: ")
        
        # Opción para salir del bucle
        if entrada_usuario.lower() in ["salir", "exit", "quit"]:
            print("\n¡Hasta luego! Éxito en tu práctica.")
            break
            
        # Añadir tu mensaje al historial
        historial.append({"role": "user", "content": entrada_usuario})
        
        try:
            # 2. Enviar a Gemma local
            respuesta = ollama.chat(model='gemma4', messages=historial)
            
            # 3. Extraer e imprimir la respuesta
            texto_respuesta = respuesta['message']['content']
            print(f"\nGemma: {texto_respuesta}")
            
            # Guardar la respuesta de la IA en el historial para mantener el contexto
            historial.append({"role": "assistant", "content": texto_respuesta})
            
        except Exception as e:
            print(f"\nOcurrió un error (¿Asegúrate de que Ollama está corriendo?): {e}")

# Ejecutar la función
if __name__ == "__main__":
    charlar_con_gemma_w()