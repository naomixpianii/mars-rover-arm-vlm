import ollama

def charlar_con_gemma():
    print("==================================================")
    print("  ¡Asistente Gemma Activo en Ubuntu!")
    print("==================================================\n")
    
    historial = [
        {"role": "system", "content": "Eres un tutor de robótica amigable. Respondes de forma clara y breve."}
    ]
    
    while True:
        entrada = input("\nTú: ")
        if entrada.lower() in ["salir", "exit"]:
            print("\n¡Hasta luego!")
            break
            
        historial.append({"role": "user", "content": entrada})
        
        try:
            respuesta = ollama.chat(model='gemma2', messages=historial)
            texto = respuesta['message']['content']
            print(f"\nGemma: {texto}")
            historial.append({"role": "assistant", "content": texto})
        except Exception as e:
            print(f"\nError de comunicación con Ollama: {e}")

if __name__ == "__main__":
    charlar_con_gemma()