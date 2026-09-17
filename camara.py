import cv2

# El valor 0 selecciona la cámara integrada o la primera cámara USB
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No se puede acceder a la cámara web.")
else:
    print("Cámara detectada con éxito. Presiona 'q' en la ventana de video para salir.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error al recibir el fotograma.")
            break
        
        # Mostrar el fotograma en pantalla
        cv2.imshow('Prueba Vision - Mars Rover', frame)
        
        # Presiona 'q' para cerrar la ventana
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()