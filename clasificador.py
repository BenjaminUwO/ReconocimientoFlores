import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
import pathlib

def entrenar_modelo():
    print("--- 1. Descargando y preparando el dataset ---")
    dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
    data_dir = tf.keras.utils.get_file('flower_photos', origin=dataset_url, untar=True)
    data_dir = pathlib.Path(data_dir)

    # Configuración de parámetros básicos
    batch_size = 32
    img_height = 180
    img_width = 180

    # División de datos (80% entrenamiento, 20% validación)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=0.2, subset="training", seed=123,
        image_size=(img_height, img_width), batch_size=batch_size)

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=0.2, subset="validation", seed=123,
        image_size=(img_height, img_width), batch_size=batch_size)

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"Clases detectadas: {class_names}")

    print("\n--- 2. Construyendo la Red Neuronal Convolucional (CNN) ---")
    model = models.Sequential([
        # Normalización de los píxeles (de 0-255 a 0-1)
        layers.Rescaling(1./255, input_shape=(img_height, img_width, 3)),
        
        # Capas de extracción de características (Convoluciones y MaxPooling)
        layers.Conv2D(16, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        
        # Capas densas de clasificación
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes)
    ])

    # Compilación del modelo
    model.compile(optimizer='adam',
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])

    model.summary()

    print("\n--- 3. Iniciando el entrenamiento ---")
    epochs = 10
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs
    )
    
    print("\n--- 4. Guardando el modelo entrenado ---")
    # Guardamos el modelo (este archivo se ignorará en Git gracias al .gitignore)
    model.save('modelo_flores.keras')
    print("Modelo guardado exitosamente como 'modelo_flores.keras'")

if __name__ == "__main__":
    entrenar_modelo()
