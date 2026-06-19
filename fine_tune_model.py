import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.applications.resnet50 import preprocess_input
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Preprocessing: CLAHE + Salt & Pepper noise reduction (Median Filter) + to RGB + ResNet preprocessing
def preprocess(image):
    img = image.astype(np.uint8)

    # Convert to grayscale if needed
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Apply median filter for salt & pepper noise reduction (kernel size 3)
    # img = cv2.medianBlur(img, 3)
    img = cv2.fastNlMeansDenoising(img, h=10) # h controls filter strength
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(img)

    # Convert back to RGB
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

    # ResNet50 preprocess input
    processed = preprocess_input(rgb.astype(np.float32))

    return processed

# Load the pretrained model
print("Loading model...")
model = load_model("brain_tumor_resnet50_finetune.h5")
print(f"Model loaded with {len(model.layers)} layers.")

# Data augmentation with preprocessing
datagen = ImageDataGenerator(
    preprocessing_function=preprocess,
    rotation_range=25,
    zoom_range=0.15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    "Epic_and_CSCR_hospital_Dataset/Train",
    target_size=(224, 224),
    batch_size=16,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_gen = datagen.flow_from_directory(
    "Epic_and_CSCR_hospital_Dataset/Train",
    target_size=(224, 224),
    batch_size=16,
    class_mode="categorical",
    subset="validation",
    shuffle=True
)

print(f"Train samples: {train_gen.samples}, Validation samples: {val_gen.samples}")
print(f"Classes: {train_gen.class_indices}")

# Fine-tune last N layers of base model (ResNet50 usually)
def fine_tune(model, unfrozen_layers=30, learning_rate=5e-5, epochs=5):
    # Find base model (ResNet50)
    base_model = None
    for layer in model.layers:
        if hasattr(layer, 'layers') and len(layer.layers) > 100:
            base_model = layer
            break

    if base_model:
        # Freeze all except last unfrozen_layers in base model
        base_model.trainable = True
        for i, layer in enumerate(base_model.layers):
            layer.trainable = i >= len(base_model.layers) - unfrozen_layers
    else:
        # Fallback: freeze all except last few layers
        for i, layer in enumerate(model.layers):
            layer.trainable = i >= len(model.layers) - unfrozen_layers

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7),
        ModelCheckpoint("brain_tumor_resnet50_finetune.h5", save_best_only=True, monitor='val_accuracy')
    ]

    # Train
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks
    )
    return history

def plot_history(history):
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='train acc')
    plt.plot(history.history['val_accuracy'], label='val acc')
    plt.legend()
    plt.title('Accuracy')

    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='train loss')
    plt.plot(history.history['val_loss'], label='val loss')
    plt.legend()
    plt.title('Loss')

    plt.show()

if __name__ == "__main__":
    print("Starting fine-tuning (last 30 layers)...")
    history = fine_tune(model, unfrozen_layers=30, learning_rate=5e-5, epochs=5)
    plot_history(history)
    print("Fine-tuning complete. Model saved as 'brain_tumor_resnet50_finetune.h5'")
