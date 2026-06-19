from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping
import cv2
import numpy as np

# applies CLAHE preprocessing to enhance contrast
# we make the gray image 3 channel image because Resnet expects 3 channel image 
# for example if the pixel is = 100 then its (100,100,100) in RGB

def clahe_and_to_rgb(image):
    img = image.astype(np.uint8)

    # Convert to grayscale only if needed
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    enhanced = clahe.apply(img) / 255.0

    # convert back to 3 channels
    rgb = cv2.cvtColor((enhanced * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)

    return rgb.astype(np.float32)


def preprocess(image):
    image = clahe_and_to_rgb(image)
    return preprocess_input(image)   # rescales to the format ResNet expects



# rescales pixel values from 0-255 to 0-1 (which neural networks prefer)
datagen = ImageDataGenerator(
    preprocessing_function=preprocess,
    rotation_range=20,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    "Brain_Tumor_MRI_dataset/Training",
    target_size=(224, 224), # Resizes all images to 224x224 pixels regardless of their original size
    batch_size=32,
    class_mode="categorical",
    shuffle=True,
    subset='training'
)

val_gen = datagen.flow_from_directory(
    "Brain_Tumor_MRI_dataset/Training",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    shuffle=True,
    subset='validation'
)

print(train_gen.class_indices)

base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)      # convert feature maps to a vector
x = Dropout(0.5)(x)                 # add dropout for regularization
outputs = Dense(4, activation='softmax')(x)  # apply Dense to pooled features
model = Model(inputs=base_model.input, outputs=outputs)

model.compile(optimizer=Adam(learning_rate=1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Add early stopping callback
early_stopping = EarlyStopping(
    patience=5,
    restore_best_weights=True,
    monitor='val_loss'
)

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=15,
    callbacks=[early_stopping],
    steps_per_epoch=len(train_gen),
    validation_steps=len(val_gen)
)

model.save("brain_tumor_resnet50.h5")
