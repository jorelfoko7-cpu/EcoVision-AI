import os
import json
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# -----------------------------
# CONFIGURATION
# -----------------------------

DATASET_DIR = "dataset"
MODEL_DIR = "models"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10

os.makedirs(MODEL_DIR, exist_ok=True)


# -----------------------------
# CHECK DATASET
# -----------------------------

if not os.path.isdir(DATASET_DIR):
    raise FileNotFoundError(
        "Dataset folder not found. Create dataset folders first."
    )

class_folders = [
    folder for folder in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, folder))
]

if len(class_folders) < 2:
    raise ValueError(
        "At least two waste category folders are required."
    )


# -----------------------------
# LOAD DATASET
# -----------------------------

train_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

validation_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

class_names = train_data.class_names

number_of_classes = len(class_names)

print("Waste categories:", class_names)


# -----------------------------
# DATA AUGMENTATION
# -----------------------------

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10)
])


def prepare_training(images, labels):

    images = augmentation(images, training=True)

    images = preprocess_input(images)

    return images, labels


def prepare_validation(images, labels):

    images = preprocess_input(images)

    return images, labels


AUTOTUNE = tf.data.AUTOTUNE

train_data = (
    train_data
    .map(prepare_training, num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)

validation_data = (
    validation_data
    .map(prepare_validation, num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)


# -----------------------------
# LOAD MOBILENETV2
# -----------------------------

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False


# -----------------------------
# BUILD CLASSIFICATION MODEL
# -----------------------------

inputs = layers.Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    number_of_classes,
    activation="softmax"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs
)


# -----------------------------
# COMPILE MODEL
# -----------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# -----------------------------
# TRAIN MODEL
# -----------------------------

print("\nStarting waste classification training...\n")

model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS
)


# -----------------------------
# SAVE TRAINED MODEL
# -----------------------------

model_path = os.path.join(
    MODEL_DIR,
    "waste_model.keras"
)

model.save(model_path)


# -----------------------------
# SAVE CLASS NAMES
# -----------------------------

class_path = os.path.join(
    MODEL_DIR,
    "class_names.json"
)

with open(class_path, "w", encoding="utf-8") as file:

    json.dump(
        class_names,
        file,
        indent=4
    )


print("\n===================================")
print("MODEL TRAINING COMPLETED")
print("===================================")

print("Saved model:", model_path)

print("Saved categories:", class_path)

print("Categories:", class_names)
