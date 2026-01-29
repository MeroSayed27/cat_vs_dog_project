# cat_vs_dog.py

import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Constants
IMG_SIZE = 128
BATCH_SIZE = 32

# Function to normalize & resize images
def normalize_resize(image, label):
    image = tf.cast(image, tf.float32)/255.0
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    return image, label

# Load dataset (replace with your own dataset path)
# Example: using TensorFlow Datasets
import tensorflow_datasets as tfds
dataset, info = tfds.load('cats_vs_dogs', split='train', with_info=True, as_supervised=True)
train_dataset = dataset.take(2000).map(normalize_resize).batch(BATCH_SIZE).shuffle(1000)
test_dataset = dataset.skip(2000).take(500).map(normalize_resize).batch(BATCH_SIZE)

# Build model
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(2, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
model.fit(train_dataset, validation_data=test_dataset, epochs=5)

# Save model
model.save("cat_vs_dog_model.keras")