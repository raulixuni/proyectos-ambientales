# Import necessary libraries

import numpy as np                     # For numerical operations
import matplotlib.pyplot as plt        # For plotting graphs
import tensorflow as tf                # Machine Learning framework
#import Early Stopping
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rescale=1./255,          # Normalize pixel values (0–255 → 0–1)
    validation_split=0.2,    # 80% training, 20% validation

    # Data augmentation (helps reduce overfitting)
    rotation_range=30,
    zoom_range=0.2,
    horizontal_flip=True
)

# Load training data
train_data = train_datagen.flow_from_directory(
    'dataset/',
    target_size=(150,150),
    batch_size=16,
    class_mode='binary',
    subset='training'
)

# Load validation data
val_data = train_datagen.flow_from_directory(
    'dataset/',
    target_size=(150,150),
    batch_size=16,
    class_mode='binary',
    subset='validation'
)

# Display class labels
print("Class indices:", train_data.class_indices)