"""
Data Loading and Preprocessing Module
"""
import tensorflow as tf
import numpy as np

def load_dataset(data_dir="data/", validation_split=0.2):
    """Load and preprocess the dataset."""
    # Load sample dataset (CIFAR-10 for demo)
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    # Normalize pixel values
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    return (x_train, y_train), (x_test, y_test)

def augment_data(images, labels):
    """Apply data augmentation."""
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )
    return datagen.flow(images, labels, batch_size=32)
