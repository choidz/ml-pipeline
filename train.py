"""
ML Pipeline - Model Training Script
"""
import tensorflow as tf
from model import create_model
from data_loader import load_dataset

def train(epochs=10, batch_size=32):
    """Train the model."""
    print("Loading dataset...")
    train_data, val_data = load_dataset()

    print("Creating model...")
    model = create_model()

    print(f"Training for {epochs} epochs...")
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        batch_size=batch_size
    )

    print("Saving model...")
    model.save("models/trained_model.h5")

    return history

if __name__ == "__main__":
    train()
