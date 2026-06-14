import os
import sys
import json
import argparse

# Add workspace root to sys.path for modular imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from src.data.load_data import load_reviews_data
from src.modeling.model import build_sentiment_model

def train_model(
    epochs=10, 
    batch_size=32, 
    embedding_dim=64, 
    lstm_units=64, 
    learning_rate=0.001, 
    max_len=50,
    csv_path="data/reviews.csv",
    models_dir="models",
    callback=None
):
    # Resolve relative paths relative to workspace root
    workspace_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    if not os.path.isabs(csv_path):
        csv_path = os.path.join(workspace_dir, csv_path)
    if not os.path.isabs(models_dir):
        models_dir = os.path.join(workspace_dir, models_dir)
        
    os.makedirs(models_dir, exist_ok=True)
    vocab_maps_path = os.path.join(models_dir, "vocab_maps.json")
    
    # Load dataset
    X_train, X_val, y_train, y_val, word_to_idx = load_reviews_data(
        csv_path=csv_path, 
        max_len=max_len,
        vocab_maps_path=None
    )
    
    # Save vocabulary mapping
    with open(vocab_maps_path, 'w', encoding='utf-8') as f:
        json.dump({"word_to_idx": word_to_idx}, f, indent=4)
        
    vocab_size = len(word_to_idx)
    
    # Build model
    model = build_sentiment_model(
        vocab_size=vocab_size, 
        embedding_dim=embedding_dim, 
        lstm_units=lstm_units, 
        max_len=max_len
    )
    
    # Compile
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    
    # Train
    callbacks_list = []
    if callback:
        callbacks_list.append(callback)
        
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks_list,
        verbose=1
    )
    
    # Save model
    model_path = os.path.join(models_dir, "model.keras")
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    # Save history
    history_dict = {
        "loss": [float(x) for x in history.history["loss"]],
        "accuracy": [float(x) for x in history.history["accuracy"]],
        "val_loss": [float(x) for x in history.history["val_loss"]],
        "val_accuracy": [float(x) for x in history.history["val_accuracy"]]
    }
    history_path = os.path.join(models_dir, "history.json")
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history_dict, f, indent=4)
    print(f"History saved to {history_path}")
    
    return history_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM for Sentiment Analysis")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--embedding_dim", type=int, default=64, help="Embedding dimension size")
    parser.add_argument("--lstm_units", type=int, default=64, help="LSTM units size")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate")
    
    args = parser.parse_args()
    
    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        embedding_dim=args.embedding_dim,
        lstm_units=args.lstm_units,
        learning_rate=args.learning_rate
    )
