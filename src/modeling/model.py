import tensorflow as tf
from tensorflow.keras import layers, Model

def build_sentiment_model(vocab_size, embedding_dim=64, lstm_units=64, max_len=50):
    """
    Builds an LSTM classification model for sentiment analysis.
    """
    inputs = layers.Input(shape=(max_len,), dtype=tf.int32, name="input_layer")
    
    # Embedding layer with mask_zero=True to ignore padding
    embedding = layers.Embedding(
        input_dim=vocab_size, 
        output_dim=embedding_dim, 
        mask_zero=True, 
        name="embedding_layer"
    )(inputs)
    
    # LSTM layer for sequential processing
    lstm = layers.LSTM(units=lstm_units, name="lstm_layer")(embedding)
    
    # Dense output for binary sentiment rating (positive/negative)
    outputs = layers.Dense(units=1, activation="sigmoid", name="output_layer")(lstm)
    
    model = Model(inputs=inputs, outputs=outputs, name="Sentiment_LSTM")
    return model
