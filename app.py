import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Resolve paths dynamically
workspace_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(workspace_dir)

import tensorflow as tf
from src.data.load_data import load_reviews_data, clean_text
from src.modeling.train import train_model
from src.utils.helpers import clean_input_review, interpret_sentiment

# Page Config
st.set_page_config(
    page_title="Sentiment Analysis - LSTM Dashboard",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark theme styling
st.markdown("""
<style>
    .main { background-color: #0E1117; color: #FAFAFA; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #1E293B;
        border-radius: 4px 4px 0px 0px;
        color: #94A3B8;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #10B981 !important;
        color: white !important;
    }
    .sentiment-badge {
        font-size: 1.5em;
        font-weight: bold;
        padding: 10px 20px;
        border-radius: 8px;
        color: white;
        display: inline-block;
        margin-top: 10px;
    }
    .pos-badge { background-color: #059669; }
    .neg-badge { background-color: #DC2626; }
</style>
""", unsafe_allow_html=True)

st.title("🛍️ Sentiment Analysis using LSTM")
st.markdown("An E-commerce review classifier workspace mapping customer text to binary Positive/Negative ratings.")

# Sidebar - Retraining Parameters
st.sidebar.header("🛠️ Model Hyperparameters")
epochs = st.sidebar.slider("Epochs", min_value=1, max_value=50, value=10)
batch_size = st.sidebar.select_slider("Batch Size", options=[8, 16, 32, 64], value=32)
learning_rate = st.sidebar.select_slider("Learning Rate", options=[0.01, 0.005, 0.001, 0.0005, 0.0001], value=0.001)
embedding_dim = st.sidebar.slider("Embedding Dim", min_value=16, max_value=128, value=64, step=16)
lstm_units = st.sidebar.slider("LSTM Hidden Units", min_value=16, max_value=128, value=64, step=16)

# Paths
models_dir = os.path.join(workspace_dir, "models")
model_path = os.path.join(models_dir, "model.keras")
history_path = os.path.join(models_dir, "history.json")
vocab_maps_path = os.path.join(models_dir, "vocab_maps.json")
csv_path = os.path.join(workspace_dir, "data", "reviews.csv")

# Streamlit Keras Callback
class StreamlitCallback(tf.keras.callbacks.Callback):
    def __init__(self, progress_bar, status_text, total_epochs):
        self.progress_bar = progress_bar
        self.status_text = status_text
        self.total_epochs = total_epochs

    def on_epoch_end(self, epoch, logs=None):
        percent = (epoch + 1) / self.total_epochs
        self.progress_bar.progress(percent)
        self.status_text.write(
            f"**Epoch {epoch + 1}/{self.total_epochs}** — Loss: `{logs['loss']:.4f}` | "
            f"Acc: `{logs['accuracy']:.4f}` | Val Loss: `{logs['val_loss']:.4f}` | Val Acc: `{logs['val_accuracy']:.4f}`"
        )

# Tabs
tab1, tab2, tab3 = st.tabs(["📋 Model Overview", "📊 Model Analysis & Training", "🔮 Live Inference"])

with tab1:
    st.subheader("Architecture Details")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Long Short-Term Memory (LSTM)** networks are recurrent neural networks well-suited for text classification.
        - **Embedding Layer**: Learns continuous dense representations of tokens, ignoring padding via masks.
        - **LSTM Layer**: Learns standard recurrent temporal patterns across sentences. It propagates cell state updates to remember/forget context.
        - **Sigmoid Output**: Outputs a probability score representing sentiment orientation.
        """)
        
    with col2:
        if os.path.exists(model_path):
            try:
                model = tf.keras.models.load_model(model_path)
                stringlist = []
                model.summary(print_fn=lambda x: stringlist.append(x))
                summary_str = "\n".join(stringlist)
                st.code(summary_str, language="text")
            except Exception as e:
                st.warning("Could not display model summary. Please retrain.")
        else:
            st.info("Train the model in Tab 2 to view details.")

    st.subheader("Local Reviews Dataset Preview")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        st.dataframe(df.head(10), use_container_width=True)
    else:
        st.error("Dataset file reviews.csv not found.")

with tab2:
    st.subheader("Training Control Panel")
    
    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        retrain = st.button("🚀 Start Retraining", use_container_width=True)
    
    if retrain:
        progress_bar = st.progress(0.0)
        status_text = st.empty()
        status_text.write("Initializing training pipeline...")
        
        callback = StreamlitCallback(progress_bar, status_text, epochs)
        
        with st.spinner("Training model offline..."):
            history_dict = train_model(
                epochs=epochs,
                batch_size=batch_size,
                embedding_dim=embedding_dim,
                lstm_units=lstm_units,
                learning_rate=learning_rate,
                csv_path=csv_path,
                models_dir=models_dir,
                callback=callback
            )
        st.success("Model trained and serialized successfully!")

    # Performance curves
    if os.path.exists(history_path):
        with open(history_path, 'r', encoding='utf-8') as f:
            history = json.load(f)
            
        st.subheader("Performance Curves")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.patch.set_facecolor('#0E1117')
        
        for ax in [ax1, ax2]:
            ax.set_facecolor('#1E293B')
            ax.spines['bottom'].set_color('#FAFAFA')
            ax.spines['top'].set_color('#FAFAFA')
            ax.spines['left'].set_color('#FAFAFA')
            ax.spines['right'].set_color('#FAFAFA')
            ax.tick_params(colors='#FAFAFA')
            ax.yaxis.label.set_color('#FAFAFA')
            ax.xaxis.label.set_color('#FAFAFA')
            ax.title.set_color('#FAFAFA')
            
        epochs_range = range(1, len(history['loss']) + 1)
        
        # Loss plot
        ax1.plot(epochs_range, history['loss'], label='Train Loss', color='#10B981', linewidth=2)
        ax1.plot(epochs_range, history['val_loss'], label='Val Loss', color='#EF4444', linewidth=2)
        ax1.set_title('Binary Cross-Entropy Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Accuracy plot
        ax2.plot(epochs_range, history['accuracy'], label='Train Acc', color='#3B82F6', linewidth=2)
        ax2.plot(epochs_range, history['val_accuracy'], label='Val Acc', color='#F59E0B', linewidth=2)
        ax2.set_title('Classification Accuracy')
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        
        st.pyplot(fig)
    else:
        st.info("No training history logs found. Run retraining above to see charts.")

with tab3:
    st.subheader("Live Sentiment Sandbox")
    
    if not os.path.exists(model_path) or not os.path.exists(vocab_maps_path):
        st.warning("Please train the model first under 'Model Analysis & Training'.")
    else:
        # Load maps and model
        with open(vocab_maps_path, 'r', encoding='utf-8') as f:
            maps = json.load(f)
            word_to_idx = maps['word_to_idx']
            
        model = tf.keras.models.load_model(model_path)
        
        user_input = st.text_area("Enter a product review:", "I love this product, it is absolutely great and works perfectly.")
        
        if st.button("🔮 Analyze Sentiment", use_container_width=True):
            cleaned = clean_input_review(user_input)
            words = cleaned.split()
            
            if not words:
                st.error("Please enter a valid review text.")
            else:
                # Tokenize & pad
                idx_seq = [word_to_idx.get(w, word_to_idx["<UNK>"]) for w in words]
                max_len = model.input_shape[1]
                
                if len(idx_seq) > max_len:
                    idx_seq = idx_seq[:max_len]
                else:
                    idx_seq = idx_seq + [word_to_idx["<PAD>"]] * (max_len - len(idx_seq))
                    
                input_array = np.array([idx_seq], dtype=np.int32)
                
                # Predict
                score = float(model.predict(input_array)[0][0])
                sentiment_label, confidence = interpret_sentiment(score)
                
                # Display output
                badge_class = "pos-badge" if "Positive" in sentiment_label else "neg-badge"
                
                st.write("### Inference Output:")
                st.markdown(
                    f'<div class="sentiment-badge {badge_class}">{sentiment_label} ({confidence * 100:.2f}% Confidence)</div>', 
                    unsafe_allow_html=True
                )
                
                st.write("### Detailed Score Info:")
                st.metric(label="Raw Sigmoid Score (Probability of Positive)", value=f"{score:.4f}")
