# Workspace 7: Sentiment Analysis using LSTM - E-commerce Review Classifier

This workspace implements an **LSTM** binary classification model for predicting positive or negative sentiment from Amazon product reviews.

## 🏗️ Directory Layout

The workspace follows a strict, modular layout:
- `data/`: Contains the Amazon Reviews dataset CSV (`reviews.csv`).
- `models/`: Stores serialized model files (`model.keras`), training curves (`history.json`), and vocabulary mappings (`vocab_maps.json`).
- `src/data/`: Data loading pipelines (`load_data.py`).
- `src/modeling/`: Model architecture (`model.py`) and training runner (`train.py`).
- `src/utils/`: Helper utilities (`helpers.py`).
- `app.py`: Streamlit Dashboard application.
- `requirements.txt`: Python package requirements.

## 🧠 Model Architecture

The review classifier learns semantic representation of sequential text:
1. **Embedding Layer**: Words are projected to a dense continuous vector space of size `embedding_dim`. Padding tokens are masked (`mask_zero=True`).
2. **LSTM Layer**: Processes the sequence step-by-step, capturing long-term sequential dependencies and dependencies across words.
3. **Dense Output Layer**: Projections of the final LSTM state to a single sigmoid output node, representing the probability of a positive rating (0 = negative, 1 = positive).

## ⚙️ Running Locally

### 1. Training from CLI
To train the model on local data using CLI commands:
```bash
python src/modeling/train.py --epochs 10 --batch_size 32 --embedding_dim 64 --lstm_units 64 --learning_rate 0.001
```

### 2. Streamlit Dashboard
Launch the visual Streamlit dashboard:
```bash
streamlit run app.py
```
Use the dashboard interface to inspect the architecture, adjust training configurations, retrain the model, and score custom review text.
