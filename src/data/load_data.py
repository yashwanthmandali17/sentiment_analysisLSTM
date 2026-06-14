import pandas as pd
import numpy as np
import json
import os
import re
from sklearn.model_selection import train_test_split

def clean_text(text):
    # Lowercase and remove punctuation
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()

def load_reviews_data(csv_path="data/reviews.csv", max_len=50, vocab_maps_path=None):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Reviews dataset not found at {csv_path}. Generate it first.")
        
    df = pd.read_csv(csv_path)
    
    reviews = [clean_text(r).split() for r in df['review'].values]
    labels = df['sentiment'].values.astype(np.float32)
    
    if vocab_maps_path and os.path.exists(vocab_maps_path):
        with open(vocab_maps_path, 'r', encoding='utf-8') as f:
            maps = json.load(f)
            word_to_idx = maps['word_to_idx']
    else:
        word_to_idx = {"<PAD>": 0, "<UNK>": 1}
        for words in reviews:
            for word in words:
                if word not in word_to_idx:
                    word_to_idx[word] = len(word_to_idx)
                    
    X = []
    for words in reviews:
        seq = [word_to_idx.get(w, word_to_idx["<UNK>"]) for w in words]
        if len(seq) > max_len:
            seq = seq[:max_len]
        else:
            seq = seq + [word_to_idx["<PAD>"]] * (max_len - len(seq))
        X.append(seq)
        
    X = np.array(X, dtype=np.int32)
    
    # Train-test split
    X_train, X_val, y_train, y_val = train_test_split(X, labels, test_size=0.2, random_state=42)
    
    return X_train, X_val, y_train, y_val, word_to_idx
