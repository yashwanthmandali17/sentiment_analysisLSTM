import re

def clean_input_review(text):
    """
    Cleans a user input review: lowercases and removes punctuation.
    """
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()

def interpret_sentiment(score):
    """
    Interprets raw sigmoid output score into human-readable sentiment and confidence.
    """
    if score >= 0.5:
        return "Positive Rating", score
    else:
        return "Negative Rating", 1.0 - score
