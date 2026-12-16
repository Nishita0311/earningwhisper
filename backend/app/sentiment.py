import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "ProsusAI/finbert"

# Module-level cache: model ek hi baar RAM mein load hoga, har function call pe nahi
_tokenizer = None
_model = None


def _load_finbert():
    """Load FinBERT tokenizer and model once on CPU."""
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        print(f"[Info] Loading {MODEL_NAME} on CPU (first run downloads ~440 MB)...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval()  # Inference mode: dropout layers band kar deta hai
    return _tokenizer, _model


def score_headlines(headlines: list[str], batch_size: int = 32) -> pd.DataFrame:
    """
    Score a list of news headlines using ProsusAI/finbert on CPU.
    Returns a DataFrame with p_positive, p_negative, p_neutral, sentiment_score, and label.
    """
    if not headlines:
        return pd.DataFrame(
            columns=["p_positive", "p_negative", "p_neutral", "sentiment_score", "label"]
        )

    tokenizer, model = _load_finbert()

    # Label indices ko hardcode nahi karte—model config se dynamically padhte hain
    id2label = {idx: lbl.lower() for idx, lbl in model.config.id2label.items()}
    label2id = {lbl: idx for idx, lbl in id2label.items()}
    pos_idx = label2id["positive"]
    neg_idx = label2id["negative"]
    neu_idx = label2id["neutral"]

    results = []

    # 32-32 headlines ke batches mein score karo taaki CPU fast chale aur RAM overload na ho
    for i in range(0, len(headlines), batch_size):
        batch = headlines[i : i + batch_size]

        # max_length=128 headlines ke liye kaafi hai (512 se 4x faster on CPU)
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )

        # Inference mein gradients nahi chahiye—torch.no_grad() RAM aur time dono bachata hai
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

        for row in probs:
            p_pos = float(row[pos_idx])
            p_neg = float(row[neg_idx])
            p_neu = float(row[neu_idx])
            score = p_pos - p_neg
            top_label = id2label[int(row.argmax())]

            results.append({
                "p_positive": round(p_pos, 4),
                "p_negative": round(p_neg, 4),
                "p_neutral": round(p_neu, 4),
                "sentiment_score": round(score, 4),
                "label": top_label,
            })

    return pd.DataFrame(results)


def score_news_df(news_df: pd.DataFrame, batch_size: int = 32) -> pd.DataFrame:
    """Attach FinBERT sentiment columns to a news DataFrame from fetch_news()."""
    if news_df.empty:
        return news_df.copy()

    scores_df = score_headlines(news_df["headline"].tolist(), batch_size=batch_size)
    return pd.concat([news_df.reset_index(drop=True), scores_df], axis=1)


if __name__ == "__main__":
    # Sanity-check on 5 clear sample headlines before running on real data
    sample_headlines = [
        "Apple beats quarterly revenue and earnings expectations as iPhone sales surge",
        "Apple faces major antitrust lawsuit and regulatory fine in Europe",
        "Apple announces date for annual shareholders meeting next month",
        "Analysts cut Apple price target amid slowing China demand",
        "Apple unveils new M-series chips with major efficiency gains",
    ]

    scores = score_headlines(sample_headlines)
    output = pd.concat([pd.Series(sample_headlines, name="headline"), scores], axis=1)
    print("\n--- FinBERT Sample Sanity Check ---")
    print(output[["label", "sentiment_score", "p_positive", "p_negative", "headline"]].to_string(index=False))
