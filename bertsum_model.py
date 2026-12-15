import os
import torch
import torch.nn as nn
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer, AutoModel
from oracle_labels import generate_oracle_labels

MODEL_NAME = "bert-base-uncased"
CHECKPOINT_PATH = "bertsum_checkpoint.pt"

class BERTSumExtractive(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size  # 768 for bert-base-uncased
        self.classifier = nn.Linear(hidden_size, 1)    # w^T h_i + b

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h_i = outputs.last_hidden_state[:, 0, :]       # [CLS] representation h_i
        logits = self.classifier(h_i).squeeze(-1)      # w^T h_i + b
        return logits                                  # sigmoid(logits) = P_BERT(s_i)

from tqdm import tqdm

def train_bertsum(training_pairs: list[tuple[str, str]], epochs: int = 2, lr: float = 2e-5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = BERTSumExtractive(MODEL_NAME).to(device)

    # Freeze bottom 10 BERT layers for fast CPU fine-tuning; train top 2 layers + (w, b)
    for name, param in model.encoder.named_parameters():
        if not ("encoder.layer.10" in name or "encoder.layer.11" in name or "pooler" in name):
            param.requires_grad = False

    # Precompute greedy oracle labels once (instead of every epoch)
    precomputed = []
    for doc, ref in tqdm(training_pairs, desc="Generating Oracle Labels"):
        sentences, labels, _ = generate_oracle_labels(doc, ref)
        if sentences:
            precomputed.append((sentences[:25], labels[:25]))  # Cap at 25 sentences for CPU speed

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    bce_loss_fn = nn.BCEWithLogitsLoss(reduction="sum")

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for sentences, labels in tqdm(precomputed, desc=f"Epoch {epoch + 1}/{epochs}"):
            encoded = tokenizer(
                sentences,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt"
            ).to(device)
            y = torch.tensor(labels, dtype=torch.float32, device=device)

            optimizer.zero_grad()
            logits = model(encoded["input_ids"], encoded["attention_mask"])
            loss = bce_loss_fn(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs} | Total BCE Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Saved fine-tuned model to {CHECKPOINT_PATH}")

_cached_tokenizer = None
_cached_model = None

def bertsum_predict(documents: list[str], num_sentences: int = 4) -> str:
    """
    Scores each sentence s_i with P_BERT(s_i) = sigmoid(w^T h_i + b)
    and returns the top-k sentences in original order.
    """
    global _cached_tokenizer, _cached_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if _cached_model is None:
        _cached_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _cached_model = BERTSumExtractive(MODEL_NAME).to(device)
        if os.path.exists(CHECKPOINT_PATH):
            _cached_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
        _cached_model.eval()

    combined = " ".join(documents)
    sentences = sent_tokenize(combined)
    if len(sentences) <= num_sentences:
        return combined

    encoded = _cached_tokenizer(
        sentences,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        logits = _cached_model(encoded["input_ids"], encoded["attention_mask"])
        probs = torch.sigmoid(logits).cpu().tolist()  # P_BERT(s_i)

    ranked = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
    top_indices = sorted(idx for idx, _ in ranked[:num_sentences])
    return " ".join(sentences[i] for i in top_indices)

if __name__ == "__main__":
    # Quick fine-tuning + inference test on sample (D, G) pairs
    sample_data = [
        (
            "Artificial intelligence is transforming healthcare by enabling faster diagnostics. "
            "Many hospitals still use paper filing systems in some departments. "
            "Machine learning models analyze medical images with high accuracy to detect tumors early. "
            "However, data privacy remains a key challenge in clinical AI.",
            "AI transforms healthcare diagnostics and tumor detection, while data privacy remains a challenge."
        ),
        (
            "Renewable energy adoption has accelerated globally due to falling solar panel costs. "
            "Several regional conferences were held last month to discuss local zoning laws. "
            "Wind and solar power now account for a growing share of electricity generation worldwide.",
            "Falling solar costs have accelerated global renewable energy adoption in electricity generation."
        ),
    ]

    train_bertsum(sample_data, epochs=2)
    print("\n--- Predicted Summary ---")
    print(bertsum_predict([sample_data[0][0]], num_sentences=2))