import math
import numpy as np
import networkx as nx
import torch
from nltk.tokenize import sent_tokenize
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from bertsum_model import BERTSumExtractive, MODEL_NAME, CHECKPOINT_PATH
import os

_lemmatizer = WordNetLemmatizer()
_tokenizer = None
_model = None

def _get_bertsum():
    global _tokenizer, _model
    if _model is None:
        from transformers import AutoTokenizer
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = BERTSumExtractive(MODEL_NAME).to(device)
        if os.path.exists(CHECKPOINT_PATH):
            _model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
        _model.eval()
    return _tokenizer, _model

def unified_summarize(documents: list[str], num_sentences: int = 4, alpha: float = 0.6, lambda_param: float = 0.7) -> str:
    """
    Unified Multi-Document Summarizer combining:
      1. BERTSum probability P_BERT(s_i)
      2. TextRank graph centrality
      3. MMR redundancy reduction
    """
    combined = " ".join(documents)
    sentences = sent_tokenize(combined)
    if len(sentences) <= num_sentences:
        return combined

    # 1. TextRank centrality scores (normalized to [0, 1])
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(sentences)
    sim_matrix = cosine_similarity(tfidf_matrix)

    graph = nx.from_numpy_array(sim_matrix)
    pr_dict = nx.pagerank(graph)
    tr_scores = np.array([pr_dict[i] for i in range(len(sentences))])
    if tr_scores.max() > tr_scores.min():
        tr_scores = (tr_scores - tr_scores.min()) / (tr_scores.max() - tr_scores.min())

    # 2. BERTSum extraction probabilities P_BERT(s_i)
    tokenizer, model = _get_bertsum()
    device = next(model.parameters()).device
    encoded = tokenizer(sentences, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(encoded["input_ids"], encoded["attention_mask"])
        bert_scores = torch.sigmoid(logits).cpu().numpy()

    # 3. Unified Relevance R(s_i) + MMR Iterative Selection
    relevance = alpha * bert_scores + (1.0 - alpha) * tr_scores
    selected = []
    candidates = list(range(len(sentences)))

    for _ in range(min(num_sentences, len(sentences))):
        if not selected:
            best_idx = int(np.argmax(relevance))
        else:
            mmr_scores = []
            for idx in candidates:
                redundancy = max(sim_matrix[idx][s] for s in selected)
                score = lambda_param * relevance[idx] - (1.0 - lambda_param) * redundancy
                mmr_scores.append((score, idx))
            best_idx = max(mmr_scores, key=lambda x: x[0])[1]

        selected.append(best_idx)
        candidates.remove(best_idx)

    selected.sort()
    return " ".join(sentences[i] for i in selected)

def extract_keywords_with_meanings(summary: str, top_k: int = 6) -> list[tuple[str, str]]:
    """
    Extracts complex, domain-specific words using length, TF-IDF weight,
    and WordNet sense specificity.
    """
    if not summary.strip():
        return []

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([summary])
    words = vectorizer.get_feature_names_out()
    tfidf_scores = tfidf.toarray()[0]

    scored_candidates = []
    for word, tfidf_val in zip(words, tfidf_scores):
        if not word.isalpha() or len(word) < 7:  # Filter out short/simple words
            continue
        lemma = _lemmatizer.lemmatize(word.lower())
        synsets = wordnet.synsets(lemma)
        if not synsets:
            synsets = wordnet.synsets(word.lower())
        if not synsets:
            continue

        # Reward longer, less-ambiguous (more technical) words
        complexity_score = tfidf_val * (len(word) / (1.0 + math.log(1.0 + len(synsets))))
        meaning = synsets[0].definition().capitalize()
        scored_candidates.append((complexity_score, word, meaning))

    scored_candidates.sort(reverse=True, key=lambda x: x[0])
    return [(w, m) for _, w, m in scored_candidates[:top_k]]