import time
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from tqdm import tqdm
from datasets import load_dataset
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from bertsum_model import bertsum_predict
from summarizer_engine import unified_summarize
from evaluator import evaluate_summary

def textrank_only(docs: list[str], num_sentences: int = 3) -> str:
    combined = " ".join(docs)
    sentences = sent_tokenize(combined)
    if len(sentences) <= num_sentences:
        return combined
    vec = TfidfVectorizer(stop_words="english").fit_transform(sentences)
    sim = cosine_similarity(vec)
    scores = nx.pagerank(nx.from_numpy_array(sim))
    top_idx = sorted(sorted(scores, key=scores.get, reverse=True)[:num_sentences])
    return " ".join(sentences[i] for i in top_idx)

def mmr_only(docs: list[str], num_sentences: int = 3, lam: float = 0.7) -> str:
    combined = " ".join(docs)
    sentences = sent_tokenize(combined)
    if len(sentences) <= num_sentences:
        return combined
    vec = TfidfVectorizer(stop_words="english").fit_transform(sentences)
    doc_vec = np.asarray(vec.mean(axis=0))
    sim_doc = cosine_similarity(vec, doc_vec).flatten()
    sim_sent = cosine_similarity(vec)
    selected, candidates = [], list(range(len(sentences)))
    for _ in range(num_sentences):
        if not selected:
            best = int(np.argmax(sim_doc))
        else:
            best = max(candidates, key=lambda i: lam * sim_doc[i] - (1 - lam) * max(sim_sent[i][s] for s in selected))
        selected.append(best)
        candidates.remove(best)
    selected.sort()
    return " ".join(sentences[i] for i in selected)

def main():
    test_data = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test[:20]")
    methods = {
        "TextRank": textrank_only,
        "MMR": mmr_only,
        "BERTSum": bertsum_predict,
        "Unified": unified_summarize,
    }
    results = {name: {"r1": [], "r2": [], "rl": [], "t": []} for name in methods}

    for item in tqdm(test_data, desc="Running Ablation Comparison"):
        article, ref = item["article"], item["highlights"]
        for name, fn in methods.items():
            start = time.time()
            summary = fn([article], num_sentences=3)
            elapsed = time.time() - start
            m = evaluate_summary(summary, ref, article, elapsed)
            results[name]["r1"].append(m["rouge1_f1"])
            results[name]["r2"].append(m["rouge2_f1"])
            results[name]["rl"].append(m["rougeL_f1"])
            results[name]["t"].append(m["time_seconds"])

    print("\n=== Ablation Study (20 CNN/DailyMail Test Articles) ===")
    print(f"{'Method':<12} | {'ROUGE-1':<8} | {'ROUGE-2':<8} | {'ROUGE-L':<8} | {'Avg Time':<8}")
    print("-" * 56)
    r1_means, r2_means, rl_means = [], [], []
    for name in methods:
        r1 = np.mean(results[name]["r1"])
        r2 = np.mean(results[name]["r2"])
        rl = np.mean(results[name]["rl"])
        tm = np.mean(results[name]["t"])
        r1_means.append(r1); r2_means.append(r2); rl_means.append(rl)
        print(f"{name:<12} | {r1:<8.4f} | {r2:<8.4f} | {rl:<8.4f} | {tm:<7.3f}s")

    # Plot comparison chart
    x = np.arange(len(methods))
    w = 0.25
    plt.figure(figsize=(8, 5))
    plt.bar(x - w, r1_means, w, label="ROUGE-1 F1", color="#2563eb")
    plt.bar(x,     r2_means, w, label="ROUGE-2 F1", color="#0d9488")
    plt.bar(x + w, rl_means, w, label="ROUGE-L F1", color="#6366f1")
    plt.xticks(x, list(methods.keys()))
    plt.ylabel("F1 Score")
    plt.title("Summarization Ablation Study (CNN/DailyMail Test Slice)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("rouge_comparison.png", dpi=200)
    print("\nSaved chart to rouge_comparison.png")

if __name__ == "__main__":
    main()