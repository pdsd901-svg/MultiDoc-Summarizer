import time
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from summarizer_engine import unified_summarize
from evaluator import evaluate_summary

def main():
    print("Loading 20 CNN/DailyMail test articles...")
    test_data = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test[:20]")

    r1_scores, r2_scores, rl_scores, reductions, times = [], [], [], [], []

    for item in tqdm(test_data, desc="Evaluating Unified Summarizer"):
        article = item["article"]
        reference = item["highlights"]

        start = time.time()
        summary = unified_summarize([article], num_sentences=3)
        elapsed = time.time() - start

        metrics = evaluate_summary(summary, reference, article, elapsed)
        r1_scores.append(metrics["rouge1_f1"])
        r2_scores.append(metrics["rouge2_f1"])
        rl_scores.append(metrics["rougeL_f1"])
        reductions.append(metrics["reduction_percent"])
        times.append(metrics["time_seconds"])

    print("\n=== Unified Summarizer (BERTSum + TextRank + MMR) Benchmark ===")
    print(f"Avg ROUGE-1 F1    : {np.mean(r1_scores):.4f}")
    print(f"Avg ROUGE-2 F1    : {np.mean(r2_scores):.4f}")
    print(f"Avg ROUGE-L F1    : {np.mean(rl_scores):.4f}")
    print(f"Avg Reduction     : {np.mean(reductions):.2f}%")
    print(f"Avg Latency / Doc : {np.mean(times):.3f}s")

if __name__ == "__main__":
    main()