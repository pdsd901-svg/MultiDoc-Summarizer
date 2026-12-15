from rouge_score import rouge_scorer

def evaluate_summary(generated_summary: str, reference_summary: str, source_text: str, elapsed_seconds: float = None) -> dict:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference_summary, generated_summary)

    src_words = max(len(source_text.split()), 1)
    sum_words = len(generated_summary.split())
    compression_ratio = round(sum_words / src_words, 4)
    reduction_pct = round((1 - (sum_words / src_words)) * 100, 2)

    result = {
        "rouge1_precision": round(scores["rouge1"].precision, 4),
        "rouge1_recall": round(scores["rouge1"].recall, 4),
        "rouge1_f1": round(scores["rouge1"].fmeasure, 4),
        "rouge2_precision": round(scores["rouge2"].precision, 4),
        "rouge2_recall": round(scores["rouge2"].recall, 4),
        "rouge2_f1": round(scores["rouge2"].fmeasure, 4),
        "rougeL_f1": round(scores["rougeL"].fmeasure, 4),
        "compression_ratio": compression_ratio,
        "reduction_percent": reduction_pct,
    }

    if elapsed_seconds is not None:
        result["time_seconds"] = round(elapsed_seconds, 3)

    return result

if __name__ == "__main__":
    import time
    from summarizer_engine import textrank_summarize, mmr_summarize, bertsum_summarize

    docs = [
        "Artificial intelligence is transforming healthcare by enabling faster diagnostics. Machine learning models analyze medical images with high accuracy. Hospitals are adopting AI tools to reduce administrative workload.",
        "AI in healthcare helps doctors detect diseases early using predictive analytics. Medical imaging systems powered by deep learning identify tumors reliably. However, data privacy remains a key challenge in clinical AI."
    ]
    reference = "AI transforms healthcare through faster diagnostics and accurate medical image analysis, though data privacy remains a challenge."
    source_text = " ".join(docs)

    for name, fn in [("TextRank", textrank_summarize), ("MMR", mmr_summarize), ("BERTSum", bertsum_summarize)]:
        start = time.time()
        summary = fn(docs, num_sentences=2)
        elapsed = time.time() - start
        metrics = evaluate_summary(summary, reference, source_text, elapsed)
        print(f"\n--- {name} Metrics ---")
        for k, v in metrics.items():
            print(f"{k}: {v}")