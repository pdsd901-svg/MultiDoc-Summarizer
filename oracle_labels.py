from nltk.tokenize import sent_tokenize
from rouge_score import rouge_scorer

def generate_oracle_labels(document: str, reference_summary: str) -> tuple[list[str], list[int], float]:
    """
    Implements Liu & Lapata (2019) greedy oracle search using the mean of
    ROUGE-1 F1 and ROUGE-2 F1 to assign binary labels y_i in {0, 1}.
    """
    sentences = sent_tokenize(document)
    if not sentences:
        return [], [], 0.0

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2"], use_stemmer=True)
    selected_indices = set()
    best_score = 0.0

    while True:
        best_candidate_idx = None
        best_candidate_score = best_score

        for i in range(len(sentences)):
            if i in selected_indices:
                continue

            # Evaluate candidate subset (S_oracle U {s_i}) in document order
            trial_indices = sorted(selected_indices | {i})
            candidate_text = " ".join(sentences[idx] for idx in trial_indices)

            scores = scorer.score(reference_summary, candidate_text)
            mean_rouge = 0.5 * (scores["rouge1"].fmeasure + scores["rouge2"].fmeasure)

            if mean_rouge > best_candidate_score:
                best_candidate_score = mean_rouge
                best_candidate_idx = i

        # Stopping criterion: only add s* if it strictly improves R_best
        if best_candidate_idx is not None and best_candidate_score > best_score:
            selected_indices.add(best_candidate_idx)
            best_score = best_candidate_score
        else:
            break

    labels = [1 if i in selected_indices else 0 for i in range(len(sentences))]
    return sentences, labels, round(best_score, 4)

if __name__ == "__main__":
    sample_doc = (
        "Artificial intelligence is transforming healthcare by enabling faster diagnostics. "
        "Many hospitals still use legacy paper filing systems in some departments. "
        "Machine learning models analyze medical images with high accuracy to detect tumors early. "
        "However, data privacy and regulatory compliance remain key challenges in clinical AI."
    )
    reference_summary = (
        "AI improves healthcare diagnostics and tumor detection through medical image analysis, "
        "while data privacy remains a challenge."
    )

    sents, y, oracle_rouge = generate_oracle_labels(sample_doc, reference_summary)
    print(f"Oracle Mean ROUGE-1/2 F1: {oracle_rouge}\n")
    for idx, (sent, label) in enumerate(zip(sents, y)):
        print(f"s_{idx} [y={label}]: {sent}")