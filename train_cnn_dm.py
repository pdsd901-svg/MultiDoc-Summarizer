from datasets import load_dataset
from bertsum_model import train_bertsum

def main():
    print("Loading CNN/DailyMail dataset...")
    # Load a 200-article slice for fast local training (increase for higher accuracy)
    dataset = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train[:50]")

    training_pairs = [
        (item["article"], item["highlights"])
        for item in dataset
        if item["article"].strip() and item["highlights"].strip()
    ]

    print(f"Prepared {len(training_pairs)} (D, G) pairs. Generating oracle labels & fine-tuning...")
    train_bertsum(training_pairs, epochs=2, lr=2e-5)

if __name__ == "__main__":
    main()