import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from data_loader import load_imdb_data
from model import SentimentLSTM
from train import IMDBDataset


def evaluate_model():
    print("Loading saved model...")
    checkpoint = torch.load(
        "models/sentiment_lstm.pth",
        map_location="cpu",
        weights_only=False
    )

    vocab = checkpoint["vocab"]

    model = SentimentLSTM(
        vocab_size=len(vocab)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()
    print("Model loaded successfully!")
    dataset = load_imdb_data()
    test_dataset = IMDBDataset(
        dataset["test"],
        vocab,
        max_length=200
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False
    )

    all_predictions = []
    all_labels = []

    print("\nEvaluating model...")

    with torch.no_grad():
        for batch_idx, (texts, lengths, labels) in enumerate(test_loader):

            outputs = model(
                texts,
                lengths
            ).squeeze(1)

            probabilities = torch.sigmoid(outputs)

            predictions = (
                probabilities >= 0.5
            ).float()

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"Processed {batch_idx + 1}/{len(test_loader)} batches"
                )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions
    )

    recall = recall_score(
        all_labels,
        all_predictions
    )

    f1 = f1_score(
        all_labels,
        all_predictions
    )

    print("\n==============================")
    print("Evaluation Results")
    print("==============================")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("==============================")


if __name__ == "__main__":
    evaluate_model()