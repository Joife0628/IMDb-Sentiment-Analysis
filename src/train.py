import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from data_loader import load_imdb_data, build_vocab, encode_text
from model import SentimentLSTM


class IMDBDataset(Dataset):
    def __init__(self, hf_dataset, vocab, max_length=200):
        self.dataset = hf_dataset
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]

        text = example["text"]
        label = example["label"]

        encoded_text, length = encode_text(
            text,
            self.vocab,
            self.max_length
        )

        label = torch.tensor(
            label,
            dtype=torch.float32
        )

        return encoded_text, length, label


if __name__ == "__main__":
    print("Loading dataset...")
    dataset = load_imdb_data()
    print("\nBuilding vocabulary...")
    vocab = build_vocab(dataset)
    print("Vocabulary size:", len(vocab))
    train_dataset = IMDBDataset(
        dataset["train"],
        vocab,
        max_length=200
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    model = SentimentLSTM(
        vocab_size=len(vocab)
    )

    texts, lengths, labels = next(iter(train_loader))
    print("\nBatch text shape:")
    print(texts.shape)
    print("\nBatch lengths shape:")
    print(lengths.shape)
    print("\nBatch label shape:")
    print(labels.shape)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=0.0005
    )

    epochs = 5
    print("\nStarting training...")

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for batch_idx, (texts, lengths, labels) in enumerate(train_loader):

            optimizer.zero_grad()

            outputs = model(
                texts,
                lengths
            ).squeeze(1)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs}, "
                    f"Batch {batch_idx + 1}/{len(train_loader)}, "
                    f"Loss: {loss.item():.4f}"
                )

        average_loss = total_loss / len(train_loader)

        print(
            f"\nEpoch {epoch + 1} completed. "
            f"Average Loss: {average_loss:.4f}"
        )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab": vocab
        },
        "models/sentiment_lstm.pth"
    )

    print("\nModel saved to models/sentiment_lstm.pth")
    print("\nTraining completed!")