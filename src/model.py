import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class SentimentLSTM(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=128,
        output_dim=1,
        num_layers=1,
        dropout=0.3
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_dim,
            output_dim
        )

    def forward(self, text, lengths):
        embedded = self.embedding(text)

        packed_embedded = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed_embedded)

        hidden = hidden[-1]
        hidden = self.dropout(hidden)

        output = self.fc(hidden)

        return output


if __name__ == "__main__":
    vocab_size = 10000
    batch_size = 4
    sequence_length = 100

    model = SentimentLSTM(vocab_size=vocab_size)

    dummy_input = torch.randint(
        0,
        vocab_size,
        (batch_size, sequence_length)
    )

    dummy_lengths = torch.tensor([100, 80, 60, 40])

    output = model(dummy_input, dummy_lengths)

    print(model)
    print("\nInput shape:", dummy_input.shape)
    print("Output shape:", output.shape)