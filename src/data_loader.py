import re
from collections import Counter
import torch
from datasets import load_dataset

def load_imdb_data():
    print("Loading IMDb dataset...")
    dataset = load_dataset("stanfordnlp/imdb")
    print("Dataset loaded successfully!")
    print(dataset)
    return dataset

def clean_text(text):
    text = re.sub(r"<.*?>", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text):
    text = clean_text(text)
    return text.split()

def build_vocab(dataset, max_vocab_size=20000):
    counter = Counter()
    for example in dataset["train"]:
        tokens = tokenize(example["text"])
        counter.update(tokens)
    most_common_words = counter.most_common(max_vocab_size - 2)
    vocab = {
        "<PAD>": 0,
        "<UNK>": 1
    }
    for word, _ in most_common_words:
        vocab[word] = len(vocab)
    return vocab

def encode_text(text, vocab, max_length=200):
    tokens = tokenize(text)
    token_ids = [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens
    ]
    token_ids = token_ids[:max_length]
    length = len(token_ids)
    if len(token_ids) < max_length:
        token_ids += [vocab["<PAD>"]] * (max_length - len(token_ids))
    return torch.tensor(token_ids, dtype=torch.long), length

if __name__ == "__main__":
    dataset = load_imdb_data()
    sample_text = dataset["train"][0]["text"]
    print("\nOriginal text:")
    print(sample_text)
    print("\nCleaned text:")
    print(clean_text(sample_text))
    print("\nBuilding vocabulary...")
    vocab = build_vocab(dataset)
    print("Vocabulary size:", len(vocab))
    print("\nSample tokens:")
    tokens = tokenize(sample_text)
    print(tokens[:20])
    print("\nSample token IDs:")
    token_ids = [vocab.get(token, vocab["<UNK>"]) for token in tokens[:20]]
    print(token_ids)
    encoded, length = encode_text(sample_text, vocab)
    print("\nEncoded review shape:")
    print(encoded.shape)
    print("\nOriginal sequence length:")
    print(length)
    print("\nFirst 20 encoded values:")
    print(encoded[:20])