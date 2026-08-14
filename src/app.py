import streamlit as st
import torch

from data_loader import encode_text
from model import SentimentLSTM


@st.cache_resource
def load_model_and_vocab():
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
    return model, vocab


def predict_sentiment(text, model, vocab):
    encoded_text, length = encode_text(
        text,
        vocab,
        max_length=200
    )

    encoded_text = encoded_text.unsqueeze(0)

    lengths = torch.tensor([length])

    with torch.no_grad():
        output = model(
            encoded_text,
            lengths
        ).squeeze()

        probability = torch.sigmoid(output).item()

    if probability >= 0.5:
        prediction = "Positive"
        confidence = probability
    else:
        prediction = "Negative"
        confidence = 1 - probability

    return prediction, confidence

st.set_page_config(
    page_title="IMDb Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 IMDb Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review below and the LSTM model will "
    "predict whether the sentiment is positive or negative."
)

model, vocab = load_model_and_vocab()

review = st.text_area(
    "Movie Review",
    placeholder="Example: I really enjoyed this movie. The acting was excellent!",
    height=180
)

if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a movie review.")

    else:
        prediction, confidence = predict_sentiment(
            review,
            model,
            vocab
        )
        st.subheader("Prediction")
        if prediction == "Positive":
            st.success(f"Positive 😊")
        else:
            st.error(f"Negative 😞")
        st.write(
            f"Confidence: **{confidence * 100:.2f}%**"
        )