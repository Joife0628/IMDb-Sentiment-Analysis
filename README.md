# IMDb Movie Review Sentiment Analysis using Deep Learning

## Project Overview

This project aims to use the IMDb movie review dataset to build a deep learning model for sentiment classification of movie reviews. The system will classify user reviews into two categories:

- Positive
- Negative

The project is implemented in Python using PyTorch and will include model training, evaluation, and a simple web application for sentiment prediction.

---

## Objectives

The objectives of this project are:

- Build an end-to-end sentiment analysis pipeline.
- Compare different deep learning models.
- Evaluate model performance using multiple metrics.
- Develop a simple web interface for prediction.

---

## Dataset

Dataset:

IMDb Large Movie Review Dataset

- 25,000 training reviews
- 25,000 testing reviews
- Binary sentiment classification

Dataset source will be cited in the References section.

---

## Planned Models

Current plan:

- Baseline Embedding Model
- LSTM
- (Optional) BiLSTM

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

---

## Current Progress

- Project environment configured
- PyTorch environment established
- IMDb dataset downloaded
- Repository initialized
- Project structure created

---

## Repository Structure

```
IMDb-Sentiment-Analysis/
│
├── data/
├── models/
├── notebooks/
├── outputs/
├── src/
└── README.md
```

---

## Future Work

- Data preprocessing
- Vocabulary construction
- LSTM implementation
- Model training
- Performance evaluation
- Streamlit web application

## Model

The project uses an LSTM-based neural network implemented in PyTorch.

Main components:

- Text cleaning and tokenization
- Vocabulary size: 20,000
- Maximum sequence length: 200
- Embedding dimension: 128
- LSTM hidden dimension: 128
- Binary sentiment classification
- Padding-aware sequence processing using `pack_padded_sequence`

---

## Training

The model was trained on 25,000 labeled IMDb movie reviews.

Training configuration:

- Optimizer: Adam
- Learning rate: 0.0005
- Batch size: 32
- Epochs: 5
- Loss function: BCEWithLogitsLoss

The final training loss decreased to approximately 0.3740.

---

## Evaluation Results

The trained model was evaluated on 25,000 IMDb test reviews.

| Metric | Score |
|---|---:|
| Accuracy | 82.42% |
| Precision | 80.97% |
| Recall | 84.78% |
| F1 Score | 82.83% |

The results show that the LSTM model can successfully classify positive and negative movie reviews with reasonable performance.

---

## Web Application

A Streamlit web application is included for interactive sentiment prediction.

Users can enter a movie review, and the application returns:

- Predicted sentiment: Positive or Negative
- Prediction confidence

Run the application with:

```bash
streamlit run src/app.py