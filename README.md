# Next Word Prediction using LSTM

A deep learning project that predicts the **next word in a sentence** using an **LSTM (Long Short-Term Memory)** network built with **PyTorch**.  
The model is trained on a text corpus and learns sequential language patterns so it can generate text word by word from a given seed input.

---

## Project Overview

This project implements a **word-level next word prediction system**.  
Given a short input such as:

```text
what is
```

the model predicts the most likely next word, and can continue generating multiple words to form a sequence.


The project covers the complete pipeline:
- loading and preprocessing text data
- tokenization and vocabulary creation
- generating training sequences
- padding input sequences
- training an LSTM model
- saving the trained model checkpoint
- running inference from the command line

---

## Project Structure

```bash
├── data/
│   └── data.txt                      # Training text corpus
├── next_word_prediction_LSTM.ipynb   # Notebook for preprocessing, training, and experimentation
├── inference.py                      # Loads trained model and generates text
├── next_word_lstm.pth                # Saved model checkpoint
├── requirements.txt                  # Project dependencies
└── README.md                         # Project documentation
```

---

## Tech Stack

- **Python**
- **PyTorch**
- **NLTK**
- **NumPy**
- **Jupyter Notebook**

---

## Installation

Clone the repository:

```bash
git clone https://github.com/SKumar9696/next_word_prediction-LSTM.git
cd next_word_prediction-LSTM
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Current dependencies:

```txt
torch>=1.9.0
nltk>=3.6
numpy>=1.19
```

Download the required NLTK tokenizer resources (first time only):

```python
import nltk
nltk.download("punkt")
nltk.download("punkt_tab")
```
---

## How to Run Inference

Run the inference script:

```bash
python inference.py
```

You will be asked for:
- **seed text**
- **number of words to generate**

---

## Limitations

This project is a good **learning project for NLP and sequence modeling**, but it has some limitations:

- trained on a single text corpus, so vocabulary is limited
- output quality depends strongly on training data quality and size
- greedy decoding (`argmax`) is used instead of more advanced sampling methods
- does not use modern transformer-based architectures
- may generate repetitive or less meaningful text for some prompts

---

## Possible Improvements

- train on a larger and cleaner dataset
- use **GRU** or **Transformer** models for comparison
- add **top-k sampling** or **temperature-based sampling** for better text generation
- create a **Flask/Streamlit web app** for interactive prediction
- add training/validation split and evaluation metrics
- use pretrained embeddings
- package the project with a better folder structure for GitHub

---