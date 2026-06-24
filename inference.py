import torch
import torch.nn as nn
import nltk
from nltk.tokenize import word_tokenize

# ---------------- Download NLTK resources if not available ----------------
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  #for GPU support

class LSTMmodel(nn.Module):                                            #Model class (same as training) 
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Linear(256, vocab_size)

    def forward(self, X):
        x = self.embedding(X)
        output, (hidden, cell) = self.lstm(x)
        last_hidden = hidden[-1]
        out = self.fc(last_hidden)
        return out


# Load checkpoint 
checkpoint = torch.load("next_word_lstm.pth", map_location=device)

vocab = checkpoint["vocab"]
index_to_word = checkpoint["index_to_word"]
max_len = checkpoint["max_len"]

model = LSTMmodel(len(vocab)).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


#  Helper function 
def text_to_indices(tokens, vocab):
    return [vocab.get(word, vocab["<unk>"]) for word in tokens]


#  Predict one next word 
def predict_next_word(model, vocab, index_to_word, text, max_len, device):
    model.eval()

    tokenized_text = word_tokenize(text.lower())
    numerical_text = text_to_indices(tokenized_text, vocab)

    # keep only last max_len-1 tokens
    numerical_text = numerical_text[-(max_len - 1):]

    # left pad to fixed length
    padded_text = [0] * (max_len - 1 - len(numerical_text)) + numerical_text
    padded_text = torch.tensor([padded_text], dtype=torch.long).to(device)

    with torch.no_grad():
        output = model(padded_text)
        pred_index = torch.argmax(output, dim=1).item()

    predicted_word = index_to_word[pred_index]
    return predicted_word


# ---------------- Generate multiple words ----------------
def generate_text(model, vocab, index_to_word, seed_text, max_len, device, num_words=5):
    text = seed_text

    for _ in range(num_words):
        next_word = predict_next_word(model, vocab, index_to_word, text, max_len, device)
        text = text + " " + next_word

    return text


# ---------------- CLI ----------------
if __name__ == "__main__":
    print("Next Word Prediction using LSTM")
    seed_text = input("Enter seed text: ").strip()
    num_words = int(input("How many words to generate? ").strip())

    generated_text = generate_text(
        model=model,
        vocab=vocab,
        index_to_word=index_to_word,
        seed_text=seed_text,
        max_len=max_len,
        device=device,
        num_words=num_words
    )

    print("\nGenerated Text:")
    print(generated_text)