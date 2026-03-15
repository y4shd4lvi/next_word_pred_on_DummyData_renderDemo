from flask import Flask, render_template, request
import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load model and tokenizer
with open("text_generation_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Infer max sequence length used during training
max_sequence_len = model.input_shape[1]

def predict_next_words(seed_text, next_words):
    """Predict multiple next words sequentially"""
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')

        predicted_probs = model.predict(token_list, verbose=0)
        predicted_index = np.argmax(predicted_probs, axis=-1)[0]

        # Find the predicted word
        predicted_word = None
        for word, index in tokenizer.word_index.items():
            if index == predicted_index:
                predicted_word = word
                break

        if predicted_word is None:
            break
        seed_text += ' ' + predicted_word
    return seed_text


@app.route("/", methods=["GET", "POST"])
def index():
    output_text = ""
    input_text = ""
    num_words = 1

    if request.method == "POST":
        input_text = request.form["input_text"]
        num_words = int(request.form["num_words"])

        if input_text.strip():
            output_text = predict_next_words(input_text, num_words)

    return render_template("index.html", output_text=output_text, input_text=input_text, num_words=num_words)


if __name__ == "__main__":
    app.run(debug=True)
