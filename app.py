import numpy as np
import tensorflow as tf
import pickle
import os
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load Model and Tokenizers (Only Hindi)
model = load_model('models/translator_model.h5')
with open('models/encoder_tokenizer.pkl', 'rb') as f:
    eng_tk = pickle.load(f)
with open('models/decoder_tokenizer.pkl', 'rb') as f:
    hin_tk = pickle.load(f)

rev_hin_index = {v: k for k, v in hin_tk.word_index.items()}
max_seq_len = 20

def translate_logic(sentence):
    if not sentence.strip(): return ""
    input_seq = eng_tk.texts_to_sequences([sentence.lower()])
    input_padded = pad_sequences(input_seq, maxlen=max_seq_len, padding='post')
    decoder_input_matrix = np.zeros((1, max_seq_len))
    decoder_input_matrix[0, 0] = hin_tk.word_index.get('starttoken', 1)
    
    translated_words = []
    for i in range(1, max_seq_len):
        predictions = model.predict([input_padded, decoder_input_matrix], verbose=0)
        sampled_token_index = np.argmax(predictions[0, i-1, :])
        sampled_word = rev_hin_index.get(sampled_token_index, '')
        if sampled_word == 'endtoken' or sampled_word == '': break
        translated_words.append(sampled_word)
        if i < max_seq_len: decoder_input_matrix[0, i] = sampled_token_index
    return " ".join(translated_words)
# --- app.py ke routes aur HTML part ---

@app.route('/', methods=['GET', 'POST'])
def index():
    res = ""
    orig = ""
    if request.method == 'POST':
        orig = request.form.get('english_text', '')
        res = translate_logic(orig)
    
    return f'''
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>AI Language Translator</title>
        <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap" rel="stylesheet">
        <style>
            * {{ margin: 0; padding: 0; box-sizing: border-box; font-family: 'Poppins', sans-serif; }}
            
            body {{ 
                background: linear-gradient(135deg, #fdf2f4 0%, #ffeef0 100%); 
                height: 100vh; 
                display: flex; 
                justify-content: center; 
                align-items: center; 
            }}

            .container {{
                background: rgba(255, 255, 255, 0.9);
                backdrop-filter: blur(10px);
                padding: 40px;
                border-radius: 30px;
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.05);
                width: 100%;
                max-width: 500px;
                border: 1px solid rgba(245, 108, 128, 0.2);
                text-align: center;
            }}

            h2 {{
                color: #F56C80;
                font-weight: 600;
                margin-bottom: 30px;
                font-size: 28px;
                letter-spacing: -0.5px;
            }}

            .input-group {{ margin-bottom: 25px; text-align: left; }}
            
            label {{
                font-size: 14px;
                color: #888;
                margin-left: 10px;
                font-weight: 400;
            }}

            input[type="text"] {{
                width: 100%;
                padding: 15px 20px;
                border-radius: 15px;
                border: 2px solid #eee;
                outline: none;
                font-size: 16px;
                transition: 0.3s;
                margin-top: 8px;
            }}

            input[type="text"]:focus {{
                border-color: #F56C80;
                box-shadow: 0 0 15px rgba(245, 108, 128, 0.1);
            }}

            button {{
                background: linear-gradient(135deg, #F56C80 0%, #d45669 100%);
                color: white;
                border: none;
                padding: 15px 40px;
                border-radius: 15px;
                font-size: 16px;
                font-weight: 600;
                cursor: pointer;
                transition: 0.4s;
                width: 100%;
                box-shadow: 0 10px 20px rgba(245, 108, 128, 0.3);
            }}

            button:hover {{
                transform: translateY(-3px);
                box-shadow: 0 15px 25px rgba(245, 108, 128, 0.4);
            }}

            .result-container {{
                margin-top: 35px;
                padding: 20px;
                background: #fff9fa;
                border-radius: 18px;
                border: 2px dashed #F56C80;
                position: relative;
            }}

            .result-label {{
                position: absolute;
                top: -12px;
                left: 20px;
                background: #F56C80;
                color: white;
                padding: 2px 12px;
                font-size: 12px;
                border-radius: 20px;
                text-transform: uppercase;
                letter-spacing: 1px;
            }}

            .result-text {{
                font-size: 24px;
                color: #333;
                font-weight: 500;
                margin-top: 10px;
                min-height: 36px;
            }}

            .footer-note {{
                margin-top: 25px;
                font-size: 11px;
                color: #bbb;
                text-transform: uppercase;
                letter-spacing: 2px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h2>AI Translator</h2>
            
            <form method="post">
                <div class="input-group">
                    <label>Enter English Text</label>
                    <input type="text" name="english_text" placeholder="e.g. How are you?" value="{orig}" required autocomplete="off">
                </div>
                
                <button type="submit">Translate to Hindi</button>
            </form>

            <div class="result-container">
                <span class="result-label">Hindi Translation</span>
                <div class="result-text">{'---' if not res else res}</div>
            </div>

            <div class="footer-note">Powered by RNN Deep Learning</div>
        </div>
    </body>
    </html>
    '''

if __name__ == '__main__':
    app.run(debug=True)
