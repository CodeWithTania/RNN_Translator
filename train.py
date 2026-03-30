import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense
from tensorflow.keras.models import Model
from utils import load_data
from preprocess import tokenize_and_pad, save_tokenizer

# --- STEP 0: DEBUG PRINT ---
print(">>> Program Shuru Ho Gaya Hai...")

# Settings
num_samples = 10000
max_seq_len = 20
latent_dim = 256
dataset_path = 'data/hin.txt'

# --- STEP 1: CHECK IF FILE EXISTS ---
if not os.path.exists(dataset_path):
    print(f"!!! ERROR: File '{dataset_path}' nahi mili. Check karein ke folder sahi hai.")
    exit()

print(">>> Data load ho raha hai...")
input_texts, target_texts = load_data(dataset_path, num_samples)

print(f">>> {len(input_texts)} sentences mil gaye hain. Tokenization shuru...")
X_enc, enc_tokenizer = tokenize_and_pad(input_texts, max_len=max_seq_len)
X_dec, dec_tokenizer = tokenize_and_pad(target_texts, max_len=max_seq_len)

save_tokenizer(enc_tokenizer, 'encoder')
save_tokenizer(dec_tokenizer, 'decoder')

Y_dec = np.zeros_like(X_dec)
Y_dec[:, :-1] = X_dec[:, 1:] 

# --- STEP 2: MODEL ARCHITECTURE ---
input_vocab = len(enc_tokenizer.word_index) + 1
target_vocab = len(dec_tokenizer.word_index) + 1

enc_inputs = Input(shape=(max_seq_len,))
enc_emb = Embedding(input_vocab, latent_dim)(enc_inputs)
_, state_h, state_c = LSTM(latent_dim, return_state=True)(enc_emb)
encoder_states = [state_h, state_c]

dec_inputs = Input(shape=(max_seq_len,))
dec_emb = Embedding(target_vocab, latent_dim)(dec_inputs)
dec_lstm = LSTM(latent_dim, return_sequences=True, return_state=True)
dec_outputs, _, _ = dec_lstm(dec_emb, initial_state=encoder_states)
dec_dense = Dense(target_vocab, activation='softmax')
dec_outputs = dec_dense(dec_outputs)

model = Model([enc_inputs, dec_inputs], dec_outputs)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print(">>> Model build ho gaya. Training shuru ho rahi hai...")
# --- STEP 3: TRAINING ---
model.fit([X_enc, X_dec], Y_dec, batch_size=64, epochs=30, validation_split=0.2)

model.save('models/translator_model.h5')
print(">>> MUBARAK HO! Model train ho kar save ho gaya hai.")