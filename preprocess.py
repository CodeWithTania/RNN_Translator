import pickle
import os
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def tokenize_and_pad(texts, max_len=20):
    # for hindi 
    tokenizer = Tokenizer(filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n')
    
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    
    # Padding 'post' rakhi hai taake model sequence ko sahi se read kare
    padded = pad_sequences(sequences, maxlen=max_len, padding='post')
    
    return padded, tokenizer

def save_tokenizer(tokenizer, name):
    # Models folder check karke tokenizer save karna
    if not os.path.exists('models'):
        os.makedirs('models')
    
    with open(f'models/{name}_tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    print(f">>> {name} Tokenizer save ho gaya hai.")