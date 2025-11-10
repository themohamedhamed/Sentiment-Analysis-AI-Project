import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

# Download required NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

class SentimentModelTrainer:
    def __init__(self):
        self.model = None
        self.tokenizer = Tokenizer(num_words=5000, oov_token='<OOV>')
        self.le = LabelEncoder()
        self.max_length = 100
        self.vocab_size = 5000
        self.embedding_dim = 100
        
    def create_sample_data(self):
        """Create sample training data"""
        data = {
            'text': [
                'I love this product! It is amazing and works perfectly.',
                'This is the worst experience I have ever had.',
                'The product is okay, nothing special but it works.',
                'Absolutely fantastic! Would recommend to everyone.',
                'Terrible quality, very disappointed with the purchase.',
                'It is a decent product for the price.',
                'Outstanding performance and great value for money.',
                'Poor customer service and bad product quality.',
                'The item meets my expectations, good enough.',
                'Excellent! Better than I expected.',
                'Not good at all, would not buy again.',
                'Average product, does the job but could be better.',
                'Brilliant! Exceeded all my expectations.',
                'Very poor quality, broke after first use.',
                'Satisfactory product, meets basic requirements.',
                'I am extremely happy with this purchase!',
                'Waste of money, completely useless.',
                'Good product, reliable and efficient.',
                'Horrible experience, never buying again.',
                'Nice product, works as advertised.'
            ],
            'sentiment': [
                'positive', 'negative', 'neutral', 'positive', 'negative',
                'neutral', 'positive', 'negative', 'neutral', 'positive',
                'negative', 'neutral', 'positive', 'negative', 'neutral',
                'positive', 'negative', 'positive', 'negative', 'positive'
            ]
        }
        return pd.DataFrame(data)
    
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        lemmatizer = WordNetLemmatizer()
        stop_words = set(stopwords.words('english'))
        
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        words = text.split()
        words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
        return ' '.join(words)
    
    def prepare_data(self, df):
        """Prepare data for training"""
        # Preprocess texts
        df['cleaned_text'] = df['text'].apply(self.preprocess_text)
        
        # Tokenize texts
        self.tokenizer.fit_on_texts(df['cleaned_text'])
        sequences = self.tokenizer.texts_to_sequences(df['cleaned_text'])
        X = pad_sequences(sequences, maxlen=self.max_length)
        
        # Encode labels
        y = self.le.fit_transform(df['sentiment'])
        
        return X, y
    
    def build_model(self):
        """Build the neural network model"""
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim, input_length=self.max_length),
            LSTM(64, dropout=0.2, recurrent_dropout=0.2),
            Dense(32, activation='relu'),
            Dropout(0.5),
            Dense(3, activation='softmax')  # 3 classes: positive, negative, neutral
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, X, y, epochs=50):
        """Train the model"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.model = self.build_model()
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=32,
            validation_data=(X_test, y_test),
            verbose=1
        )
        
        return history, X_test, y_test
    
    def save_model(self, model_path='model/sentiment_model.h5'):
        """Save the trained model and preprocessing objects"""
        import os
        os.makedirs('model', exist_ok=True)
        
        self.model.save(model_path)
        with open('model/tokenizer.pkl', 'wb') as handle:
            pickle.dump(self.tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with open('model/label_encoder.pkl', 'wb') as handle:
            pickle.dump(self.le, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
        print(f"Model saved to {model_path}")
        print("Tokenizer and label encoder saved")

def main():
    print("🚀 Training Sentiment Analysis Model...")
    
    # Initialize trainer
    trainer = SentimentModelTrainer()
    
    # Create and prepare data
    print("📊 Creating sample data...")
    df = trainer.create_sample_data()
    X, y = trainer.prepare_data(df)
    
    # Train model
    print("🎯 Training model...")
    history, X_test, y_test = trainer.train(X, y, epochs=50)
    
    # Evaluate model
    test_loss, test_accuracy = trainer.model.evaluate(X_test, y_test, verbose=0)
    print(f"\n📈 Test Accuracy: {test_accuracy:.2%}")
    print(f"📈 Test Loss: {test_loss:.4f}")
    
    # Save model
    trainer.save_model()
    
    print("\n✅ Training completed! Model is ready for use.")

if __name__ == "__main__":
    main()