import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

class SentimentAnalyzer:
    def __init__(self, model_path='model/sentiment_model.h5'):
        self.model = load_model(model_path)
        with open('model/tokenizer.pkl', 'rb') as handle:
            self.tokenizer = pickle.load(handle)
        with open('model/label_encoder.pkl', 'rb') as handle:
            self.le = pickle.load(handle)
        
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.max_length = 100
        
    def preprocess_text(self, text):
        """Clean and preprocess input text"""
        # Convert to lowercase
        text = text.lower()
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        # Tokenize and remove stopwords
        words = text.split()
        words = [self.lemmatizer.lemmatize(word) for word in words if word not in self.stop_words]
        return ' '.join(words)
    
    def predict_sentiment(self, text):
        """Predict sentiment of input text"""
        # Preprocess text
        cleaned_text = self.preprocess_text(text)
        
        # Convert to sequence
        sequence = self.tokenizer.texts_to_sequences([cleaned_text])
        padded_sequence = pad_sequences(sequence, maxlen=self.max_length)
        
        # Make prediction
        prediction = self.model.predict(padded_sequence, verbose=0)
        predicted_class = np.argmax(prediction, axis=1)
        confidence = np.max(prediction)
        
        # Convert back to label
        sentiment = self.le.inverse_transform(predicted_class)[0]
        
        return {
            'sentiment': sentiment,
            'confidence': float(confidence),
            'probabilities': {
                'positive': float(prediction[0][0]),
                'negative': float(prediction[0][1]),
                'neutral': float(prediction[0][2])
            }
        }

def main():
    # Initialize analyzer
    analyzer = SentimentAnalyzer()
    
    print("🤖 AI Sentiment Analyzer")
    print("Type 'quit' to exit\n")
    
    while True:
        text = input("Enter text to analyze: ")
        if text.lower() == 'quit':
            break
            
        result = analyzer.predict_sentiment(text)
        
        print(f"\nText: {text}")
        print(f"Sentiment: {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Probabilities: {result['probabilities']}")
        print("-" * 50)

if __name__ == "__main__":
    main()