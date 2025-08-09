# ml_service/app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import pickle
import os
import requests
import zipfile
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

class FakeNewsDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))
        self.model = LogisticRegression(max_iter=1000)
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.is_trained = False

    def preprocess_text(self, text):
        """Clean and preprocess text data"""
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove special characters and digits, keep spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        # Remove stopwords and stem
        words = text.split()
        words = [self.stemmer.stem(word) for word in words if word not in self.stop_words and len(word) > 2]

        return ' '.join(words)

    def download_kaggle_dataset(self):
        """Load ISOT Fake News Dataset or other real datasets"""
        print("Looking for ISOT Fake News Dataset...")
        
        # Check for ISOT dataset files (Fake.csv and True.csv)
        fake_path = "datasets/Fake.csv"
        true_path = "datasets/True.csv"
        
        # Also check for common alternative names
        alt_paths = [
            ("datasets/fake.csv", "datasets/true.csv"),
            ("datasets/fake.csv", "datasets/real.csv"),
            ("datasets/Fake.csv", "datasets/Real.csv")
        ]
        
        # Try ISOT dataset first
        if os.path.exists(fake_path) and os.path.exists(true_path):
            return self.process_isot_dataset(fake_path, true_path)
        
        # Try alternative names
        for fake_alt, true_alt in alt_paths:
            if os.path.exists(fake_alt) and os.path.exists(true_alt):
                return self.process_isot_dataset(fake_alt, true_alt)
        
        # Look for any processed dataset
        processed_paths = [
            "datasets/processed_fake_news_dataset.csv",
            "datasets/processed_dataset.csv"
        ]
        
        for path in processed_paths:
            if os.path.exists(path):
                print(f"Found processed dataset at: {path}")
                try:
                    df = pd.read_csv(path)
                    if 'text' in df.columns and 'label' in df.columns:
                        print(f"Successfully loaded {len(df)} samples from {path}")
                        return df
                except Exception as e:
                    print(f"Error loading {path}: {e}")
                    continue
        
        print("No ISOT dataset found, using enhanced dummy dataset...")
        print("Place Fake.csv and True.csv in datasets/ folder to use real data")
        return self.create_enhanced_dataset()
    
    def process_isot_dataset(self, fake_path, true_path):
        """Process ISOT Fake News Dataset (Fake.csv + True.csv)"""
        try:
            print("Processing ISOT Fake News Dataset...")
            
            # Read fake news
            print(f"Reading fake news from: {fake_path}")
            fake_df = pd.read_csv(fake_path)
            fake_df['label'] = 0  # Fake = 0
            
            # Read real news
            print(f"Reading real news from: {true_path}")
            real_df = pd.read_csv(true_path)
            real_df['label'] = 1  # Real = 1
            
            print(f"Fake news samples: {len(fake_df)}")
            print(f"Real news samples: {len(real_df)}")
            
            # Combine datasets
            combined_df = pd.concat([fake_df, real_df], ignore_index=True)
            
            # ISOT dataset typically has 'title' and 'text' columns
            # Combine title and text for better training
            if 'title' in combined_df.columns and 'text' in combined_df.columns:
                print("Combining title and text columns...")
                combined_df['content'] = combined_df['title'].fillna('') + " " + combined_df['text'].fillna('')
            elif 'title' in combined_df.columns:
                combined_df['content'] = combined_df['title']
            elif 'text' in combined_df.columns:
                combined_df['content'] = combined_df['text']
            else:
                print("Error: No suitable text columns found!")
                print("Available columns:", list(combined_df.columns))
                return None
            
            # Create final dataset
            final_df = combined_df[['content', 'label']].copy()
            final_df.columns = ['text', 'label']
            
            # Clean dataset
            final_df = final_df.dropna()
            final_df = final_df[final_df['text'].str.len() > 50]  # Remove very short articles
            
            # Remove duplicates
            final_df = final_df.drop_duplicates(subset=['text'])
            
            # Shuffle dataset
            final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
            
            print(f"Final processed dataset: {len(final_df)} samples")
            print(f"Fake news: {sum(final_df['label'] == 0)}")
            print(f"Real news: {sum(final_df['label'] == 1)}")
            
            # Save processed dataset for future use
            output_path = "datasets/processed_isot_dataset.csv"
            final_df.to_csv(output_path, index=False)
            print(f"Saved processed dataset to: {output_path}")
            
            return final_df
            
        except Exception as e:
            print(f"Error processing ISOT dataset: {e}")
            return None

    def create_enhanced_dataset(self):
        """Create a more realistic dataset for training"""
        print("Creating enhanced dataset...")
        
        # More realistic fake news examples
        fake_news = [
            # Conspiracy theories
            "Government secretly controls weather using HAARP technology to manipulate elections",
            "5G towers are being used to control human minds through electromagnetic frequencies",
            "Chemtrails contain mind control chemicals sprayed by shadow government agencies",
            "Vaccines contain microchips designed to track and control population movements",
            "Moon landing was completely staged in Hollywood studio with paid actors",
            
            # Health misinformation
            "Drinking bleach cures all types of cancer and viral infections naturally",
            "Essential oils can completely replace all modern medicine and pharmaceuticals",
            "Doctors hide simple cure for diabetes to maintain pharmaceutical industry profits",
            "Microwaving food destroys DNA and causes immediate cellular damage",
            "Fluoride in water supply is government plot to reduce intelligence levels",
            
            # Technology fear-mongering
            "WiFi radiation causes brain tumors in children within months of exposure",
            "Social media platforms use AI to brainwash users into political compliance",
            "Smartphone cameras are secretly recording everything for government surveillance",
            "Electric cars explode randomly and government covers up safety reports",
            "Internet cookies can steal your identity and empty bank accounts",
            
            # Economic conspiracy
            "Banks secretly print unlimited money to crash global economy deliberately",
            "Cryptocurrency was invented by aliens to destabilize human financial systems",
            "Stock market is completely controlled by time travelers from future",
            "Gold prices are artificially suppressed by underground lizard people society",
            "Credit scores are designed to keep poor people permanently in debt",
            
            # Political misinformation
            "Election voting machines can be hacked remotely by foreign governments",
            "Politicians are replaced by identical clones after taking office",
            "Secret society controls all world leaders through blackmail and bribery",
            "United Nations plans to establish one world government by 2025",
            "Immigration statistics are completely fabricated to hide invasion plans"
        ]

        # More realistic real news examples
        real_news = [
            # Science and technology
            "Researchers develop new method for early detection of Alzheimer's disease",
            "Climate change continues to affect agricultural yields across multiple regions",
            "Scientists discover potential treatment for rare genetic disorders",
            "New archaeological findings provide insights into ancient civilizations",
            "Technology companies invest in renewable energy infrastructure development",
            
            # Health and medicine
            "Medical study shows benefits of regular exercise for mental health",
            "Healthcare workers report increased stress levels during ongoing challenges",
            "New drug shows promise in clinical trials for treating depression",
            "Vaccination programs help reduce spread of preventable diseases",
            "Healthy diet linked to reduced risk of cardiovascular disease",
            
            # Economics and business
            "Economic indicators show mixed signals for upcoming fiscal quarter",
            "Small businesses adapt to changing consumer preferences and market conditions",
            "Employment rates vary significantly across different industry sectors",
            "Supply chain disruptions continue to affect manufacturing and retail",
            "Housing market experiences regional variations in prices and availability",
            
            # Social issues
            "Educational institutions implement new programs to improve student outcomes",
            "Community organizations work to address local food insecurity issues",
            "Public transportation systems undergo modernization and expansion projects",
            "Environmental conservation efforts show positive results in protected areas",
            "Local governments address infrastructure maintenance and improvement needs",
            
            # International news
            "International cooperation essential for addressing global climate challenges",
            "Trade agreements between countries aim to boost economic development",
            "Diplomatic efforts continue to resolve regional conflicts peacefully",
            "Cultural exchange programs promote understanding between different nations",
            "International organizations coordinate humanitarian aid for disaster relief"
        ]

        # Create variations and expand dataset
        all_fake = []
        all_real = []
        
        # Add variations to make dataset larger
        for fake in fake_news:
            all_fake.extend([
                fake,
                fake.replace("Government", "Federal authorities"),
                fake.replace("secretly", "allegedly"),
                f"Breaking news: {fake}",
                f"Exclusive report reveals {fake.lower()}"
            ])
        
        for real in real_news:
            all_real.extend([
                real,
                real.replace("New", "Recent"),
                real.replace("study", "research"),
                f"Report: {real}",
                f"Analysis shows {real.lower()}"
            ])

        # Create DataFrame
        data = all_fake + all_real
        labels = [0] * len(all_fake) + [1] * len(all_real)  # 0 = fake, 1 = real
        
        df = pd.DataFrame({'text': data, 'label': labels})
        
        # Shuffle the dataset
        df = df.sample(frac=1).reset_index(drop=True)
        
        print(f"Created dataset with {len(df)} samples")
        print(f"Fake news samples: {len(all_fake)}")
        print(f"Real news samples: {len(all_real)}")
        
        return df

    def load_real_dataset_from_file(self, filepath):
        """Load dataset from CSV file if available"""
        try:
            if filepath.endswith('.csv'):
                df = pd.read_csv(filepath)
                
                # Handle different possible column names
                text_col = None
                label_col = None
                
                # Common column name patterns
                text_columns = ['text', 'title', 'content', 'news', 'article', 'body']
                label_columns = ['label', 'fake', 'target', 'class', 'category']
                
                for col in df.columns.str.lower():
                    if any(tc in col for tc in text_columns):
                        text_col = df.columns[df.columns.str.lower() == col][0]
                    if any(lc in col for lc in label_columns):
                        label_col = df.columns[df.columns.str.lower() == col][0]
                
                if text_col and label_col:
                    df = df[[text_col, label_col]].rename(columns={text_col: 'text', label_col: 'label'})
                    
                    # Standardize labels (ensure 0 = fake, 1 = real)
                    unique_labels = df['label'].unique()
                    if len(unique_labels) == 2:
                        if set(unique_labels) == {'fake', 'real'}:
                            df['label'] = df['label'].map({'fake': 0, 'real': 1})
                        elif set(unique_labels) == {'FAKE', 'REAL'}:
                            df['label'] = df['label'].map({'FAKE': 0, 'REAL': 1})
                        elif set(unique_labels) == {0, 1}:
                            pass  # Already in correct format
                        elif set(unique_labels) == {'True', 'False'}:
                            df['label'] = df['label'].map({'False': 0, 'True': 1})
                    
                    print(f"Loaded {len(df)} samples from {filepath}")
                    return df
                else:
                    print(f"Could not identify text and label columns in {filepath}")
                    return None
                    
        except Exception as e:
            print(f"Error loading dataset from {filepath}: {e}")
            return None

    def train_model(self, dataset_path=None):
        """Train the fake news detection model"""
        print("Training fake news detection model...")

        # Try to load real dataset if path provided
        if dataset_path and os.path.exists(dataset_path):
            df = self.load_real_dataset_from_file(dataset_path)
            if df is None:
                print("Failed to load real dataset, using enhanced dummy data...")
                df = self.create_enhanced_dataset()
        else:
            # Try to download real dataset, fallback to enhanced dummy
            df = self.download_kaggle_dataset()

        # Remove any rows with missing data
        df = df.dropna().reset_index(drop=True)
        
        # Ensure minimum text length
        df = df[df['text'].str.len() > 20].reset_index(drop=True)

        # LIMIT DATASET SIZE FOR FASTER TRAINING
        if len(df) > 10000:
            print(f"Large dataset detected ({len(df)} samples). Using subset for faster training...")
            df = df.sample(n=10000, random_state=42).reset_index(drop=True)

        print(f"Training on {len(df)} samples...")

        # Preprocess text with progress
        print("Preprocessing text data...")
        processed_texts = []
        batch_size = 1000
        
        for i in range(0, len(df), batch_size):
            batch = df.iloc[i:i+batch_size]
            batch_processed = batch['text'].apply(self.preprocess_text)
            processed_texts.extend(batch_processed.tolist())
            print(f"Processed {min(i+batch_size, len(df))}/{len(df)} texts...")
        
        df['cleaned_text'] = processed_texts
        
        # Remove empty processed texts
        df = df[df['cleaned_text'].str.len() > 0].reset_index(drop=True)

        # Split data
        X = df['cleaned_text']
        y = df['label']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print("Vectorizing text...")
        # Use smaller feature set for faster training
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 1))
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        print("Training model...")
        # Train model
        self.model.fit(X_train_vec, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model trained with accuracy: {accuracy:.4f}")
        print(f"Training completed successfully!")

        self.is_trained = True

        # Save model and vectorizer
        self.save_model()
        
        return accuracy

    def save_model(self):
        """Save trained model and vectorizer"""
        os.makedirs('models', exist_ok=True)
        
        with open('models/vectorizer.pkl', 'wb') as f:
            pickle.dump(self.vectorizer, f)
        with open('models/model.pkl', 'wb') as f:
            pickle.dump(self.model, f)
            
        print("Model saved successfully!")

    def load_model(self):
        """Load pre-trained model and vectorizer"""
        try:
            with open('models/vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            with open('models/model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            self.is_trained = True
            print("Model loaded successfully!")
            return True
        except FileNotFoundError:
            print("No saved model found. Training new model...")
            return False

    def predict(self, text):
        """Predict if news is fake or real"""
        if not self.is_trained:
            return {"error": "Model not trained", "success": False}

        # Preprocess text
        cleaned_text = self.preprocess_text(text)

        if not cleaned_text.strip():
            return {
                "success": False,
                "prediction": "uncertain",
                "confidence": 0.5,
                "message": "Unable to analyze empty or invalid text"
            }

        # Vectorize
        text_vec = self.vectorizer.transform([cleaned_text])

        # Predict
        prediction = self.model.predict(text_vec)[0]
        probability = self.model.predict_proba(text_vec)[0]
        confidence = max(probability)

        result = {
            "prediction": "real" if prediction == 1 else "fake",
            "confidence": float(confidence),
            "probability_fake": float(probability[0]),
            "probability_real": float(probability[1])
        }

        return result

# Initialize detector
detector = FakeNewsDetector()

# Load or train model on startup
if not detector.load_model():
    detector.train_model()

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy", "model_trained": detector.is_trained})

@app.route('/predict', methods=['POST'])
def predict_news():
    try:
        data = request.get_json()

        if not data or 'text' not in data:
            return jsonify({"success": False, "error": "No text provided"}), 400

        text = data['text'].strip()

        if len(text) < 10:
            return jsonify({"success": False, "error": "Text too short for analysis"}), 400

        if len(text) > 10000:
            return jsonify({"success": False, "error": "Text too long. Please limit to 10,000 characters"}), 400

        result = detector.predict(text)

        if "error" in result:
            return jsonify(result), 500

        return jsonify({
            "success": True,
            "prediction": result["prediction"],
            "confidence": result["confidence"]
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/retrain', methods=['POST'])
def retrain_model():
    try:
        # Check if custom dataset path is provided
        data = request.get_json() or {}
        dataset_path = data.get('dataset_path', None)
        
        accuracy = detector.train_model(dataset_path)
        return jsonify({
            "success": True, 
            "message": "Model retrained successfully",
            "accuracy": accuracy
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/dataset-info', methods=['GET'])
def dataset_info():
    """Get information about available datasets"""
    return jsonify({
        "supported_formats": ["CSV"],
        "required_columns": ["text (content)", "label (0=fake, 1=real)"],
        "example_datasets": [
            "fake-news-detection datasets from Kaggle",
            "LIAR dataset",
            "FakeNewsNet dataset"
        ],
        "upload_instructions": "Use /retrain endpoint with dataset_path parameter"
    })

if __name__ == '__main__':
    print("Starting Enhanced Fake News Detection ML Service...")
    print("Available endpoints:")
    print("- GET /health - Check service health")
    print("- POST /predict - Predict if news is fake or real")
    print("- POST /retrain - Retrain model (optionally with custom dataset)")
    print("- GET /dataset-info - Get dataset requirements info")
    print("\nTo use real datasets:")
    print("1. Download CSV dataset with 'text' and 'label' columns")
    print("2. Call /retrain with dataset_path parameter")
    app.run(debug=True, host='0.0.0.0', port=5000)