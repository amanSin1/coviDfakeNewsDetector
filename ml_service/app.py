# ml_service/app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import pickle
import os
import glob
import warnings
from datetime import datetime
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

class COVID19FakeNewsDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=15000, 
            stop_words='english', 
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95
        )
        # Using ensemble model for better accuracy
        self.lr_model = LogisticRegression(max_iter=2000, C=1.0)
        self.rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model = VotingClassifier(
            estimators=[('lr', self.lr_model), ('rf', self.rf_model)],
            voting='soft'
        )
        
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.is_trained = False
        self.training_info = {}
        
        # COVID-19 specific terms to enhance detection
        self.covid_terms = {
            'medical': ['vaccine', 'vaccination', 'covid', 'coronavirus', 'pandemic', 'symptom', 'treatment', 'medicine', 'doctor', 'hospital'],
            'conspiracy': ['microchip', 'control', 'government', 'conspiracy', 'secret', 'hidden', 'agenda', 'plot', 'lie'],
            'misinformation': ['cure', 'miracle', 'instant', 'guaranteed', 'proven', 'scientists', 'study', 'research']
        }

    def discover_datasets(self):
        """Automatically discover and analyze all CSV and Excel files in datasets folder"""
        datasets_info = []
        csv_files = glob.glob('datasets/*.csv')
        excel_files = glob.glob('datasets/*.xlsx') + glob.glob('datasets/*.xls')
        dataset_files = csv_files + excel_files
        
        print(f"Found {len(dataset_files)} files ({len(csv_files)} CSV, {len(excel_files)} Excel):")
        
        for file_path in dataset_files:
            try:
                # Read first few rows to understand structure
                file_extension = os.path.splitext(file_path)[1].lower()
                
                if file_extension == '.csv':
                    df_sample = pd.read_csv(file_path, nrows=5)
                    df_full = pd.read_csv(file_path)
                elif file_extension in ['.xlsx', '.xls']:
                    df_sample = pd.read_excel(file_path, nrows=5)
                    df_full = pd.read_excel(file_path)
                else:
                    continue
                
                file_info = {
                    'file_path': file_path,
                    'file_name': os.path.basename(file_path),
                    'file_type': file_extension,
                    'columns': list(df_sample.columns),
                    'shape': df_full.shape,
                    'text_columns': [],
                    'label_columns': [],
                    'usable': False
                }
                
                # Identify potential text columns
                for col in df_sample.columns:
                    col_lower = col.lower()
                    if any(term in col_lower for term in ['title', 'text', 'content', 'news', 'claim', 'article']):
                        file_info['text_columns'].append(col)
                
                # Identify potential label columns
                for col in df_sample.columns:
                    col_lower = col.lower()
                    if any(term in col_lower for term in ['label', 'fake', 'real', 'true', 'false', 'target', 'class']):
                        file_info['label_columns'].append(col)
                        # Check unique values
                        unique_vals = df_full[col].unique()
                        file_info[f'{col}_unique_values'] = list(unique_vals)
                
                # Mark as usable if we have both text and label columns
                if file_info['text_columns'] and file_info['label_columns']:
                    file_info['usable'] = True
                
                datasets_info.append(file_info)
                print(f"✓ {file_info['file_name']}: {file_info['shape']} - Usable: {file_info['usable']}")
                
            except Exception as e:
                print(f"✗ Error analyzing {file_path}: {e}")
                continue
        
        return datasets_info

    def preprocess_text(self, text):
        """Enhanced text preprocessing for COVID-19 content"""
        if not isinstance(text, str) or pd.isna(text):
            return ""

        # Convert to lowercase
        text = str(text).lower()

        # Remove URLs, emails, and social media handles
        text = re.sub(r'http\S+|www\S+|https\S+|@\w+|#\w+|\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove special characters but keep spaces and basic punctuation
        text = re.sub(r'[^a-zA-Z\s.,!?]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        # Tokenize and process
        words = text.split()
        
        # Remove stopwords and apply stemming
        processed_words = []
        for word in words:
            if len(word) > 2 and word not in self.stop_words:
                stemmed_word = self.stemmer.stem(word)
                processed_words.append(stemmed_word)
        
        return ' '.join(processed_words)

    def load_and_process_datasets(self):
        """Load and combine all usable datasets"""
        datasets_info = self.discover_datasets()
        usable_datasets = [d for d in datasets_info if d['usable']]
        
        if not usable_datasets:
            print("No usable datasets found! Creating sample dataset...")
            return self.create_sample_covid_dataset()
        
        print(f"\nProcessing {len(usable_datasets)} usable datasets...")
        
        all_dataframes = []
        total_samples = 0
        
        for dataset_info in usable_datasets:
            try:
                print(f"\nProcessing: {dataset_info['file_name']}")
                
                # Load file based on type
                file_extension = dataset_info['file_type']
                if file_extension == '.csv':
                    df = pd.read_csv(dataset_info['file_path'])
                elif file_extension in ['.xlsx', '.xls']:
                    df = pd.read_excel(dataset_info['file_path'])
                else:
                    continue
                
                # Select best text column
                text_col = dataset_info['text_columns'][0]  # Take first text column
                label_col = dataset_info['label_columns'][0]  # Take first label column
                
                # Create standardized dataframe
                processed_df = pd.DataFrame()
                processed_df['text'] = df[text_col].astype(str)
                processed_df['label'] = df[label_col]
                processed_df['source_file'] = dataset_info['file_name']
                
                # Standardize labels to 0 (fake) and 1 (real)
                unique_labels = processed_df['label'].unique()
                print(f"Original labels: {unique_labels}")
                
                # Handle different label formats
                if len(unique_labels) == 2:
                    # Binary classification - determine which is fake/real
                    label_mapping = self.determine_label_mapping(unique_labels, dataset_info['file_name'])
                    processed_df['label'] = processed_df['label'].map(label_mapping)
                else:
                    print(f"Skipping {dataset_info['file_name']} - Not binary classification")
                    continue
                
                # Clean data
                processed_df = processed_df.dropna()
                processed_df = processed_df[processed_df['text'].str.len() > 20]  # Minimum text length
                processed_df = processed_df.drop_duplicates(subset=['text'])
                
                print(f"Processed {len(processed_df)} samples from {dataset_info['file_name']}")
                all_dataframes.append(processed_df)
                total_samples += len(processed_df)
                
            except Exception as e:
                print(f"Error processing {dataset_info['file_name']}: {e}")
                continue
        
        if not all_dataframes:
            print("No datasets could be processed successfully!")
            return self.create_sample_covid_dataset()
        
        # Combine all datasets
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        
        # Balance the dataset if needed
        fake_count = len(combined_df[combined_df['label'] == 0])
        real_count = len(combined_df[combined_df['label'] == 1])
        
        print(f"\nCombined dataset: {len(combined_df)} total samples")
        print(f"Fake news: {fake_count} samples")
        print(f"Real news: {real_count} samples")
        
        # Shuffle the final dataset
        combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        return combined_df

    def determine_label_mapping(self, unique_labels, filename):
        """Intelligently determine how to map labels to 0 (fake) and 1 (real)"""
        labels = [str(label).lower() for label in unique_labels]
        
        # Common patterns for fake news datasets
        fake_indicators = ['fake', 'false', '0', 'no', 'unreliable', 'misleading']
        real_indicators = ['real', 'true', '1', 'yes', 'reliable', 'factual']
        
        mapping = {}
        
        for original_label in unique_labels:
            label_str = str(original_label).lower()
            
            if any(indicator in label_str for indicator in fake_indicators):
                mapping[original_label] = 0  # Fake
            elif any(indicator in label_str for indicator in real_indicators):
                mapping[original_label] = 1  # Real
            else:
                # Default mapping based on filename or position
                if 'fake' in filename.lower():
                    mapping[original_label] = 0 if original_label == unique_labels[0] else 1
                else:
                    mapping[original_label] = 0 if original_label == unique_labels[0] else 1
        
        print(f"Label mapping: {mapping}")
        return mapping

    def create_sample_covid_dataset(self):
        """Create sample COVID-19 dataset if no real datasets available"""
        print("Creating sample COVID-19 dataset...")
        
        fake_news = [
            "COVID-19 vaccines contain microchips for government tracking and mind control",
            "Drinking bleach or disinfectant cures coronavirus infection completely",
            "5G towers spread coronavirus through electromagnetic radiation waves",
            "COVID-19 was artificially created in laboratory as biological weapon",
            "Face masks reduce oxygen levels and cause carbon dioxide poisoning",
            "Natural immunity from herbs is better than COVID-19 vaccination",
            "Hydroxychloroquine cures COVID-19 within 48 hours guaranteed",
            "Vitamin C megadoses prevent all coronavirus infections naturally",
            "COVID-19 lockdowns are government plot to control population movement",
            "Coronavirus symptoms are actually caused by 5G radiation exposure"
        ]
        
        real_news = [
            "COVID-19 vaccines have been shown to be effective in clinical trials",
            "Health officials recommend wearing masks to reduce virus transmission",
            "Social distancing measures help slow the spread of coronavirus",
            "Medical researchers continue studying COVID-19 treatment options",
            "Vaccination programs are being rolled out globally by health authorities",
            "Scientists monitor COVID-19 variants for public health planning",
            "Healthcare workers report increased patient loads during pandemic surges",
            "Economic support programs help businesses affected by pandemic restrictions",
            "International cooperation essential for global pandemic response efforts",
            "Public health data shows effectiveness of preventive measures"
        ]
        
        # Create expanded dataset
        all_texts = fake_news + real_news
        all_labels = [0] * len(fake_news) + [1] * len(real_news)
        
        df = pd.DataFrame({
            'text': all_texts,
            'label': all_labels,
            'source_file': 'sample_covid_dataset'
        })
        
        return df.sample(frac=1, random_state=42).reset_index(drop=True)

    def train_model(self):
        """Train the COVID-19 fake news detection model"""
        print("\n" + "="*50)
        print("TRAINING COVID-19 FAKE NEWS DETECTOR")
        print("="*50)
        
        start_time = datetime.now()
        
        # Load and process datasets
        df = self.load_and_process_datasets()
        
        if len(df) == 0:
            raise Exception("No training data available")
        
        # Store training info
        self.training_info = {
            'total_samples': len(df),
            'fake_samples': len(df[df['label'] == 0]),
            'real_samples': len(df[df['label'] == 1]),
            'training_time': None,
            'accuracy': None
        }
        
        print(f"\nPreprocessing {len(df)} text samples...")
        
        # Preprocess texts in batches for better memory management
        batch_size = 1000
        processed_texts = []
        
        for i in range(0, len(df), batch_size):
            batch_end = min(i + batch_size, len(df))
            batch_texts = df.iloc[i:batch_end]['text'].apply(self.preprocess_text)
            processed_texts.extend(batch_texts.tolist())
            print(f"Processed {batch_end}/{len(df)} texts...")
        
        df['processed_text'] = processed_texts
        
        # Remove empty processed texts
        df = df[df['processed_text'].str.len() > 5].reset_index(drop=True)
        print(f"Final dataset size: {len(df)} samples")
        
        # Prepare training data
        X = df['processed_text']
        y = df['label']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Vectorize text
        print("Creating TF-IDF vectors...")
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        print(f"Feature vector shape: {X_train_vec.shape}")
        
        # Train ensemble model
        print("Training ensemble model...")
        self.model.fit(X_train_vec, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Cross-validation for more robust accuracy estimate
        cv_scores = cross_val_score(self.model, X_train_vec, y_train, cv=5)
        
        end_time = datetime.now()
        training_duration = (end_time - start_time).total_seconds()
        
        # Update training info
        self.training_info.update({
            'accuracy': float(accuracy),
            'cv_mean_accuracy': float(cv_scores.mean()),
            'cv_std_accuracy': float(cv_scores.std()),
            'training_time': training_duration,
            'feature_count': X_train_vec.shape[1]
        })
        
        self.is_trained = True
        
        print(f"\nTraining completed in {training_duration:.2f} seconds")
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Cross-validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Save model
        self.save_model()
        
        return accuracy

    def predict(self, text):
        """Predict if COVID-19 news is fake or real"""
        if not self.is_trained:
            return {"error": "Model not trained", "success": False}

        # Validate input
        if not text or not isinstance(text, str):
            return {
                "success": False,
                "prediction": "uncertain",
                "confidence": 0.5,
                "message": "Invalid input text"
            }

        # Preprocess text
        cleaned_text = self.preprocess_text(text)

        if len(cleaned_text.strip()) < 3:
            return {
                "success": False,
                "prediction": "uncertain",
                "confidence": 0.5,
                "message": "Text too short or contains no meaningful content"
            }

        try:
            # Vectorize
            text_vec = self.vectorizer.transform([cleaned_text])

            # Predict
            prediction = self.model.predict(text_vec)[0]
            probabilities = self.model.predict_proba(text_vec)[0]
            confidence = float(max(probabilities))

            # Analyze COVID-related terms
            covid_analysis = self.analyze_covid_terms(text.lower())

            result = {
                "success": True,
                "prediction": "real" if prediction == 1 else "fake",
                "confidence": confidence,
                "probability_fake": float(probabilities[0]),
                "probability_real": float(probabilities[1]),
                "covid_analysis": covid_analysis,
                "recommendation": self.get_recommendation(prediction, confidence, covid_analysis)
            }

            return result

        except Exception as e:
            return {
                "success": False,
                "error": f"Prediction error: {str(e)}",
                "prediction": "uncertain",
                "confidence": 0.5
            }

    def analyze_covid_terms(self, text):
        """Analyze COVID-related terms in the text"""
        analysis = {
            'medical_terms': 0,
            'conspiracy_terms': 0,
            'misinformation_terms': 0,
            'total_covid_terms': 0
        }
        
        for category, terms in self.covid_terms.items():
            count = sum(1 for term in terms if term in text)
            analysis[f'{category}_terms'] = count
            analysis['total_covid_terms'] += count
        
        return analysis

    def get_recommendation(self, prediction, confidence, covid_analysis):
        """Provide recommendation based on prediction and analysis"""
        if confidence < 0.6:
            return "Low confidence prediction. Verify with multiple reliable sources."
        elif prediction == 0 and covid_analysis['conspiracy_terms'] > 0:
            return "High risk of misinformation detected. Consult health authorities."
        elif prediction == 1 and confidence > 0.8:
            return "Likely reliable information. Still recommend cross-checking."
        else:
            return "Moderate confidence. Consider source credibility and cross-reference."

    def save_model(self):
        """Save trained model and vectorizer"""
        os.makedirs('models', exist_ok=True)
        
        with open('models/covid_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.vectorizer, f)
        with open('models/covid_model.pkl', 'wb') as f:
            pickle.dump(self.model, f)
        with open('models/training_info.pkl', 'wb') as f:
            pickle.dump(self.training_info, f)
            
        print("Model saved successfully!")

    def load_model(self):
        """Load pre-trained model and vectorizer"""
        try:
            with open('models/covid_vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            with open('models/covid_model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            with open('models/training_info.pkl', 'rb') as f:
                self.training_info = pickle.load(f)
            self.is_trained = True
            print("Pre-trained model loaded successfully!")
            return True
        except FileNotFoundError:
            print("No saved model found. Will train new model...")
            return False

# Initialize detector
detector = COVID19FakeNewsDetector()

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy", 
        "model_trained": detector.is_trained,
        "training_info": detector.training_info if detector.is_trained else None
    })

@app.route('/predict', methods=['POST'])
def predict_news():
    try:
        data = request.get_json()

        if not data or 'text' not in data:
            return jsonify({"success": False, "error": "No text provided"}), 400

        text = data['text'].strip()

        if len(text) < 10:
            return jsonify({"success": False, "error": "Text too short for analysis (minimum 10 characters)"}), 400

        if len(text) > 50000:
            return jsonify({"success": False, "error": "Text too long (maximum 50,000 characters)"}), 400

        result = detector.predict(text)
        
        if not result.get("success", True):
            return jsonify(result), 400

        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/train', methods=['POST'])
def train_model():
    try:
        print("Starting model training...")
        accuracy = detector.train_model()
        return jsonify({
            "success": True, 
            "message": "COVID-19 fake news detection model trained successfully",
            "training_info": detector.training_info
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/datasets', methods=['GET'])
def list_datasets():
    """Get information about available datasets"""
    try:
        datasets_info = detector.discover_datasets()
        return jsonify({
            "success": True,
            "total_files": len(datasets_info),
            "usable_files": len([d for d in datasets_info if d['usable']]),
            "datasets": datasets_info
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/model-info', methods=['GET'])
def model_info():
    """Get detailed model information"""
    return jsonify({
        "model_trained": detector.is_trained,
        "training_info": detector.training_info,
        "model_features": {
            "vectorizer": "TF-IDF with 1-3 grams",
            "classifier": "Ensemble (Logistic Regression + Random Forest)",
            "max_features": 15000,
            "preprocessing": "Advanced text cleaning with stemming"
        }
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("COVID-19 FAKE NEWS DETECTION ML SERVICE")
    print("="*60)
    print("Available endpoints:")
    print("• GET  /health      - Check service health")
    print("• POST /predict     - Predict if news is fake or real")
    print("• POST /train       - Train model with available datasets")
    print("• GET  /datasets    - List available datasets")
    print("• GET  /model-info  - Get model information")
    print("="*60)
    
    # Try to load existing model, otherwise train new one
    if not detector.load_model():
        print("Training model with available datasets...")
        try:
            detector.train_model()
        except Exception as e:
            print(f"Training failed: {e}")
            print("Service will start but model training will be required")
    
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)