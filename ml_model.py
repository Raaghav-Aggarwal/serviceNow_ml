# model_deployment.py
# Simplified ServiceNow Ticket Classifier for Azure ML Deployment

import pandas as pd
import numpy as np
import pickle
import joblib
import xgboost as xgb
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import re
import os
from typing import List, Dict, Any
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer
import xgboost as xgb
import os
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score


class ServiceNowClassifier:
    """Simplified ServiceNow Ticket Classifier for deployment"""
    
    def __init__(self):
        self.sentence_transformer = None
        self.primary_model = None
        self.subcategory_model = None
        self.primary_encoder = None
        self.subcategory_encoder = None
        self.scaler = None
        
        # Initialize NLP components
        try:
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
            nltk.download('punkt', quiet=True)
        except:
            pass
            
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
        # Domain-specific stopwords
        domain_stopwords = {
            'please', 'thanks', 'thank', 'regards', 'hi', 'hello', 'dear', 'team',
            'sir', 'madam', 'kindly', 'request', 'urgent', 'asap', 'ticket',
            'incident', 'issue', 'problem', 'unable', 'getting', 'facing',
            'user', 'users', 'system', 'application', 'app', 'service',
            'need', 'needed', 'require', 'required', 'want', 'help',
            'support', 'assistance', 'resolve', 'fix', 'solution'
        }
        self.stop_words.update(domain_stopwords)
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for classification"""
        if pd.isna(text) or text == '':
            return ''
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove special characters, numbers, and extra spaces
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if len(token) > 2 and token not in self.stop_words:
                lemmatized = self.lemmatizer.lemmatize(token)
                processed_tokens.append(lemmatized)
        
        return ' '.join(processed_tokens)
    
    def load_models(self, model_dir: str):
        """Load all trained models and encoders"""
        try:
            # Load sentence transformer
            self.sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Load XGBoost models
            self.primary_model = joblib.load(os.path.join(model_dir, 'primary_model.pkl'))
            self.subcategory_model = joblib.load(os.path.join(model_dir, 'subcategory_model.pkl'))
            
            # Load encoders
            self.primary_encoder = joblib.load(os.path.join(model_dir, 'primary_encoder.pkl'))
            self.subcategory_encoder = joblib.load(os.path.join(model_dir, 'subcategory_encoder.pkl'))
            
            print("Models loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading models: {e}")
            return False
    
    def save_models(self, model_dir: str):
        """Save all trained models and encoders"""
        os.makedirs(model_dir, exist_ok=True)
        
        # Save XGBoost models
        joblib.dump(self.primary_model, os.path.join(model_dir, 'primary_model.pkl'))
        joblib.dump(self.subcategory_model, os.path.join(model_dir, 'subcategory_model.pkl'))
        
        # Save encoders
        joblib.dump(self.primary_encoder, os.path.join(model_dir, 'primary_encoder.pkl'))
        joblib.dump(self.subcategory_encoder, os.path.join(model_dir, 'subcategory_encoder.pkl'))
        
        print(f"Models saved to {model_dir}")
    
    def predict(self, short_description: str, description: str) -> Dict[str, Any]:
        """Predict category and subcategory for a ticket"""
        try:
            # Combine descriptions
            combined_text = f"{short_description} {description}"
            
            # Preprocess text
            processed_text = self.preprocess_text(combined_text)
            
            if not processed_text:
                return {
                    'error': 'No meaningful text found after preprocessing',
                    'primary_category': 'Unknown',
                    'subcategory': 'Unknown',
                    'confidence_primary': 0.0,
                    'confidence_subcategory': 0.0
                }
            
            # Generate embeddings
            embeddings = self.sentence_transformer.encode([processed_text])
            
            # Predict primary category
            primary_pred = self.primary_model.predict(embeddings)[0]
            primary_proba = self.primary_model.predict_proba(embeddings)[0]
            primary_category = self.primary_encoder.inverse_transform([primary_pred])[0]
            primary_confidence = float(np.max(primary_proba))
            
            # Predict subcategory
            subcategory_pred = self.subcategory_model.predict(embeddings)[0]
            subcategory_proba = self.subcategory_model.predict_proba(embeddings)[0]
            subcategory = self.subcategory_encoder.inverse_transform([subcategory_pred])[0]
            subcategory_confidence = float(np.max(subcategory_proba))
            
            return {
                'primary_category': primary_category,
                'subcategory': subcategory,
                'confidence_primary': primary_confidence,
                'confidence_subcategory': subcategory_confidence,
                'processed_text': processed_text
            }
            
        except Exception as e:
            return {
                'error': f'Prediction failed: {str(e)}',
                'primary_category': 'Error',
                'subcategory': 'Error',
                'confidence_primary': 0.0,
                'confidence_subcategory': 0.0
            }
    
    def predict_batch(self, tickets: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Predict categories for multiple tickets"""
        results = []
        for ticket in tickets:
            result = self.predict(
                ticket.get('short_description', ''),
                ticket.get('description', '')
            )
            results.append(result)
        return results

def clean_data(df):
        """
        Clean and preprocess the dataset
        """
        print("Starting data cleaning...")
        initial_count = len(df)
        
        # Handle missing values
        print(f"Initial dataset size: {initial_count}")
        
        # Check for missing values in key columns
        print("\nMissing values:")
        key_columns = ['short_description', 'description']
        for col in key_columns:
            if col in df.columns:
                missing_count = df[col].isnull().sum()
                print(f"{col}: {missing_count}")
        
        # Fill missing values or drop rows
        if 'resolution_notes' in df.columns:
            df['resolution_notes'] = df['resolution_notes'].fillna('')

        # Drop rows where both short_description and description are missing
        df = df.dropna(subset=['short_description', 'description'], how='all')

        # Fill remaining missing values with empty string
        df['short_description'] = df['short_description'].fillna('')
        df['description'] = df['description'].fillna('')
        
        # Remove duplicates
        before_dedup = len(df)
        df = df.drop_duplicates(subset=['short_description', 'description'])
        after_dedup = len(df)
        
        print(f"After cleaning: {after_dedup} records")
        print(f"Removed {initial_count - after_dedup} records ({((initial_count - after_dedup)/initial_count)*100:.2f}%)")
        print(f"Duplicates removed: {before_dedup - after_dedup}")
        
        return df

# Function to save your trained models from the main script
def save_trained_models(processor, model_dir: str = './models'):
    """Extract and save models from your ServiceNowTicketProcessor"""
    classifier = ServiceNowClassifier()
    
    # Extract models from your processor
    if processor.xgboost_model:
        classifier.primary_model = processor.xgboost_model['primary']['model']
        classifier.subcategory_model = processor.xgboost_model['subcategory']['model']
        classifier.primary_encoder = processor.label_encoders['primary']
        classifier.subcategory_encoder = processor.label_encoders['subcategory']
        
        # Save models
        classifier.save_models(model_dir)
        return True
    else:
        print("No trained models found in processor!")
        return False
    
def create_full_description(df):
        """
        Combine all text fields into a single field for processing
        """
        print("Creating full description field...")

        # Combine text fields safely
        text_fields = []
        if 'short_description' in df.columns:
            text_fields.append(df['short_description'].fillna(''))
        if 'description' in df.columns:
            text_fields.append(df['description'].fillna(''))
        if 'resolution_notes' in df.columns:
            text_fields.append(df['resolution_notes'].fillna(''))

        # Concatenate element-wise across all selected fields
        if text_fields:
            df['full_description'] = text_fields[0]
            for col in text_fields[1:]:
                df['full_description'] = df['full_description'] + ' ' + col

            # Normalize spaces
            df['full_description'] = df['full_description'].apply(lambda x: ' '.join(x.split()))
        else:
            df['full_description'] = ""

        return df

def preprocess_text(text):
        """
        Comprehensive text preprocessing pipeline
        """
        stop_words = set(stopwords.words('english'))
        lemmatizer = WordNetLemmatizer()
        domain_stopwords = {
            'please', 'thanks', 'thank', 'regards', 'hi', 'hello', 'dear', 'team',
            'sir', 'madam', 'kindly', 'request', 'urgent', 'asap', 'ticket',
            'incident', 'issue', 'problem', 'unable', 'getting', 'facing',
            'user', 'users', 'system', 'application', 'app', 'service',
            'need', 'needed', 'require', 'required', 'want', 'help',
            'support', 'assistance', 'resolve', 'fix', 'solution'
        }
        stop_words.update(domain_stopwords)
        if pd.isna(text) or text == '':
            return ''
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove special characters, numbers, and extra spaces
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if len(token) > 2 and token not in stop_words:
                lemmatized = lemmatizer.lemmatize(token)
                processed_tokens.append(lemmatized)
        
        return ' '.join(processed_tokens)

if __name__ == "__main__":
   
    # ===== Load Dataset =====
    DATA_PATH = "servicenow_tickets_10k.csv"  # change to your dataset path
    df = pd.read_csv(DATA_PATH)

    # ===== Initialize classifier for preprocessing =====
    classifier = ServiceNowClassifier()

    df = clean_data(df)

    # ===== Combine & preprocess text =====
    df = create_full_description(df)
        
    # Apply preprocessing
    df['processed_text'] = df['full_description'].apply(preprocess_text)
        
    # Remove empty processed texts
    df = df[df['processed_text'].str.len() > 0]
    
    # ===== Create Embeddings =====
    print("Generating sentence embeddings...")
    # sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
    
    # X_embeddings = sentence_transformer.encode(df["combined_text"].tolist(), show_progress_bar=True)
    sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
        
    # Generate embeddings
    embeddings = sentence_transformer.encode(
            df['processed_text'].tolist(),
            batch_size=64,
            show_progress_bar=True
    )

    # ===== Encode Labels =====
    print("Encoding labels...")
    # X = np.array([emb for emb in df['embeddings']])
    primary_encoder = LabelEncoder()
    subcategory_encoder = LabelEncoder()

    y_primary = primary_encoder.fit_transform(df["primary_category"])
    y_subcategory = subcategory_encoder.fit_transform(df["subcategory"])

    
    #     
    # Split data
    X_train, X_test, y_primary_train, y_primary_test, y_subcategory_train, y_subcategory_test = train_test_split(
        embeddings, y_primary, y_subcategory, test_size=0.2, random_state=42, stratify=y_primary
    ) 
    results = {}
    
    # Train primary category classifier
    print("Training primary category classifier...")
    primary_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss'
    )
    
    primary_model.fit(X_train, y_primary_train)
    
    y_primary_pred = primary_model.predict(X_test)
    
    primary_accuracy = accuracy_score(y_primary_test, y_primary_pred)
    primary_f1 = f1_score(y_primary_test, y_primary_pred, average='weighted')
    
    results['primary'] = {
        'model': primary_model,
        'accuracy': primary_accuracy,
        'f1_score': primary_f1,
        'predictions': y_primary_pred,
        'true_labels': y_primary_test
    }
    
    print(f"Primary category - Accuracy: {primary_accuracy:.4f}, F1-Score: {primary_f1:.4f}")
    
    # Train subcategory classifier
    print("Training subcategory classifier...")
    subcategory_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss'
    )
    
    subcategory_model.fit(X_train, y_subcategory_train)
    y_subcategory_pred = subcategory_model.predict(X_test)
    
    subcategory_accuracy = accuracy_score(y_subcategory_test, y_subcategory_pred)
    subcategory_f1 = f1_score(y_subcategory_test, y_subcategory_pred, average='weighted')
    
    results['subcategory'] = {
        'model': subcategory_model,
        'accuracy': subcategory_accuracy,
        'f1_score': subcategory_f1,
        'predictions': y_subcategory_pred,
        'true_labels': y_subcategory_test
    }
    
    print("Training complete!")
    # print(results)
    
    print(f"Subcategory - Accuracy: {subcategory_accuracy:.4f}, F1-Score: {subcategory_f1:.4f}")
    
    # Store models
    # self.xgboost_model = results
    
    # return results

    # ===== Save Models =====
    print("Saving models...")
    os.makedirs("./models", exist_ok=True)
    joblib.dump(primary_model, "./models/primary_model.pkl")
    joblib.dump(subcategory_model, "./models/subcategory_model.pkl")
    joblib.dump(primary_encoder, "./models/primary_encoder.pkl")
    joblib.dump(subcategory_encoder, "./models/subcategory_encoder.pkl")
    joblib.dump(sentence_transformer, "./models/sentence_transformer.pkl")

    print("Training complete! Models saved in './models'.")

