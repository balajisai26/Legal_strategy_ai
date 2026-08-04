#!/usr/bin/env python3
"""
train_verdict_predictor.py — Trains a binary classification model (RandomForest/LogisticRegression)
on case facts and metadata to predict victory probability, using CountVectorizer
and preprocessing logic identical to the supreme-court-judgement-prediction notebook.
"""

import sys
import os
import re
import pickle
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Ensure NLTK datasets are downloaded
def download_nltk_dependencies():
    logger.info("Checking NLTK dependencies...")
    try:
        import ssl
        try:
            _create_unverified_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        else:
            ssl._create_default_https_context = _create_unverified_https_context
            
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        nltk.download('punkt', quiet=True)
        logger.info("✓ NLTK dependencies are satisfied.")
    except Exception as e:
        logger.warning(f"Failed to download NLTK dependencies: {e}. Attempting fallback.")

def utils_preprocess_text(text, flg_stemm=False, flg_lemm=True, lst_stopwords=None):
    """Exactly matches the notebook's text preprocessing logic."""
    # Clean (convert to lowercase and remove punctuations and characters and then strip)
    text = re.sub(r'[^\w\s]', '', str(text).lower().strip())
            
    # Tokenize (convert from string to list)
    lst_text = text.split()
    
    # Remove Stopwords
    if lst_stopwords is not None:
        lst_text = [word for word in lst_text if word not in lst_stopwords]
                
    # Stemming (remove -ing, -ly, ...)
    if flg_stemm:
        ps = nltk.stem.porter.PorterStemmer()
        lst_text = [ps.stem(word) for word in lst_text]
                
    # Lemmatisation (convert the word into root word)
    if flg_lemm:
        lem = nltk.stem.wordnet.WordNetLemmatizer()
        lst_text = [lem.lemmatize(word) for word in lst_text]
            
    # Back to string from list
    text = " ".join(lst_text)
    return text

def main():
    download_nltk_dependencies()
    
    # Load dataset
    dataset_path = Path("data/raw/indian_legal_dataset.json")
    if not dataset_path.exists():
        logger.error(f"Dataset file not found at: {dataset_path.absolute()}")
        sys.exit(1)
        
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    logger.info(f"Loaded {len(data)} case records for training.")
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # 1. Clean the facts using the notebook's logic
    lst_stopwords = nltk.corpus.stopwords.words("english")
    logger.info("Preprocessing text data...")
    df["facts_clean"] = df["facts"].apply(
        lambda x: utils_preprocess_text(x, flg_stemm=False, flg_lemm=True, lst_stopwords=lst_stopwords)
    )
    
    # 2. Extract target variable
    # outcome represents victory for the appellant / accused (Acquittal = 1, Conviction = 0)
    # Let's map outcomes
    def map_outcome(val):
        val_str = str(val).strip().lower()
        if any(k in val_str for k in ["acquittal", "acquitted", "allowed", "quashed", "released"]):
            return 1
        else:
            return 0
            
    df["target"] = df["outcome"].apply(map_outcome)
    
    # Show class distribution
    class_counts = df["target"].value_counts().to_dict()
    logger.info(f"Class distribution: Acquittals/Wins (1): {class_counts.get(1, 0)}, Convictions/Losses (0): {class_counts.get(0, 0)}")
    
    # Features
    X = df[["facts_clean", "case_type", "court"]]
    y = df["target"]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. Create Preprocessor ColumnTransformer
    # Text vectorizer
    text_features = "facts_clean"
    text_transformer = CountVectorizer(ngram_range=(1, 2), max_features=3000)
    
    # Categorical encoder
    categorical_features = ["case_type", "court"]
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", text_transformer, text_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )
    
    # 4. Construct ML Pipeline
    # Using RandomForestClassifier for complex nonlinear relationships, matching the best performing candidate in the notebook
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced"))
        ]
    )
    
    # Train
    logger.info("Training the ML Verdict Predictor pipeline...")
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    logger.info(f"Model validation accuracy: {accuracy:.4f}")
    logger.info("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Conviction/Loss", "Acquittal/Win"]))
    
    # Re-train on all data to maximize data utilization for production
    logger.info("Re-training model on full dataset...")
    pipeline.fit(X, y)
    
    # Save the pipeline to pickle
    output_dir = Path("backend/core")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = output_dir / "verdict_predictor.pkl"
    with open(model_path, "wb") as f_model:
        pickle.dump(pipeline, f_model)
        
    logger.info(f"✓ Successfully serialized and saved verdict prediction pipeline to: {model_path}")
    
    # Simple self-test
    logger.info("Testing serialized model loader...")
    with open(model_path, "rb") as f_load:
        loaded_pipeline = pickle.load(f_load)
        
    test_case = pd.DataFrame([{
        "facts_clean": "the accused was charged with theft under section 379. there was no recovery of any stolen item and no eyewitnesses were present.",
        "case_type": "theft",
        "court": "Supreme Court of India"
    }])
    
    prob = loaded_pipeline.predict_proba(test_case)[0][1]
    pred = loaded_pipeline.predict(test_case)[0]
    logger.info(f"Self-test prediction: win_probability={prob:.2%}, verdict={pred}")
    logger.info("✓ Verdict Predictor training successfully completed!")

if __name__ == "__main__":
    main()
