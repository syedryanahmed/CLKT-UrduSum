"""Data preprocessing for Urdu text summarization."""

import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from config import Config

def clean_urdu_text(text):
    """Clean and normalize Urdu text."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'[^\u0600-\u06FF\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_first_sentence(text):
    """Extract the first sentence from text."""
    if not isinstance(text, str):
        return ""
    sentences = text.split('۔')
    return sentences[0].strip() + '۔' if sentences else ""

def preprocess_data(input_file, output_dir):
    """Preprocess the dataset and split into train/val/test."""
    print(f"Loading data from {input_file}...")
    
    try:
        df = pd.read_csv(input_file, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(input_file, encoding='ISO-8859-1')
        except Exception as e:
            print(f"Error reading file: {e}")
            return
    
    # Check if required columns exist
    required_columns = {'Headline', 'News Text'}
    if not required_columns.issubset(df.columns):
        print(f"Error: Required columns not found. Available columns: {df.columns.tolist()}")
        return
    
    print(f"Original dataset size: {len(df)}")
    
    # Clean and preprocess
    df['article'] = df['News Text'].apply(clean_urdu_text)
    df['headline'] = df['Headline'].fillna(df['News Text'].apply(extract_first_sentence))
    df = df[['article', 'headline']].dropna()
    
    # Split data
    train, temp = train_test_split(df, test_size=0.2, random_state=42)
    val, test = train_test_split(temp, test_size=0.5, random_state=42)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save splits
    train_path = os.path.join(output_dir, "train.csv")
    val_path = os.path.join(output_dir, "val.csv")
    test_path = os.path.join(output_dir, "test.csv")
    
    train.to_csv(train_path, index=False, encoding='utf-8')
    val.to_csv(val_path, index=False, encoding='utf-8')
    test.to_csv(test_path, index=False, encoding='utf-8')
    
    print(f"✅ Data saved to {output_dir}")
    print(f"  - Train: {len(train)} samples")
    print(f"  - Val: {len(val)} samples")
    print(f"  - Test: {len(test)} samples")
    
    return train_path, val_path, test_path

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess Urdu text summarization data')
    parser.add_argument('--input', type=str, default=os.path.join('dataset', 'urdu-news-dataset-1M.csv'),
                       help='Path to input CSV file')
    parser.add_argument('--output', type=str, default=os.path.join('data', 'processed'),
                       help='Output directory for processed data')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output, exist_ok=True)
    
    preprocess_data(args.input, args.output)
