"""Dataset class for Urdu text summarization."""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import MBart50Tokenizer
from config import Config

class UrduNewsDataset(Dataset):
    """Dataset for Urdu news summarization."""
    
    def __init__(self, csv_file, tokenizer, max_source_length=512, max_target_length=128):
        """Initialize the dataset.
        
        Args:
            csv_file (str): Path to the CSV file
            tokenizer: Tokenizer instance
            max_source_length (int): Maximum source sequence length
            max_target_length (int): Maximum target sequence length
        """
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        
        # Load and preprocess data
        try:
            self.data = pd.read_csv(csv_file, encoding='utf-8')
        except UnicodeDecodeError:
            self.data = pd.read_csv(csv_file, encoding='ISO-8859-1')
        
        print(f"Loaded dataset from {csv_file} with {len(self.data)} samples")
        
        # Filter out None values and empty strings
        self.data = self.data.dropna(subset=["News Text", "Headline"])
        self.data = self.data[
            (self.data["News Text"] != "") & 
            (self.data["Headline"] != "")
        ]
        print(f"After filtering, {len(self.data)} samples remain")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """Get a single item from the dataset."""
        try:
            article = str(self.data.iloc[idx]["News Text"])
            headline = str(self.data.iloc[idx]["Headline"])
            
            # Tokenize the inputs
            model_inputs = self.tokenizer(
                article,
                max_length=self.max_source_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
            # Tokenize the labels with the target tokenizer
            with self.tokenizer.as_target_tokenizer():
                labels = self.tokenizer(
                    headline,
                    max_length=self.max_target_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                )
            
            # Replace padding token id with -100 for loss calculation
            labels = labels["input_ids"]
            labels[labels == self.tokenizer.pad_token_id] = -100
            
            model_inputs["labels"] = labels
            
            return {
                "input_ids": model_inputs["input_ids"].squeeze(),
                "attention_mask": model_inputs["attention_mask"].squeeze(),
                "labels": model_inputs["labels"].squeeze()
            }
            
        except Exception as e:
            print(f"Error processing sample {idx}: {e}")
            # Return empty tensors with correct dimensions
            return {
                "input_ids": torch.zeros(self.max_source_length, dtype=torch.long),
                "attention_mask": torch.zeros(self.max_source_length, dtype=torch.long),
                "labels": torch.full((self.max_target_length,), -100, dtype=torch.long)
            }

def create_data_loader(dataset, batch_size=4, shuffle=True, num_workers=2):
    """Create a DataLoader for the dataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda x: {
            'input_ids': torch.stack([d['input_ids'] for d in x]),
            'attention_mask': torch.stack([d['attention_mask'] for d in x]),
            'labels': torch.stack([d['labels'] for d in x])
        }
    )
