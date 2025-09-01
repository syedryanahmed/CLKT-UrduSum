#!/usr/bin/env python
# coding: utf-8

# Install necessary libraries
import subprocess
import sys

def install_packages():
    packages = [
        'torch==2.0.1',
        'transformers==4.35.0',
        'adapters==0.2.0',
        'datasets==2.14.0',
        'rouge-score==0.1.2',
        'pandas==2.0.3',
        'numpy==1.24.3',
        'sentencepiece==0.1.99',
        'tqdm',
        'scikit-learn'
    ]
    for package in packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package.split('==')[0] if '==' in package else package])

# Uncomment to install packages
# install_packages()

# Note: Make sure to have your dataset file 'urdu-news-dataset-1M.csv' in the same directory


# 3. Data Preprocessing



import pandas as pd
import re
import os
from sklearn.model_selection import train_test_split

def clean_urdu_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'[^\u0600-\u06FF\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_first_sentence(text):
    if not isinstance(text, str):
        return ""
    sentences = text.split('۔')
    return sentences[0].strip() + '۔' if sentences else ""

def preprocess_data(input_file, output_dir):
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
        
    df = df.rename(columns={
        'Headline': 'headline',
        'News Text': 'text'
    })

    df['article'] = df['text'].apply(clean_urdu_text)
    df['headline'] = df['headline'].fillna(df['text'].apply(extract_first_sentence))
    df = df[['article', 'headline']].dropna()

    train, temp = train_test_split(df, test_size=0.2, random_state=42)
    val, test = train_test_split(temp, test_size=0.5, random_state=42)

    os.makedirs(output_dir, exist_ok=True)
    train.to_csv(f"{output_dir}/train.csv", index=False)
    val.to_csv(f"{output_dir}/val.csv", index=False)
    test.to_csv(f"{output_dir}/test.csv", index=False)

    print(f"✅ Data saved! Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")

# Run preprocessing
preprocess_data("urdu-news-dataset-1M.csv", "data")


# 4. Model Definition with Adapters

# In[28]:


from transformers import MBartForConditionalGeneration, MBart50Tokenizer
from adapters import AdapterConfig
import torch

class UrduSummarizationModel:
    def __init__(self, model_name="facebook/mbart-large-50-many-to-many-mmt", 
                 device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = torch.device(device)
        print(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = MBart50Tokenizer.from_pretrained(model_name)
        self.model = MBartForConditionalGeneration.from_pretrained(model_name).to(self.device)
        
        # Set source and target language for Urdu
        self.tokenizer.src_lang = "ur_Arab"
        
        try:
            # Add adapters
            adapter_config = AdapterConfig.load("pfeiffer", reduction_factor=16)
            self.model.add_adapter("urdu_language", config=adapter_config)
            self.model.add_adapter("summarization", config=adapter_config)
            self.model.train_adapter(["urdu_language", "summarization"])
            print("Successfully initialized model with adapters")
        except Exception as e:
            print(f"Error initializing adapters: {e}")
            print("Continuing without adapters")

    def tokenize(self, texts, summaries=None, max_length=512, summary_max_length=128):
        inputs = self.tokenizer(texts, return_tensors="pt", max_length=max_length, truncation=True, padding=True).to(self.device)
        if summaries:
            targets = self.tokenizer(summaries, return_tensors="pt", max_length=summary_max_length, truncation=True, padding=True).to(self.device)
            inputs["labels"] = targets["input_ids"]
        return inputs

    def train(self): self.model.train()
    def eval(self): self.model.eval()
    def save(self, path): self.model.save_pretrained(path); self.tokenizer.save_pretrained(path)

    def generate_summary(self, text, max_length=128):
        self.eval()
        inputs = self.tokenize([text])
        summary_ids = self.model.generate(**inputs, max_length=max_length, num_beams=4, early_stopping=True)
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)


# Dataset Class for Training

# In[1]:


import os
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import MBartForConditionalGeneration, MBart50Tokenizer

class UrduNewsDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_source_length=512, max_target_length=128):
        try:
            self.data = pd.read_csv(csv_file, encoding='utf-8')
        except UnicodeDecodeError:
            self.data = pd.read_csv(csv_file, encoding='ISO-8859-1')
            
        print(f"Loaded dataset with {len(self.data)} samples")
        print("Columns in dataset:", self.data.columns)
        
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        
        # Filter out None values and empty strings
        self.data = self.data.dropna(subset=["News Text", "Headline"])
        self.data = self.data[(self.data["News Text"] != "") & (self.data["Headline"] != "")]
        print(f"After filtering, {len(self.data)} samples remain")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        try:
            article = str(self.data.iloc[idx]["News Text"])
            headline = str(self.data.iloc[idx]["Headline"])
            
            # Tokenize the inputs and labels
            model_inputs = self.tokenizer(
                article,
                max_length=self.max_source_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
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

def main():
    # Initialize model and tokenizer
    model = UrduSummarizationModel()
    
    # Preprocess data
    input_file = "urdu-news-dataset-1M.csv"  # Update this path if needed
    output_dir = "data"
    preprocess_data(input_file, output_dir)
    
    # Initialize datasets
    train_dataset = UrduNewsDataset(
        os.path.join(output_dir, "train.csv"),
        tokenizer=model.tokenizer
    )
    val_dataset = UrduNewsDataset(
        os.path.join(output_dir, "val.csv"),
        tokenizer=model.tokenizer
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,
        collate_fn=lambda x: {k: torch.stack([d[k] for d in x]) for k in x[0]}
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        collate_fn=lambda x: {k: torch.stack([d[k] for d in x]) for k in x[0]}
    )
    
    # Train the model
    train_model(model, train_loader, val_loader, num_epochs=5)

if __name__ == "__main__":
    import os
    import torch
    from torch.utils.data import DataLoader
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    main()


# 5. Training Loop

# In[1]:


def train_model(model, train_loader, val_loader=None, num_epochs=5, learning_rate=1e-4, output_dir="output"):
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up device
    device = next(model.model.parameters()).device
    print(f"Starting training on {device}")
    
    # Set up optimizer and scheduler
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        # Progress bar
        from tqdm import tqdm
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        
        for batch in progress_bar:
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"]
            )
            
            loss = outputs.loss
            
            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Update progress
            total_loss += loss.item()
            progress_bar.set_postfix({"loss": loss.item()})
        
        # Update learning rate
        scheduler.step()
        
        # Print epoch statistics
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}, Average Loss: {avg_loss:.4f}")
        
        # Save model checkpoint
        checkpoint_path = os.path.join(output_dir, f"checkpoint_epoch_{epoch+1}")
        model.save(checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")
        
        # Evaluate on validation set if available
        if val_loader is not None:
            eval_loss = evaluate_model(model, val_loader)
            print(f"Validation Loss: {eval_loss:.4f}")
    
    return model

def evaluate_model(model, data_loader):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            # Move batch to device
            batch = {k: v.to(next(model.model.parameters()).device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"]
            )
            
            total_loss += outputs.loss.item()
    
    return total_loss / len(data_loader)
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss / len(train_loader)}")

# Save the model
os.makedirs("results", exist_ok=True)
model.save_pretrained(f"results/model_epoch_{epoch+1}")


# 6. Evaluation

# In[ ]:


from rouge_score import rouge_scorer
import json

def evaluate_model():
    test_df = pd.read_csv("data/test.csv")
    model = UrduSummarizationModel(model_name="results/model")
    model.eval()

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    summaries = []

    for idx, row in test_df.iterrows():
        generated = model.generate_summary(row["article"])
        reference = row["headline"]
        score = scorer.score(reference, generated)
        for key in scores:
            scores[key].append(score[key].fmeasure)
        summaries.append({"article": row["article"], "reference": reference, "generated": generated})

    avg_scores = {key: sum(vals) / len(vals) for key, vals in scores.items()}

    with open("results/rouge_scores.json", "w", encoding="utf-8") as f:
        json.dump(avg_scores, f, ensure_ascii=False, indent=2)

    with open("results/generated_summaries.txt", "w", encoding="utf-8") as f:
        for s in summaries[:10]:
            f.write(f"Article: {s['article']}\nReference: {s['reference']}\nGenerated: {s['generated']}\n\n")

    print("Evaluation complete. Scores:", avg_scores)

evaluate_model()

