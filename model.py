"""Model definition for Urdu text summarization with adapters."""

import torch
from transformers import MBartForConditionalGeneration, MBart50Tokenizer
from adapters import AdapterConfig
from config import Config

class UrduSummarizationModel:
    """MBart model with adapters for Urdu text summarization."""
    
    def __init__(self, config=Config()):
        """Initialize the model with adapters."""
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = MBart50Tokenizer.from_pretrained(config.MODEL_NAME)
        self.model = MBartForConditionalGeneration.from_pretrained(
            config.MODEL_NAME
        ).to(self.device)
        
        # Set source and target language
        self.tokenizer.src_lang = config.SRC_LANG
        
        try:
            # Add adapters
            adapter_config = AdapterConfig.load(
                config.ADAPTER_CONFIG["name"],
                reduction_factor=config.ADAPTER_CONFIG["reduction_factor"]
            )
            self.model.add_adapter("urdu_language", config=adapter_config)
            self.model.add_adapter("summarization", config=adapter_config)
            self.model.train_adapter(["urdu_language", "summarization"])
            print("Successfully initialized model with adapters")
        except Exception as e:
            print(f"Error initializing adapters: {e}")
            print("Continuing without adapters")
    
    def tokenize(self, texts, summaries=None, max_length=None):
        """Tokenize input texts and optionally summaries."""
        if max_length is None:
            max_length = self.config.MAX_SOURCE_LENGTH
            
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding=True
        ).to(self.device)
        
        if summaries is not None:
            with self.tokenizer.as_target_tokenizer():
                labels = self.tokenizer(
                    summaries,
                    return_tensors="pt",
                    max_length=self.config.MAX_TARGET_LENGTH,
                    truncation=True,
                    padding=True
                )
            inputs["labels"] = labels["input_ids"].to(self.device)
            
        return inputs
    
    def generate_summary(self, text, max_length=None):
        """Generate summary for input text."""
        if max_length is None:
            max_length = self.config.MAX_TARGET_LENGTH
            
        self.model.eval()
        inputs = self.tokenize([text])
        
        with torch.no_grad():
            summary_ids = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=4,
                early_stopping=True
            )
            
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    
    def train(self):
        """Set model to training mode."""
        self.model.train()
    
    def eval(self):
        """Set model to evaluation mode."""
        self.model.eval()
    
    def save(self, path):
        """Save model and tokenizer."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"Model saved to {path}")
    
    def load(self, path):
        """Load model and tokenizer."""
        self.model = self.model.from_pretrained(path).to(self.device)
        self.tokenizer = self.tokenizer.from_pretrained(path)
        print(f"Model loaded from {path}")
        return self
