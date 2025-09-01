"""Configuration settings for Urdu Text Summarization with Adapters."""

class Config:
    # Model configuration
    MODEL_NAME = "facebook/mbart-large-50-many-to-many-mmt"
    SRC_LANG = "ur_Arab"
    TGT_LANG = "ur_Arab"
    MAX_SOURCE_LENGTH = 512
    MAX_TARGET_LENGTH = 128
    
    # Training configuration
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 5
    
    # Paths
    DATA_DIR = "dataset"
    OUTPUT_DIR = "output"
    
    # Adapter configuration
    ADAPTER_CONFIG = {
        "name": "pfeiffer",
        "reduction_factor": 16
    }
