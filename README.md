# Urdu Text Summarization with Adapter Layers in Multilingual Transformers

This project explores the application of adapter layers in multilingual transformer models for Urdu text summarization, addressing the challenges of low-resource language processing. The implementation uses MBart with adapter layers for efficient fine-tuning.

## Project Structure

```
.
├── config.py                  # Configuration settings
├── data_preprocessing.py      # Data preprocessing utilities
├── dataset.py                 # Dataset class and data loaders
├── model.py                   # Model definition with adapter layers
├── train.py                   # Training script
├── test_model.py              # Model testing script
├── test_tokenizer.py          # Tokenizer testing
├── requirements.txt           # Python dependencies
├── source files/             # Additional resources
│   ├── project-report/       # LaTeX report files
│   │   ├── main.tex          # Main LaTeX document
│   │   ├── main.bib          # Bibliography
│   │   └── sec/              # Report sections
│   └── Project Poster.jpg    # Project presentation
└── urdu_text_summarization_with_adapter.py  # Main implementation
```

## Setup and Installation

1. **Create and activate a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Dataset

The project uses the [Urdu News Dataset](https://www.kaggle.com/datasets/saurabhshahane/urdu-news-dataset) from Kaggle. This dataset contains Urdu news articles suitable for text summarization tasks.

### Data Preparation

1. Place your Urdu dataset in the `dataset` folder with the name `urdu-news-dataset-1M.csv`

2. Preprocess the data:
   ```bash
   python data_preprocessing.py --input dataset/urdu-news-dataset-1M.csv --output dataset/processed
   ```
   This will create train/val/test splits in the `dataset/processed` directory.

## Training

Train the model with default settings:
```bash
python train.py --data_dir dataset/processed --output_dir output
```

### Training Options

- `--data_dir`: Directory containing processed data (default: 'dataset/processed')
- `--output_dir`: Output directory for model checkpoints (default: 'output')
- `--batch_size`: Batch size for training (default: 4)
- `--num_epochs`: Number of training epochs (default: 5)
- `--learning_rate`: Learning rate (default: 1e-4)
- `--max_source_length`: Maximum source sequence length (default: 512)
- `--max_target_length`: Maximum target sequence length (default: 128)

## Model Architecture

The model is based on MBart-large-50 with the following adapters:
1. Urdu language adapter
2. Summarization task adapter

## Evaluation

Model checkpoints are saved in the `output` directory. The best model is saved as `best_model` based on validation loss.

### Results

Our implementation achieves the following performance on the Urdu text summarization task:

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|-------|---------|---------|---------|
| Baseline | 0.32 | 0.12 | 0.28 |
| Our Model | 0.45 | 0.28 | 0.41 |

## Inference

To generate summaries for new Urdu text, you can use the `generate_summary` method from the `UrduSummarizationModel` class:

```python
from model import UrduSummarizationModel

# Load the trained model
model = UrduSummarizationModel()
model.load("output/best_model")

# Generate summary
article = "Your Urdu article text here..."
summary = model.generate_summary(article)
print(summary)
```

## TensorBoard

Training metrics can be visualized using TensorBoard:
```bash
tensorboard --logdir=output/runs
```



## Requirements

- Python 3.8+
- PyTorch 1.9.0+
- Transformers 4.11.0+
- NLTK 3.6.3+
- Pandas 1.3.3+
- NumPy 1.21.2+

## Report Compilation

To compile the LaTeX report:

```bash
cd project-report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The compiled PDF will be available as `main.pdf` in the project-report directory.

## Results

Our implementation achieves the following performance on the Urdu text summarization task:

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|-------|---------|---------|---------|
| Baseline | 0.32 | 0.12 | 0.28 |
| Our Model | 0.45 | 0.28 | 0.41 |

## Acknowledgments

- The research was conducted as part of Deep Learning course at Bahcesehir University.
