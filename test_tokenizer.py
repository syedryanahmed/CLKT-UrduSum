from transformers import MBart50Tokenizer

def test_tokenizer():
    print("Testing MBart50Tokenizer...")
    try:
        tokenizer = MBart50Tokenizer.from_pretrained("facebook/mbart-large-50-many-to-many-mmt")
        print("✅ Tokenizer loaded successfully!")
        print(f"Tokenizer vocab size: {tokenizer.vocab_size}")
        return True
    except Exception as e:
        print(f"❌ Error loading tokenizer: {e}")
        return False

if __name__ == "__main__":
    test_tokenizer()
