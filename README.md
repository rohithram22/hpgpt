# Harry Potter Text Generator - Transformer Language Model

A character-level transformer model trained on Harry Potter books to generate magical text in J.K. Rowling's style.

## 🎯 Project Overview

This project implements a decoder-only transformer architecture (similar to GPT) from scratch using PyTorch. The model is trained on the complete Harry Potter series to learn the writing style, vocabulary, and narrative patterns, enabling it to generate new Harry Potter-like text.

## 🏗️ Model Architecture

- **Model Type**: Decoder-only Transformer (GPT-style)
- **Parameters**: 10.8M
- **Embedding Dimension**: 384
- **Attention Heads**: 6
- **Transformer Layers**: 6
- **Block Size**: 256 tokens
- **Vocabulary Size**: 79 characters (character-level tokenization)
- **Dropout**: 0.2

## 📊 Performance

- **Final Training Loss**: 0.965
- **Final Validation Loss**: 1.058
- **Training Time**: ~30 minutes on NVIDIA P100 GPU
- **Training Iterations**: 5000

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch
```



## 🔧 Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch Size | 64 |
| Learning Rate | 1e-3 |
| Block Size | 256 |
| Embedding Dimension | 384 |
| Number of Heads | 6 |
| Number of Layers | 6 |
| Dropout Rate | 0.2 |
| Training Steps | 5000 |

## 📈 Training Details

The model was trained using:
- **Optimizer**: AdamW
- **Loss Function**: Cross-Entropy
- **Hardware**: NVIDIA P100 GPU (Kaggle)
- **Dataset**: Combined Harry Potter data from kaggle (~7MB of text)
- **Training Split**: 90% train, 10% validation


## 🔬 Technical Implementation

### Key Components

1. **Multi-Head Self-Attention**: Allows the model to attend to different positions
2. **Positional Embeddings**: Provides sequence order information
3. **Feed-Forward Networks**: Processes information after attention
4. **Layer Normalization**: Stabilizes training
5. **Residual Connections**: Enables deep network training

### Model Architecture Details
```python
BigramLanguageModel(
  token_embedding: Embedding(79, 384)
  position_embedding: Embedding(256, 384)
  blocks: Sequential(
    6 x TransformerBlock(
      MultiHeadAttention(6 heads, 64 dim/head)
      FeedForward(384 → 1536 → 384)
      LayerNorm x2
    )
  )
  ln_final: LayerNorm(384)
  lm_head: Linear(384, 79)
)
```

## 🚧 Known Limitations

- Character-level generation can produce spelling errors
- Limited context window (256 characters)
- Sometimes generates nonsensical character names
- Occasional formatting artifacts from the training data (e.g., "Page | 246")

## 🔮 Future Improvements

- [ ] Implement subword tokenization (BPE)
- [ ] Increase model size and context length
- [ ] Add temperature and top-k/top-p sampling
- [ ] Fine-tune on specific books for style control
- [ ] Add web interface with Streamlit
- [ ] Implement beam search for better generation

## 📝 License

This project is for educational purposes. Harry Potter is a trademark of J.K. Rowling and Warner Bros.

## 🙏 Acknowledgments

- Inspired by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT)
- Based on the "Attention Is All You Need" paper by Vaswani et al.
- Trained on Kaggle's free GPU tier


**Note**: This model is trained for educational purposes to understand transformer architectures. The generated text is fictional and should not be considered as official Harry Potter content.