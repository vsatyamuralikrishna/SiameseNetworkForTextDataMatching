# Siamese Network for Text Data Matching

A Siamese Neural Network implementation for text similarity detection using BERT embeddings and triplet loss. This project demonstrates how to train a model to determine semantic similarity between pairs of text inputs, making it useful for tasks like duplicate question detection, semantic search, and information retrieval.

## 🎯 Project Overview

This project implements a Siamese Network architecture that learns to embed text data into a semantic space where similar texts are close together and dissimilar texts are far apart. The model is trained on the Quora Question Pairs dataset using triplet loss to learn meaningful text representations.

## 🏗️ Architecture

- **Base Model**: BERT (bert-base-uncased) for text encoding
- **Loss Function**: Triplet Loss with margin ranking
- **Training Strategy**: Triplet learning with anchor-positive-negative examples
- **Embedding**: 768-dimensional BERT pooled output vectors

## 📊 Dataset

The project uses the **Quora Question Pairs** dataset, which contains:
- Over 400,000 question pairs
- Binary labels indicating if questions are duplicates
- Questions from various topics and domains

### Dataset Structure
```
id, qid1, qid2, question1, question2, is_duplicate
```

## 🚀 Features

- **Triplet Loss Training**: Learns relative similarity between text pairs
- **BERT Integration**: Leverages pre-trained BERT for robust text understanding
- **GPU/MPS Support**: Automatic device detection for optimal performance
- **Cosine Similarity**: Built-in similarity measurement for inference
- **Scalable Architecture**: Easy to extend for different text matching tasks

## 📁 Project Structure

```
SiameseNetworkForTextDataMatching/
├── DataMatching/
│   ├── train.ipynb                    # Main training notebook
│   └── quora-question-pairs/          # Dataset directory
│       ├── train.csv                  # Training data
│       ├── test.csv                   # Test data
│       └── sample_submission.csv      # Submission format
├── README.md                          # This file
└── LICENSE                           # License file
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- PyTorch
- Transformers library

### Setup
1. Clone the repository:
```bash
git clone git@github.com:vsatyamuralikrishna/SiameseNetworkForTextDataMatching.git
cd SiameseNetworkForTextDataMatching
```

2. Install required packages:
```bash
pip install torch transformers pandas scikit-learn tqdm
```

## 🎮 Usage

### Training the Model

1. Open the Jupyter notebook:
```bash
jupyter notebook DataMatching/train.ipynb
```

2. Run all cells to:
   - Load and preprocess the Quora dataset
   - Create triplet examples (anchor, positive, negative)
   - Initialize BERT encoder and triplet loss
   - Train the Siamese network
   - Evaluate similarity predictions

### Key Components

#### Triplet Loss Implementation
```python
class TripletLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.loss_fn = nn.MarginRankingLoss(margin=margin)
```

#### BERT Encoder
```python
class BertEncoder(nn.Module):
    def __init__(self, model_name='bert-base-uncased'):
        super(BertEncoder, self).__init__()
        self.bert = BertModel.from_pretrained(model_name)
```

### Inference Example

```python
# Get embeddings for text similarity
anchor_embedding = get_embeddings("How do I learn Python?", tokenizer, encoder)
positive_embedding = get_embeddings("What's the best way to learn Python?", tokenizer, encoder)

# Calculate cosine similarity
cos_sim = cosine_similarity(anchor_embedding, positive_embedding)
print(f"Similarity Score: {cos_sim}")
```

## 📈 Training Results

The model achieves the following performance:
- **Epoch 1**: Loss: 2.7836
- **Epoch 2**: Loss: 1.4101  
- **Epoch 3**: Loss: 1.4098

The decreasing loss indicates successful learning of semantic relationships between text pairs.

## 🔧 Configuration

### Hyperparameters
- **Learning Rate**: 2e-5
- **Batch Size**: 16
- **Max Length**: 128 tokens
- **Margin**: 1.0 (for triplet loss)
- **Epochs**: 3

### Device Support
- Automatic GPU detection (CUDA)
- Apple Silicon MPS support
- CPU fallback

## 🎯 Applications

This Siamese Network can be applied to various text matching tasks:

- **Duplicate Detection**: Identify duplicate questions, posts, or documents
- **Semantic Search**: Find semantically similar content
- **Recommendation Systems**: Suggest similar items based on text content
- **Information Retrieval**: Match queries to relevant documents
- **Content Moderation**: Detect similar inappropriate content

## 🔬 Technical Details

### Triplet Learning Strategy
1. **Anchor**: Reference text
2. **Positive**: Similar text (same meaning)
3. **Negative**: Dissimilar text (different meaning)

The model learns to minimize distance between anchor-positive pairs while maximizing distance between anchor-negative pairs.

### BERT Integration
- Uses pre-trained BERT-base-uncased model
- Fine-tunes on triplet loss objective
- Leverages CLS token for sentence-level embeddings
- Supports up to 128 token sequences

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Quora](https://www.quora.com/) for providing the question pairs dataset
- [Hugging Face](https://huggingface.co/) for the Transformers library
- [Google Research](https://research.google/) for the BERT model

## 📚 References

- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [Siamese Neural Networks for One-shot Image Recognition](https://www.cs.cmu.edu/~rsalakhu/papers/oneshot1.pdf)
- [Quora Question Pairs Dataset](https://www.kaggle.com/c/quora-question-pairs)


## 📞 Contact

**Venkata Satya Murali Krishna Chittlu**
- Email: satyamuralikrishna13@gmail.com
- Contact: +1 (520) 283-5536
- GitHub: [@vsatyamuralikrishna](https://github.com/vsatyamuralikrishna)

---

⭐ If you found this project helpful, please give it a star!
