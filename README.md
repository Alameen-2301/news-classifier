# News Classifier — Fine-tuned BERT

A text classification system that categorizes news headlines
into 4 categories using fine-tuned BERT.

Built as Project 3 of my AI portfolio.

## Categories
- World
- Sports
- Business
- Science / Technology

## Results
- Training Loss: 0.69 → 0.14 across 3 epochs
- Test Accuracy: 87.40% on 500 unseen headlines

## How it works
Fine-tuned BERT (bert-base-uncased) on the AG News dataset
using PyTorch. BERT was pre-trained on massive general text.
Fine-tuning specialized it for news classification using
2000 training examples.

## What I learned
- How fine-tuning works vs training from scratch
- How to prepare and tokenize a dataset for BERT
- How training loss decreasing means the model is learning
- How to evaluate model accuracy on unseen data

## Limitations
- Trained on only 2000 examples out of 120000 available
- Full training would likely exceed 90% accuracy
- Model may struggle with headlines mixing multiple topics

## How to run
pip install transformers datasets torch scikit-learn
python classifier.py

## Built with
- Python 3.14
- HuggingFace Transformers
- PyTorch
- BERT (bert-base-uncased)
- AG News Dataset
