# News Classifier

A learning project that fine-tunes `bert-base-uncased` on a subset of AG News and evaluates predictions across four categories: **World**, **Sports**, **Business**, and **Science/Technology**.

The implementation includes dataset loading, tokenization, a PyTorch training loop, and test accuracy calculation in one script.

## Experiment setup

| Setting | Value in the script |
| --- | --- |
| Base model | `bert-base-uncased` |
| Dataset | `ag_news` |
| Training subset | First 2,000 training examples |
| Evaluation subset | First 500 test examples |
| Maximum sequence length | 128 tokens |
| Epochs | 3 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | `2e-5` |

## Reported result

The original project README reported **87.40% accuracy on 500 test examples**, with training loss decreasing from **0.69 to 0.14** over three epochs.

These are previously reported figures, not a newly reproduced benchmark. The repository does not include training logs or a fixed random seed, and this result covers a small test subset rather than the full AG News test split.

## Quick start

```bash
git clone https://github.com/Alameen-2301/news-classifier.git
cd news-classifier
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install torch transformers datasets
python classifier.py
```

The first run downloads the dataset and model weights. The script tokenizes the full dataset before selecting its training and evaluation subsets. It runs on the CPU as written, so training can take time.

During execution, it prints an average loss for each epoch and a final accuracy percentage.

## Implementation

[Classifier script](classifier.py)

1. Load AG News and the BERT tokenizer.
2. Tokenize text, rename labels, and prepare PyTorch tensors.
3. Create data loaders for the selected subsets.
4. Fine-tune a four-label classification model.
5. Evaluate with gradients disabled and calculate accuracy.

## Limitations

- The subsets are selected by position rather than random sampling.
- No random seed is set, so training results can vary.
- Accuracy alone does not show performance for each category.
- The script retrains on every run and does not save a checkpoint or expose an inference interface.
- Model and dependency versions are not pinned.

## Built with

Python · PyTorch · Hugging Face Transformers · Hugging Face Datasets
