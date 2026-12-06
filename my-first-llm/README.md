# my-first-llm

A learning path from a first neural network to a small language model that
you train and run on your own Mac (Apple M1). No pretrained models are used:
every weight is learned from data on your machine.

| Stage | Project | Status |
|---|---|---|
| 1 | Neural network from scratch in NumPy (digit recognizer) | done: `01-numpy-network/` |
| 2 | Same network in PyTorch; then a credit-risk network on the `High-Yield-Credit-Risk` data | next |
| 3 | Character-level language model (bigram -> MLP -> small transformer) | planned |
| 4 | Tiny GPT with your own tokenizer, ~10-30M parameters | planned |
| 5 | Fine-tune for chat and serve it locally | planned |

## What an M1 Mac can realistically do
- Stages 1-3: minutes to an hour on CPU.
- Stage 4: a 10-30M parameter model trains in hours using PyTorch's `mps` (Apple GPU) backend.
- Output quality: fluent-looking text in the style of your training data, not a general assistant.

## Setup (on your Mac, in Terminal)
```bash
cd Personal-Work-Projects/my-first-llm
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
