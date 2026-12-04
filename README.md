
# Neural Network from Scratch (Pure Python)

## What I Understood So Far

- **Tensor operations (`src/tensor_ops.py`):** Lists represent vectors/matrices, `W @ x + b` computes linear combinations, `relu` adds non-linearity, `softmax` turns scores into probabilities, and cross-entropy measures error.
- **Neural network (`src/network.py`):** Forward pass computes layer activations and probabilities; backpropagation sends error backward and updates weights/biases via gradient descent.
- **Dataset note:** Standard MNIST covers digits `0–9`; letters (`A–Z`) require EMNIST Letters or a letter dataset.

## Notes (2026-12-04)
- Building core forward/backward passes in pure Python before training on character data.
- Standard MNIST covers digits `0–9`; will use a letter dataset (such as EMNIST Letters) for `A–Z` recognition.
