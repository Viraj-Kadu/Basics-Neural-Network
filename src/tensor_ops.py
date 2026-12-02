import math
import random


def zeros_vector(size: int) -> list[float]:
    return [0.0 for _ in range(size)]


def zeros_matrix(rows: int, cols: int) -> list[list[float]]:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def he_init_matrix(rows: int, cols: int) -> list[list[float]]:
    """He initialization for weights feeding into ReLU layers."""
    std = math.sqrt(2.0 / cols)
    return [[random.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


def dot_product(v1: list[float], v2: list[float]) -> float:
    return sum(a * b for a, b in zip(v1, v2))


def matvec_add(weights: list[list[float]], inputs: list[float], biases: list[float]) -> list[float]:
    """Computes W @ x + b for a single sample."""
    return [dot_product(row, inputs) + b for row, b in zip(weights, biases)]


def relu(z: list[float]) -> list[float]:
    return [val if val > 0.0 else 0.0 for val in z]


def relu_derivative(z: list[float]) -> list[float]:
    return [1.0 if val > 0.0 else 0.0 for val in z]


def softmax(logits: list[float]) -> list[float]:
    """Numerically stable softmax."""
    max_val = max(logits)
    exps = [math.exp(val - max_val) for val in logits]
    total = sum(exps)
    return [e / total for e in exps]


def cross_entropy_loss(probs: list[float], target_idx: int) -> float:
    eps = 1e-12
    return -math.log(max(probs[target_idx], eps))