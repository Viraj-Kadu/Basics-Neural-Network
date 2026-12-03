from src.tensor_ops import (
    he_init_matrix,
    matvec_add,
    relu,
    relu_derivative,
    softmax,
    zeros_matrix,
    zeros_vector,
)


class NeuralNetwork:
    """Multi-layer perceptron (MLP) with ReLU hidden layers and Softmax output."""

    def __init__(self, layer_sizes: list[int], learning_rate: float = 0.01) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must include at least input and output sizes.")

        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.num_layers = len(layer_sizes) - 1

        # weights[l] has shape (layer_sizes[l + 1], layer_sizes[l])
        # biases[l] has shape (layer_sizes[l + 1],)
        self.weights: list[list[list[float]]] = [
            he_init_matrix(layer_sizes[l + 1], layer_sizes[l])
            for l in range(self.num_layers)
        ]
        self.biases: list[list[float]] = [
            zeros_vector(layer_sizes[l + 1])
            for l in range(self.num_layers)
        ]

    def forward(self, x: list[float]) -> tuple[list[float], list[list[float]], list[list[float]]]:
        """Runs forward pass for one sample; returns (probs, zs, activations)."""
        activations: list[list[float]] = [x]
        zs: list[list[float]] = []

        current = x
        for l in range(self.num_layers):
            z = matvec_add(self.weights[l], current, self.biases[l])
            zs.append(z)

            if l < self.num_layers - 1:
                current = relu(z)
            else:
                current = softmax(z)

            activations.append(current)

        return current, zs, activations

    def predict_proba(self, x: list[float]) -> list[float]:
        probs, _, _ = self.forward(x)
        return probs

    def predict(self, x: list[float]) -> int:
        probs = self.predict_proba(x)
        return max(range(len(probs)), key=lambda idx: probs[idx])

    def train_step(self, x: list[float], target_idx: int) -> float:
        """Performs forward pass, backpropagation, and SGD update for one sample."""
        probs, zs, activations = self.forward(x)

        # Cross-entropy loss
        eps = 1e-12
        import math
        loss = -math.log(max(probs[target_idx], eps))

        # Gradients to accumulate per layer
        grad_w = [
            zeros_matrix(self.layer_sizes[l + 1], self.layer_sizes[l])
            for l in range(self.num_layers)
        ]
        grad_b = [
            zeros_vector(self.layer_sizes[l + 1])
            for l in range(self.num_layers)
        ]

        # Output layer gradient: dL/dz_last = probs - one_hot(target_idx)
        dz = list(probs)
        dz[target_idx] -= 1.0

        for l in reversed(range(self.num_layers)):
            a_prev = activations[l]
            out_dim = len(dz)
            in_dim = len(a_prev)

            for i in range(out_dim):
                grad_b[l][i] = dz[i]
                dz_i = dz[i]
                for j in range(in_dim):
                    grad_w[l][i][j] = dz_i * a_prev[j]

            # Propagate backward to previous layer if not at input
            if l > 0:
                da_prev = zeros_vector(in_dim)
                for j in range(in_dim):
                    s = 0.0
                    for i in range(out_dim):
                        s += self.weights[l][i][j] * dz[i]
                    da_prev[j] = s

                relu_deriv = relu_derivative(zs[l - 1])
                dz = [da_prev[j] * relu_deriv[j] for j in range(in_dim)]

        # Update parameters with SGD
        for l in range(self.num_layers):
            for i in range(self.layer_sizes[l + 1]):
                self.biases[l][i] -= self.learning_rate * grad_b[l][i]
                for j in range(self.layer_sizes[l]):
                    self.weights[l][i][j] -= self.learning_rate * grad_w[l][i][j]

        return loss