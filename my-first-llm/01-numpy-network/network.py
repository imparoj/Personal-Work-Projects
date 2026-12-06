"""A two-layer neural network written from scratch with NumPy.

    input (784 pixels)
      -> Linear layer 1 (W1, b1)  -> ReLU
      -> Linear layer 2 (W2, b2)  -> softmax -> probabilities for digits 0-9

Everything a deep-learning library normally hides is written out here:
the forward pass, the loss, and backpropagation (the gradients).
"""
import numpy as np


class TwoLayerNet:
    def __init__(self, n_in=784, n_hidden=128, n_out=10, seed=0):
        rng = np.random.default_rng(seed)
        # "He" initialization: random weights scaled so signals neither
        # explode nor vanish as they pass through ReLU layers.
        self.params = {
            "W1": rng.standard_normal((n_in, n_hidden)).astype(np.float32) * np.sqrt(2.0 / n_in),
            "b1": np.zeros(n_hidden, dtype=np.float32),
            "W2": rng.standard_normal((n_hidden, n_out)).astype(np.float32) * np.sqrt(2.0 / n_hidden),
            "b2": np.zeros(n_out, dtype=np.float32),
        }

    # ---------- forward pass: input -> prediction ----------
    def forward(self, x):
        p = self.params
        z1 = x @ p["W1"] + p["b1"]       # (batch, hidden)  weighted sums
        h1 = np.maximum(0, z1)           # ReLU: keep positives, zero out negatives
        logits = h1 @ p["W2"] + p["b2"]  # (batch, 10)      raw score per digit
        self._cache = (x, z1, h1)        # remembered for the backward pass
        return logits

    @staticmethod
    def softmax(logits):
        # Subtract the max per row for numerical stability (doesn't change the result).
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    # ---------- loss: how wrong are we? ----------
    def loss(self, x, y):
        """Cross-entropy loss: the average of -log(probability of the correct digit)."""
        logits = self.forward(x)
        probs = self.softmax(logits)
        n = x.shape[0]
        loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
        self._probs, self._y = probs, y
        return loss

    # ---------- backward pass: which way should each weight move? ----------
    def backward(self):
        """Backpropagation: apply the chain rule from the loss back to every weight.

        Must be called right after loss(). Returns a dict of gradients,
        one per parameter, with the same shapes as the parameters.
        """
        x, z1, h1 = self._cache
        p = self.params
        n = x.shape[0]

        # Gradient of cross-entropy + softmax w.r.t. the logits has a neat form:
        # (predicted probabilities) - (1 for the correct class, 0 elsewhere)
        dlogits = self._probs.copy()
        dlogits[np.arange(n), self._y] -= 1
        dlogits /= n

        grads = {}
        grads["W2"] = h1.T @ dlogits          # how the loss changes with each W2 weight
        grads["b2"] = dlogits.sum(axis=0)
        dh1 = dlogits @ p["W2"].T             # pass the error back to the hidden layer
        dz1 = dh1 * (z1 > 0)                  # ReLU passes gradient only where it was active
        grads["W1"] = x.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        return grads

    # ---------- utilities ----------
    def predict(self, x):
        return self.forward(x).argmax(axis=1)

    def accuracy(self, x, y):
        return float((self.predict(x) == y).mean())

    def save(self, path):
        np.savez(path, **self.params)

    def load(self, path):
        data = np.load(path)
        self.params = {k: data[k] for k in self.params}
