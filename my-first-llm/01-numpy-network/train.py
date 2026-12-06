"""Train the two-layer network on MNIST with mini-batch gradient descent.

Run:  python train.py            (about 1 minute on an M1 Mac)
      python train.py --epochs 20 --hidden 256 --lr 0.05
"""
import argparse
import time
from pathlib import Path

import numpy as np

from data import load_mnist
from network import TwoLayerNet

WEIGHTS = Path(__file__).resolve().parent / "mnist_weights.npz"


def ascii_digit(pixels):
    """Draw a 28x28 image in the terminal."""
    chars = " .:-=+*#%@"
    rows = pixels.reshape(28, 28)[::2, ::1]  # skip every other row so it isn't too tall
    return "\n".join("".join(chars[int(v * 9)] for v in row) for row in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1, help="learning rate (step size)")
    args = ap.parse_args()

    x_train, y_train, x_test, y_test = load_mnist()
    print(f"Train: {x_train.shape}, Test: {x_test.shape}")

    net = TwoLayerNet(n_hidden=args.hidden)
    rng = np.random.default_rng(0)
    n = x_train.shape[0]
    print(f"Before training: test accuracy {net.accuracy(x_test, y_test):.1%} (random guessing ~10%)\n")

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        order = rng.permutation(n)  # shuffle each epoch
        losses = []
        for i in range(0, n, args.batch):
            idx = order[i : i + args.batch]
            losses.append(net.loss(x_train[idx], y_train[idx]))
            grads = net.backward()
            # Gradient descent: step every weight a little bit downhill.
            for k in net.params:
                net.params[k] -= args.lr * grads[k]
        print(
            f"epoch {epoch:2d} | loss {np.mean(losses):.4f} | "
            f"train acc {net.accuracy(x_train, y_train):.2%} | "
            f"test acc {net.accuracy(x_test, y_test):.2%} | {time.time() - start:.1f}s"
        )

    net.save(WEIGHTS)
    print(f"\nSaved weights to {WEIGHTS.name}")

    # Show a few test digits with the model's guesses.
    probs = net.softmax(net.forward(x_test[:3]))
    for i in range(3):
        print("\n" + ascii_digit(x_test[i]))
        print(f"Model says: {probs[i].argmax()} ({probs[i].max():.0%} sure) | true label: {y_test[i]}")


if __name__ == "__main__":
    main()
