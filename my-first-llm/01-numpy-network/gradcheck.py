"""Check that the hand-written backpropagation is correct.

For a few random weights we nudge the weight up and down by a tiny amount,
measure how the loss changes (the "numerical" gradient), and compare it
with what backward() computed (the "analytic" gradient). They should agree.

Run:  python gradcheck.py
"""
import numpy as np

from network import TwoLayerNet

rng = np.random.default_rng(1)
net = TwoLayerNet(n_in=20, n_hidden=16, n_out=5)
# Use float64 here so the comparison isn't swamped by rounding error.
net.params = {k: v.astype(np.float64) for k, v in net.params.items()}
x = rng.standard_normal((8, 20))
y = rng.integers(0, 5, size=8)

net.loss(x, y)
grads = net.backward()

eps = 1e-5
worst = 0.0
for name, param in net.params.items():
    for _ in range(5):
        idx = tuple(rng.integers(0, s) for s in param.shape)
        old = param[idx]
        param[idx] = old + eps
        loss_plus = net.loss(x, y)
        param[idx] = old - eps
        loss_minus = net.loss(x, y)
        param[idx] = old
        numeric = (loss_plus - loss_minus) / (2 * eps)
        analytic = grads[name][idx]
        rel_err = abs(numeric - analytic) / max(1e-8, abs(numeric) + abs(analytic))
        worst = max(worst, rel_err)
        print(f"{name}{list(idx)}: analytic={analytic:+.6f} numeric={numeric:+.6f} rel_err={rel_err:.1e}")

print(f"\nWorst relative error: {worst:.1e}")
print("PASS - backprop matches." if worst < 1e-5 else "FAIL - check backward().")
