# Stage 1: a neural network from scratch (NumPy only)

Recognizes handwritten digits (MNIST). Expect about 97-98% test accuracy
after 10 epochs, about 1 second per epoch on an M1.

## Run it
```bash
cd 01-numpy-network
python gradcheck.py   # proves the hand-written backprop is correct
python train.py       # downloads MNIST (~11 MB) on first run, then trains
```

## Use it: draw a digit in your browser
After training, start the local web page:
```bash
python app.py
```
Open http://localhost:8000 (Cmd+click the link in Terminal). Draw a digit with
your mouse or trackpad and watch the model's guess and its confidence for each
digit. Press Ctrl+C in Terminal to stop it. It runs only on your computer: no
login, nothing is sent anywhere. If it says no weights were found, run
`python train.py` first.

Tips: draw one big digit that fills most of the box. Try messy handwriting,
digits drawn tiny, or a letter, and see how it fails. Then retrain with
`--hidden 8` and compare.

Try: `python train.py --hidden 32`, `--lr 0.01`, `--lr 1.0`, `--epochs 30`.

## Read the code in this order
1. `network.py`: `forward` -> `loss` -> `backward`. The whole idea of deep learning is here.
2. `gradcheck.py`: how to test gradient code by nudging weights.
3. `train.py`: the loop: shuffle, take a batch, forward, loss, backward, step downhill.

## Concepts
- **Forward pass**: multiply by weights, add bias, apply ReLU, repeat; end with 10 scores.
- **Softmax**: turns the 10 scores into probabilities that sum to 1.
- **Cross-entropy loss**: large when the model gives the right digit low probability.
- **Backpropagation**: the chain rule, used to find how the loss changes with every weight.
- **Gradient descent**: nudge each weight opposite its gradient; the learning rate sets the step size.

## Exercises
1. What happens to accuracy with `--hidden 4`? With `--hidden 512`?
2. Set `--lr 5`. Why does training break?
3. Add a second hidden layer (the hardest part is extending `backward`; use `gradcheck.py` to verify).
4. Print the most-confidently-wrong test digits. Do you agree with the model?
