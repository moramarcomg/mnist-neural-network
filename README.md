# Neural Network from Scratch for Digit Recognition (MNIST)

This project implements a simple neural network **using only NumPy** (no TensorFlow or Keras) to recognize handwritten digits (0-9), using the **MNIST / Digit Recognizer** dataset from Kaggle.

The point of building it "from scratch" is to understand what actually happens **inside** a neural network, instead of relying on a library that handles everything automatically.

> Based on: [Simple MNIST NN from Scratch (NumPy, no TF/Keras)](https://www.kaggle.com/code/wwsalmon/simple-mnist-nn-from-scratch-numpy-no-tf-keras)

---

## What does the project do, in simple terms?

1. Loads thousands of images of handwritten digits (each image is 28x28 pixels).
2. Converts each image into a list of 784 numbers (28 × 28), where each number represents how dark a pixel is.
3. Builds a small neural network (2 layers) that learns to associate those numbers with the correct digit (0, 1, 2... 9).
4. Trains the network by showing it thousands of examples and gradually adjusting its internal "weights" until it gets most predictions right.
5. At the end, tests how well it predicts digits it has never seen before.

---

## The data

- **File:** `train.csv` — each row is one image. The first column is the label (the correct digit, 0-9), and the other 784 columns are the pixel values (0 = black, 255 = white).
- **Preprocessing:**
  - Data is converted into a NumPy array.
  - It's shuffled so it's not in a fixed order.
  - It's split into two groups: `dev` (used to check performance while training) and `train` (used for actual training).
  - Pixels are normalized by dividing by 255, so values fall between 0 and 1 instead of 0 and 255 (this helps the network train faster and more reliably).

---

## Network architecture (2 layers)

```
Input (784 numbers, one per pixel)
        ↓
Hidden layer (10 neurons) + ReLU activation function
        ↓
Output layer (10 neurons, one per digit 0-9) + Softmax function
        ↓
Prediction (the digit with the highest probability)
```

- **ReLU**: a simple function that "turns off" (sets to 0) negative values and lets positive values pass through. It helps the network learn non-linear patterns.
- **Softmax**: converts the 10 output values into probabilities that add up to 1 (e.g. 90% chance it's a "7", 5% chance it's a "1", etc.). The final prediction is the digit with the highest probability.

---

## How the network learns (the training loop)

This repeats many times (hundreds or thousands of iterations):

1. **Forward propagation:**
   The network receives an image, runs calculations layer by layer, and produces a prediction.

2. **Error calculation:**
   The network's prediction is compared against the correct answer (using *one-hot encoding*, which converts the correct digit into a vector like `[0,0,0,1,0,0,0,0,0,0]` to represent "it's a 3").

3. **Backward propagation (backpropagation):**
   The network calculates **how much each weight contributed to the error**, working backward from the output toward the input (hence "backward").

4. **Gradient descent:**
   The network's weights are adjusted slightly, in the direction that reduces the error. This repeats over and over until the network improves.

**Simple analogy:** it's like learning to throw darts blindfolded. You throw, someone tells you how far off you were and in which direction, and you adjust your next throw a little. You repeat this thousands of times until you almost always hit the center.

---

## Evaluation

- **Accuracy** (the percentage of correct predictions) is measured by comparing the network's predictions against the real labels, both on the training data and on the `dev` data (data the network didn't use for training).
- If accuracy on `dev` is similar to accuracy on `train`, the network generalized well. If it's much lower, the network likely memorized the training data instead of learning the general pattern — this is called *overfitting*.

---

## Key concepts to review before an interview

| Concept | One-line explanation |
|---|---|
| **Neural network** | A system of "layers" of neurons that transform input data into a prediction |
| **Weight** | A number the network adjusts during training; determines the importance of each connection |
| **Activation function** | Introduces non-linearity so the network can learn complex patterns (e.g. ReLU) |
| **Forward propagation** | Passing data through the network to get a prediction |
| **Backpropagation** | Calculating how much each weight contributed to the error, working from output back to input |
| **Gradient descent** | A method to adjust weights gradually in the direction that reduces error |
| **One-hot encoding** | Representing a category (e.g. the digit 3) as a vector with a single 1 and the rest zeros |
| **Softmax** | Converts values into probabilities that add up to 1, used in the output layer |
| **Accuracy** | Percentage of correct predictions out of the total |
| **Overfitting** | When a model memorizes the training data instead of learning the general pattern |

---

## How to run it

```bash
pip install numpy pandas matplotlib
```

Open the notebook in Jupyter or Google Colab and run the cells in order from top to bottom. The data (`train.csv`) can be downloaded from the [Digit Recognizer competition on Kaggle](https://www.kaggle.com/competitions/digit-recognizer).

---

## Why I built this without TensorFlow/Keras

Using only NumPy forces you to manually implement every step (forward propagation, backpropagation, weight updates) instead of letting a library handle it automatically. This helps you understand **what's really happening under the hood** in a neural network — knowledge that later makes it much easier to use frameworks like TensorFlow or PyTorch, since you already understand the logic behind their functions.
