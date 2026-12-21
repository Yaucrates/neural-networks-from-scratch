# Neural Networks from Scratch: Labs

These are the labs for Impart Education's
[Neural Networks from Scratch](https://www.imparteducation.com/courses/neural-networks-from-scratch) course.
You'll build a neural network using only Python and NumPy, and then train it to read handwritten digits.

## Setup

You need [Python 3](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads).
Open a terminal and run these commands one at a time:

```bash
git clone https://github.com/Yaucrates/neural-networks-from-scratch.git
cd neural-networks-from-scratch
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
jupyter notebook neural-network.ipynb
```

On Windows, type `python` instead of `python3`, and activate the environment with `.venv\Scripts\activate`.

Leave `neural-network.ipynb` in the root folder. It can't find the images or the `MnistData` class if you move it.

## The labs

You'll write both labs in `neural-network.ipynb`. The instructions are on the website:

| Lab | What you'll write | Accuracy to expect |
| --- | --- | --- |
| [Lab 1: Neural Network Architecture](https://www.imparteducation.com/courses/neural-networks-from-scratch/2-digit-classifier-neural-network-architecture) | `__init__`, `activation_function`, `activation_function_derivative`, `feed_forward`, `evaluate` | About 10%, because the network isn't trained yet |
| [Lab 2: Training a Neural Network](https://www.imparteducation.com/courses/neural-networks-from-scratch/4-digit-classifier-training-a-neural-network) | `cost_derivative`, `stochastic_gradient_descent`, `update_mini_batch`, `back_propagation` | About 92% to 93% after 10 epochs |

Every method in the notebook has a docstring that explains its inputs and outputs.

## What's in this repo

- `neural-network.ipynb`: the notebook that you'll be working in.
- `solutions/Lab1-Solution.ipynb` and `solutions/Lab2-Solution.ipynb`: one possible solution for each lab.
- `solutions/mnistdata.py`: the `MnistData` class, which loads the images and labels.
- `mnist-data/`: the MNIST dataset, with 60,000 training images and 10,000 test images.
