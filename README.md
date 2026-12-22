# Neural Networks from Scratch: Labs

These are the labs for Impart Education's
[Neural Networks from Scratch](https://www.imparteducation.com/courses/neural-networks-from-scratch) course.
You'll build a neural network using only Python and NumPy, and then train it to read handwritten digits.

The labs for the next course, [Optimizing Training from Scratch](https://www.imparteducation.com/courses/optimizing-training-from-scratch),
are in the `optimizing-training` folder. They keep improving the same digit classifier.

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

## The Optimizing Training from Scratch labs

Each of these labs has its own notebook in the `optimizing-training` folder. Set up the repository the same way, and
then open a lab from the root folder, for example:

```bash
jupyter notebook optimizing-training/lab1-validation-and-diagnostics.ipynb
```

Leave the notebooks in the `optimizing-training` folder. They find the images and the `MnistData` class by going up one
folder. The instructions are on the website:

| Lab | Notebook | What you'll write | Accuracy to expect |
| --- | --- | --- | --- |
| [Lab 1: Validation and Diagnostics](https://www.imparteducation.com/courses/optimizing-training-from-scratch/3-digit-classifier-validation-and-diagnostics) | `lab1-validation-and-diagnostics.ipynb` | `split_data`, `total_cost`, `accuracy`, learning curves in `stochastic_gradient_descent`, `confusion_matrix`, `precision_and_recall` | 93.2% to 93.7% for the first of three networks, after 30 epochs |
| [Lab 2: Upgrading Activations and Cost](https://www.imparteducation.com/courses/optimizing-training-from-scratch/7-digit-classifier-upgrading-activations-and-cost) | `lab2-upgrading-activations-and-cost.ipynb` | `relu`, `relu_derivative`, `softmax`, `cost`, `output_error`, `initialize` | 94.5% to 95.1% after 10 epochs |
| [Lab 3: Better Optimization](https://www.imparteducation.com/courses/optimizing-training-from-scratch/10-digit-classifier-better-optimization) | `lab3-better-optimization.ipynb` | `batch_norm_forward`, `batch_norm_backward`, `Momentum.step`, `Adam.step` | About 97.9% after 10 epochs |
| [Lab 4: Regularization](https://www.imparteducation.com/courses/optimizing-training-from-scratch/13-digit-classifier-regularization) | `lab4-regularization.ipynb` | `dropout_forward`, `shift_images`, dropout and L2 in `back_propagation`, `EarlyStopping.should_stop` | 98.4% to 98.6% with all of the training data |
| [Lab 5: The Optimized Network](https://www.imparteducation.com/courses/optimizing-training-from-scratch/15-digit-classifier-the-optimized-network) | `lab5-optimized-network.ipynb` | `learning_rate`, `sample_settings` | About 98.7% on the test images |

The accuracies for Labs 1 to 4 are on the validation images. Lab 5 measures the test images once, at the very end.

## What's in this repo

- `neural-network.ipynb`: the notebook that you'll be working in.
- `solutions/Lab1-Solution.ipynb` and `solutions/Lab2-Solution.ipynb`: one possible solution for each lab.
- `solutions/mnistdata.py`: the `MnistData` class, which loads the images and labels.
- `mnist-data/`: the MNIST dataset, with 60,000 training images and 10,000 test images.
- `optimizing-training/`: the notebooks for the Optimizing Training from Scratch labs.
- `optimizing-training/solutions/`: one possible solution for each of those labs.
