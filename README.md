# Neural Networks & Convolutional Neural Networks

A from-scratch deep learning project that builds intuition for neural networks and CNNs through progressive implementation — starting with NumPy-only multi-layer perceptrons on synthetic 2D data, then hand-implementing convolution, backpropagation, and training loops, and finally applying PyTorch to CIFAR-10 classification, bottleneck architectures, and weight pruning.

**Author:** Muhammad Ahsan Khan Lodhi  
**Course context:** CS437 / CS5317 / EE414 / EE513 — Deep Learning

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [What This Project Covers](#what-this-project-covers)
3. [Theory](#theory)
   - [Neural Networks & the MLP](#neural-networks--the-mlp)
   - [Activation Functions](#activation-functions)
   - [Loss Functions & Backpropagation](#loss-functions--backpropagation)
   - [Weight Initialization](#weight-initialization)
   - [Convolutional Neural Networks](#convolutional-neural-networks)
   - [1×1 Convolutions & Bottleneck Blocks](#11-convolutions--bottleneck-blocks)
   - [Model Sparsity & Pruning](#model-sparsity--pruning)
4. [How Theory Was Applied in Code](#how-theory-was-applied-in-code)
5. [Repository Structure & Navigation Guide](#repository-structure--navigation-guide)
6. [Setup & Installation](#setup--installation)
7. [Running the Project](#running-the-project)
8. [Results Summary](#results-summary)
9. [Design Decisions & Lessons Learned](#design-decisions--lessons-learned)
10. [Dependencies](#dependencies)
11. [License & Acknowledgments](#license--acknowledgments)

---

## Project Overview

This repository is organized as a **two-part learning arc**:

| Part | Focus | Core Stack | Dataset(s) |
|------|-------|------------|------------|
| **Part 1** | Multi-Layer Perceptrons (MLPs) from scratch | NumPy, Matplotlib | 8 synthetic 2D classification problems |
| **Part 2** | CNNs — manual implementation, PyTorch, and sparsity | NumPy → PyTorch | scikit-learn Digits (8×8), CIFAR-10 (32×32) |

The central theme is **understanding every layer of the stack** before relying on frameworks. Part 1 teaches forward/backward passes, gradient descent, and architecture design on interpretable 2D data. Part 2 extends those ideas to spatial feature extraction (convolution), then uses PyTorch for scale, and finally explores efficiency via pruning.

```
Part 1: MLP (NumPy)          Part 2: CNNs
┌─────────────────────┐      ┌──────────────────────────────────────────┐
│ 2D synthetic data   │      │ Task 1: CNN from scratch (NumPy)         │
│ Forward / Backward  │ ──►  │ Task 2: PyTorch CNN + Bottleneck blocks  │
│ Decision boundaries │      │ Task 3: Sparse / pruned CNN (PyTorch)    │
└─────────────────────┘      └──────────────────────────────────────────┘
```

---

## What This Project Covers

### Part 1 — Neural Networks (`Part 1 - Neural Networks/`)

- **`dataset_generator.py`** — Generates 8 distinct 2D binary classification datasets (linear, circular, XOR, spiral, moons, Gaussian mixture, checkerboard, high noise).
- **`Neural_Networks.ipynb`** — Full MLP implementation and experimentation:
  - **Task 1:** Build an `MLP` class with forward pass, backpropagation, mini-batch SGD, BCE loss, and accuracy tracking.
  - **Task 2:** Tune architecture, activation functions, learning rates, and depth across all 8 problems under constrained activation budgets (e.g., tanh used at most once, ReLU at most once).

### Part 2 — CNNs (`Part 2 - CNNs/`)

- **`CNN Own Implementation/`** — NumPy CNN with modular layers, a training `Model` class, pytest unit tests, and visualization utilities. Trains on 8×8 handwritten digits.
- **`Task 2 - CNN-Using-Pytorch/`** — PyTorch CNN on CIFAR-10 (resized to 224×224), training/evaluation loops, and a comparison between **PlainCNN** (standard 3×3 convolutions) and **BottleneckCNN** (1×1 → 3×3 → 1×1 blocks).
- **`Task 3 - Sparse CNN/`** — `SparseConv2d` layer using PyTorch's L1 unstructured pruning; full training and evaluation on CIFAR-10.

---

## Theory

### Neural Networks & the MLP

A **Multi-Layer Perceptron (MLP)** is a feedforward network of fully connected layers. For layer \(l\):

\[
\mathbf{z}^{(l)} = \mathbf{W}^{(l)} \mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}, \quad \mathbf{a}^{(l)} = f(\mathbf{z}^{(l)})
\]

where \(f\) is a nonlinear activation. Without nonlinearity, stacking linear layers collapses to a single linear map — the network cannot learn curved decision boundaries (e.g., XOR, spirals).

**Binary classification** uses a sigmoid output \(\hat{y} \in (0,1)\) and threshold at 0.5. The MLP learns a **decision boundary** in feature space; visualizing this boundary on 2D plots makes the effect of depth and activation choice immediately visible.

### Activation Functions

| Activation | Formula | Role in This Project |
|------------|---------|----------------------|
| **ReLU** | \(\max(0, z)\) | Default hidden nonlinearity; avoids vanishing gradients for \(z > 0\) |
| **Leaky ReLU** | \(\max(\alpha z, z)\) | Used on moon/checkerboard problems; small gradient for \(z < 0\) |
| **Sigmoid** | \(\sigma(z) = 1/(1+e^{-z})\) | Hidden layers on simpler/smooth boundaries; always used on output layer |
| **Tanh** | \(\tanh(z)\) | Used once on the spiral problem; zero-centered, often faster convergence |

Each activation has a matching derivative used in backpropagation. For example, ReLU's derivative is 1 where the pre-activation was positive, 0 otherwise.

### Loss Functions & Backpropagation

**Binary Cross-Entropy (BCE)** for Part 1:

\[
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \left[ y_i \log \hat{y}_i + (1-y_i)\log(1-\hat{y}_i) \right]
\]

**Cross-Entropy with Softmax** for Part 2 (multi-class):

\[
\mathcal{L} = -\frac{1}{N}\sum_{i,c} y_{i,c} \log \hat{y}_{i,c}
\]

When Softmax and Cross-Entropy are combined, the gradient w.r.t. logits simplifies to \(\hat{y} - y\) — which is exactly what `CrossEntropy.backward()` returns in the NumPy implementation.

**Backpropagation** applies the chain rule layer-by-layer:

1. **Forward pass** — cache activations and inputs at each layer.
2. **Loss gradient** — compute \(\partial \mathcal{L}/\partial \hat{y}\).
3. **Backward pass** — propagate gradients from output to input; accumulate weight/bias gradients.
4. **Update** — \(\mathbf{W} \leftarrow \mathbf{W} - \eta \nabla_\mathbf{W} \mathcal{L}\).

The `Model` class in Part 2 Task 1 formalizes this as a composable pipeline: each layer exposes `forward()`, `backward()`, and optionally `update()`.

### Weight Initialization

Poor initialization causes vanishing/exploding activations. This project uses:

- **He initialization** (scale \(\sqrt{2/n_{in}}\)) for ReLU / Leaky ReLU — accounts for ReLU halving variance.
- **Xavier initialization** (scale \(\sqrt{1/n_{in}}\)) for sigmoid / tanh — keeps variance stable for saturating activations.

This is implemented in the MLP constructor in `Neural_Networks.ipynb`.

### Convolutional Neural Networks

CNNs exploit **spatial structure** in images via three key ideas:

1. **Local receptive fields** — each neuron looks at a small patch (e.g., 3×3, 5×5), not the entire image.
2. **Weight sharing** — the same filter slides across the image, drastically reducing parameters vs. a fully connected layer on flattened pixels.
3. **Hierarchical features** — early layers detect edges/textures; deeper layers combine them into parts and objects.

**2D Convolution** (implemented naively with nested loops in `ConvolutionLayer`):

\[
O[b, f, i, j] = \sum_{c,u,v} I[b, c, i+u, j+v] \cdot W[f, c, u, v] + b_f
\]

Output spatial size (no padding):

\[
H_{out} = \left\lfloor \frac{H_{in} - K}{stride} \right\rfloor + 1
\]

**Pooling** (MaxPool in PyTorch tasks) downsamples feature maps, adding translation tolerance and reducing compute.

**Typical CNN block:** Conv → ReLU → Pool → … → Flatten → Linear → (Softmax / logits).

### 1×1 Convolutions & Bottleneck Blocks

A **1×1 convolution** mixes channels at each spatial location without enlarging the receptive field. A **bottleneck block** replaces one expensive 3×3 conv with:

```
in_channels ──► 1×1 Conv (reduce) ──► 3×3 Conv ──► 1×1 Conv (expand) ──► out_channels
```

This pattern (used in ResNet and Inception) **cuts FLOPs and parameters** while preserving representational power — the Task 2 notebook compares `PlainCNN` vs `BottleneckCNN` parameter counts on identical depth/width schedules.

### Model Sparsity & Pruning

**Pruning** zeroes out unimportant weights (here via L1 unstructured pruning on conv kernels). Benefits:

- Smaller effective model size
- Potential inference speedups (especially with sparse-aware hardware)
- Lower memory footprint

**Trade-off:** higher sparsity → fewer parameters → often lower accuracy unless sparsity is tuned carefully. Task 3 explores this with `prune.l1_unstructured` at 50% on each `SparseConv2d` layer.

---

## How Theory Was Applied in Code

### Part 1 — MLP on Synthetic Data

| Theory | Application |
|--------|-------------|
| Forward propagation | `MLP.forward()` iterates layers, applying \(Wx+b\) then activation; output layer always sigmoid |
| Backpropagation | `MLP.backward()` starts from BCE+sigmoid gradient, walks backward through hidden layers with activation-specific derivatives |
| Mini-batch SGD | `MLP.train()` shuffles data each epoch, processes batches, updates after each batch |
| Architecture search | Different `layer_sizes` and activations per problem — e.g., `[2,16,6,1]` + tanh for spirals, `[2,32,32,32,1]` + leaky ReLU for checkerboard |
| Regularization via capacity | Shallow nets for linearly separable data; deeper nets only when geometry demands it |
| Decision boundary visualization | `plot_decision_boundary()` runs forward pass on a mesh grid to show learned regions |

**Key insight from Problem 8 (High Noise):** When labels are random, no 2D MLP can do better than ~50% accuracy — the decision boundary becomes meaningless. This demonstrates the difference between **model capacity limits** and **fundamental data limits**.

### Part 2, Task 1 — NumPy CNN

| Component | File | What It Does |
|-----------|------|--------------|
| `ConvolutionLayer` | `modules/layers.py` | Explicit 4-nested-loop convolution + full backward with gradient accumulation |
| `LinearLayer` | `modules/layers.py` | Fully connected layer: `dot(x, W.T) + b` |
| `Flatten` | `modules/layers.py` | Reshapes (B, C, H, W) → (B, C·H·W) with shape restore on backward |
| `ReLU`, `Softmax` | `modules/activation.py` | Nonlinearities; numerically stable softmax via max subtraction |
| `CrossEntropy` | `modules/loss.py` | Clipped log loss; backward returns `predictions - targets` |
| `Model` | `modules/model.py` | Orchestrates forward → loss → backward → SGD update over layer list |
| `main.py` | entry point | Wires architecture, trains 25 epochs, plots loss/predictions/confusion matrix |
| Tests | `tests/` | Shape checks, numeric gradient checks, end-to-end accuracy target (>90%) |

**Architecture used:**

```
Input (1×8×8) → Conv(1→3, k=5) → ReLU → Flatten(48) → Linear(48→10) → Softmax
```

On 8×8 digits, a single conv layer extracts local stroke patterns; the linear head performs class separation in 48-D feature space.

### Part 2, Task 2 — PyTorch CNN + Bottlenecks

| Theory | Application |
|--------|-------------|
| Data pipeline | CIFAR-10 loaded via `torchvision`, resized to 224×224, normalized to [-1, 1] |
| Modular CNN | `SimpleCNN` stacks Conv2d → ReLU → MaxPool blocks + FC classifier |
| Training loop | Explicit `train_step` / `eval_step` with GPU device placement |
| Bottleneck efficiency | `get_bottleneck_conv()` wraps 1×1 → 3×3 → 1×1; `BottleneckCNN` mirrors `PlainCNN` depth with fewer params |
| Optimization | Adam optimizer, CrossEntropyLoss, 10 epochs, lr=3e-4 |

### Part 2, Task 3 — Sparse CNN

| Theory | Application |
|--------|-------------|
| L1 pruning | `prune.l1_unstructured(conv, 'weight', amount=0.5)` zeros smallest-magnitude weights |
| Permanent sparsity | `prune.remove()` makes masks permanent |
| End-to-end sparse model | `SparseModel` replaces `nn.Conv2d` with `SparseConv2d` in a 2-conv + 2-FC architecture |
| Training on CIFAR-10 | 20 epochs, Adam, CrossEntropyLoss; tracks per-epoch loss and accuracy |

---

## Repository Structure & Navigation Guide

Use this section as a **visitor's map** — read top-down for the learning narrative, or jump directly to any component.

```
Neural Network and CNNs/
│
├── README.md                          ← You are here
├── .gitignore                         ← Excludes caches, datasets, generated figures
│
├── Part 1 - Neural Networks/
│   ├── dataset_generator.py           ← START HERE for Part 1 data (8 problem types)
│   └── Neural_Networks.ipynb          ← Main Part 1 notebook (MLP + experiments)
│
└── Part 2 - CNNs/
    │
    ├── CNN Own Implementation/        ← Part 2, Task 1: NumPy CNN
    │   ├── main.py                    ← Entry point: train & evaluate on Digits
    │   ├── utils.py                   ← Data loading, plotting, accuracy
    │   ├── requirements.txt           ← Python dependencies for this subproject
    │   ├── modules/
    │   │   ├── layers.py              ← ConvolutionLayer, LinearLayer, Flatten
    │   │   ├── activation.py          ← ReLU, Sigmoid, Softmax
    │   │   ├── loss.py                ← CrossEntropy loss
    │   │   └── model.py               ← Model: train / predict / backprop loop
    │   ├── tests/
    │   │   ├── test_convolution.py    ← Conv forward/backward unit tests
    │   │   ├── test_linear.py         ← Linear layer unit tests
    │   │   ├── test_loss.py           ← Cross-entropy unit tests
    │   │   └── test_model.py          ← End-to-end accuracy integration test
    │   └── figures/                   ← Generated at runtime (gitignored)
    │
    ├── Task 2 - CNN-Using-Pytorch/
    │   ├── CNN_Using_Pytorch.ipynb    ← Part 2, Task 2: PyTorch CNN + bottlenecks
    │   └── data/                      ← CIFAR-10 auto-downloads here (gitignored)
    │
    └── Task 3 - Sparse CNN/
        ├── Sparse_CNN.ipynb           ← Part 2, Task 3: Pruned / sparse CNN
        └── data/                      ← CIFAR-10 auto-downloads here (gitignored)
```

### Recommended Reading Order

#### If you are new to the project

1. **`Part 1 - Neural Networks/dataset_generator.py`** — See what the 8 synthetic datasets look like (5 minutes).
2. **`Part 1 - Neural Networks/Neural_Networks.ipynb`** — Read the MLP class (Cell 10), then skim one problem experiment (e.g., Problem 3 XOR) and the performance summary table.
3. **`Part 2 - CNNs/CNN Own Implementation/modules/`** — Read in this order:
   - `activation.py` → `loss.py` → `layers.py` → `model.py`
4. **`Part 2 - CNNs/CNN Own Implementation/main.py`** — See how layers are composed into a full pipeline.
5. **`Part 2 - CNNs/CNN Own Implementation/tests/`** — Understand expected behavior from tests before reading PyTorch notebooks.
6. **`Part 2 - CNNs/Task 2 - CNN-Using-Pytorch/CNN_Using_Pytorch.ipynb`** — PyTorch CNN, then scroll to bottleneck section.
7. **`Part 2 - CNNs/Task 3 - Sparse CNN/Sparse_CNN.ipynb`** — Sparse layers and reflection questions.

#### If you want to understand backpropagation

| Go to | Why |
|-------|-----|
| `Neural_Networks.ipynb` → `MLP.backward()` | Chain rule on fully connected layers with multiple activations |
| `modules/layers.py` → `LinearLayer.backward()` | Matrix calculus for dense layers |
| `modules/layers.py` → `ConvolutionLayer.backward()` | Spatial gradient accumulation (hardest part) |
| `modules/loss.py` → `CrossEntropy.backward()` | Simplified softmax+CE gradient |

#### If you want to run code quickly

| Goal | Command / File |
|------|----------------|
| Train NumPy CNN | `cd "Part 2 - CNNs/CNN Own Implementation" && python main.py` |
| Run unit tests | `cd "Part 2 - CNNs/CNN Own Implementation" && pytest tests/ -v` |
| Part 1 experiments | Open `Neural_Networks.ipynb` in Jupyter |
| PyTorch CNN | Open `CNN_Using_Pytorch.ipynb` (GPU recommended) |
| Sparse CNN | Open `Sparse_CNN.ipynb` |

### File-by-File Reference

#### `Part 1 - Neural Networks/dataset_generator.py`

| Function | Description |
|----------|-------------|
| `generate_problem(problem_id)` | Returns `(X, y, title)` for IDs 1–8. Fixed seed (42) for reproducibility. |

| ID | Name | Separability | Why It's Interesting |
|----|------|--------------|---------------------|
| 1 | Linear Separation | Easy | Baseline — single neuron suffices |
| 2 | Circular Boundary | Nonlinear | Needs hidden layer for radial decision surface |
| 3 | XOR Pattern | Nonlinear | Classic proof that linear models fail |
| 4 | Spiral Pattern | Hard | Requires depth + expressive activation (tanh) |
| 5 | Moon Pattern | Medium | Interleaved crescents — leaky ReLU helps |
| 6 | Gaussian Mixture | Easy | Two well-separated blobs |
| 7 | Checkerboard | Hard | Needs high capacity (deep + wide) |
| 8 | High Noise | Impossible | Labels ~ random — accuracy ceiling ~50% |

#### `Part 2 - CNNs/CNN Own Implementation/modules/layers.py`

| Class | `forward` | `backward` | Trainable |
|-------|-----------|------------|-----------|
| `ConvolutionLayer` | Sliding-window conv | Gradients for W, b, input | Yes |
| `LinearLayer` | Affine transform | Standard FC gradients | Yes |
| `Flatten` | Reshape to 2D | Reshape gradient back | No |

#### `Part 2 - CNNs/CNN Own Implementation/utils.py`

| Function | Purpose |
|----------|---------|
| `load_dataset()` | Loads scikit-learn Digits, 80/20 split, one-hot labels, shape (N,1,8,8) |
| `compute_accuracy()` | Argmax comparison for multi-class |
| `plot_history()` | Saves training loss curve to `figures/training_loss.png` |
| `plot_predictions()` | Grid of test digit images with predicted labels |
| `plot_confusion_matrix()` | 10×10 heatmap of true vs predicted classes |

---

## Setup & Installation

### Prerequisites

- Python 3.9+
- (Recommended for Part 2 Tasks 2–3) CUDA-capable GPU or Google Colab / Kaggle GPU

### Part 1 — Neural Networks

```bash
pip install numpy matplotlib
jupyter notebook "Part 1 - Neural Networks/Neural_Networks.ipynb"
```

### Part 2, Task 1 — NumPy CNN

```bash
cd "Part 2 - CNNs/CNN Own Implementation"
pip install -r requirements.txt
python main.py          # Train and generate figures/
pytest tests/ -v        # Run all unit tests
```

### Part 2, Tasks 2 & 3 — PyTorch Notebooks

```bash
pip install torch torchvision matplotlib tqdm seaborn pandas scikit-learn opencv-python torchsummary
jupyter notebook
```

CIFAR-10 downloads automatically on first run into each task's `data/` directory.

---

## Running the Project

### Part 1 — Train MLP on a Single Problem

Inside `Neural_Networks.ipynb`, after defining the `MLP` class and helper functions:

```python
from dataset_generator import generate_problem

X, y, title = generate_problem(problem_id=3)  # XOR
X, y = prepare_data(X, y)

classifier = MLP([2, 4, 1], activation='sigmoid', learning_rate=0.5)
classifier.train(X, y, epochs=15)
plot_decision_boundary(classifier, X, y, title=title)
```

### Part 2, Task 1 — NumPy CNN Pipeline

`main.py` executes the full pipeline:

1. Load Digits dataset via `utils.load_dataset()`
2. Build layer list: Conv → ReLU → Flatten → Linear → Softmax
3. Train 25 epochs (batch size 32, lr 0.01)
4. Evaluate on test set; save plots to `figures/`

Hyperparameters are defined at the top of `main.py`:

```python
EPOCHS = 25
LEARNING_RATE = 0.01
BATCH_SIZE = 32
```

### Part 2, Task 2 — PyTorch Training Loop

The notebook defines reusable `train_step` and `eval_step` functions. Training runs for 10 epochs with Adam (`lr=3e-4`). Target validation accuracy: **~67%** on CIFAR-10 from scratch (no transfer learning).

### Part 2, Task 3 — Sparse CNN

`SparseModel` is trained for 20 epochs. Evaluation reports test accuracy; sample predictions are visualized in a 2×2 grid.

---

## Results Summary

### Part 1 — MLP Performance Across 8 Problems

| Problem | Parameters | Accuracy | Loss | Activation |
|---------|------------|----------|------|------------|
| 1 — Linear | 3 | 99.5% | 0.3090 | ReLU |
| 2 — Circular | 17 | 94.0% | 0.1944 | Sigmoid |
| 3 — XOR | 17 | 93.3% | 0.2239 | Sigmoid |
| 4 — Spiral | 157 | 92.6% | 0.3397 | Tanh |
| 5 — Moons | 105 | 91.3% | 0.2085 | Leaky ReLU |
| 6 — Gaussian | 3 | 99.9% | 0.0124 | Sigmoid |
| 7 — Checkerboard | 2,241 | 93.6% | 0.5187 | Leaky ReLU |
| 8 — High Noise | 17 | 49.7% | 0.7044 | Sigmoid |

**Activation budget used:** Tanh ×1, Sigmoid ×4, ReLU ×1, Leaky ReLU ×2.

### Part 2 — Key Outcomes

| Task | Metric | Notes |
|------|--------|-------|
| Task 1 (NumPy CNN) | >90% test accuracy on Digits | Validated by `tests/test_model.py`; 17/18 unit tests pass on layer components |
| Task 2 (SimpleCNN) | ~67% val accuracy target | CIFAR-10 from scratch, 10 epochs |
| Task 2 (Bottleneck vs Plain) | Fewer parameters in BottleneckCNN | Same feature map sizes, reduced FLOPs via 1×1 bottlenecks |
| Task 3 (Sparse CNN) | 50% weight sparsity per conv layer | Trade-off between model size and accuracy documented in notebook reflections |

---

## Design Decisions & Lessons Learned

1. **Start simple, add complexity only when data demands it.** Problem 1 needs 3 parameters; Problem 7 needs 2,241. Matching capacity to geometry prevents overfitting on easy tasks and underfitting on hard ones.

2. **Activation choice matters as much as depth.** Spirals responded best to tanh; checkerboards needed deep leaky ReLU networks. Sigmoid hidden units can saturate; ReLU family avoids that for positive regions.

3. **Implement before abstracting.** The NumPy CNN uses explicit loops for convolution so every index in the backward pass is traceable. PyTorch is introduced only after the mechanics are understood.

4. **Modular layer interfaces enable testing.** Each layer returns a consistent dict (`d_out`, `d_weights`, `d_bias`) so `Model` can treat conv, linear, and activation layers uniformly.

5. **Not all data is learnable.** Problem 8 is a deliberate reminder that no architecture fixes bad labels — evaluation metrics must be interpreted in context.

6. **Efficiency has a cost.** Bottleneck blocks and pruning reduce parameters, but require careful tuning to avoid accuracy drops.

---

## Dependencies

### Part 1
- `numpy`
- `matplotlib`

### Part 2, Task 1 (`requirements.txt`)
- `numpy==1.26.4`
- `matplotlib==3.8.2`
- `pandas==2.2.0`
- `scikit-learn==1.4.0`
- `seaborn==0.13.2`
- `pytest==8.0.0`
- `scipy==1.12.0`
- `pillow==10.2.0`

### Part 2, Tasks 2 & 3
- `torch`, `torchvision`
- `tqdm`, `matplotlib`, `numpy`
- `opencv-python`, `torchsummary` (Task 3)

---

## License & Acknowledgments

This project was developed as coursework for a Deep Learning course (CS437 / CS5317 / EE414 / EE513). Dataset utilities and assignment scaffolding were provided as part of the course materials; all core implementations (MLP, CNN layers, training loops, PyTorch models, sparse layers) were written and experimented with as part of the learning process.

If you use or reference this repository, please credit **Muhammad Ahsan Khan Lodhi**.

---

## Quick Links

| I want to… | Open this |
|------------|-----------|
| See synthetic datasets | [`dataset_generator.py`](Part%201%20-%20Neural%20Networks/dataset_generator.py) |
| Read the MLP implementation | [`Neural_Networks.ipynb`](Part%201%20-%20Neural%20Networks/Neural_Networks.ipynb) |
| Understand convolution from scratch | [`modules/layers.py`](Part%202%20-%20CNNs/CNN%20Own%20Implementation/modules/layers.py) |
| Run the NumPy CNN | [`main.py`](Part%202%20-%20CNNs/CNN%20Own%20Implementation/main.py) |
| Run unit tests | [`tests/`](Part%202%20-%20CNNs/CNN%20Own%20Implementation/tests/) |
| Explore PyTorch CNNs | [`CNN_Using_Pytorch.ipynb`](Part%202%20-%20CNNs/Task%202%20-%20CNN-Using-Pytorch/CNN_Using_Pytorch.ipynb) |
| Explore pruning / sparsity | [`Sparse_CNN.ipynb`](Part%202%20-%20CNNs/Task%203%20-%20Sparse%20CNN/Sparse_CNN.ipynb) |
