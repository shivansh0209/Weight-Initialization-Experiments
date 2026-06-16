# Project 2: Weight Initialization Experiments and Batch Normalization Analysis

## Overview

This project investigates the impact of different weight initialization strategies on the training dynamics of a neural network. The goal is to understand how initialization affects:

* Model convergence
* Final validation accuracy
* Gradient flow during training
* Dead neuron occurrence
* The effectiveness of Batch Normalization

The following initialization methods were compared:

1. Zero Initialization
2. Random Normal Initialization
3. Xavier (Glorot) Initialization
4. He Normal Initialization

Additionally, Batch Normalization was introduced to evaluate its effect on training stability and performance.

---

## Objectives

* Train the same neural network architecture using different initialization schemes.
* Compare validation accuracy and loss curves.
* Analyze gradient norms to study exploding and vanishing gradients.
* Perform dead neuron analysis on hidden layers.
* Evaluate the impact of Batch Normalization on training stability.

---

## Dataset

The experiments were conducted using the same dataset and architecture across all initialization methods to ensure a fair comparison.

---

## Network Architecture

The architecture remained unchanged throughout the experiments.

```
Input Layer
    ↓
Dense + ReLU
    ↓
Dropout
    ↓
Dense + ReLU
    ↓
Dropout
    ↓
Dense + ReLU
    ↓
Dropout
    ↓
Output Layer (Softmax)
```

For the Batch Normalization experiment:

```
Input Layer
    ↓
Dense
    ↓
Batch Normalization
    ↓
Dropout
    ↓
ReLU
    ↓
Dense
    ↓
Batch Normalization
    ↓
Dropout
    ↓
ReLU
    ↓
Dense
    ↓
Dropout
    ↓
Output Layer
```

---

# Results

## Validation Accuracy Comparison

| Initialization Method     | Validation Accuracy |
| ------------------------- | ------------------- |
| Zero Initialization       | ~10%                |
| Random Normal             | ~83%                |
| Xavier (Glorot)           | ~88%                |
| He Normal                 | ~88%                |
| Random Normal + BatchNorm | **88.67%**          |

### Observations

#### Zero Initialization

The model completely failed to learn.

* Validation accuracy remained around 10%.
* Equivalent to random guessing.
* All neurons learned identical weights due to symmetry.
* Gradients quickly collapsed to zero.

#### Random Normal Initialization

* Learned successfully.
* Achieved approximately 83% validation accuracy.
* Training was less stable compared to Xavier and He initialization.
* Gradient norms fluctuated significantly.

#### Xavier (Glorot) Initialization

* Achieved approximately 88% validation accuracy.
* Stable training behavior.
* Maintained healthy gradient flow.
* Minimal dead neurons.

#### He Normal Initialization

* Achieved approximately 88% validation accuracy.
* Particularly suitable for ReLU activations.
* Stable gradients throughout training.
* No dead neurons observed.

#### Random Normal + Batch Normalization

* Validation accuracy improved from 83% to **88.67%**.
* Performance became comparable to Xavier and He initialization.
* Training became significantly more stable.
* Gradient norms were smoother and less erratic.

---

# Gradient Norm Analysis

Gradient norm monitoring was performed to analyze the magnitude of gradients during training.

---

## Zero Initialization

### Observed Behavior

* Gradient norms immediately dropped to zero.
* No meaningful parameter updates occurred.
* Model failed to escape the symmetric state.

### Interpretation

All neurons received identical gradients and evolved identically, preventing effective learning.

---

## Random Normal Initialization

### Observed Behavior

* Gradient norms fluctuated aggressively.
* Training was relatively unstable.
* Higher variance in updates.

### Interpretation

Random initialization created uneven signal propagation across layers, leading to unstable gradient flow.

---

## Xavier Initialization

### Observed Behavior

* Stable gradient norms.
* Smooth training progression.

### Interpretation

Xavier initialization successfully preserved variance between layers, reducing gradient instability.

---

## He Normal Initialization

### Observed Behavior

* Consistently stable gradient norms.
* No signs of vanishing gradients.

### Interpretation

He initialization is specifically designed for ReLU networks and effectively maintains gradient flow.

---

## Random Normal + Batch Normalization

### Observed Behavior

* Much smoother gradient norm curves.
* Reduced fluctuations compared to Random Normal alone.
* Stable training throughout epochs.

### Interpretation

Batch Normalization regularized activations and improved gradient propagation, resulting in more reliable optimization.

---

# Dead Neuron Analysis

Dead neurons are neurons whose activations remain zero for all inputs, preventing them from contributing to learning.

---

## Zero Initialization

### Results

| Layer   | Dead Neurons |
| ------- | ------------ |
| dense   | 100.00%      |
| dense_1 | 100.00%      |
| dense_2 | 100.00%      |

### Interpretation

All neurons became dead.

The network was completely unable to learn due to symmetry and zero gradients.

---

## Glorot Initialization

### Results

| Layer   | Dead Neurons |
| ------- | ------------ |
| dense_4 | 0.00%        |
| dense_5 | 0.00%        |
| dense_6 | 0.00%        |

### Interpretation

Perfect neuron utilization.

No dead neurons were observed.

---

## He Normal Initialization

### Results

| Layer    | Dead Neurons |
| -------- | ------------ |
| dense_8  | 0.00%        |
| dense_9  | 0.00%        |
| dense_10 | 0.00%        |

### Interpretation

Excellent neuron utilization.

Confirms why He initialization is preferred for ReLU-based networks.

---

## Random Normal Initialization

### Results

| Layer    | Dead Neurons |
| -------- | ------------ |
| dense_12 | 0.39%        |
| dense_13 | 0.00%        |
| dense_14 | 1.56%        |

### Interpretation

Very few dead neurons were observed.

However, training instability was still present due to poor gradient flow.

---

## Xavier Initialization

### Results

| Layer    | Dead Neurons |
| -------- | ------------ |
| dense_16 | 0.00%        |
| dense_17 | 3.91%        |
| dense_18 | 4.69%        |

### Interpretation

A small number of neurons became inactive.

Despite this, overall network performance remained strong.

---

## Random Normal + Batch Normalization

### Results

| Layer    | Dead Neurons |
| -------- | ------------ |
| dense_20 | 1.56%        |
| dense_21 | 0.00%        |
| dense_22 | 0.00%        |

### Interpretation

Batch Normalization helped maintain healthy activations across the network and prevented widespread neuron death.

---

# Key Findings

### 1. Zero Initialization Fails Completely

* Accuracy remained near random guessing (~10%).
* Gradients vanished immediately.
* 100% dead neurons across all layers.
* Demonstrates the symmetry-breaking problem.

---

### 2. Xavier and He Initialization Perform Best

* Achieved approximately 88% validation accuracy.
* Stable gradient propagation.
* Almost no dead neurons.
* Reliable convergence.

---

### 3. Random Initialization is Less Stable

* Lower accuracy (~83%).
* More volatile gradient norms.
* Slightly higher dead neuron percentages.

---

### 4. Batch Normalization Significantly Improves Training

* Increased Random Normal accuracy from 83% to 88.67%.
* Smoothed gradient flow.
* Reduced training instability.
* Produced performance comparable to Xavier and He initialization.

---

# Conclusion

This experiment demonstrates that weight initialization has a major impact on neural network training. Zero initialization completely prevents learning due to symmetry and gradient collapse. Xavier and He initialization provide stable gradient propagation and strong performance, making them preferred choices for deep networks.

The addition of Batch Normalization substantially improved the performance of Random Normal initialization, increasing validation accuracy from approximately 83% to 88.67% while also stabilizing gradient flow. This highlights the importance of Batch Normalization as a technique for improving optimization and reducing sensitivity to initialization choices.

Overall, **He Initialization and Xavier Initialization emerged as the most reliable strategies**, while **Batch Normalization proved highly effective in stabilizing training and improving convergence**.
