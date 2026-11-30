# Machine Learning Learning Resources

This study guide is intended for students with a computer networking background but little or no machine learning experience. Its goal is to provide the ML foundations needed to understand the project's Graph Neural Network (GNN) for network-wide load balancing.

The topics are organized in the recommended learning order.

## Primary resource

[Hands-On Machine Learning, 3rd edition — notebook repository](https://github.com/ageron/handson-ml3). The notebooks use Scikit-Learn, Keras and TensorFlow. Study the relevant concepts rather than learning TensorFlow as a prerequisite for this PyTorch project. Notebook assignments are selective; not every checklist item has a direct notebook match. The suggested focus areas are study guidance, not a complete audit of every notebook cell.

## 1. Mathematical Foundations

- [ ] Vectors, matrices, and tensors
- [ ] Derivatives and partial derivatives
- [ ] Gradients and the chain rule
- [ ] Objective functions and minimization
- [ ] Exponential and logarithmic functions

### Recommended notebooks

- [Linear algebra](https://github.com/ageron/handson-ml3/blob/main/math_linear_algebra.ipynb) — Vectors, matrices and matrix operations. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/math_linear_algebra.ipynb))
- [Differential calculus](https://github.com/ageron/handson-ml3/blob/main/math_differential_calculus.ipynb) — Derivatives, partial derivatives and chain rule. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/math_differential_calculus.ipynb))
- [NumPy tutorial](https://github.com/ageron/handson-ml3/blob/main/tools_numpy.ipynb) — Array shapes, indexing and broadcasting. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/tools_numpy.ipynb))

## 2. Machine Learning Fundamentals

- [ ] Features and feature engineering
- [ ] Feature normalization
- [ ] Model parameters vs. hyperparameters
- [ ] Supervised, unsupervised, and self-supervised learning
- [ ] Loss functions
- [ ] Training vs. inference
- [ ] Generalization
- [ ] Overfitting and underfitting

### Recommended notebooks

- [Chapter 1: ML landscape](https://github.com/ageron/handson-ml3/blob/main/01_the_machine_learning_landscape.ipynb) — Introductory ML concepts; use the accompanying chapter for conceptual background. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/01_the_machine_learning_landscape.ipynb))
- [Chapter 2: End-to-end ML project](https://github.com/ageron/handson-ml3/blob/main/02_end_to_end_machine_learning_project.ipynb) — Feature preparation, scaling, training and evaluation. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/02_end_to_end_machine_learning_project.ipynb))

**Coverage note:** The notebooks are practical companions; learning paradigms and generalization may need the accompanying book.

## 3. Artificial Neural Networks (ANNs)

- [ ] Artificial neurons
- [ ] Input, hidden, and output layers
- [ ] Weights and biases
- [ ] Fully connected layers
- [ ] Activation functions (especially ReLU)
- [ ] Multilayer Perceptrons (MLPs)
- [ ] Forward propagation
- [ ] Backpropagation
- [ ] Hidden representations and embeddings

### Recommended notebooks

- [Chapter 10: Neural networks](https://github.com/ageron/handson-ml3/blob/main/10_neural_nets_with_keras.ipynb) — Dense layers, ReLU, MLPs, forward predictions and training; use accompanying chapter for backpropagation theory. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/10_neural_nets_with_keras.ipynb))

## 4. Neural Network Optimization

- [ ] Gradient descent
- [ ] Stochastic and mini-batch gradient descent
- [ ] Adam optimizer
- [ ] Learning rate
- [ ] Batch size and epochs
- [ ] Automatic differentiation
- [ ] Gradient accumulation
- [ ] Gradient clipping

### Recommended notebooks

- [Chapter 4: Training linear models](https://github.com/ageron/handson-ml3/blob/main/04_training_linear_models.ipynb) — Batch, stochastic and mini-batch gradient descent; learning rates. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/04_training_linear_models.ipynb))
- [Gradient descent comparison](https://github.com/ageron/handson-ml3/blob/main/extra_gradient_descent_comparison.ipynb) — Visual comparison of optimization methods. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/extra_gradient_descent_comparison.ipynb))
- [Chapter 11: Training deep neural networks](https://github.com/ageron/handson-ml3/blob/main/11_training_deep_neural_networks.ipynb) — Focus on gradient clipping and Adam optimization. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/11_training_deep_neural_networks.ipynb))
- [Automatic differentiation](https://github.com/ageron/handson-ml3/blob/main/extra_autodiff.ipynb) — Differentiation techniques. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/extra_autodiff.ipynb))
- [Chapter 12: Custom training](https://github.com/ageron/handson-ml3/blob/main/12_custom_models_and_training_with_tensorflow.ipynb) — Focus on automatic differentiation and custom training loops. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/12_custom_models_and_training_with_tensorflow.ipynb))

**Coverage note:** Gradient accumulation as implemented in this project needs additional study.

## 5. Graph Neural Networks (GNNs)

- [ ] Graph representation of data
- [ ] Node features and embeddings
- [ ] Bipartite graphs
- [ ] Message Passing Neural Networks (MPNNs)
- [ ] Neighborhood aggregation (sum, mean, and weighted mean)
- [ ] Message-passing rounds
- [ ] Parameter sharing
- [ ] Residual connections
- [ ] Iterative refinement

### Recommended notebooks

No matching notebook.

**Coverage note:** No dedicated GNN notebook in this repository. All graph-specific topics above require a separate resource.

## 6. Specialized ML Techniques

- [ ] Logits
- [ ] Softmax function
- [ ] Grouped softmax
- [ ] Differentiable optimization
- [ ] LogSumExp and smooth maximum approximation
- [ ] Composite loss functions
- [ ] Constraint-aware predictions
- [ ] Penalty-based optimization
- [ ] Imitation of optimization solutions (optional in this project)

### Recommended notebooks

- [Chapter 4: Training linear models](https://github.com/ageron/handson-ml3/blob/main/04_training_linear_models.ipynb) — Focus on softmax regression and optimization. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/04_training_linear_models.ipynb))
- [Chapter 10: Neural networks](https://github.com/ageron/handson-ml3/blob/main/10_neural_nets_with_keras.ipynb) — Focus on softmax outputs. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/10_neural_nets_with_keras.ipynb))
- [Chapter 12: Custom models and training](https://github.com/ageron/handson-ml3/blob/main/12_custom_models_and_training_with_tensorflow.ipynb) — Focus on custom losses, constraints and differentiable training loops. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/12_custom_models_and_training_with_tensorflow.ipynb))

**Coverage note:** Grouped softmax, LogSumExp as a smooth maximum, routing-specific penalties and imitation of LP solutions require supplemental material or study of the project code.

## 7. Machine Learning Evaluation

- [ ] Training, validation, and test sets
- [ ] Data leakage
- [ ] Baseline comparisons
- [ ] Performance metrics
- [ ] Model checkpointing and selection
- [ ] Inference time
- [ ] Reproducibility
- [ ] Generalization to unseen data and graph structures

### Recommended notebooks

- [Chapter 2: End-to-end ML project](https://github.com/ageron/handson-ml3/blob/main/02_end_to_end_machine_learning_project.ipynb) — Data splitting, preprocessing, evaluation and model selection. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/02_end_to_end_machine_learning_project.ipynb))
- [Chapter 10: Neural networks](https://github.com/ageron/handson-ml3/blob/main/10_neural_nets_with_keras.ipynb) — Validation, checkpoints and early stopping. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/10_neural_nets_with_keras.ipynb))

**Coverage note:** Topology-aware data splitting, routing baselines and inference timing require project-specific study.

## 8. PyTorch Fundamentals

- [ ] Tensors and tensor dimensions
- [ ] Tensor indexing and broadcasting
- [ ] `nn.Module`, `nn.Linear`, and `nn.Sequential`
- [ ] Autograd
- [ ] `backward()` and `optimizer.step()`
- [ ] `index_add_()` and `scatter_reduce()`
- [ ] `torch.no_grad()` and `detach()`
- [ ] Model training and evaluation modes

### Recommended notebooks

- [NumPy tutorial (preparation only)](https://github.com/ageron/handson-ml3/blob/main/tools_numpy.ipynb) — Array operations transferable to PyTorch. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/tools_numpy.ipynb))
- [Chapter 12: TensorFlow (conceptual comparison only)](https://github.com/ageron/handson-ml3/blob/main/12_custom_models_and_training_with_tensorflow.ipynb) — Tensor operations, automatic differentiation and custom training loops; not PyTorch APIs. ([Colab](https://colab.research.google.com/github/ageron/handson-ml3/blob/main/12_custom_models_and_training_with_tensorflow.ipynb))

**Coverage note:** No PyTorch tutorial in this repository. The PyTorch APIs above require a separate resource.

## Learning Priorities

If study time is limited, prioritize MLPs, backpropagation, gradient descent, loss functions, softmax, and GNN message passing.
