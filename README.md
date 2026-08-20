# Autograd Engine

A tiny automatic differentiation engine written in Python.

It is inspired by the idea behind PyTorch autograd, but it is much smaller and only uses NumPy for the raw numerical operations.

The computational graph and backward pass are implemented here.

## Files

```text
autograd-engine/
|-- autograd.py
`-- README.md
```

## Requirements

Python 3.9+ and NumPy.

Install NumPy:

```powershell
py -m pip install numpy
```

## Run

```powershell
python autograd.py
```

The file contains a small neural network demo at the bottom.

It trains:

```text
2 inputs
   |
Linear
   |
ReLU
   |
Linear
   |
MSE
```

with the autograd engine.

## Basic example

```python
from autograd import Tensor

x = Tensor([2.0], requires_grad=True)
w = Tensor([3.0], requires_grad=True)

y = x * w + x
loss = y ** 2

loss.backward()

print(x.grad)
print(w.grad)
```

The operations build a dynamic graph during the forward pass.

Then:

```python
loss.backward()
```

walks through that graph in reverse topological order.

## Tensor

A Tensor stores a few things:

```text
data
grad
requires_grad
parents
backward function
```

`data` is a NumPy array.

`grad` starts as `None` and is filled during backpropagation.

## Implemented operations

Current operations include:

```text
+
-
*
/
power
matrix multiplication
sum
mean
exp
log
ReLU
sigmoid
tanh
softmax
reshape
transpose
```

There is also basic NumPy-style broadcasting for elementwise operations.

## Backpropagation

Every differentiable operation creates a new Tensor and stores a small local backward function.

For example:

```text
a ----\
       multiply ---> c
b ----/
```

If:

```text
c = a * b
```

then:

```text
dc/da = b
dc/db = a
```

The local backward function uses the gradient arriving at `c` and sends the correct gradient to both parents.

The whole graph is traversed backwards after a topological sort.

## Broadcasting

Broadcasting makes gradients slightly annoying.

For example:

```python
x = Tensor([[1, 2], [3, 4]], requires_grad=True)
b = Tensor([1, 2], requires_grad=True)

y = x + b
```

`b` is broadcast across multiple rows.

During backward the engine has to sum those repeated gradient contributions back into the original shape of `b`.

That is what `_unbroadcast()` does.

## Matrix multiplication

Matrix multiplication uses:

```python
a @ b
```

The gradients are:

```text
dA = dC @ B^T
dB = A^T @ dC
```

This implementation is mainly intended for the usual 2D neural network case.

NumPy supports more complicated batched matrix multiplication, but the backward code here is not trying to cover every strange case.

## Neural network helpers

There is a very small `Linear` class:

```python
layer = Linear(4, 8)
```

and a simple SGD optimizer:

```python
opt = SGD(parameters, lr=0.01)
```

Training looks like this:

```python
pred = model(x)
loss = mse_loss(pred, y)

opt.zero_grad()
loss.backward()
opt.step()
```

## Example training

The demo at the bottom of `autograd.py` trains a two-layer network.

A run should look roughly like:

```text
training tiny network
step   0  loss ...
step  50  loss ...
step 100  loss ...
...
```

The loss should generally go down.

## What NumPy is doing

NumPy is only being used for things like:

```text
array storage
matrix multiplication
exp
log
sum
reshape
```

It is not doing automatic differentiation.

There is no:

```text
torch.autograd
jax.grad
tensorflow.GradientTape
```

The gradients are calculated by this project.

## Limitations

This is intentionally a small engine.

Some missing things are:

- convolution
- slicing gradients
- indexing gradients
- max/min gradients
- cross entropy
- LayerNorm
- optimizer state like Adam
- GPU support
- graph visualisation
- in-place operation tracking
- mixed precision
- higher order derivatives
- proper modules/state dictionaries
- batched matmul edge cases

It also does not have the amount of shape checking that a real tensor library should have.

## Why this project exists

The useful part is not the small neural network API.

The useful part is understanding this path:

```text
forward operations
       |
       v
dynamic computational graph
       |
       v
scalar loss
       |
       v
backward()
       |
       v
chain rule
       |
       v
parameter gradients
       |
       v
optimizer step
```

A good next improvement would be either adding cross entropy and classification or comparing every gradient against PyTorch on random inputs.
