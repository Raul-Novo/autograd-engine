import numpy as np


def _array(x):
    if isinstance(x, np.ndarray):
        return x.astype(np.float32, copy=False)
    return np.array(x, dtype=np.float32)


def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    for i, size in enumerate(shape):
        if size == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)

    return grad


class Tensor:
    def __init__(self, data, requires_grad=False, _parents=(), _op=""):
        self.data = _array(data)
        self.requires_grad = requires_grad
        self.grad = None

        self._parents = set(_parents)
        self._op = _op
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    def __repr__(self):
        return f"Tensor(data={self.data}, grad={self.grad})"

    def zero_grad(self):
        self.grad = None

    def detach(self):
        return Tensor(self.data.copy())

    def backward(self, grad=None):
        if not self.requires_grad:
            return

        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be given for non-scalar tensors")
            grad = np.ones_like(self.data)
        else:
            grad = _array(grad)

        topo = []
        seen = set()

        def build(node):
            if id(node) in seen:
                return
            seen.add(id(node))

            for p in node._parents:
                build(p)

            topo.append(node)

        build(self)

        self.grad = grad

        for node in reversed(topo):
            node._backward()

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        req = self.requires_grad or other.requires_grad
        out = Tensor(self.data + other.data, req, (self, other), "+")

        def backward():
            if out.grad is None:
                return

            if self.requires_grad:
                g = _unbroadcast(out.grad, self.data.shape)
                self.grad = g if self.grad is None else self.grad + g

            if other.requires_grad:
                g = _unbroadcast(out.grad, other.data.shape)
                other.grad = g if other.grad is None else other.grad + g

        out._backward = backward
        return out

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        out = Tensor(-self.data, self.requires_grad, (self,), "neg")

        def backward():
            if self.requires_grad and out.grad is not None:
                g = -out.grad
                self.grad = g if self.grad is None else self.grad + g

        out._backward = backward
        return out

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        req = self.requires_grad or other.requires_grad
        out = Tensor(self.data * other.data, req, (self, other), "*")

        def backward():
            if out.grad is None:
                return

            if self.requires_grad:
                g = _unbroadcast(out.grad * other.data, self.data.shape)
                self.grad = g if self.grad is None else self.grad + g

            if other.requires_grad:
                g = _unbroadcast(out.grad * self.data, other.data.shape)
                other.grad = g if other.grad is None else other.grad + g

        out._backward = backward
        return out

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return Tensor(other) / self

    def __pow__(self, power):
        if isinstance(power, Tensor):
            raise TypeError("Tensor powers are not implemented")

        out = Tensor(self.data ** power, self.requires_grad, (self,), f"**{power}")

        def backward():
            if self.requires_grad and out.grad is not None:
                g = out.grad * power * (self.data ** (power - 1))
                self.grad = g if self.grad is None else self.grad + g

        out._backward = backward
        return out

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        req = self.requires_grad or other.requires_grad
        out = Tensor(self.data @ other.data, req, (self, other), "@")

        def backward():
            if out.grad is None:
                return

            if self.requires_grad:
                g = out.grad @ np.swapaxes(other.data, -1, -2)
                self.grad = g if self.grad is None else self.grad + g

            if other.requires_grad:
                g = np.swapaxes(self.data, -1, -2) @ out.grad
                other.grad = g if other.grad is None else other.grad + g

        out._backward = backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            self.requires_grad,
            (self,),
            "sum",
        )

        def backward():
            if not self.requires_grad or out.grad is None:
                return

            g = out.grad

            if axis is None:
                g = np.broadcast_to(g, self.data.shape)
            else:
                axes = axis if isinstance(axis, tuple) else (axis,)
                axes = tuple(a if a >= 0 else a + self.data.ndim for a in axes)

                if not keepdims:
                    for a in sorted(axes):
                        g = np.expand_dims(g, axis=a)

                g = np.broadcast_to(g, self.data.shape)

            self.grad = g if self.grad is None else self.grad + g

        out._backward = backward
        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            n = self.data.size
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            n = 1
            for a in axes:
                n *= self.data.shape[a]

        return self.sum(axis=axis, keepdims=keepdims) / n

    def exp(self):
        data = np.exp(self.data)
        out = Tensor(data, self.requires_grad, (self,), "exp")

        def backward():
            if self.requires_grad and out.grad is not None:
                g = out.grad * data
                self.grad = g if self.grad is None else self.grad + g

        out._backward = backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), self.requires_grad, (self,), "log")

        def backward():
            if self.requires_grad and out.grad is not None:
                g = out.grad / self.data
                self.grad = g if self.grad is None else self.grad + g

        out._backward = backward
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0), self.requires_grad, (self,), "relu")

        def backward():
            if self.requires_grad and out.grad is not None:
                g = out.grad * (self.data > 0)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = backward
        return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), self.requires_grad, (self,), "reshape")

        def backward():
            if self.requires_grad and out.grad is not None:
                g = out.grad.reshape(self.data.shape)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = backward
        return out

    def transpose(self, *axes):
        if not axes:
            axes = tuple(reversed(range(self.data.ndim)))

        out = Tensor(self.data.transpose(*axes), self.requires_grad, (self,), "transpose")

        def backward():
            if self.requires_grad and out.grad is not None:
                inverse = np.argsort(axes)
                g = out.grad.transpose(*inverse)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = backward
        return out

    @property
    def T(self):
        return self.transpose()

    def sigmoid(self):
        return 1 / (1 + (-self).exp())

    def tanh(self):
        e2x = (self * 2).exp()
        return (e2x - 1) / (e2x + 1)

    def softmax(self, axis=-1):
        m = self.data.max(axis=axis, keepdims=True)
        shifted = self + Tensor(-m)
        ex = shifted.exp()
        return ex / ex.sum(axis=axis, keepdims=True)


class Linear:
    def __init__(self, in_features, out_features):
        scale = np.sqrt(2.0 / in_features)
        self.weight = Tensor(
            np.random.randn(in_features, out_features).astype(np.float32) * scale,
            requires_grad=True,
        )
        self.bias = Tensor(np.zeros((1, out_features), dtype=np.float32), requires_grad=True)

    def __call__(self, x):
        return x @ self.weight + self.bias

    def parameters(self):
        return [self.weight, self.bias]


class SGD:
    def __init__(self, parameters, lr=0.01):
        self.parameters = list(parameters)
        self.lr = lr

    def zero_grad(self):
        for p in self.parameters:
            p.zero_grad()

    def step(self):
        for p in self.parameters:
            if p.grad is not None:
                p.data -= self.lr * p.grad


def mse_loss(pred, target):
    target = target if isinstance(target, Tensor) else Tensor(target)
    return ((pred - target) ** 2).mean()


def demo():
    np.random.seed(4)

    x = Tensor([
        [-2.0, -1.0],
        [-1.0,  1.0],
        [ 1.0, -1.0],
        [ 2.0,  1.0],
    ])

    y = Tensor([
        [-3.0],
        [ 1.0],
        [-1.0],
        [ 3.0],
    ])

    l1 = Linear(2, 8)
    l2 = Linear(8, 1)

    params = l1.parameters() + l2.parameters()
    opt = SGD(params, lr=0.03)

    print("training tiny network")

    for step in range(401):
        pred = l2(l1(x).relu())
        loss = mse_loss(pred, y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 50 == 0:
            print(f"step {step:3d}  loss {float(loss.data):.6f}")

    print()
    print("predictions:")
    print(l2(l1(x).relu()).data)


if __name__ == "__main__":
    demo()
