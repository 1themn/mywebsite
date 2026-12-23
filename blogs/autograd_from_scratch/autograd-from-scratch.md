# Autograd from Scratch - [Code](https://github.com/1themn/mngrad)

## The idea

In the language model, once we calculated the loss, we did something like

```python
W.grad = None
loss.backward()
W.data += -0.1*W.grad
```

Now, we have tons of weights in `W`, and all we have is one number for the loss. How do we know how much to change each of those weights by?

Let's take a much simpler function.

```python
import math
import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return x**2 + 4*x + 2

f(4)
```

```text
34
```

Let's take a bunch of values for `x` and plot the corresponding values of `y`.

```python
xs = np.arange(-5,5,.25)
ys = f(xs)
plt.plot(xs,ys)
plt.show()
```

![Plot of x squared plus 4x plus 2, with its minimum at x = -2](mngrad-quadratic.png)

Let's say we are at `x = -2.5`. If we wanted to decrease the value of `y`, we could look at the graph and tell that we should increase `x` a little bit. Now, how do we determine that without looking at the graph?

We could increase `x` by a very small number `h` and see how much `y` changes by.

```python
h=0.000001
x= -2.5
(f(x+h)-f(x))/h
```

```text
-0.9999990000508774
```

So the slope is approximately **-1**. We could've also taken the derivative of the function, which is $2x + 4$, and plugged in $-2.5$ to get the same thing.

Now let's do the same thing with a function of more than one variable.

```python
h=0.00001

a=2
b=3
c=-4
d1= a*b+c
c+=h
d2= a*b+c

print(d1)
print(d2)
print("slope",(d2-d1)/h)
```

```text
2
2.00001
slope 1.0000000000065512
```

Here, I only changed `c` and kept `a` and `b` the same. Whatever we add to `c` gets added to `d`, so the slope is 1. If we added `h` to `a` instead, we'd be adding `h*b` to `d`, so the slope would be 3. Similarly, for `b`, it would be 2.

We could do this for every single weight in the neural net, but we'd have to calculate the loss all over again for each one of those weights.

## Keeping track of the operations

Let's take the same expression and break it down into two operations.

```python
e = a*b
d = e+c
```

If all I gave you was `d = 2`, you'd have no idea how I got the 2. So along with the value of `d`, I also want to keep track of `e` and `c` and the fact that I added the two. Similarly, `e` would keep track of `a` and `b` and the multiplication.

I use Graphviz to visualize this. Starting at `d`, we go through all the previous values in `_prev` and get a set of nodes and edges.

```python
from graphviz import Digraph

def trace(root):
    nodes, edges = set(), set()

    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)

    build(root)
    return nodes, edges

def draw_dot(root):
    dot = Digraph(format='svg')
    nodes, edges = trace(root)
    for n in nodes:
        uid = str(id(n))
        label = "{%s | data %.4f | grad : %s}" % (n.label, n.data, n.grad)
        dot.node(uid, label=label, shape='record')
        if n._op:
            dot.node(uid + n._op, label=n._op)
            dot.edge(uid + n._op, uid)
    for n1, n2 in edges:
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)
    return dot
```

## Value

Now, instead of storing `a`, `b` and `c` as regular Python numbers, I create a class called `Value`. `data` is the actual number and `grad` is going to tell us how sensitive the final output is to a change in that number.

```python
class Value:
    def __init__(self, data, _children=(), _op='', label = ''):
        self.data = data
        self._prev = set(_children)
        self._backward = lambda : None
        self._op = _op
        self.grad = 0
        self.label = label

    def __repr__(self):
        return f"Value (Data={self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += 1 * out.grad
            other.grad += 1 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self+other
    def __neg__(self):
        return self*-1
    def __sub__(self, other):
        return self+(-other)


    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data*other.data,(self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/flt values for now"
        out = Value(self.data ** other, (self,), '**')
        def _backward():
            self.grad += other*self.data**(other -1)*out.grad
        out._backward = _backward
        return out
    def __rmul__(self,other):
        return self*other

    def __truediv__(self, other):
        return self*other**-1

    def tanh(self):
        x = self.data
        t = (math.exp(2*x)-1)/(math.exp(2*x)+1)
        out = Value(t, (self, ), 'tanh')
        def _backward():
            self.grad += (1- t**2) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        x = self.data
        out = Value(math.exp(x), (self, ), 'exp')
        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        self.grad=1

        for node in reversed(topo):
            node._backward()
```

Let's look at the addition part of it. In `d = e+c`, the derivative of `d` with respect to `e` is 1 and the derivative of `d` with respect to `c` is also 1. So both of them get the gradient of `d` multiplied by 1.

Now, for `e = a*b`, we know how much `e` changes with respect to `a`, but what we actually want to know is how much **d** changes with respect to `a`.

Using the chain rule,

$$
\frac{\partial d}{\partial a} =
\frac{\partial d}{\partial e}
\frac{\partial e}{\partial a} = 1 \times 3 = 3
$$

This is what we are doing in `__mul__` when we do `self.grad += other.data * out.grad`.

Why are we adding to the gradient? Let's say we did `a*a`. In this case, both `self` and `other` are the same `a`. If `a = 2`, we get a 2 from the first one and another 2 from the second one, giving us 4, which is exactly what we'd expect from the derivative of $a^2$.

## Backpropagation

Let's try subtracting two numbers.

```python
a = Value(2.0)
b = Value(3)
c = a-b
c.grad=1
c._backward()
b.grad
```

```text
0
```

We'd expect this to be **-1**. If you look at how I implemented subtraction, `a-b` is actually `a + (b * -1)`. So far, all we've done by calling `c._backward()` is backpropagate through the addition. The gradient of `b * -1` is 1, and we still have to go through the multiplication to get to `b`.

This is where `backward()` comes in. We first put the values in topological order so that every value comes after the ones used to calculate it. We then go through that list in reverse and call `_backward()` on each one of them. We start off with a gradient of 1 as the derivative of the output with respect to itself is 1.

## A single neuron

Let's take two inputs, multiply each one by its corresponding weight, add them up and add a bias to it. We then pass the result through a tanh activation function.

```python
x1 = Value(2, label='x1')
x2 = Value(0, label='x2')
w1 = Value(-3, label='w1')
w2 = Value(1, label='w2')
x1w1 = x1*w1; x1w1.label='x1w1'
x2w2 = x2*w2; x2w2.label='x2w2'
b = Value(6.8813735870195432, label='b')
x1w1x2w2 = x1w1+x2w2; x1w1x2w2.label='x1w1+x2w2'

n = x1w1x2w2 + b; n.label='n'
o = n.tanh(); o.label='o'
draw_dot(o)
```

![The two weighted inputs add up to -6. Adding the bias gives 0.8814 and tanh gives 0.7071.](mngrad-neuron.svg)

All the gradients are 0 as we haven't done the backward pass yet.

Now, in `tanh()`, I explicitly told it that the derivative is $1-\tanh^2(n)$. What if we didn't know the derivative of tanh? We already know how to add, subtract, multiply, divide and exponentiate, so we could just write it out.

$$
\tanh(n) = \frac{e^{2n}-1}{e^{2n}+1}
$$

```python
e1 = (2*n).exp()
o = (e1-1)/(e1+1)
o.label = 'o'
o.backward()
draw_dot(o)
```

![Gradients flowing back through both occurrences of e1 to the inputs and weights](mngrad-backward.svg)

Here, `e1` is being used twice, once in the numerator and once in the denominator. So we have to accumulate both gradients before going back through `exp()`.

We get a gradient of approximately **0.5** at `n`. We could've also just done $1 - 0.7071^2$ and gotten pretty much the same thing.

```python
print(o.data)
for v in [x1, w1, x2, w2]:
    print(v.label, ':', round(v.grad, 4))
```

```text
0.7071067811865477
x1 : -1.5
w1 : 1.0
x2 : 0.5
w2 : 0.0
```

## Comparing the gradients

Let's do the exact same thing in PyTorch.

```python
import torch
import random

x1 = torch.tensor([2]).double(); x1.requires_grad = True
w1 = torch.tensor([-3]).double(); w1.requires_grad = True
x2 = torch.tensor([0]).double(); x2.requires_grad = True
w2 = torch.tensor([1]).double(); w2.requires_grad = True
b = torch.tensor([6.8813735870195432]).double(); b.requires_grad = True
n = x1*w1 + x2*w2 + b
o = torch.tanh(n)
print(o.data.item())
o.backward()

print("x1 :", x1.grad.item())
print("w1 :", w1.grad.item())
print("x2 :", x2.grad.item())
print("w2 :", w2.grad.item())
```

```text
0.7071066904050358
x1 : -1.5000003851533106
w1 : 1.0000002567688737
x2 : 0.5000001283844369
w2 : 0.0
```

There's very little difference in the two. Here, the bias gets rounded when we create the tensor, before we call `.double()` on it.

What's interesting is that the gradient of `w2` is 0. We could change `w2` to pretty much anything and it wouldn't make a difference to the output as we are multiplying it by `x2`, which is 0. Changing `x2`, on the other hand, would make a difference as `w2` is 1.

## Neural network

Now, we don't want to manually define `x1w1`, `x2w2` and so on for every single neuron. So given the number of inputs, I randomly initialize a weight for each input and a bias for the neuron.

```python
class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))

    def __call__(self, x):
        act = sum((wi*xi for wi,xi in zip(self.w,x)), self.b)
        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]
```

A layer is just a bunch of these neurons taking in the same inputs. We could then take the outputs of one layer and use them as the inputs to the next one, giving us a multilayer perceptron.

```python
class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs)==1 else outs

    def parameters(self):
        params = []
        for x in self.neurons:
            ps=x.parameters()
            params.extend(ps)
        return params


class MLP:
    def __init__(self, nin, nouts):
        sz = [nin]+nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []
        for x in self.layers:
            ps=x.parameters()
            params.extend(ps)
        return params
```

```python
n = MLP(3,[4,4,1])
```

Here, we have 3 inputs, two hidden layers of 4 neurons each and a single output neuron. The first layer has 4 neurons with 3 weights and a bias each, giving us 16 parameters. Similarly, the second layer has 20 and the last one has 5.

```python
len(n.parameters())
```

```text
41
```

Let's take 4 examples and the corresponding outputs we'd like the neural net to predict.

```python
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]
ys=[1.0,-1.0,-1.0,1.0]
```

## Training the neural network

Let's say for the first example we predicted -1 when we actually wanted a 1. The squared difference between the two would be 4. If we predicted 0.9 instead, it would only be 0.01. We could add up these squared differences for all 4 examples and try to minimize that sum.

```python
for k in range(1000):
    # forward
    ypred = [n(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

    # backward
    for p in n.parameters():
        p.grad = 0.0
    loss.backward()

    # tuning

    for p in n.parameters():
        p.data += -0.01*p.grad

    print(k, loss.data)
```

```text
0 1.072572418164965
1 0.9621705072268603
2 0.87016451225267
...
997 0.0035242653451029336
998 0.0035205061470759973
999 0.0035167547923392766
```

Here, we are using the same 41 parameters for all 4 examples, so we actually want the gradients from all 4 examples to add up. What we don't want is to keep adding the gradients from the previous iteration, which is why I set them to 0 before calling `loss.backward()`.

My loss went down from **1.073** to **0.0035**. Since we randomly initialized the weights and biases, these numbers are going to vary.

Now let's compare the predictions.

**Neural network predictions:**

```python
[round(y.data, 4) for y in ypred]
```

```text
[0.9701, -0.9766, -0.9635, 0.9727]
```

**Original outputs:**

```text
[1.0, -1.0, -1.0, 1.0]
```

Pretty close, although these are the same 4 examples we trained on.

## Visualizing gradient descent

Going back to the very first graph, we could tell which way to move `x` to decrease `y`. Now we have 41 different weights and biases we could change to decrease the loss.

I built a small visualizer where we could pick any two of those parameters and plot the loss by varying the two and keeping the rest of them fixed.

```python
from visualization.frontend import launch

launch(
    model_factory=lambda: MLP(3, [4, 4, 1]),
    xs=xs,
    ys=ys
)
```

This starts off with a new set of randomly initialized weights. Try picking two weights going into the output neuron and taking a single step. If the gradient of one of them is negative, you'll see that weight increase, just like we wanted to increase `x` when we were at -2.5.

The only difference is that here, with a single call to `loss.backward()`, we figured out which way to move all 41 of them.
