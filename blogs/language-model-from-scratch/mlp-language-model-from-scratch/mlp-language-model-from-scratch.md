# Language Model from Scratch - MLP - [Code](https://github.com/1themn/language-model-from-scratch)

## The idea

In the [previous part](blog.html?post=bm), where we took the bigram approach, we looked at a single previous character and tried predicting the next character using a lookup table of counts. These counts were then normalized into probabilities. We also tried learning similar probabilities using a neural network.

The problem, though, with this approach was that the generated names did not really make much sense.

**Probability-based bigram model:**

```text
sovalairile gat pary.
st.
igarky.
ca.
pangh.
```

**Neural network-based bigram model:**

```text
sovalairile g-xnixoy.
st.
igarky.
ca.
pangh.
```

And if we increase the previous context size, the size of our lookup table will also increase exponentially. For example, if we look at three characters instead of one, the size of the table goes from 30 × 30 to 30³ × 30. A lot of these combinations might have very small counts or might not even occur in our dataset.

So instead of moving forward with the count-based approach, I am going to train an MLP to predict the next character by looking at three previous characters.

## A neural probabilistic language model

This model follows a similar approach to [Bengio et al. (2003)](https://www.jmlr.org/papers/v3/bengio03a.html).

The paper is building a word-level language model instead of a character-level language model. Let's take one of the examples discussed in the paper, where we have a vocabulary of about 17,000 words and each word is represented by a 30-dimensional feature vector.

Initially, these vectors can be initialized randomly, and then through backpropagation and gradient descent, they can be tuned so that words that play similar roles might lie close to each other in the vector space.

Let's say the context size is three words and we are trying to predict the fourth word.

The model uses C as a shared lookup table of size (17000, 30). We can pluck out three rows using the indices of the three previous words. These three 30-dimensional vectors are concatenated to form a 90-dimensional vector, which is then passed through the neural network.

The size of the hidden layer is a hyperparameter, and the output layer is of size 17,000, to which we apply softmax. While training, the fourth word's index is used to pluck out the probability assigned to it by the network. We try to increase that probability by minimizing the negative log-likelihood.

This is pretty much the approach from the paper that I am going to use, without its optional direct connection from the embeddings to the output layer.

[Neural network architecture from the paper (Figure 1)](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)

## Building the dataset

I am going to use the same preprocessed city names and character vocabulary from our bigram model. The main thing that changes here is the context size, which is now three characters. So instead of looking at just one character, we look at three before predicting the fourth one.

```python
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

chars = sorted(list(set("".join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
```

Similar to bigram, the inputs are going to be the indices of these characters from our character-to-index dictionary.

To form X and Y, I start at the first character and add padding using our special token. As I move forward, the oldest character is removed from the context and the current character is added to it.

For example, let's take 'new york' (I use an underscore here to represent a space).

```text
 X      Y
...  -> n
..n  -> e
.ne  -> w
new  -> _
ew_  -> y
w_y  -> o
_yo  -> r
yor  -> k
ork  -> .
```

Now, what if we take 'newark'? We would again have 'new' in X, but this time we would have an 'a' in Y. So even after looking at three characters, we still have multiple possibilities for the next character. This is why we are interested in the probability of each of them.

```python
block_size = 3
X,Y = [],[]

for w in words:
    context = [0] * block_size
    for ch in w + '.':
        ix = stoi[ch]
        X.append(context)
        Y.append(ix)
        context = context[1:] + [ix]

X = torch.tensor(X)
Y = torch.tensor(Y)

X.shape, Y.shape
```

```text
(torch.Size([223156, 3]), torch.Size([223156]))
```

We have 223,156 examples, each with three previous characters as input and the index of the following character as output.

## Embedding the characters

In the whole dataset we have a vocabulary of 30 characters (the alphabet, space, apostrophe, hyphen and our special token).

We can form C with random numbers at first. I am going to use a two-dimensional embedding for each character, so the shape of C is going to be (30, 2).

```python
C = torch.randn((30,2))
```

The matrix is going to act like a common lookup table for all the characters. For each input in X, we can pluck out three rows from C using the indices of the three characters.

```python
emb = C[X]
emb.shape
```

```text
torch.Size([223156, 3, 2])
```

Note that C is also a parameter of the network, just like the weights and biases, and is going to be updated while training.

Now you might be wondering, didn't we just get rid of a lookup table? Well, earlier we would have needed a separate row for each combination of three characters. Here, whether we are looking at 'new', 'ew_' or 'w_y', we pluck out the same row from C for 'w'. So if we update the embedding of 'w' while training on one of these examples, we are also changing what the network sees for the other two.

As the paper shows, the embeddings of the characters in an input are concatenated and then passed through the neural network. So we need to convert each (3, 2) tensor into a vector of six elements.

I used the view function to do this without having to explicitly concatenate the embeddings or copy their data.

```python
emb.view(-1,6).shape
```

```text
torch.Size([223156, 6])
```

## Neural network

Initially, the neural network is going to have six inputs, 100 neurons in the hidden layer and 30 neurons in the output layer.

```text
Input (3 characters)
         |
Embedding (3 × 2)
         |
Input vector (6)
         |
Hidden layer (100)
         |
Output layer (30)
```

We can form all our parameter matrices and initialize them randomly.

```python
g = torch.Generator().manual_seed(89)

C = torch.randn((30,2), generator=g)
W1 = torch.randn((6,100), generator=g)
b1 = torch.randn(100, generator=g)
W2 = torch.randn((100,30), generator=g)
b2 = torch.randn(30, generator=g)

parameters = [C,W1,b1,W2,b2]
sum(p.nelement() for p in parameters)
```

```text
3790
```

We have a total of 3,790 parameters in our network, including C.

Now for the forward pass:

```python
emb = C[X]
h = torch.tanh(emb.view(-1,6) @ W1 + b1)
logits = h @ W2 + b2
logits.shape
```

```text
torch.Size([223156, 30])
```

I am using tanh as the activation function in the hidden layer. Without a nonlinear activation function, the two linear layers would essentially act like a single linear layer on the embeddings.

Applying softmax and calculating the loss from the logits could be done the same way as we did in bigram.

```python
counts = logits.exp()
prob = counts / counts.sum(1, keepdim=True)
loss = -prob[torch.arange(Y.shape[0]), Y].log().mean()
```

But instead, we are going to use the cross-entropy function in PyTorch, which does essentially the same thing in a more numerically stable way. We can directly pass the logits and the indices of the correct characters to it, without having to calculate the probabilities ourselves.

```python
loss = F.cross_entropy(logits, Y)
```

## Splitting the dataset

I am going to use an 80%/10%/10% split.

- 80% is the training set, used to train the parameters of the network.
- 10% is the validation set, used to evaluate different hyperparameters like the embedding size and hidden layer size.
- 10% is the testing set, used to test the final network on unseen data.

Instead of splitting X and Y directly, I split the city names first so that examples from the same name do not end up in different sets.

```python
import random

def build_dataset(words):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]

    X = torch.tensor(X, dtype=torch.long).reshape(-1, block_size)
    Y = torch.tensor(Y, dtype=torch.long)
    print(X.shape, Y.shape)
    return X, Y

shuffled_words = words.copy()
random.Random(42).shuffle(shuffled_words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))

Xtr, Ytr = build_dataset(shuffled_words[:n1])
Xdev, Ydev = build_dataset(shuffled_words[n1:n2])
Xte, Yte = build_dataset(shuffled_words[n2:])
```

```text
torch.Size([178468, 3]) torch.Size([178468])
torch.Size([22319, 3]) torch.Size([22319])
torch.Size([22369, 3]) torch.Size([22369])
```

## Training the model

Now putting all of this together in a loop. One good addition would be training the neural network on random minibatches. So instead of giving it the whole dataset during each iteration, we randomly select 32 examples and do the forward and backward passes on those.

```python
for p in parameters:
    p.requires_grad_(True)

for i in range(1000):
    # minibatch
    ix = torch.randint(0,Xtr.shape[0], (32,))

    # forward pass
    emb = C[Xtr[ix]]
    h = torch.tanh(emb.view(-1,6) @ W1 + b1)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, Ytr[ix])

    # backward pass
    for p in parameters:
        p.grad = None
    loss.backward()

    # update
    lr = 0.01
    with torch.no_grad():
        for p in parameters:
            p -= lr * p.grad
```

The model taking steps in slightly different directions based on these minibatches works quite well in minimizing the loss. Each step is also much cheaper than calculating the gradient over the whole dataset.

After training, I calculate the loss on the whole training and validation sets separately.

```python
emb = C[Xtr]
h = torch.tanh(emb.view(-1,6) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, Ytr)
loss
```

```text
tensor(2.5618, grad_fn=<NllLossBackward0>)
```

The validation loss was 2.5714, which is very close to the training loss. This tells me that there isn't much evidence of overfitting at this point, but there is still room for improvement.

## Finding a good learning rate

I initially made a linspace of 1,000 values between -3 and 0, and raised 10 to the power of each of those values.

```python
lre = torch.linspace(-3,0,1000)
lrs = 10**lre
```

This gives us learning rates between 0.001 and 1. I conducted an experiment where I gradually increased the learning rate using these values instead of a constant learning rate in the training loop. I stored the loss at each iteration and visualized it to see the trend.

![Learning rate vs loss](learning-rate-log.png)

I plotted the exponents on the x-axis, so -1 here corresponds to a learning rate of 10⁻¹, which is 0.1. The loss is already fairly low around this point and starts going back up as we get closer to a learning rate of 1. So I decided to go with 0.1.

Once the model stopped learning much, I reduced it to 0.01. This is called learning rate decay, where we let the model take smaller steps and see if there is still room for improvement.

## Increasing the capacity of the model

To increase the capacity of the model, I experimented with increasing the size of the hidden layer, but I did not see much improvement in the loss.

This might be because of the embedding size, which is only 2, and I don't want that to be our bottleneck. So I increased the embedding size to 10 and used 200 neurons in the hidden layer.

The input vector is now going to be of size 30, as we concatenate three 10-dimensional vectors.

```python
g = torch.Generator().manual_seed(89)

C = torch.randn((30,10), generator=g)
W1 = torch.randn((30,200), generator=g)
b1 = torch.randn(200, generator=g)
W2 = torch.randn((200,30), generator=g)
b2 = torch.randn(30, generator=g)

parameters = [C,W1,b1,W2,b2]
sum(p.nelement() for p in parameters)
```

```text
12530
```

We now have 12,530 parameters in our neural network. I also changed the number of iterations and used learning rate decay.

```python
for p in parameters:
    p.requires_grad_(True)

lossi = []
stepi = []

for i in range(200000):
    # minibatch
    ix = torch.randint(0,Xtr.shape[0], (32,))

    # forward pass
    emb = C[Xtr[ix]]
    h = torch.tanh(emb.view(-1,30) @ W1 + b1)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, Ytr[ix])

    # backward pass
    for p in parameters:
        p.grad = None
    loss.backward()

    # update
    lr = 0.1 if i < 100000 else 0.01
    with torch.no_grad():
        for p in parameters:
            p -= lr * p.grad

    stepi.append(i)
    lossi.append(loss.log10().item())

plt.plot(stepi, lossi)
```

![Training loss](mlp-training-loss.png)

The graph is a little noisy because we are calculating the loss on a different minibatch of 32 examples each time. Also, the loss plotted here is on a logarithmic scale.

After these changes, I got a loss of **1.9861** and **2.0486** on the whole training and validation sets, respectively. Which is a huge improvement from what we had initially.

The increase in embedding size might have helped remove a bottleneck, though I also changed the number of iterations, hidden layer size and learning rate, so I cannot say that the improvement came solely from the embeddings.

Our bigram model had a loss of around 2.57, but that was calculated on the whole original dataset, so for a fair comparison we would need to evaluate it on the same split.

## Visualizing the embeddings

One good thing about having a two-dimensional embedding is that we can visualize it directly. We now have a 10-dimensional embedding, so I plotted just the first two dimensions.

```python
plt.figure(figsize=(8,8))
plt.scatter(C[:,0].detach(), C[:,1].detach(), s=200)

for i in range(C.shape[0]):
    plt.text(C[i,0].item(), C[i,1].item(), itos[i],
             ha="center", va="center", color='white')

plt.grid('minor')
```

![Character embeddings](mlp-embeddings.png)

We can see some clustering forming. For example, some of the vowels are fairly close to each other here, and characters like q and our special token lie further away from many of the other characters.

The interesting thing here is that we didn't explicitly tell the model which characters are vowels. It learned these representations just by trying to predict the next character.

Although this is only a visualization of two of the ten dimensions, so we cannot see the entire relationship between the embeddings here.

## Sampling from the model

A quick sample from the model before I wrap up.

Similar to the bigram model, we start with our special token, but this time our context is going to contain three of them. Once we sample a character, we remove the oldest character in the context and add the newly sampled one. And we repeat this until the model samples our special token again.

```python
g = torch.Generator().manual_seed(2147483647 + 10)

with torch.no_grad():
    for _ in range(20):
        out = []
        context = [0] * block_size

        while True:
            emb = C[torch.tensor([context])]
            h = torch.tanh(emb.view(1, -1) @ W1 + b1)
            logits = h @ W2 + b2
            probs = F.softmax(logits, dim=1)

            ix = torch.multinomial(probs, num_samples=1, generator=g).item()
            context = context[1:] + [ix]
            out.append(ix)

            if ix == 0:
                break

        print(''.join(itos[i] for i in out))
```

```text
kelake.
south ridge.
riggs.
knights.
subroods farristbrook.
glesleyirooksville.
carton.
nor eston.
royge.
tutkaha.
olaono.
rochescadage.
duto.
lazae.
bauxer.
paat.
glansvilley.
bown.
destawood.
southmoss creenittidulah.
```

Holy moly, what an improvement!

Compare that to what we got from our bigram model:

```text
sovalairile gat pary.
st.
igarky.
ca.
pangh.
```

I am amazed by the improvement. Although some of the names still don't make much sense, and some might already exist in our dataset, we can see structures like 'south', 'ridge' and 'ville' appearing in the generated names.

There are many ways we could move forward. We could continue optimizing the network by experimenting with the embedding size, hidden layer size, context size, etc. Once we are happy with the results on the validation set, we can evaluate the model on the test set. I haven't recorded the test loss in this notebook yet.

For now, I think it's pretty interesting how much of an improvement we got by just looking at a few more previous characters and learning their embeddings.
