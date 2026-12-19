# Language Model from Scratch - [Code](https://github.com/1themn/language-model-from-scratch)

![hero](lm.png)

## The idea

The idea behind this character-level generative model is that sequences of characters in a word like

```
C h i c a g o
```

tell us something about which characters are likely to follow one another. This means that 'C' is the first character in the sequence, followed by 'h', and so on. Let's take 'Boston' and 'Houston', and we can see the 'ton' part of the sequence tells us that 't' is followed by 'o', which is followed by 'n', and that the word is likely to end at the letter 'n'.

There are about 31K words in the original dataset, so we have tons of such structures to model. Before using them, I convert the words to lowercase, remove periods and commas, normalize accented letters, exclude names containing numbers, and remove duplicates. I keep spaces, hyphens and apostrophes.

```python
import unicodedata

words = open('uscities.txt', encoding='utf-8').read().splitlines()

cleaned = []

for word in words:
    word = word.lower().strip()

    if any(c.isdigit() for c in word):
        continue

    word = unicodedata.normalize('NFKD', word)
    word = word.encode('ascii', 'ignore').decode('ascii')

    word = word.replace('.', '').replace(',', '')

    cleaned.append(word)

# Remove duplicates while preserving order
words = list(dict.fromkeys(cleaned))
```

```python
len(words)
```

```text
20920
```

## Bigram

We take pairs of characters in a word to determine what character is likely to follow the previous character: `[previous, current]`.

For example:

```
c h i c a g o
  h i c a g o

(c,h) (h,i) (i,c) (c,a) (a,g) (g,o)
```

Now we introduce a start and end token that's going to tell us the start of the word and the end of the word.

```
<S>  c  h  i  c  a  g  o  <E>

(<S>, c), (c, h), (h, i), (i, c),
(c, a), (a, g), (g, o), (o, <E>)
```

We can count how many times these pairs occur in the dataset and basically play around with probabilities.

```python
b = {}
for w in words[:]:
    chs = ['<S>'] + list(w) + ['<E>']
    for ch1, ch2 in zip(chs,chs[1:]):
        biagram = (ch1, ch2)
        b[biagram] = b.get(biagram, 0)+1
        print(ch1,ch2)
```

One of the largest occurring pairs is `('e', '<E>')`, which occurs 4,129 times. All these words end with 'e', and another piece of useful information would be the starting letter. The starting pair `('<S>', 's')` occurs 2,054 times. Another important combination would be `('l', 'l')` and `('o', 'n')`, which occur 3,623 and 3,132 times respectively. This tells us that 'l' and 'n' are common characters to follow 'l' and 'o', respectively.

The occurrence of these pairs could be visualized using Matplotlib.

We can also store these counts in a PyTorch tensor where the row represents the first character and the column represents the second character.

We could use another special token instead of `<S>` and `<E>`, which represents both of these tokens. I used `.`, which is no longer in our vocabulary after preprocessing.

Now the grid looks like this (a simplified representation):

| Previous / Current | . | a | b | c | ... | x | y | z |
|---|---|---|---|---|---|---|---|---|
| . | .. | .a | .b | .c | ... | .x | .y | .z |
| a | a. | aa | ab | ac | ... | ax | ay | az |
| b | b. | ba | bb | bc | ... | bx | by | bz |
| c | c. | ca | cb | cc | ... | cx | cy | cz |
| ... | ... | ... | ... | ... | ... | ... | ... | ... |
| z | z. | za | zb | zc | ... | zx | zy | zz |

We got rid of some redundant space by using a single token to represent both the start and end of a word. Each cell in the grid stores the occurrence count of that bigram pair.

```python
import torch
```

```python
chars = sorted(list(set("".join(words))))
N = torch.zeros(len(chars)+1,len(chars)+1, dtype=torch.int32)
```

```python
stoi={s:i+1 for i,s in enumerate(chars)}
stoi['.']=0
```

```python
itos = {i:s for s,i in stoi.items()}
```

```python
for w in words[:]:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs,chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1,ix2]+=1
```

There are 29 unique characters in the preprocessed dataset, including spaces, hyphens and apostrophes. With our special token, we have a vocabulary of 30 characters and a 30 × 30 count matrix.

```python
import matplotlib.pyplot as plt

```

```python
plt.figure(figsize=(30,30))
plt.imshow(N, cmap='Blues') 
for i in range(30):
    for j in range(30):
        chstr = itos[i] + itos[j]
        plt.text(j, i, chstr, ha="center", va="bottom", color='gray') 
        plt.text(j, i, N[i, j].item(), ha="center", va="top", color='gray')
plt.axis ('off');
```

![Bigram count matrix generated from the notebook](bigram-counts.png)

## Sampling from the model

By looking at the previous character, we can calculate the probabilities of the next character and sample that from the model. Now the current character is going to be our previous character for the next character. When the model samples our special token (i.e. `.`), we stop. That would give us our generated sequence.

Initially, we could start with `.`, whose index is 0, and we are going to look at the first row, which gives us the occurrence counts of all the starting characters.

$$
P = \frac{\text{individual count}}{\text{sum of counts in the row}}
$$

Now we have a vector of the probabilities of the first row of the tensor. We sample one character from the first row using PyTorch's `multinomial` function and a seeded random generator.

```python
p = N[0].float()
p = p/p.sum()
p.shape
```

```python
g = torch.Generator().manual_seed(89)
ix = torch.multinomial(p, num_samples=1,replacement=True, generator=g).item()
itos[ix]
```

```text
'd'
```

For example, if the model samples 'd' as the first letter:

```
. → d
    d → ?
```

Now we could look at where 'd' is followed by the rest of the vocabulary. We repeat the same process again, but now instead of `.`, we use 'd' as the previous character, and we could calculate the probabilities of all the pairs occurring again and sample the next character.

Again, we keep doing this until the model samples `.` as the next character. That would tell us that the sequence is complete.

Another way of doing this efficiently would be if we had a probability matrix/tensor with all the probabilities calculated. We can use that and eliminate the part where we keep calculating the probabilities. We now directly sample the index from the corresponding row of the probability matrix and map the index back to a character.

```python
P = (N+1).float()
P /= P.sum(1, keepdim=True)
print(P.sum(dim=1))
P
```

Here, I also add 1 to every count before calculating the probabilities. This is called add-one smoothing, and it prevents any bigram from having a probability of zero.

After forming the probability matrix, we can redo the same process using loops.

Just to get more words, I put the character sampling loop inside another loop. I looped over the character sampling loop five times, and I got these words:

```python
g = torch.Generator().manual_seed(89)
for i in range(5):
    out = []
    ix =0
    while True:
        p = P[ix]
        ix = torch.multinomial(p, num_samples=1,replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix==0:
            break
    print(''.join(out))
```

```text
sovalairile gat pary.
st.
igarky.
ca.
pangh.
```

The first sequence I got was `sovalairile gat pary`. We started with `.`, and the program came to an end when the next `.` showed up.

My first impression of the "generated" words would be: what a terrible model! It's mainly because we are sampling from probabilities that only depend on the previous character. There are no weights to learn more complex relationships between these characters. I will implement more complex models for that in the project later.

## Evaluating the model

So far, all we dealt with were probabilities, and now we can move to an actual neural net (linear). Before we do that, we need some kind of metric to compare our probability-based model to the linear neural network. We want our neural network to produce a similar probability matrix for it to be as good as our probability-based model.

To measure how likely it is for our model to generate the US city names in the dataset, we can calculate the likelihood of that happening.

Let's take `chicago`.

The probability of this word being generated can be calculated by multiplying the conditional probabilities of its characters:

$$
\begin{aligned}
P(\text{chicago}) ={}& P(c\mid.) P(h\mid c) P(i\mid h)\\
&\cdot P(c\mid i) P(a\mid c) P(g\mid a)\\
&\cdot P(o\mid g) P(.\mid o)
\end{aligned}
$$

The likelihood of the word 'chicago' is going to be very small, so we take the log-likelihood of it and then negate it.

For probabilities between 0 and 1, the log is non-positive. Taking the negative log gives us a non-negative number, which gets increasingly higher as the probability approaches zero.

That is why we take the negative log-likelihood (NLL) of the characters. As we can see, we have a very large number, as it's an accumulated negative log-likelihood.

$$
-\log P(\text{chicago})
= -\sum_{(a,b)\in\text{bigrams of chicago}}\log P(b\mid a)
$$
![hero](log.png)

We do the same thing for every word in the dataset and add their log-likelihoods together.

```python
log_likelihood =0

n=0
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs,chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        proba = P[ix1,ix2]
        logproba = torch.log(proba)
        log_likelihood += logproba
        n+=1

    
print(f"{log_likelihood=}")
nll = -log_likelihood
print(f'{nll=}')
print(nll/n)
```

```text
log_likelihood=tensor(-572723.9375)
nll=tensor(572723.9375)
tensor(2.5665)
```

The number I have is 572,723.9375. So I would just take the mean over all the bigrams, and we will get a much better number to deal with: **2.57**.

$$
\text{Mean NLL} = \frac{572723.9375}{223156} \approx 2.5665
$$

We could treat this number as the baseline loss and try to match it while training the neural net.

## Neural network

For a neural network, we need an input and an output. These are going to be tensors, and the input is going to have all the previous characters stored in the bigram pairs, and `ys` is going to have the corresponding next characters.

Let's take the first word ('new york') and split its bigrams into `xs` and `ys`.

```python
xs, ys = [],[]
for w in words[:1]:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs,chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)
        print(f"{ch1}{ch2}")

xs = torch.tensor(xs)
ys = torch.tensor(ys)
```

```text
xs = tensor([ 0, 17,  8, 26,  1, 28, 18, 21, 14])
ys = tensor([17,  8, 26,  1, 28, 18, 21, 14,  0])
```

Essentially, what we are trying to do is calculate the probabilities, but `xs` here is a vector with nine elements. In order to get the desired matrix size, we can treat the inputs as categories and one-hot encode them to a 9 × 30 matrix, where 30 is how many characters we have in our vocabulary.

```python
import torch.nn.functional as F
xenc = F.one_hot(xs,num_classes=30).float()
```

![One-hot encoded input for New York](one-hot.png)

Initially, the matrix multiplication is going to look like this:

```
xenc @ W → logits → softmax → probabilities

(9 × 30) @ (30 × 30) → (9 × 30)
```

Initially, the weight matrix is going to be initialized randomly. We can use `torch.randn`, which gives us random floating-point numbers sampled from a standard normal distribution.

```python
import torch.nn.functional as F
g = torch.Generator().manual_seed(89)
W = torch.randn((30,30), generator=g, requires_grad=True)

# forward pass
xenc = F.one_hot(xs,num_classes=30).float()
logits = xenc @ W
counts = logits.exp()
probs = counts/counts.sum(1,keepdim=True)
```

The softmax function is:

$$
\operatorname{softmax}(z_i)=\frac{e^{z_i}}{\sum_{j=1}^{K}e^{z_j}}
$$

![hero](softmax.png)

From the probability matrix, we could calculate the mean negative log-likelihood and try to match our original negative log-likelihood, which was based on the actual occurrence counts.

```python
loss = -probs[torch.arange(9), ys].log().mean()
loss
```

```text
tensor(4.1712, grad_fn=<NegBackward0>)
```

Initially, the NLL is going to be higher, so we could treat it as loss and try to minimize it by performing backpropagation and updating the weights using gradient descent.

```python
# backward pass
W.grad = None
loss.backward()
```

```python
W.data += -0.1*W.grad
```

Now we can do the same thing for all the bigrams in the dataset.

```python
xs, ys = [],[]
num = 0
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs,chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)
        num +=1
print(num)

xs = torch.tensor(xs)
ys = torch.tensor(ys)
```

```text
223156
```

```python
W = torch.randn((30,30), generator=g, requires_grad=True)
```

```python
for i in range(100):
    # forward pass
    xenc = F.one_hot(xs,num_classes=30).float()
    logits = xenc @ W
    counts = logits.exp()
    probs = counts/counts.sum(1,keepdim=True)
    loss = -probs[torch.arange(num), ys].log().mean() + 0.01*(W**2).mean()

    
    W.grad = None   # set the grads to zero to calclate again 
    loss.backward()
    W.data += -100*W.grad

print(loss.item())
```

```text
2.597806692123413
```

Here, I also add a small L2 regularization term to the loss.

Once we get a probability matrix that is very similar to the original probabilities, we could try sampling and generating new US city names from the neural net.

My minimized loss went down to **2.598**, including the regularization term, and the original mean NLL was **2.57**.

## Comparing the predictions

Now let's compare the predictions.

```python
# sampling from the neural net
g = torch.Generator().manual_seed(89)
for i in range(5):
    out = []
    ix =0
    while True:
        # p = P[ix]
        xenc = F.one_hot(torch.tensor([ix]),num_classes=30).float()
        logits = xenc @ W
        counts = logits.exp()
        probs = counts/counts.sum(1,keepdim=True)
        ix = torch.multinomial(probs, num_samples=1,replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix==0:
            break
    print(''.join(out))
```

**Neural network generated:**

```text
sovalairile g-xnixoy.
st.
igarky.
ca.
pangh.
```

**Original probability-based model:**

```text
sovalairile gat pary.
st.
igarky.
ca.
pangh.
```

There's not much difference in those two, which should be expected, as we are trying to learn similar next-character probabilities. And maybe this is all we could do anyways with a bigram model.

Both models only look at one previous character at a time, regardless of whether the probabilities come from occurrence counts or learned weights.
