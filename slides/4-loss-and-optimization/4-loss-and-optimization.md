---
marp: true
math: katex
theme: uncover
footer: By Ramin Zarebidoky (LiterallyTheOne)
header: Deep Learning with Keras Tutorial, Loss and Optimization
size: 16:9
style: |
  .columns {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1.5rem;
  }
---


<style scoped>
p {
  color: cyan;
}
</style>

<!-- _header: "" -->
<!-- _footer: "" -->

# Deep Learning with Keras

By LiterallyTheOne

## 4: Loss and Optimization

![bg right:33% w:400](qr-code-1.webp)

---
<!-- paginate: true -->

## Introduction

- Previous Tutorial: Plot and Tensorboard
- This Tutorial: Loss and Optimization

---

## Loss function

- Multiple loss functions
- We used `sparse_categorical_crossentropy`

> <https://keras.io/api/losses/>

---

## Binary CrossEntropy

- Binary Classification

$$
\text{BCE}(y, \hat{y}) = - \left( y \log(\hat{y}) \;+\; (1 - y) \log(1 - \hat{y}) \right)
$$

- $\hat{y}$: Our prediction ([0, 1])
- $y$: Grand truth (0 or 1)

---

## Binary CrossEntropy in Keras

```python
y_true = torch.Tensor([1, 0, 1, 0])
y_pred = torch.Tensor([0.2, 0.1, 0.9, 0.05])
```

```python
result = keras.losses.binary_crossentropy(y_true, y_pred).cpu().numpy()
print(result)

"""
--------
output: 

0.46786302

"""
```

---

## Binary CrossEntropy calculation

```python
calculation = -(np.log(0.2) + np.log(0.9) + np.log(0.9) + np.log(0.95)) / 4
print(calculation)

"""
--------
output: 

0.4678630595343259

"""
```

---

## Binary CrossEntropy class

```python
bce = keras.losses.BinaryCrossentropy()

result_class = bce(y_true, y_pred).cpu().numpy()
print(result_class)

"""
--------
output: 

0.46786302

"""
```

---

## Categorical CrossEntropy

- Use for multiple class classification

$$
\text{CCE}(y, \hat{y}) = - \sum_{k=1}^{K} y_k \log(\hat{y}_k)
$$

- $\hat{y}$: Our prediction
- $y$: Grand truth
- $K$: Number of classes

---

<style scoped>
pre > code {
  font-size: 16px;
}
</style>

## Categorical CrossEntropy in Keras

<div class="columns">

```python
y_true = torch.Tensor(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ]
)
```

```python
y_pred = torch.Tensor(
    [
        [0.8, 0.05, 0.1, 0.05],
        [0.2, 0.5, 0.2, 0.1],
        [0.1, 0.1, 0.1, 0.7],
    ]
)
```

</div>

```python
result = keras.losses.categorical_crossentropy(y_true, y_pred).cpu().numpy()
print(result)

"""
--------
output: 

[0.22314352 0.6931472  0.35667494]
"""
```

---

## Categorical CrossEntropy calculation

```python
calculation = [-np.log(0.8), -np.log(0.5), -np.log(0.7)]
print(np.array(calculation))


"""
--------
output: 

[0.22314355 0.69314718 0.35667494]
"""
```

---

## Categorical CrossEntropy class

```python
cce = keras.losses.CategoricalCrossentropy(reduction=None)

result_class = cce(y_true, y_pred).cpu().numpy()

print(result_class)

"""
--------
output: 

[0.22314352 0.6931472  0.35667494]
"""
```

---

## Sparse Categorical CrossEntropy

- Same as Categorical CrossEntropy
- Doesn't require hot-ones for labels

---

## Sparse Categorical CrossEntropy in Keras

<style scoped>
pre > code {
  font-size: 16px;
}
</style>

<div class="columns">

```python
y_true = torch.Tensor(
    [
        0,
        1,
        3,
    ]
)
```

```python
y_pred = torch.Tensor(
    [
        [0.8, 0.05, 0.1, 0.05],
        [0.2, 0.5, 0.2, 0.1],
        [0.1, 0.1, 0.1, 0.7],
    ]
)
```

</div>

```python
result = keras.losses.sparse_categorical_crossentropy(y_true, y_pred).cpu().numpy()
print(result)

"""
--------
output: 

[0.22314352 0.6931472  0.35667494]
"""
```

---

## Sparse Categorical CrossEntropy calculation

```python
calculation = np.array([-np.log(0.8), -np.log(0.5), -np.log(0.7)])
print(calculation)

"""
--------
output: 

[0.22314355 0.69314718 0.35667494]
"""
```

---

## Sparse Categorical CrossEntropy Class

<style scoped>
pre > code {
  font-size: 24px;
}
</style>

```python
scce = keras.losses.SparseCategoricalCrossentropy(reduction=None)

result_class = scce(y_true, y_pred).cpu().numpy()

print(result_class)

"""
--------
output: 

[0.22314352 0.6931472  0.35667494]
"""
```

---

## Create a custom loss function

- Simple Mean Absolute Error

```python
def custom_mae_loss(y_true, y_pred):
    return torch.mean(torch.abs(y_true - y_pred))
```

---

## Run our custom loss funciton

<style scoped>
pre > code {
  font-size: 19px;
}
</style>

<div class="columns">

```python
y_true = torch.Tensor(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ]
)
```

```python
y_pred = torch.Tensor(
    [
        [0.8, 0.05, 0.1, 0.05],
        [0.2, 0.5, 0.2, 0.1],
        [0.1, 0.1, 0.1, 0.7],
    ]
)
```

</div>

```python

result = custom_mae_loss(y_true, y_pred).cpu().numpy()
print(result)

"""
--------
output: 

0.16666667
"""
```

---

## Create a class as a loss function

```python
class CustomMAELoss(keras.losses.Loss):
    def __init__(self):
        super().__init__()

    def call(self, y_true, y_pred):
        return torch.mean(torch.abs(y_true - y_pred))
```

---

## Run our loss function with class

```python

al = CustomMAELoss()

result_class = al(y_true, y_pred).cpu().numpy()
print(result_class)

"""
--------
output: 

0.16666667
"""
```

---

## Optimizers

- Multiple optimizers
- We used **Adam**

> <https://keras.io/api/optimizers/>

---

## SGD

- Stochastic Gradient Descent

$$
\theta_{t+1} = \theta_t - \eta \, \nabla_{\theta} \, L(\theta_t; x_{t}, y_{t})
$$

- $\theta$: Weights
- $\eta$: Learning rate
- $L$: Loss functoin

```python
from keras.optimizers import SGD

sgd = SGD()
```

---

## SGD pros and cons

- pros:
  - Memory efficient
  - Good Generalization
  - Simple
  - Good for smooth problems (convex)
- cons:
  - Slow convergence
  - Sensitive to Learning rate
  - Can get stuck

---

## RMSProp

- Root Mean Square Propagation

```python
from keras.optimizers import RMSprop

rmsprop = RMSprop()
```

---

## RMSProp pros and cons

- pros:
  - Adaptive Learning rate
  - Super good for RNNs
  - low-memory
  - More stable than SGD
- cons:
  - Sensitive to hyperparameters
  - Not as good as SGD in Generalization

---

## Adam

- Adaptive Moment Estimation

```python
from keras.optimizers import Adam

adam = Adam()
```

---

## Adam pros and cons

<style scoped>
ul, ol {
  font-size: 30px;
}
</style>

- pros:
  - Fast and stable convergence
  - Handles sparse gradients pretty well
  - Good for non-stationary problems
    - Reinforcement Learning
    - GAN
  - Has bias correction
    - which improves training
- cons:
  - Sometimes not having a better generalization than SGD
  - Uses more memory than SGD and RMSprop

---

## Pass optimizer and loss function to compile

```python
adam = Adam()
scce = SparseCategoricalCrossentropy()

model.compile(
    optimizer=adam,
    loss=scce,
    metrics=["accuracy"],
)
```

---

## Customize objects

```python
adam = Adam(learning_rate=0.01)
```

---

## Your turn

- Define a custom loss function and see the results
- Change the optimizer to another one and see the results

---

## Link to the tutorial and materials

![w:400](qr-code-1.webp)
