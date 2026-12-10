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

## Link to the tutorial and materials

![w:400](qr-code-1.webp)
