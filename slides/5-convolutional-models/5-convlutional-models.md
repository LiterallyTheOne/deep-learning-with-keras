---
marp: true
math: katex
theme: uncover
footer: By Ramin Zarebidoky (LiterallyTheOne)
header: Deep Learning with Keras Tutorial, Convolutional models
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

## 5: Convolutional models

![bg right:33% w:400](qr-code-1.webp)

---
<!-- paginate: true -->

## Introduction

- Previous Tutorial: Loss and Optimization
- This Tutorial: Convolutional models

---

## Convolution

- Matrix
- Kernel
- Slide kernel over the Matrix

---

<style scope>
pre > code {
  font-size: 20px;
}
</style>

## Convolution Kernel and matrix example

<div class="columns">

```python
image_size = (6, 6)
kernel_size = (3, 3)

image = np.arange(image_size[0] * image_size[1]).reshape(image_size)
kernel = np.ones(kernel_size) / (kernel_size[0] * kernel_size[1])

print("image:")
print(image)
print("kernel:")
print(kernel)
```

```python
"""
--------
output: 

image:
[[ 0  1  2  3  4  5]
 [ 6  7  8  9 10 11]
 [12 13 14 15 16 17]
 [18 19 20 21 22 23]
 [24 25 26 27 28 29]
 [30 31 32 33 34 35]]
kernel:
[[0.11111111 0.11111111 0.11111111]
 [0.11111111 0.11111111 0.11111111]
 [0.11111111 0.11111111 0.11111111]]
"""
```

</div>

---

## Convolution Example

![h:500](../../docs/5-convolutional-models/conv.gif)

---

## Convolution Calculation of first block

$$
0 \times \frac{1}{9} +
1 \times \frac{1}{9} +
2 \times \frac{1}{9} +
6 \times \frac{1}{9} +
7 \times \frac{1}{9} +
8 \times \frac{1}{9} +
12 \times \frac{1}{9} +
13 \times \frac{1}{9} +
14 \times \frac{1}{9} =
7
$$

---

## Calculate outputs dimension

- For now:

$$
W_{out}=(W_{in}-K_{w}) + 1
$$

$$
H_{out}=(H_{in}-K_{h}) + 1
$$

- W: Width
- H: Height
- K: Kernel

---

## Calculate the output size of our example

- Matrix size: 6
- Kernel size: 3

$$
W_{out}=(6-3) + 1 \rightarrow W_{out}=4
$$

$$
H_{out}=(6-3) + 1 \rightarrow H_{out}=4
$$

---

## Link to the tutorial and materials

![w:400](qr-code-1.webp)
