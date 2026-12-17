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

## Stride

- Current stride is 1
- Change stride

---

## Stride 2 example

![h:500](../../docs/5-convolutional-models/conv_stride_2.gif)

---

## Calculate dimenstion with Stride

$$
W_{out}=\frac{(W_{in}-K_{w})}{S_{w}} + 1
$$

$$
H_{out}=\frac{(H_{in}-K_{h})}{S_{h}} + 1
$$

- W: Width
- H: Height
- K: Kernel
- S: Stride

---

## Calculate our example with Stride

- Matirx size: 6
- Kernel size: 3
- stride: 2

$$
W_{out}=\frac{(6-3)}{2} + 1 \rightarrow W_{out}=2
$$

$$
H_{out}=\frac{(6-3)}{2} + 1 \rightarrow H_{out}=2
$$

---

## Padding

- Fill the surrounding
  - With Values
- Most common:
  - Zero-padding

---

## Padding=1 example

![h:500](../../docs/5-convolutional-models/conv_pad_1.gif)

---

<style scoped>
li {
  font-size: 20px;
}
p {
  font-size: 30px;
}
</style>

## Calculate dimenstion with padding

$$
W_{out}=\frac{(W_{in}+2P_w-K_w)}{S_w} + 1
$$

$$
H_{out}=\frac{(H_{in}+2P_h-K_h)}{S_h} + 1
$$

- W: Width
- H: Height
- K: Kernel
- S: Stride
- P: Padding

---

<style scoped>
li {
  font-size: 24px;
}
p {
  font-size: 30px;
}
</style>

## Calculate our example with padding

- Matrix size: 6
- Kernel size: 3
- Stride: 1
- Padding: 1

$$
W_{out}=\frac{(6+2\times1-3)}{1} + 1 \rightarrow W_{out}=6
$$

$$
H_{out}=\frac{(6+2\times1-3)}{1} + 1 \rightarrow H_{out}=6
$$

---

## Dilation

- Make the kernel bigger

$$
\begin{bmatrix}
1 & 2 & 3 \\
4 & 5 & 6 \\
7 & 8 & 9 \\
\end{bmatrix}

\xrightarrow{dilation=2}

\begin{bmatrix}
1 & 0 & 2 & 0 & 3 \\
0 & 0 & 0 & 0 & 0 \\
4 & 0 & 5 & 0 & 6 \\
0 & 0 & 0 & 0 & 0 \\
7 & 0 & 8 & 0 & 9 \\
\end{bmatrix}
$$

---

## Dilation Example

![h:500](../../docs/5-convolutional-models/conv_dilation_2.gif)

---

## Calculate dimenstions with dilation

<style scoped>
li {
  font-size: 20px;
}
p {
  font-size: 30px;
}
</style>

$$
W_{out}=\frac{(W_{in}+2P_w - D_w \times (K_w - 1) -1)}{S_w} + 1
$$

$$
H_{out}=\frac{(H_{in}+2P_h - D_h \times (K_h - 1) -1)}{S_h} + 1
$$

- W: Width
- H: Height
- K: Kernel
- S: Stride
- P: Padding
- D: Dilation

---

## Calculate with our example with dilation

<style scoped>
li {
  font-size: 24px;
}
p {
  font-size: 30px;
}
</style>

- Matrix size: 6
- Kernel size: 3
- Stride: 1
- Padding: 0
- Dilation: 2

$$
W_{out}=\frac{(6+2\times0 - 2 \times (3 - 1) -1)}{1} + 1 \rightarrow W_{out}=(6 - 2 \times 2 -1) +1 \rightarrow W_{out}=2
$$

$$
H_{out}=\frac{(6+2\times0 - 2 \times (3 - 1) -1)}{1} + 1 \rightarrow H_{out}=(6 - 2 \times 2 -1) +1 \rightarrow H_{out}=2
$$

---

# Convolutional layer In Keras

```python
from keras.layers import Conv2D

conv_1 = Conv2D(
    filters=64,
    kernel_size=(3, 3),
    padding="same",
    strides=(1, 1),
    dilation_rate=(1, 1),
)

```

---

## Convolutional layer example

```python
images, labels = next(iter(train_loader)
images = Permute((2, 3, 1))(images)
result = conv_1(images)
print(f"images shape: {images.shape}")
print(f"result shape: {result.shape}")

"""
--------
output: 
images shape: torch.Size([12, 224, 224, 3])
result shape: torch.Size([12, 224, 224, 64])
"""
```

---

## Pooling

- Downsampling
- Mostly used:
  - Feature extraction layers
  - E.g. a series of convolutional layers
- Reduces spatial dimension
- Keeps useful information

---

## Reason of using Pooling

- Compress information
- Avoid overfitting (which we are going to discuss in the upcoming tutorials)
- Achieving Translation Invariance
- Increase Receptive Field

---

## Pooling operation

- Simllar to Convolution
- Except: Kernel is Trainable
- Important poolings:
  - Average pooling
  - Max pooling

---

<style scoped>
pre > code {
  font-size: 12px;
}
</style>

## Average pooling

<div class="columns">

```python
from keras.layers import AveragePooling2D

avg_pooing_layer = AveragePooling2D((2, 2), strides=1)

a = np.arange(32, dtype=float).reshape(1, 4, 4, 2)

result = avg_pooing_layer(a).cpu().numpy()
print("differences in shapes")
print(a.shape)
print(result.shape)
print("-" * 20)

print("1st channel")
print(a[0, :, :, 0])
print("-" * 20)

print("second channel")
print(a[0, :, :, 1])
print("-" * 20)

print("result of the 1st channel")
print(result[0, :, :, 0])
print("-" * 20)

print("result of the 2nd channel")
print(result[0, :, :, 1])
print("-" * 20)
```

```python

"""
--------
output: 

differences in shapes
(1, 4, 4, 2)
(1, 3, 3, 2)
--------------------
1st channel
[[ 0.  2.  4.  6.]
 [ 8. 10. 12. 14.]
 [16. 18. 20. 22.]
 [24. 26. 28. 30.]]
--------------------
second channel
[[ 1.  3.  5.  7.]
 [ 9. 11. 13. 15.]
 [17. 19. 21. 23.]
 [25. 27. 29. 31.]]
--------------------
result of the 1st channel
[[ 5.  7.  9.]
 [13. 15. 17.]
 [21. 23. 25.]]
--------------------
result of the 2nd channel
[[ 6.  8. 10.]
 [14. 16. 18.]
 [22. 24. 26.]]
--------------------

"""
```

</div>

---

## Global Average Pooling

- Can be used instead of flatten
- Calculates the average of whole channel

---

## Global Average Pooling Example

<style scoped>
pre > code {
  font-size: 17px;
}
</style>

<div class="columns">

```python
from keras.layers import GlobalAveragePooling2D

avg_pooing_layer = GlobalAveragePooling2D()

a = np.arange(32, dtype=float).reshape(1, 4, 4, 2)

result = avg_pooing_layer(a).cpu().numpy()

print("difference in shapes")
print(a.shape)
print(result.shape)
print("-" * 20)

print("1st channel")
print(a[0, :, :, 0])
print("-" * 20)

print("second channel")
print(a[0, :, :, 1])
print("-" * 20)

print("result")
print(result)
print("-" * 20)
```

```python
"""
--------
output: 

difference in shapes
(1, 4, 4, 2)
(1, 2)
--------------------
1st channel
[[ 0.  2.  4.  6.]
 [ 8. 10. 12. 14.]
 [16. 18. 20. 22.]
 [24. 26. 28. 30.]]
--------------------
second channel
[[ 1.  3.  5.  7.]
 [ 9. 11. 13. 15.]
 [17. 19. 21. 23.]
 [25. 27. 29. 31.]]
--------------------
result
[[15. 16.]]
--------------------
"""
```

</div>

---

## Max pooling

<style scoped>
pre > code {
  font-size: 14px;
}
</style>

<div class="columns">

```python
from keras.layers import MaxPool2D

max_pooling_layer = MaxPool2D((2, 2), strides=1)

a = np.arange(32, dtype=float).reshape(1, 4, 4, 2)

result = max_pooling_layer(a).cpu().numpy()

print("differences in shapes")
print(a.shape)
print(result.shape)
print("-" * 20)

print("1st channel")
print(a[0, :, :, 0])
print("-" * 20)

print("second channel")
print(a[0, :, :, 1])
print("-" * 20)

print("result of the 1st channel")
print(result[0, :, :, 0])
print("-" * 20)

print("result of the 2nd channel")
print(result[0, :, :, 1])
print("-" * 20)
```

```python
"""
--------
output: 

differences in shapes
(1, 4, 4, 2)
(1, 3, 3, 2)
--------------------
1st channel
[[ 0.  2.  4.  6.]
 [ 8. 10. 12. 14.]
 [16. 18. 20. 22.]
 [24. 26. 28. 30.]]
--------------------
second channel
[[ 1.  3.  5.  7.]
 [ 9. 11. 13. 15.]
 [17. 19. 21. 23.]
 [25. 27. 29. 31.]]
--------------------
result of the 1st channel
[[10. 12. 14.]
 [18. 20. 22.]
 [26. 28. 30.]]
--------------------
result of the 2nd channel
[[11. 13. 15.]
 [19. 21. 23.]
 [27. 29. 31.]]
--------------------
"""
```

---

## Global Max Pooling

<style scoped>
pre > code {
  font-size: 16px;
}
</style>

<div class="columns">

```python
max_pooling_layer = GlobalMaxPooling2D()

a = np.arange(32, dtype=float).reshape(1, 4, 4, 2)

result = max_pooling_layer(a).cpu().numpy()

print("difference in shapes")
print(a.shape)
print(result.shape)
print("-" * 20)

print("1st channel")
print(a[0, :, :, 0])
print("-" * 20)

print("second channel")
print(a[0, :, :, 1])
print("-" * 20)

print("result")
print(result)
print("-" * 20)
```

```python
"""
--------
output: 

difference in shapes
(1, 4, 4, 2)
(1, 2)
--------------------
1st channel
[[ 0.  2.  4.  6.]
 [ 8. 10. 12. 14.]
 [16. 18. 20. 22.]
 [24. 26. 28. 30.]]
--------------------
second channel
[[ 1.  3.  5.  7.]
 [ 9. 11. 13. 15.]
 [17. 19. 21. 23.]
 [25. 27. 29. 31.]]
--------------------
result
[[30. 31.]]
--------------------
"""
```

</div>

---

## Activation Functions

- Remove the linearity
- Without them:
  - model is linear transformation
- Helps the model:
  - Complex relationships

---

## ReLU

<div class="columns">

<div>

- Rectified Linear Unit

$$
ReLU(x) = max(0, x)
$$

```python
from keras.activations import relu
```

</div>

<div>

![h:400](../../docs/5-convolutional-models/relu.webp)

</div>
</div>

---

## Tanh

<div class="columns">

<div>

- Hyperbolic Tangent function

$$
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

```python
from keras.activations import tanh
```

</div>

<div>

![h:400](../../docs/5-convolutional-models/tanh.webp)

</div>
</div>

---

## Sigmoid

<div class="columns">

<div>

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

```python
from keras.activations import sigmoid
```

</div>

<div>

![h:400](../../docs/5-convolutional-models/sigmoid.webp)

</div>
</div>

---

## Softmax

<div class="columns">

<div>

$$
\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

```python
from keras.activations import softmax
```

</div>

<div>

![h:400](../../docs/5-convolutional-models/sigmoid.webp)

</div>
</div>

---

## Dropout layer

- Technique
- Prevent overfitting
- Achieve regularization

---

## Dropout usage

- Input: percentage
- Randomly deactivates neurons
  - Based on the given precentage
- Helps all the neurons
  - To include in training

---

## Dropout Example in Keras

```python
from keras import Sequential
from keras.layers import Dropout, Dense, Input

model = Sequential(
    [
        Input(shape=(1024,)),
        Dropout(0.2),
        Dense(512, activation="relu"),
        Dropout(0.2),
        Dense(128, activation="relu"),
        Dropout(0.2),
        Dense(10, activation="relu"),
    ]
)
```

---

## Lenet

<div class="columns">

![h:500](../../docs/5-convolutional-models/LeNet.webp)

> <https://github.com/LiterallyTheOne/deep-learning-with-keras/blob/main/src/5-convolutional-models/a6_LeNet.ipynb>

</div>

---

## AlexNet

<div class="columns">

![h:500](../../docs/5-convolutional-models/AlexNet.webp)

> <https://github.com/LiterallyTheOne/deep-learning-with-keras/blob/main/src/5-convolutional-models/a7_AlexNet.ipynb>

</div>

---

## Your Turn

- Test **AlexNet** on your dataset.

---

## Link to the tutorial and materials

![w:400](qr-code-1.webp)
