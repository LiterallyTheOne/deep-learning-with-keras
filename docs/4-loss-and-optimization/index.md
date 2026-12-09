---
date: '2025-11-20T10:47:00+03:30'
draft: false
title: 'Loss and Optimization'
description: "A tutorial about different loss functions and optimizers"
weight: 50
tags: [ "Deep-learning", "Keras", "PyTorch", "Python", "Kaggle", "Google-colab", "matplotlib", "Tensorboard" ]
image: "loss-and-optimization.webp"
code: "https://github.com/LiterallyTheOne/deep-learning-with-keras/blob/master/src/4-loss-and-optimization"
---

# Loss and Optimization

## Introduction

In the previous tutorial, we learned about **plotting** and **Tensorboard**.
Here is the summary of the code that we have implemented so far.

```python

# -------------------[ Setup ]-------------------
import os

os.environ["KERAS_BACKEND"] = "torch"

# -------------------[ Imports ]-------------------
from pathlib import Path

from matplotlib import pyplot as plt

import torch
from torch.utils.data import random_split, DataLoader

from torchvision.datasets import ImageFolder
from torchvision import transforms

import keras
from keras import layers
from keras.applications import MobileNetV2

import kagglehub

import datetime

# -------------------[ Load the data ]-------------------
path = kagglehub.dataset_download("balabaskar/tom-and-jerry-image-classification")

data_path = Path(path) / "tom_and_jerry/tom_and_jerry"

trs = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]
)

all_data = ImageFolder(data_path, transform=trs)

g1 = torch.Generator().manual_seed(20)
train_data, val_data, test_data = random_split(all_data, [0.7, 0.2, 0.1], g1)

train_loader = DataLoader(train_data, batch_size=12, shuffle=True)
val_loader = DataLoader(val_data, batch_size=12, shuffle=False)
test_loader = DataLoader(test_data, batch_size=12, shuffle=False)

# -------------------[ Make the model ]-------------------
base_model = MobileNetV2(include_top=False, input_shape=(224, 224, 3))

base_model.trainable = False

model = keras.Sequential(
    [
        layers.Input(shape=(3, 224, 224)),
        layers.Permute((2, 3, 1)),
        base_model,
        layers.Flatten(),
        layers.Dense(4, activation="softmax"),
    ]
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# -------------------[ Train the model ]-------------------
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = keras.callbacks.TensorBoard(log_dir=log_dir)

history = model.fit(
    train_loader,
    epochs=5,
    validation_data=val_loader,
    callbacks=[tensorboard_callback],
)

# -------------------[ Evaluate the model ]-------------------

loss, accuracy = model.evaluate(test_loader)

print("loss:", loss)
print("accuracy:", accuracy)

# -------------------[ Plot the training procedure ]-------------------

plt.figure()
plt.title("loss")
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.legend(["loss", "val_loss"])

plt.figure()
plt.title("accuracy")
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.legend(["accuracy", "val_accuracy"])

plt.show()
```

In this tutorial, we are going to learn more about **loss functions** and **optimizers** in **Keras**.

## Loss function

We have multiple loss functions available in Keras.
You can access all the available functions using [this link](https://keras.io/api/losses/).
As you might recall, we were using `sparse_categorical_crossentropy` as our loss function.
In this section, we learn why we were choosing this function, learn about the other function, and how to manually define one, step by step.

### Binary CrossEntropy

**Binary CrossEntropy**, is a loss function that we can use for **Binary classification**.
We can use binary cross entropy in **Keras** using the code below:

```python
keras.losses.binary_crossentropy(y_true, y_pred)
```

The function above calculates the average binary cross entropy of its inputs using the formula below:

$$ \text{BCE}(y, \hat{y}) = - \left( y \log(\hat{y}) \;+\; (1 - y) \log(1 - \hat{y}) \right) $$

* $\hat{y}$: Our prediction ([0, 1])
* $y$: Grand truth (0 or 1)

As you can see in the formula, this function takes $\hat{y}$ (*our prediction*) and $y$ (*grand truth*) as its arguments.
$\hat{y}$ can be a number between 0 to 1 and $y$ (in general) can be eihter 0 or 1.
So, let's explain it using an example.
Imagine that you have a input like below:

```python
y_true = torch.Tensor([1, 0, 1, 0])
y_pred = torch.Tensor([0.2, 0.1, 0.9, 0.05])
```

As you can see, our input has 4 numbers, each for prediction and grand truth.
Our prediction for the first input was `0.2` but the actual value is `1.0`.
So, our prediction wasn't close to the actual result.
Then, we need a high loss value.
But, as you can see in our third prediction ($0.9$) which was so close to the actual value ($1.0$), we should expect
a lower loss value.
Let's give `y_true` and `y_pred` to the cross entropy function and see what happens.

```python
result = keras.losses.binary_crossentropy(y_true, y_pred).cpu().numpy()
print(result)

"""
--------
output: 

0.46786302

"""

```

Now let's manually calculate the losses, using the above formula, and see if the output is correct.

```python
calculation = -(np.log(0.2) + np.log(0.9) + np.log(0.9) + np.log(0.95)) / 4
print(calculation)

"""
--------
output: 

0.4678630595343259

"""
```

As you can see, our caluclation is so close the result.
We can also use a class for defining our loss function in **Keras**.
Here is an example:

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

In the code above, we created an object of `BinaryCrossentropy` and then called it with our inputs.
As you can see, the outputs of all 3 are the same.

## Your turn

## Conclusion
