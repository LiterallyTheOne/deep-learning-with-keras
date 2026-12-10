---
date: '2025-11-20T10:47:00+03:30'
lastmod: "2026-12-10T12:01:18+03:30"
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

### Categorical CrossEntropy

**Categorical CrossEntropy** has a similar approach to **Binary CrossEntropy** but it is not limited to binary classes.
We can use **Categorical CrossEntropy** in **Keras** like below:

```python
keras.losses.categorical_crossentropy(y_true, y_pred)
```

This function, gives us the loss of each input using the formula below:

$$
\text{CCE}(y, \hat{y}) = - \sum_{k=1}^{K} y_k \log(\hat{y}_k)
$$

* $\hat{y}$: Our prediction
* $y$: Grand truth
* $K$: Number of classes

Let's explain it with on example that has 3 samples and 4 classes:

```python
y_true = torch.Tensor(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ]
)

y_pred = torch.Tensor(
    [
        [0.8, 0.05, 0.1, 0.05],
        [0.2, 0.5, 0.2, 0.1],
        [0.1, 0.1, 0.1, 0.7],
    ]
)
```

As you can see in the code above, we have `y_true` and `y_pred`.
In `y_true`, there are 3 samples and the correct classification's index
is set to `1` and the other indexes are set to `0`.
This way of assigning the correct answer is called **one_hot**.
Also, for our `y_pred`, in each sample,
we have a prediction for each class.
You might have noticed that the sum of each sample's predictions
is equal to `1`.
Now, let's feed our inputs to the loss function and see the result.

```python
result = keras.losses.categorical_crossentropy(y_true, y_pred).cpu().numpy()
print(result)

"""
--------
output: 

[0.22314352 0.6931472  0.35667494]
"""
```

Now, let's calculate them manually to see if they give us the same output.

```python
calculation = [-np.log(0.8), -np.log(0.5), -np.log(0.7)]
print(np.array(calculation))


"""
--------
output: 

[0.22314355 0.69314718 0.35667494]
"""
```

As you can see, the outputs are so close.
We can also create an object of this loss and use it like this:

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

As shown above, the output is identical to the function output and pretty close to our calculation.
Also, we put the `reduction=None` in order to have the output for each sample.
If we skip this step, the output would calculate an average over all samples.

### Sparse Categorical CrossEntropy

**Sparse Categorical CrossEntropy** has the same caluclation and fomula as **Categorical CrossEntropy**.
The only difference is that it doesn't require our *grand truth* to be in one-hot format.
As you might recall, we used to use this function as our loss function when we wanted to compile our model.
Here is an example of its usage:

```python
y_true = torch.Tensor(
    [
        0,
        1,
        3,
    ]
)
y_pred = torch.Tensor(
    [
        [0.8, 0.05, 0.1, 0.05],
        [0.2, 0.5, 0.2, 0.1],
        [0.1, 0.1, 0.1, 0.7],
    ]
)

result = keras.losses.sparse_categorical_crossentropy(y_true, y_pred).cpu().numpy()
print(result)

"""
--------
output: 

[0.22314352 0.6931472  0.35667494]
"""
```

Now, let's calculate it for verification.

```python
calculation = np.array([-np.log(0.8), -np.log(0.5), -np.log(0.7)])
print(calculation)

"""
--------
output: 

[0.22314355 0.69314718 0.35667494]
"""
```

Now, let's use its class.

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

### Custom loss function

We can also create a custom loss function and pass it to our `compile` method.
Here is an example of a simple function with `mae` loss:

```python
def custom_mae_loss(y_true, y_pred):
    return torch.mean(torch.abs(y_true - y_pred))
```

As you can see in the function above, we take `y_true` and `y_pred`.
Then, we substract them and calulate their absolute value.
And finally, we calculate the average of all the given smaples.
Let's test it with some samples:

```python
y_true = torch.Tensor(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ]
)

y_pred = torch.Tensor(
    [
        [0.8, 0.05, 0.1, 0.05],
        [0.2, 0.5, 0.2, 0.1],
        [0.1, 0.1, 0.1, 0.7],
    ]
)

result = custom_mae_loss(y_true, y_pred).cpu().numpy()
print(result)

"""
--------
output: 

0.16666667
"""
```

We can also, define a custom class.
Here is an example of the same `mae`:

```python
class CustomMAELoss(keras.losses.Loss):
    def __init__(self):
        super().__init__()

    def call(self, y_true, y_pred):
        return torch.mean(torch.abs(y_true - y_pred))
```

As you can see, defining it as a class gives us so much more freedom.
Then we implement the `call` function, so its object can be called.
Here is an example usage of it:

```python
y_true = torch.Tensor(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ]
)

y_pred = torch.Tensor(
    [
        [0.8, 0.05, 0.1, 0.05],
        [0.2, 0.5, 0.2, 0.1],
        [0.1, 0.1, 0.1, 0.7],
    ]
)

al = CustomMAELoss()

result_class = al(y_true, y_pred).cpu().numpy()
print(result_class)

"""
--------
output: 

0.16666667
"""
```

## Optimizers

There are multiple optimizers available in **Keras**.
You can access all the available optimizers from [this link](https://keras.io/api/optimizers/).
As you might recall, we were using **Adam** as our main optimizer in previous tutorials.
Now, we learn about why we were using it, also we introduce two other optimizers: **SGD** and **RMSProp**.

### SGD

SGD (Stochastic Gradient Descent) is one of the most simple optimizers that we can use.
Here is a simplified version of its formula:

$$
\theta_{t+1} = \theta_t - \eta \, \nabla_{\theta} \, L(\theta_t; x_{t}, y_{t})
$$

* $\theta$: Weights
* $\eta$: Learning rate
* $L$: Loss functoin

We can use it in **Keras** like below:

```python
from keras.optimizers import SGD

sgd = SGD()
```

Now, let's talk about its pros and cons:

* pros:
  * Memory efficient
  * Good Generalization
  * Simple
  * Good for smooth problems (convex)
* cons:
  * Slow convergence
  * Sensitive to Learning rate
  * Can get stuck

### RMSProp

**RMSProp** (Root Mean Square Propagation) is another popular optimizer.
We can use it in **Keras** like below:

```python
from keras.optimizers import RMSprop

rmsprop = RMSprop()
```

Now, let's talk about its pros and cons:

* pros:
  * Adaptive Learning rate
  * Super good for RNNs
  * low-memory
  * More stable than SGD
* cons:
  * Sensitive to hyperparameters
  * Not as good as SGD in Generalization

### Adam

**Adam** (Adaptive Moment Estimation) is one of the most used and most popular optimizer in deep learning.
We can use it in **Keras** like below:

```python
from keras.optimizers import Adam

adam = Adam()
```

Now, let's talk about its pros and cons:

* pros:
  * Fast and stable convergence
  * Handles sparse gradients pretty well
  * Good for non-stationary problems
    * Reinforcement Learning
    * GAN
  * Has bias correction
    * which improves training
* cons:
  * Sometimes not having a better generalization than SGD
  * Uses more memory than SGD and RMSprop

## Pass optimizer and loss function to compile

Here is an example of defining an optimizer and a loss function and pass it to our
`compile` method instead of using strings.

```python
adam = Adam()
scce = SparseCategoricalCrossentropy()

model.compile(
    optimizer=adam,
    loss=scce,
    metrics=["accuracy"],
)
```

As you can see, now we have more freedom on how to config our loss function and optimizer before
passing it to our `compile` method.
For example we can use the learning rate of adam like this:

```python
adam = Adam(learning_rate=0.01)
```

I strongly encourage you to check documentation and learn more about the parameters that you can use.

## Your turn

* Define a custom loss function and see the results
* Change the optimizer to another one and see the results

## Conclusion

In this tutorial, we learned more about loss functions and optimizers.
First, we introduced different loss functions starting from **Binary CrossEntropy** to **Sparse Categorical CrossEntropy**.
Then, we introduced different optimizers with their pros and cons.
Finally, we illusterated on how to pass loss function and optimizer to `compile` method.
