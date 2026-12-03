---
marp: true
theme: uncover
footer: By Ramin Zarebidoky (LiterallyTheOne)
header: Deep Learning with Keras Tutorial, Plot and Tensorboard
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

## 3: Plot and Tensorboard

![bg right:33% w:400](qr-code-1.webp)

---
<!-- paginate: true -->

## Introduction

* Previous Tutorial: Model and Transfer learning
* This Tutorial: Plot and Tensorboard

---

## Save history

```python
history = model.fit(train_loader, epochs=5, validation_data=val_loader)
```

---

## history's type

```python
print(history)

"""
--------
output: 

<keras.src.callbacks.history.History object at 0x12de7e300>
"""
```

---

## history's parameters

```python
print(history.params)

"""
--------
output: 

{'verbose': 'auto', 'epochs': 5, 'steps': 320}
"""
```

---

## history.history

* loss (train, val)
* accuray (train, val)

```python
print(history.history)

"""
--------
output: 

{'accuracy': [0.41955670714378357, 0.5418513417243958, 0.5614081025123596, 0.5921773314476013, 0.6033898591995239],
 'loss': [8.836509704589844, 7.081783294677734, 6.813899517059326, 6.346843242645264, 6.222221374511719],
 'val_accuracy': [0.540145993232727, 0.5246350169181824, 0.5729926824569702, 0.6076642274856567, 0.5894160866737366],
 'val_loss': [7.019584655761719, 7.262048721313477, 6.537136554718018, 6.103211879730225, 6.454712390899658]}
"""
```

---

## Plot history

```python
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
```

---

## Plot results

<div class="columns">

<div>

![Loss plot](../../docs/3-plot-and-tensorboard/loss-plot.webp)

</div>

<div>

![Accuracy plot](../../docs/3-plot-and-tensorboard/accuracy-plot.webp)

</div>

</div>

---

## History limitations

* `fit` should finish
* Not having live plots

---

## TensorBoard

* Visualization toolkit
* Machine learning
* Has its own:
  * Logging standard
  * Visualization dashboard

---

## TensorBoard usecase

* So popular
* Standrard way
* Training procedure:
  * log
  * share

---

## Use TensorBoard

* Add TensorBoard to `fit`
* Use Tensorboard's UI
  * See the results

---

## TensorBoard Callback

```python
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = keras.callbacks.TensorBoard(log_dir=log_dir)
```

* `log_dir`: directory made by current time and date

---

## Add TensorBoard Callback to fit

```python
history = model.fit(
    train_loader,
    epochs=5,
    validation_data=val_loader,
    callbacks=[tensorboard_callback],
)
```

---

## TensorBoard Dashboard

* In Terminal:

```shell
tensorboard --logdir logs/fit


"""
--------
output: 

Serving TensorBoard on localhost; to expose to the network, use a proxy or pass --bind_all
TensorBoard 2.20.0 at http://localhost:6006/ (Press CTRL+C to quit)
"""
```

---

## Result of TensorBoard Dashboard

![h:450](../../docs/3-plot-and-tensorboard/tensorboard-dashboard.webp)

---

## Show TensorBoard in Jupyter Notebook

* Load the TensorBoard extention:

```python
%load_ext tensorboard
```

* Run TensorBoard:

```python
%tensorboard --logdir logs
```

---

<style scoped>
section{
  font-size: 25px
}
</style>

## Scalars tab

<div class="columns">

<div>

* **epoch_accuracy**
* **epoch_learning_rate**
* **epoch_loss**
* **evaluation_accuracy_vs_iteration**
* **evaluation_loss_vs_iteration**

</div>

<div>

![w:600](../../docs/3-plot-and-tensorboard/scalar-tab.webp)

</div>

</div>

---

## Load TensorBoard files in Python

* `tbparse`

```python
from tbparse import SummaryReader

log_dir = "your/log/dir"

reader = SummaryReader(log_dir)
df = reader.tensors

loss = df[df["tag"] == "epoch_loss"]
accuracy = df[df["tag"] == "epoch_accuracy"]
```

---

## Plot the TensorBoard files in Python

```python
from matplotlib import pyplot as plt

plt.figure()
plt.title("loss")
plt.plot(loss["step"], loss["value"], label="training loss")

```

---

## Link to the tutorial and materials

![w:400](qr-code-1.webp)
