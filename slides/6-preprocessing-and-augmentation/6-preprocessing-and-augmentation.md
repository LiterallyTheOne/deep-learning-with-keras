---
marp: true
math: katex
theme: uncover
footer: By Ramin Zarebidoky (LiterallyTheOne)
header: Deep Learning with Keras Tutorial, Preprocessing and Augmentation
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

## 6: Preprocessing and Data Augmentation

![bg right:33% w:400](qr-code-1.webp)

---
<!-- paginate: true -->

## Introduction

- Previous Tutorial: Convolutional models
- This Tutorial: Preprocessing and Data Augmentation

---

## Data preprocessing

- Set of steps
- Before feeding data to our model
- Helps us with:
  - Clean inputs
  - Consistent inputs
  - Meaningful inputs

---

## Past Preprocessing

- `PyTorch` in `ImageFolder`:
  - `Resize`
  - `ToTensor`
- Now let's about:
  - `Keras` preprocessing

---

## Resizing

- Resizes the input

<div class="columns">

```python
from keras.layers import Resizing

resizing_layer = Resizing(224, 224)

input_image = np.random.randint(0, 256, (1, 1920, 1080, 3))

result_image = resizing_layer(input_image)

print(f"Input's shape: {input_image.shape}")
print(f"Result's shape: {result_image.shape}")

```

```python

"""
--------
output: 

Input's shape: (1, 1920, 1080, 3)
Result's shape: torch.Size([1, 224, 224, 3])
"""
```

</div>

---

## Rescaling

- Rescale the input

<div class="columns">

```python
from keras.layers import Rescaling

rescaling_layer = Rescaling(1 / 255)

input_image = np.random.randint(0, 256, (1, 224, 224, 3))

result_image = rescaling_layer(input_image)

print(f"Input's max: {input_image.max()}")
print(f"Input's min: {input_image.min()}")
print(f"Result's max: {result_image.max()}")
print(f"Result's min: {result_image.min()}")

```

```python

"""
--------
output: 

Input's max: 255
Input's min: 0
Result's max: 1.0
Result's min: 0.0
"""
```

</div>

---

## Specific model preprocessing unit

<div class="columns">

```python
from keras.applications.mobilenet_v2 import preprocess_input

input_image = np.random.randint(0, 256, (1, 224, 224, 3))

result_image = preprocess_input(input_image)

print(f"Input's max: {input_image.max()}")
print(f"Input's min: {input_image.min()}")
print(f"Result's max: {result_image.max()}")
print(f"Result's min: {result_image.min()}")
```

```python

"""
--------
output: 

Input's max: 255
Input's min: 0
Result's max: 1.0
Result's min: -1.0
"""

```

</div>

---

## Use it as a layer

<div class="columns">

```python
from keras.layers import Lambda

input_image = np.random.randint(0, 256, (1, 224, 224, 3))
input_image = np.array(input_image, dtype=float)

preprocessing_layer = Lambda(preprocess_input)

result_image = preprocessing_layer(input_image)

print(f"Input's max: {input_image.max()}")
print(f"Input's min: {input_image.min()}")
print(f"Result's max: {result_image.max()}")
print(f"Result's min: {result_image.min()}")

```

```python

"""
--------
output: 

Input's max: 255.0
Input's min: 0.0
Result's max: 1.0
Result's min: -1.0
"""

```

</div>

---

## Data Augmentation

- Artificially
- Expand our dataset
- Using Transformations

---

## Data Augmentation benefits

- Useful when:
  - Not enough data
  - Not balanced dataset
- Helps with Generalization
- Prevents overfitting

---

## Random Flip

- 50% chance to flip its input

- modes
  - `horizontal`
  - `vertical`
  - `horizontal_and_vertical`

---

## Random flip in Keras

```python
from keras.layers import RandomFlip

random_flip_layer = RandomFlip("horizontal")

```

> See the outputs in
[this notebook](https://github.com/LiterallyTheOne/deep-learning-with-keras/blob/main/src/6-preprocessing-and-augmentation/a2-augmentation.ipynb)

---

## Random flip tips

- The most common rotation is horizontal
- Use it when left and right rotation doesn't matter

---

## Random Rotation

- Rotates the input
- With the given factor

$[-factor * \pi, +factor * \pi]$

---

## Random Flip Example

- factor=2

$$[-0.2 * \pi, +0.2 * \pi]
= [-0.2 * 180^\circ, 0.2 * 180^\circ]
=\boxed{[-36^\circ, 36^\circ]}
$$

---

## Random Rotation in Keras

```python
from keras.layers import RandomRotation

random_rotation_layer = RandomRotation(0.2)

```

> See the outputs in
[this notebook](https://github.com/LiterallyTheOne/deep-learning-with-keras/blob/main/src/6-preprocessing-and-augmentation/a2-augmentation.ipynb)

---

## Random Rotation tips

- Make your model robust to the rotation

---

## Random Zoom

- Zooms in or zooms out
- Respect to the
  - `height_factor`
  - `width_factor`

---

## Random Zoom in Keras

```python
from keras.layers import RandomZoom

random_zoom_layer = RandomZoom(0.4, 0.2)

```

> See the outputs in
[this notebook](https://github.com/LiterallyTheOne/deep-learning-with-keras/blob/main/src/6-preprocessing-and-augmentation/a2-augmentation.ipynb)

---

## Random Zoom Tips

- Helps the model to handle scale changes
- Super effective in classification problems

---

## Random Translation

- Moves the target
- Respect to:
  - `height_factor`
  - `width_factor`

---

## Random Translation in Keras

```python
from keras.layers import RandomTranslation

random_translation_layer = RandomTranslation(0.2, 0.2)

```

> See the outputs in
[this notebook](https://github.com/LiterallyTheOne/deep-learning-with-keras/blob/main/src/6-preprocessing-and-augmentation/a2-augmentation.ipynb)

---

## Random Translation tips

- Simulates small camera movements
- It is super important for the tasks that position of the object doesn't matter

---

## Random Contrast

- Changes the contrast
- Respect to the `factor`

---

## Random Contrast in Keras

```python
from keras.layers import RandomContrast

random_contrast_layer = RandomContrast(0.4)
```

> See the outputs in
[this notebook](https://github.com/LiterallyTheOne/deep-learning-with-keras/blob/main/src/6-preprocessing-and-augmentation/a2-augmentation.ipynb)

---

## Random Contrast tips

- Helps us with the different lightning setups
- Useful in outdoor scenes and natural environments

---

## Random Brightness

- Changes the brightness
- Respect to the `factor`

---

## Random Brightness in Keras

```python
from keras.layers import RandomBrightness

random_brightness_layer = RandomBrightness(0.1)
```

> See the outputs in
[this notebook](https://github.com/LiterallyTheOne/deep-learning-with-keras/blob/main/src/6-preprocessing-and-augmentation/a2-augmentation.ipynb)

---

## Random Brightness tips

- Helps us with the different lightning environments
- Specially data's taken in the different times of the day in the nature

---

## Random Crop

- Crops randomly
- Respect to given:
  - `height`
  - `width`

---

## Random Crop in Keras

```python
from keras.layers import RandomCrop

random_crop_layer = RandomCrop(224, 224)

```

> See the outputs in
[this notebook](https://github.com/LiterallyTheOne/deep-learning-with-keras/blob/main/src/6-preprocessing-and-augmentation/a2-augmentation.ipynb)

---

## Random crop tips

- Simulates random object placements
- Extremely useful in large-scale training

---

## Add preprocessing and Augmentation layers to our model

<div class="columns">

```python
augmentation_layers = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomFlip("vertical"),
        layers.RandomZoom(0.1, 0.1),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomRotation(0.05),
    ]
)
```

```python
model = keras.Sequential(
    [
        layers.Input(shape=(3, 224, 224)),
        layers.Permute((2, 3, 1)),
        layers.Rescaling(1.0 / 255),
        augmentation_layers,
        layers.Lambda(preprocess_input),
        base_model,
        layers.Flatten(),
        layers.Dense(4, activation="softmax"),
    ]
)
```

</div>

---

## Model summary

<style scoped>
pre > code {
  font-size: 14px
}
</style>

```python
"""
--------
output: 

Model: "sequential_5"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ permute_2 (Permute)             │ (None, 224, 224, 3)    │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ rescaling (Rescaling)           │ (None, 224, 224, 3)    │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ sequential_4 (Sequential)       │ (None, 224, 224, 3)    │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ lambda (Lambda)                 │ (None, 224, 224, 3)    │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ mobilenetv2_1.00_224            │ (None, 7, 7, 1280)     │     2,257,984 │
│ (Functional)                    │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ flatten_2 (Flatten)             │ (None, 62720)          │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_2 (Dense)                 │ (None, 4)              │       250,884 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 2,508,868 (9.57 MB)
 Trainable params: 250,884 (980.02 KB)
 Non-trainable params: 2,257,984 (8.61 MB)

"""
```

---

## Your turn

- choose the correct preprocessings
  - Respect to your model and dataset
- choose the correct augmentations
  - Respect to your model and dataset
- Train some epochs
- Analyze the outputs

---

## Link to the tutorial and materials

![w:400](qr-code-1.webp)
