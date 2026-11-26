# %%
# -------------------[ Setup ]-------------------
import os

os.environ["KERAS_BACKEND"] = "torch"

# %%
# -------------------[ Imports ]-------------------
from pathlib import Path

import kagglehub
import keras
import torch
from keras import layers
from keras.applications import MobileNetV2
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder

# %%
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

# %%
# -------------------[ show a batch of data ]-------------------
fig, axes = plt.subplots(3, 4)

axes_ravel = axes.ravel()

images, labels = next(iter(train_loader))

for i, (image, label) in enumerate(zip(images, labels)):
    axes_ravel[i].imshow(transforms.ToPILImage()(image))
    axes_ravel[i].set_axis_off()
    axes_ravel[i].set_title(f"{label}")

# %%
# -------------------[ Simple model ]-------------------
model = keras.Sequential(
    [
        layers.Input((3, 224, 224)),
        layers.Flatten(),
        layers.Dense(4, activation="softmax"),
    ],
)

# %%
print(model.summary())

# %%
# -------------------[ pass data to the model ]-------------------
result = model(images)
print(result.shape)

# %%
# -------------------[ Compile ]-------------------
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# %%
# -------------------[ Train the model ]-------------------
model.fit(
    train_loader,
    validation_data=val_loader,
    epochs=3,
)

# %%
# -------------------[ Test the model ]-------------------
result = model.evaluate(test_loader)
print(result)

# %%
# -------------------[ Load MobileNetV2 ]-------------------
base_model = MobileNetV2(
    include_top=False,
    input_shape=(224, 224, 3),
)

base_model.trainable = False

# %%
# -------------------[ Transfer learning ]-------------------
model = keras.Sequential(
    layers=[
        layers.Input((3, 224, 224)),
        layers.Permute((2, 3, 1)),
        base_model,
        layers.Flatten(),
        layers.Dense(4, activation="softmax"),
    ],
)

# %%
# -------------------[ Complie the model ]-------------------
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# %%
# -------------------[ Model summary ]-------------------
print(model.summary())

# %%
# -------------------[ Fit the model  ]-------------------
model.fit(
    train_loader,
    epochs=5,
    validation_data=val_loader,
)

# %%
# -------------------[ test the model ]-------------------
result = model.evaluate(test_loader)
print(result)

# %%
# -------------------[ Ramin Zarebidoky ]-------------------
# -------------------[ LiterallyTheOne.github.io ]-------------------
