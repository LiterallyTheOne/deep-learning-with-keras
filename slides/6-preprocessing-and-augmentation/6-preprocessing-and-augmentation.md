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

## Link to the tutorial and materials

![w:400](qr-code-1.webp)
