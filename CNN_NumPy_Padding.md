# Zero Padding with NumPy in the CNN Demo

In [CNN_Demo.ipynb](CNN_Demo.ipynb), this line adds a one-pixel border of zeros around each image.

```python
padded = np.pad(batch, ((0, 0), (1, 1), (1, 1)))
```

The shape of `batch` is `(number of images, height, width)`. Each pair tells NumPy how much padding to add **before** and **after** the corresponding axis. By default, NumPy fills the added entries with zeros.

| Axis | Padding | Effect |
| --- | --- | --- |
| Number of images | `(0, 0)` | Keeps the number of images the same |
| Height | `(1, 1)` | Adds one row of zeros above and below each image |
| Width | `(1, 1)` | Adds one column of zeros to the left and right of each image |

## Why is the first pair `(0, 0)`?

The notebook starts with one 8 × 8 image. The expression `image[None]` gives it a batch axis, so its shape becomes `(1, 8, 8)`. Padding just the height and width gives `(1, 10, 10)`.

**If you change the first pair to `(1, 1)`, NumPy adds one all-zero image before the original image and one after it.** The result is now `(3, 10, 10)`. The same rule applies to larger batches. For example, a batch of five images would grow to seven.

```python
import numpy as np

batch = np.ones((1, 8, 8), dtype=int)

spatial_only = np.pad(batch, ((0, 0), (1, 1), (1, 1)))
print(spatial_only.shape)  # (1, 10, 10)

all_axes = np.pad(batch, ((1, 1), (1, 1), (1, 1)))
print(all_axes.shape)  # (3, 10, 10)
assert np.all(all_axes[0] == 0)
assert np.all(all_axes[-1] == 0)
```

## Why does the output stay 8 × 8?

A 3 × 3 filter moves one pixel at a time (stride 1) across the padded 10 × 10 image. It fits at `10 - 3 + 1 = 8` positions in each direction, so each filter produces an **8 × 8 feature map**. The filter slides within each image, so the notebook uses `(0, 0)` on the batch axis even when processing multiple images.
