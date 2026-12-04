# Vertical and horizontal edge filters in the CNN demo

In [CNN_Demo.ipynb](CNN_Demo.ipynb), the order of the two matrices in `kernels` determines which output channel contains each filter's response.

```python
kernels = np.array([
    # kernels[0] detects vertical edges by comparing left and right.
    [[-1, 0, 1],
     [-2, 0, 2],
     [-1, 0, 1]],

    # kernels[1] detects horizontal edges by comparing top and bottom.
    [[-1, -2, -1],
     [ 0,  0,  0],
     [ 1,  2,  1]],
], dtype=float) / 4
```

The vertical filter has negative weights on the left and positive weights on the right. It responds positively when the right side is brighter. The horizontal filter has negative weights on top and positive weights on the bottom. It responds positively when the bottom is brighter. The name describes the direction of the **edge**, so a vertical edge is detected by comparing brightness across it from left to right.

## Follow each filter through the code

| Stage | Vertical edges (channel 0) | Horizontal edges (channel 1) |
| --- | --- | --- |
| Filter weights | `kernels[0]` | `kernels[1]` |
| Convolution output | `responses[0]` | `responses[1]` |
| After ReLU | `activated[0]` | `activated[1]` |
| Figure | Top row | Bottom row |

`np.einsum("nhwij,fij->nfhw", patches, kernels)` applies **both** filters to every image patch. Here, `n` indexes images, `f` indexes filters, `h` and `w` index output rows and columns, and `i` and `j` index positions within a patch. Summing over `i` and `j` gives one value for each image, filter, and output location.

## Two uses of `[0]`

```python
responses = convolve(image[None])[0]
```

`image[None]` adds a batch dimension, so `convolve` returns an array of shape `(1, 2, 8, 8)`. The trailing `[0]` selects the **first image**, leaving `responses` with shape `(2, 8, 8)`. In `responses[0]`, the first axis is now the **filter axis**, so `[0]` selects the vertical feature map.

## Check one output value by hand

At the same output row and column, multiply the 3 × 3 patch by either filter and sum the nine products.

```python
row, col = 3, 3
patch = np.pad(image, 1)[row:row + 3, col:col + 3]

vertical = (patch * kernels[0]).sum()
horizontal = (patch * kernels[1]).sum()

assert np.isclose(vertical, responses[0, row, col])
assert np.isclose(horizontal, responses[1, row, col])
```

These checks use the convolution output before ReLU. ReLU replaces negative values with zero independently in each channel.
