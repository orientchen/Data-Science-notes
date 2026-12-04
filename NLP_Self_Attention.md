# Self-Attention in the Café Review Walkthrough

In [Step 4 of the NLP notebook](NLP_Cafe_Review_Walkthrough.ipynb), we compute one self-attention output for **good** in “coffee was not good.” Self-attention lets the representation of a token incorporate information from tokens in the same sequence.

## 1. Compare the query with each key

```python
from math import exp

words = ["coffee", "was", "not", "good"]
query = 1.0
keys = [0.0, 0.0, 2.0, 1.0]
values = [0.0, 0.0, -1.0, 1.0]

scores = [query * key for key in keys]
```

The query belongs to **good**, the token whose representation we are updating. Each token has a key and a value. Comparing the query with a key gives a score for that token. The demo uses one-dimensional vectors, so each comparison is a multiplication. The scores are `[0.0, 0.0, 2.0, 1.0]`. The word **not** gets the highest score because we assigned it the largest key in this example.

## 2. Turn the scores into attention weights

```python
exponentials = [exp(score - max(scores)) for score in scores]
total = sum(exponentials)
weights = [value / total for value in exponentials]
```

This calculation is **softmax**. Subtracting the maximum shifts the scores to `[-2.0, -2.0, 0.0, -1.0]`. The shift keeps the exponentials numerically stable and leaves the final weights unchanged. Exponentiating and dividing by their sum produces positive weights that add up to 1.

### Worked calculation for `not`

1. The score for `not` is `2.0`, which is also the maximum score. Its exponential is `exp(2.0 - 2.0) = 1.0`.
2. The four exponentials for `coffee`, `was`, `not`, and `good` are approximately `[0.1353, 0.1353, 1.0000, 0.3679]`. Their total is approximately `1.6385`.
3. For `not`, the list comprehension divides `1.0000` by that total. Its attention weight is approximately **`1.0000 / 1.6385 = 0.6103`**.

The comprehension repeats the division for each token using the same total. The loop variable `value` here is an entry in `exponentials`. The separate `values` list is used in the next step to compute the weighted sum.

| Token | Score | Attention weight (rounded) | Value |
| --- | ---: | ---: | ---: |
| coffee | 0.0 | 0.083 | 0.0 |
| was | 0.0 | 0.083 | 0.0 |
| not | 2.0 | 0.610 | −1.0 |
| good | 1.0 | 0.225 | +1.0 |

## 3. Combine the values

Multiply each attention weight in the table by the value in the same row.

| Token | Weight × value | Contribution |
| --- | --- | ---: |
| coffee | `0.083 × 0.0` | `0.000` |
| was | `0.083 × 0.0` | `0.000` |
| not | `0.610 × (−1.0)` | `−0.610` |
| good | `0.225 × (+1.0)` | `+0.225` |

Adding the four contributions gives `0.000 + 0.000 − 0.610 + 0.225 = −0.385` using the rounded weights in the table. The code below uses the full-precision weights and displays `−0.386` when rounded to three decimal places.

```python
mixed_value = sum(weight * value for weight, value in zip(weights, values))

print(f"Weighted sum: {mixed_value:.3f}")
assert abs(sum(weights) - 1) < 1e-10
```

The **key** helps determine how much weight a token receives. The **value** is what the token contributes after its weight is applied. Here, **coffee** and **was** have nonzero weights, but their values are zero. The weighted sum is the new contextual feature for **good** in this toy calculation. The assertion checks the sum of the unrounded weights within a small floating-point tolerance.

## Why is it called self-attention?

The query, keys, and values all come from the **same input sequence**. In a trained Transformer, learned projections produce query, key, and value vectors from token representations. An attention layer computes an output for each token position. This demo isolates one position and uses hand-chosen numbers so you can follow each step.

**Try it:** Change the key for **not** from `2.0` to `0.0`. How do its attention weight and the contextual feature for **good** change?
