# Day 56 — Approach

## Chat format

```
<|user|>\n{prompt}\n<|assistant|>          ← prompt (ends at the assistant marker)
\n{answer}<|end|>                           ← completion (non-empty answer)
<|end|>                                     ← completion (empty answer)
```

- The model is trained to write the newline after `<|assistant|>` itself, so inference prompts
  must end exactly at `<|assistant|>`.
- Special token IDs: user 50257, assistant 50258, end 50259, pad 50260. Each is asserted to encode
  to exactly one ID.
- A **dedicated** pad token: masking targets equal to the pad ID can never remove real `<|end|>`
  targets (the common pad = end-of-text shortcut would, and the model would never learn to stop).

## Encoding checks

- Prompt and completion are encoded separately so `prompt_length` gives the exact boundary;
  asserted equal to encoding the whole string (join test on edge cases: leading space, leading
  newline, empty answer).
- Overlong sequences are rejected rather than truncated, so no example loses its answer.

## The loss mask

After the shift (inputs = tokens 0…L−2, targets = tokens 1…L−1), target position *i* holds token
*i*+1. A target counts when **i ≥ P − 1** (P = prompt length) **and** it is not padding.

```
target:  \n   Hi   \n  <|assistant|>  \n   Hello  <|end|>
mask:     0    0    0        0         1     1       1
```

Checks in the batching code: mask is 0 on every pad target; per-example mask sum equals the
independently counted completion length; mask sum is never 0 (no 0/0 NaN).

**Masked loss** = Σ(per-token loss × mask) ÷ Σ mask, from logits computed with no `labels=`
argument (Hugging Face would shift labels a second time). Verified against `ignore_index` in
float64: difference 0.0.

**Unmasked objective** (ablation): every non-pad target counts. Validation is always answer-masked
for both, so the two runs are compared on the same metric.

## Initializing the new embedding rows

GPT-2 ties input and output embeddings, so a new token's row is also its output score.

| Initialization | Initial masked loss | Answer tokens | `<|end|>` |
|---|---|---|---|
| Random (`mean_resizing=False`) | 67.6 | 86.8 | 5.4 |
| Mean of existing rows | 6.79 | 4.25 | 15.0 |

Under random initialization, real-token logits averaged −82.7 at their maximum while the new tokens
scored +1.4; the model's top prediction was `<|pad|>` or `<|assistant|>`. Restricted to the original
vocabulary, the same model's loss was 4.79 — the pretrained knowledge was intact, outscored by the
new rows. **Mean initialization is used for all training.**

## Experiment design

- Both runs start from one saved mean-initialized checkpoint, with the same seed and shuffle order.
- Per epoch: answer loss, `<|end|>` loss, `<|end|>` top-1 (teacher-forced).
- Best checkpoint chosen by combined validation loss (see learnings: this hid answer-loss overfitting).
- Generation: explicit greedy loop with KV cache; stops at `<|end|>` or 40 tokens.
- Continuation ablation: last checkpoint, exactly 40 tokens with **no** stopping; counts `<|user|>`
  after the first `<|end|>`.
- Base GPT-2 stop rate uses its native end-of-text token on `Question:/Answer:` prompts — descriptive
  only, since base GPT-2 cannot emit the custom `<|end|>`.
- Held-out fact: the training data is checked for "Pakistan", "Islamabad" and "Karachi".