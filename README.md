# Day 56 — Instruction Tuning (SFT) on GPT-2

Turns base GPT-2 (124M) into a model that answers and stops: a chat template with new special
tokens, loss masking so only answer tokens are graded, and a masked vs unmasked comparison from the
same starting checkpoint.

## Chat format

```
<|user|>\n{prompt}\n<|assistant|>\n{answer}<|end|>
```

Only the completion (`\n{answer}<|end|>`) contributes to the loss. Padding uses a dedicated
`<|pad|>` token, so masking padding can never mask the stop token.

## Results — single seed, 360 training / 40 validation examples

| | Base GPT-2 | Masked SFT | Unmasked SFT |
|---|---|---|---|
| Stop rate (40 prompts, 40 tokens) | 0% | **100%** | **100%** |
| `<|end|>` validation loss: start → best | — | 15.56 → 0.09 | 15.56 → 0.59 |
| Best validation loss | — | 1.326 | 1.397 |
| Pakistan's capital (held out of training) | Karachi | Lisbon | Nairobi |

- SFT taught the **format** in a few epochs: every validation prompt now ends with `<|end|>`.
- It did not teach **knowledge**: answers are fluent, short, and often wrong.
- The masked/unmasked difference is within one-seed noise; the `<|user|>`-after-`<|end|>` test could
  not detect masking effects because the data is single-turn (see learnings).

## Finding: initializing new tokens

| New embedding rows | Initial loss |
|---|---|
| Random | 67.6 |
| Mean of existing rows | 6.8 |

GPT-2's real-token logits sit far below zero (max ≈ −83 on average); a near-zero random row scores
≈ +1.4 and wins everywhere. Mean initialization fixes it.

## Key insight

A single overall loss can hide the token that matters most. The first run's loss fell while the
model never learned to stop (0/40); the final run's combined loss fell while answer-token loss was
already rising. Track the stop token and the answer tokens separately.