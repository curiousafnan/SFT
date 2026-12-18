# Day 56 — Learnings

## Key concepts

**What loss masking changes:** which targets contribute to the loss and gradients. It does not
change the architecture, the input sequence, or causal attention — the prompt is still read, just
never graded. Two different masks: the causal mask controls what a position can *see* (training
and generation); the loss mask controls which predictions are *graded* (training only).

**SFT teaches format, not knowledge.** It teaches the model how to respond and when to stop. Facts
come from pretraining; SFT cannot add a fact the base model lacks, and putting one in the data
only memorizes that answer.

## Results — single seed (42)

| | Base GPT-2 | Masked SFT | Unmasked SFT |
|---|---|---|---|
| Stop rate, 40 validation prompts | 0% (native EOS) | **100%** | **100%** |
| Best validation loss (epoch) | — | 1.326 (5) | 1.397 (4) |
| `<|user|>` after `<|end|>`, 40-token continuation | — | 0 / 40 | 0 / 40 |
| Pakistan's capital (held out) | "Karachi", kept generating | "Lisbon", stopped | "Nairobi", stopped |

Masked vs unmasked validation loss: a 0.07 gap on one seed — a tie.

### Per-epoch validation, masked run

| Epoch | Answer loss | `<|end|>` loss | `<|end|>` top-1 |
|---|---|---|---|
| 0 | 3.329 | 15.56 | 0% |
| 1 | 1.529 | 10.28 | 0% |
| 2 | **1.499** | 3.56 | 85% |
| 3 | 1.508 | 0.70 | 95% |
| 4 | 1.648 | 0.035 | 100% |
| 5 | 1.618 | 0.093 | 100% |

Unmasked run: answer loss 3.329 → 1.691 → 1.608 → 1.608 → **1.587** → 1.702; `<|end|>` loss
15.56 → 10.10 → 3.52 → 0.82 → 0.59 → 0.44.

### What the results show

1. **Format learned fast.** `<|end|>` started at 15.6 nats — above ln V ≈ 10.8, because the
   mean-initialized row scores like an average token while GPT-2's hidden state at the end of an
   answer strongly favours a specific real token. By epoch 4 it was predicted correctly at every
   validation answer end.
2. **Knowledge not learned.** The tuned model stops cleanly and is usually wrong: Austria → "Rome",
   Mona Lisa → "Lisa", 54 − 37 → "2", Pakistan → "Lisbon". Base GPT-2 was already wrong on Pakistan.
   Stop rate measures format, not correctness.
3. **The combined validation loss hid overfitting on answers.** Answer loss was lowest at epoch 2
   (1.499) and rose to 1.618 by epoch 5; the combined loss kept falling only because `<|end|>` was
   still improving. The "best" checkpoint (epoch 5) was chosen by that combined number.

### Why the `<|user|>` ablation detected nothing

The data is single-turn: every example ends at `<|end|>`, followed only by padding, which is masked.
Neither model ever saw `<|end|>` followed by `<|user|>`, so neither could learn that transition. The
test could not fire — a design error in the checklist, not evidence about masking.

Qualitative hint only: in continuations, the unmasked model produced prompt-style text after
`<|end|>` ("What is 2 * 4?", "Capitalize the first letter only: …") — text that appears only on the
user side of the data.

## Bugs and findings, and how they were found

1. **Random initialization of new tokens:** loss 71 on the first run, far above ln V. The logit
   comparison confirmed the new rows outscored every real token. Fixed with mean initialization.
2. **Combined loss hides the stop token:** the first run (batch 32, 3 epochs, 36 steps) reached
   validation loss 3.15 with a **0/40** stop rate — greedy generations looped. Found by measuring
   stop rate, then logging `<|end|>` loss separately.
3. **Off-by-one boundary, checked:** the mask table showed the newline after `<|assistant|>` as
   counted; traced to `format_completion` owning that newline — a design decision, not a bug.
4. **Two settings changed at once** between the first and current run (batch 32 → 8, epochs 3 → 5),
   so the improvement cannot be attributed to either alone.

## Predictions

`predictions.json` contains unedited template text ("Suggested prediction … edit before running").
No predictions were made before these runs.

## Tool-assisted

Dataset preparation, coding, debugging, experiment setup, visualization and notebook organization
were AI-assisted. I ran the experiments and developed my understanding through implementation and
discussion.

## Open items

- **Prompt-token loss on validation, masked vs unmasked** — the measurement that can show what
  masking changes with single-turn data
- Multi-turn data, to make the `<|user|>`-after-`<|end|>` test meaningful
- Answer-accuracy metric alongside stop rate
- Choose checkpoints by answer loss, reported separately from `<|end|>` loss
- Three seeds before comparing masked and unmasked
- Spot-check the AI-generated examples by hand