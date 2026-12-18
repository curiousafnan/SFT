# Day 56 — Instruction Tuning (SFT): Problem Statement

## The problem

A pretrained language model continues text; it does not answer. Given
`Question: What is the capital of Pakistan?\nAnswer:`, base GPT-2 produced
" The capital of Pakistan is Karachi.\nSource: http://www.cnn.com/…" and kept going — wrong, and
with no notion of where an answer ends. On 40 validation prompts it stopped (native end-of-text)
within 40 tokens **0 times**.

## Why the obvious approach fails

Pretraining text has no request → response → stop structure, so nothing teaches the model to
produce one answer and then end. Training on chat data with the loss on **every** token would
also teach the model to write the user's side of the conversation.

## The shape of the fix

1. A chat template with dedicated tokens: `<|user|>`, `<|assistant|>`, `<|end|>`, plus `<|pad|>`.
2. Supervised fine-tuning on prompt/answer pairs.
3. **Loss masking:** only answer targets (including `<|end|>`) count toward the loss. The prompt
   is still read through attention; it is never graded.

## How we will know it worked

- Stop rate: share of validation prompts that emit `<|end|>` within 40 tokens.
- Per-token `<|end|>` loss and top-1 accuracy on validation, tracked separately from answer tokens.
- A masked vs unmasked comparison from the same starting checkpoint.
- A held-out fact (Pakistan's capital, absent from the data) to separate format from knowledge.

## Setup and compute (Rule 17)

- Base model: GPT-2 124M (`openai-community/gpt2`), vocabulary expanded to 50,261
- Data: 360 training / 40 validation prompt-answer pairs (AI-assisted), single-turn
- Training: AdamW, lr 5e-5, batch 8, 5 epochs (225 steps), max length 128, seed 42
- Hardware: CPU; ~7 minutes per training run (449 s masked, 414 s unmasked)