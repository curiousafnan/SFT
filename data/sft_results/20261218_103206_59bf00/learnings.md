# Learnings

- The old run used batch size 32 and 3 epochs (36 steps), reached validation loss 3.1453, and stopped correctly on 0/40 prompts.
- This run uses batch size 8 and 5 epochs (225 steps per SFT model). Both settings changed from the old run, so differences cannot be attributed to either setting alone.
- No prediction was recorded before the original base Pakistan generation; that run is not a prospective test.
- New embedding rows are untrained at initialization. Random initialization can dominate the original vocabulary logits; mean-based initialization is used for both SFT runs.
- Earlier random-initialization diagnostic reported mean max original/new logits of approximately -82.7/+1.4 and original-vocabulary-only loss 4.79.
- The prompt ends at the assistant marker; the answer includes its leading newline when nonempty and ends with END. Empty answers contain only END.
- Validation uses the same answer-only loss for both training objectives. END top-1 is measured with teacher forcing, not free generation.
- Base native EOS and SFT custom END stop rates are descriptive, not identical token events; the base model cannot emit the custom END ID.
- The continuation ablation uses last-epoch models after identical update counts, generates exactly 40 tokens, and counts USER only after the first END. Conditional rates are undefined when no outputs emit END.
- The Pakistan fact is excluded from training; a correct answer alone would not prove factual learning from SFT.
- All results are single seed. Stop rate measures emission of END, not overall answer correctness.

Current seed: 42
Random initial diagnostic loss: 67.6123
Mean initial diagnostic loss: 6.7872
Base native EOS stop rate: 0.0%

**masked SFT**
- Initial validation loss: 5.6698
- Initial END loss: 15.5611
- Best epoch: 5
- Best validation loss: 1.3259
- Best END loss: 0.0929
- Last END loss: 0.0929
- Best stop rate: 100.0%
- USER after END (last checkpoint): 0/40
- Held-out fact output: '\nLisbon.'
- Fact exact-match: False; stopped: True

**unmasked SFT**
- Initial validation loss: 5.6698
- Initial END loss: 15.5611
- Best epoch: 4
- Best validation loss: 1.3967
- Best END loss: 0.5930
- Last END loss: 0.4405
- Best stop rate: 100.0%
- USER after END (last checkpoint): 0/40
- Held-out fact output: '\nNairobi.'
- Fact exact-match: False; stopped: True
