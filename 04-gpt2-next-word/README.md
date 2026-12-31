# 04 — GPT-2 Next-Word Prediction (Final Project)

[`gpt2_next_word.py`](gpt2_next_word.py) fine-tunes **GPT-2** as a next-word predictor on **WikiText-2**.

- Drops WikiText-2's empty lines (they contain no tokens to learn from and can make a batch's loss NaN)
- Tokenizes each line to 64 tokens, using GPT-2's end-of-text token for padding, and masks padding out of the loss
  (`-100` labels)
- Fine-tunes `GPT2LMHeadModel` for 1 epoch with the Hugging Face `Trainer` (seed 42, no intermediate checkpoints)
- Evaluates the validation split two ways: `exp(eval_loss)` from the `Trainer`, and the token-weighted **perplexity**
  (exp of the total loss over all predicted tokens divided by their number)
- `predict_next_words(prompt)` greedily continues a prompt by 5 tokens through a `text-generation` pipeline, e.g.
  "Machine learning is …"

## Result

| GPT-2 on the validation split | Perplexity (lower is better) | `exp(eval_loss)` |
|---|---|---|
| Before fine-tuning | 81.7 | 84.7 |
| After 1 epoch | **35.1** | 30.1 |

One run (seed 42, December 2026; about 20 minutes on a laptop RTX 3050). Perplexity is taken over all 106,813 predicted
tokens. `exp(eval_loss)` from the `Trainer` is a different number and should not be quoted as perplexity: its
`eval_loss` averages over batches of 2 lines, so short lines count as much as long ones, and divides by all tokens of a
line, including the first one, which is never predicted. The first makes the untuned model look worse here, the second
makes every loss look smaller.

Each line is scored on its own and cut to 64 tokens. That cuts 57% of the validation lines and keeps only 44% of their
tokens, so these values are not comparable with published WikiText-2 perplexities, which use long running context. The
fine-tuned model continues "Machine learning is" with "a technique that has been".

```bash
python gpt2_next_word.py      # a GPU is strongly recommended
```
