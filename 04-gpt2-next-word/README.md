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

| GPT-2 on the validation split | Loss | exp(loss) (lower is better) |
|---|---|---|
| Before fine-tuning | 4.439 | 84.7 |
| After 1 epoch | 3.406 | **30.1** |

One run (seed 42, December 2026). These are `exp(eval_loss)` from the `Trainer`, not per-token perplexity:
`eval_loss` is the mean, over validation batches of 2 lines, of each batch's mean token loss, so a batch of two short
lines counts as much as a batch of two long ones. The script now also prints the token-weighted perplexity, which was
not measured for this run. Each line is scored on its own and cut to 64 tokens, so these values are not comparable
with published WikiText-2 perplexities, which use long running context. The fine-tuned model continues "Machine learning
is" with "a technique that has been".

```bash
python gpt2_next_word.py      # a GPU is strongly recommended
```
