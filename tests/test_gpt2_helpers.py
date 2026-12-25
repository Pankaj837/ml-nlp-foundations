"""Stage 04 helper test. Skipped unless the deep-learning stack is installed; it never downloads a model."""

import math

import pytest

pytest.importorskip("transformers")
pytest.importorskip("datasets")

import torch  # noqa: E402
from gpt2_next_word import mask_padding, token_perplexity  # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel  # noqa: E402


def test_mask_padding_uses_attention_mask():
    input_ids = [[10, 11, 50256, 50256], [50256, 7, 8, 9]]
    attention_mask = [[1, 1, 0, 0], [1, 1, 1, 1]]
    # Padding is masked; a real end-of-text token (same id as the pad token) is kept.
    assert mask_padding(input_ids, attention_mask) == [[10, 11, -100, -100], [50256, 7, 8, 9]]


def test_token_perplexity_weights_every_token_equally():
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=20, n_positions=8, n_embd=16, n_layer=1, n_head=2)).eval()
    # A long line (7 predicted tokens) and a short one (1 predicted token), padded to 8.
    ids = [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 0, 0, 0, 0, 0, 0]]
    mask = [[1] * 8, [1, 1, 0, 0, 0, 0, 0, 0]]
    labels = mask_padding(ids, mask)
    rows = [{"input_ids": i, "attention_mask": m, "labels": y} for i, m, y in zip(ids, mask, labels, strict=True)]
    with torch.no_grad():
        line_losses = [model(**{key: torch.tensor([value]) for key, value in row.items()}).loss.item() for row in rows]

    expected = math.exp((7 * line_losses[0] + 1 * line_losses[1]) / 8)
    assert token_perplexity(model, rows, batch_size=1) == pytest.approx(expected, rel=1e-5)
    assert token_perplexity(model, rows, batch_size=2) == pytest.approx(expected, rel=1e-5)
    # exp of the mean of per-batch mean losses (what exp(eval_loss) is) gives a different number.
    assert math.exp(sum(line_losses) / 2) != pytest.approx(expected, rel=1e-3)
