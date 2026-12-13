"""Stage 04 helper test. Skipped unless the deep-learning stack is installed; it never downloads a model."""

import pytest

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from gpt2_next_word import mask_padding  # noqa: E402


def test_mask_padding_uses_attention_mask():
    input_ids = [[10, 11, 50256, 50256], [50256, 7, 8, 9]]
    attention_mask = [[1, 1, 0, 0], [1, 1, 1, 1]]
    # Padding is masked; a real end-of-text token (same id as the pad token) is kept.
    assert mask_padding(input_ids, attention_mask) == [[10, 11, -100, -100], [50256, 7, 8, 9]]
