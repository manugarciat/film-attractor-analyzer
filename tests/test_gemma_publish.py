import numpy as np
from src.gemma_publish import ranks


def test_rank_counts_duplicate_caption_once():
    text = np.array([[1,0], [1,0], [0,1]])
    rank, n = ranks(text[[1,2,2]], text, ["a","a","b"])
    assert n == 2
    assert rank.tolist() == [1,2,1]
