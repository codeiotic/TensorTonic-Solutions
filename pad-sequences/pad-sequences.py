import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code here
    # sizes = [len(seq) for seq in seqs]
    # if max_len is None and len(sizes) is not 0:
    #    max_len = max(sizes)
    # elif max_len is None and len(sizes) is 0:
    #    max_len = 0

    if not seqs:
        return np.array([], dtype=int).reshape(0, 0)

    if max_len is None:
        max_len = max(len(seq) for seq in seqs)

    for seq in seqs:
        more_elems = max_len - len(seq)

        if more_elems >= 0:
            for i in range(more_elems):
                seq.append(pad_value)
        else:
            for i in range(abs(more_elems)):
                seq.pop()

    return np.asarray(seqs, dtype=int).reshape(len(seqs), max_len)