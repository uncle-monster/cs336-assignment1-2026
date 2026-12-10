import os
from .pretokenization import pre_tokenization


def tuple_to_bytes(
    input: tuple[bytes, ...],
) -> bytes:
    return b"".join(input)


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a BPE tokenizer.

    Args:
        input_path: Path to a text file containing BPE training data.
        vocab_size: Maximum final vocabulary size, including:
            - Initial byte vocabulary.
            - Tokens produced by merging.
            - Special tokens.
        special_tokens: Strings to add to the vocabulary.
            Treat them as hard boundaries to prevent merges across
            their spans. Exclude them from merge statistics.

    Returns:
        vocab: dict[int, bytes]
            Mapping from token IDs to their corresponding byte sequences.

        merges: list[tuple[bytes, bytes]]
            BPE merges in order of creation. Each tuple (token1, token2)
            represents the merging of token1 and token2.
    """

    """1.Vocabulary initialization"""

    vocab = {i: bytes([i]) for i in range(256)}
    for string in special_tokens:
        assert len(vocab) < vocab_size
        vocab[len(vocab)] = string.encode("utf-8")

    """2.Pre-tokenization
    inputs:
        input_path(str | os.PathLike)
        special_tokens (list[str])
    outputs:
        pre_tokens (dict[tuple[bytes, ...], int])
    """
    pre_tokens = pre_tokenization(input_path, special_tokens)

    """3.Merges
    inputs:
        pre_tokens (dict[tuple[bytes, ...], int])
        vocab_size (int)
    outputs:
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
    """
    merges = []
    while len(vocab) < vocab_size:
        counts = {}
        for pre_token, num in pre_tokens.items():
            pair_list = [(pre_token[i], pre_token[i + 1]) for i in range(len(pre_token) - 1)]
            for pair in pair_list:
                if pair in counts:
                    counts[pair] += num
                else:
                    counts[pair] = num
        """if counts are empty, s.t. no more pair, 
        then end training
        """
        if len(counts) == 0:
            break

        chosen_pair_tuple = max(counts, key=lambda pair: (counts[pair], pair))
        merges.append(chosen_pair_tuple)
        vocab[len(vocab)] = tuple_to_bytes(chosen_pair_tuple)
        new_pre_tokens = {}
        for pre_token, num in pre_tokens.items():
            new_pre_token = []
            i = 0
            while i < len(pre_token):
                if i < len(pre_token) - 1 and (pre_token[i], pre_token[i + 1]) == chosen_pair_tuple:
                    new_pre_token.append(vocab[len(vocab) - 1])
                    i += 2
                else:
                    new_pre_token.append(pre_token[i])
                    i += 1
            if tuple(new_pre_token) in new_pre_tokens:
                new_pre_tokens[tuple(new_pre_token)] += num
            else:
                new_pre_tokens[tuple(new_pre_token)] = num
        pre_tokens = new_pre_tokens
    return (vocab, merges)
