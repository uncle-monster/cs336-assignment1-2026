import os
from .pretokenization import pre_tokenization_parallel
from .pretokenization import pre_tokenization_serial


def tuple_to_bytes(
    input: tuple[bytes, ...],
) -> bytes:
    return b"".join(input)


def chosen_pair_tuple_not_found(
    pre_token: tuple[bytes, ...],
    chosen_pair_tuple: tuple[bytes, bytes],
) -> bool:
    result = True
    for i in range(len(pre_token)):
        if i < len(pre_token) - 1 and (pre_token[i], pre_token[i + 1]) == chosen_pair_tuple:
            result = False
            break
    return result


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
    pre_tokens = pre_tokenization_parallel(input_path, special_tokens)

    """3.Merges
    inputs:
        pre_tokens (dict[tuple[bytes, ...], int])
        vocab_size (int)
    outputs:
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
    """
    merges = []
    counts = {}
    for pre_token, num in pre_tokens.items():
        pair_list = [(pre_token[i], pre_token[i + 1]) for i in range(len(pre_token) - 1)]
        for pair in pair_list:
            if pair in counts:
                counts[pair] += num
            else:
                counts[pair] = num
    while len(vocab) < vocab_size:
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
            if chosen_pair_tuple_not_found(pre_token, chosen_pair_tuple):
                if tuple(pre_token) in new_pre_tokens:
                    new_pre_tokens[tuple(pre_token)] += num
                else:
                    new_pre_tokens[tuple(pre_token)] = num
            else:
                i = 0
                while i < len(pre_token):
                    if i < len(pre_token) - 1 and (pre_token[i], pre_token[i + 1]) == chosen_pair_tuple:
                        new_pre_token.append(vocab[len(vocab) - 1])
                        i += 2
                        """"update counts{} [x,a,b,c]->[x,ab,c]"""
                        if len(new_pre_token) > 1:
                            if (new_pre_token[len(new_pre_token) - 2], vocab[len(vocab) - 1]) in counts:
                                counts[(new_pre_token[len(new_pre_token) - 2], vocab[len(vocab) - 1])] += num
                            else:
                                counts[(new_pre_token[len(new_pre_token) - 2], vocab[len(vocab) - 1])] = num
                            counts[(new_pre_token[len(new_pre_token) - 2], chosen_pair_tuple[0])] -= num
                            """del if =0"""
                            if counts[(new_pre_token[len(new_pre_token) - 2], chosen_pair_tuple[0])] == 0:
                                del counts[(new_pre_token[len(new_pre_token) - 2], chosen_pair_tuple[0])]
                        if i < len(pre_token):
                            if (vocab[len(vocab) - 1], pre_token[i]) in counts:
                                counts[(vocab[len(vocab) - 1], pre_token[i])] += num
                            else:
                                counts[(vocab[len(vocab) - 1], pre_token[i])] = num
                            counts[(chosen_pair_tuple[1], pre_token[i])] -= num
                            """del if =0"""
                            if counts[(chosen_pair_tuple[1], pre_token[i])] == 0:
                                del counts[(chosen_pair_tuple[1], pre_token[i])]
                        counts[chosen_pair_tuple] -= num
                        """del if =0"""
                        if counts[chosen_pair_tuple] == 0:
                            del counts[chosen_pair_tuple]

                    else:
                        new_pre_token.append(pre_token[i])
                        i += 1
                if tuple(new_pre_token) in new_pre_tokens:
                    new_pre_tokens[tuple(new_pre_token)] += num
                else:
                    new_pre_tokens[tuple(new_pre_token)] = num
        pre_tokens = new_pre_tokens
    return (vocab, merges)
