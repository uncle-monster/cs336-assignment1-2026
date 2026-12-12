from __future__ import annotations
from .pretokenization import pre_tokenization_parallel
import json
import os
from collections.abc import Iterator, Iterable
import regex as re


def read_str_from_path(
    input_path: str | os.PathLike,
    start: int | None = None,
    end: int | None = None,
) -> str:
    with open(input_path, "rb") as f:
        if start is None:
            start = 0
        f.seek(start)

        if end is None:
            chunk = f.read()
        else:
            chunk = f.read(end - start)

        chunk = chunk.decode("utf-8", errors="ignore")
    return chunk


def str_worker_pretoken_iter(
    input_str: str,
    special_tokens: list[str] | None,
) -> Iterator[tuple[bytes, ...] | bytes]:
    """把str转成pre_token iterator"""
    if special_tokens:
        sorted_tokens = sorted(special_tokens, key=len, reverse=True)
        PAT_special_token = "|".join(re.escape(string) for string in sorted_tokens)
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    chunk = input_str

    # Run pre-tokenization on your chunk and store the counts for each pre-token
    # 移除每个chunk中的special_token,分成更小的chunk

    if not special_tokens:
        for string in re.finditer(PAT, chunk):
            string_encoding = string.group().encode("utf-8")
            tuple_bytes = tuple(string_encoding[i : i + 1] for i in range(len(string_encoding)))
            yield tuple_bytes

    else:
        pos = 0
        for match in re.finditer(PAT_special_token, chunk):
            chunk_small = chunk[pos : match.start()]
            for string in re.finditer(PAT, chunk_small):
                string_encoding = string.group().encode("utf-8")
                tuple_bytes = tuple(string_encoding[i : i + 1] for i in range(len(string_encoding)))
                yield tuple_bytes
            yield match.group().encode("utf-8")
            pos = match.end()
        chunk_small = chunk[pos:]
        for string in re.finditer(PAT, chunk_small):
            string_encoding = string.group().encode("utf-8")
            tuple_bytes = tuple(string_encoding[i : i + 1] for i in range(len(string_encoding)))
            yield tuple_bytes


def pre_token_encoder(
    pre_token: tuple[bytes, ...],
    encoder: dict[bytes, int],
    merges_dict: dict[tuple[bytes, bytes], int],
) -> list[int]:
    """把pre_token转成token_id"""
    while True:
        merge_list = []
        merge_pair = ()
        # merge循环
        for i in range(len(pre_token) - 1):
            candidate_pair = (pre_token[i], pre_token[i + 1])
            if merge_pair == ():
                if candidate_pair in merges_dict:
                    merge_pair = candidate_pair
                    merge_list.append(i)
            elif merge_pair and candidate_pair in merges_dict:
                if merges_dict[candidate_pair] < merges_dict[merge_pair]:
                    merge_pair = candidate_pair
                    merge_list = [i]
                elif (
                    merges_dict[candidate_pair] == merges_dict[merge_pair] and i != merge_list[len(merge_list) - 1] + 1
                ):
                    merge_list.append(i)
        # 如果没有merge pair终止循环
        if merge_pair == ():
            break
        # merge操作
        new_pre_token = []
        index = 0
        ptr_merge = 0
        while index < len(pre_token):
            if ptr_merge < len(merge_list) and index == merge_list[ptr_merge]:
                new_pre_token.append(pre_token[index] + pre_token[index + 1])
                index += 2
                ptr_merge += 1
            else:
                new_pre_token.append(pre_token[index])
                index += 1
        pre_token = tuple(new_pre_token)
    token_id = [encoder[i] for i in pre_token]
    return token_id


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        self.encoder = {token: token_id for token_id, token in self.vocab.items()}
        self.merges_dict = {merges[i]: i for i in range(len(merges))}

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            vocab_json = json.load(f)
            vocab = {int(token_id): bytes.fromhex(token_bytes) for token_id, token_bytes in vocab_json.items()}
        with open(merges_filepath, "r", encoding="utf-8") as f:
            merges_json = json.load(f)
            merges = [(bytes.fromhex(token1), bytes.fromhex(token2)) for token1, token2 in merges_json]
        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        """Encode an input text into a sequence of token IDs"""
        token_ids = []
        for pre_token in str_worker_pretoken_iter(
            text,
            self.special_tokens,
        ):
            if isinstance(pre_token, bytes):
                token_ids.append(self.encoder[pre_token])
            else:
                token_id = pre_token_encoder(pre_token, self.encoder, self.merges_dict)
                token_ids += token_id
        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for string in iterable:
            for pre_token in str_worker_pretoken_iter(
                string,
                self.special_tokens,
            ):
                if isinstance(pre_token, bytes):
                    yield self.encoder[pre_token]
                else:
                    yield from pre_token_encoder(pre_token, self.encoder, self.merges_dict)

    def decode(
        self,
        ids: list[int],
    ) -> str:
        token_bytes = b"".join(self.vocab[id] for id in ids)
        return token_bytes.decode("utf-8", errors="replace")
