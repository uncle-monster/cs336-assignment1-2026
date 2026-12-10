import os
from typing import BinaryIO
import regex as re
from concurrent.futures import ProcessPoolExecutor


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


## Usage
def pre_tokenization_serial(
    input_path: str | os.PathLike,
    special_tokens: list[str],
) -> dict[tuple[bytes, ...], int]:

    PAT_special_token = "|".join(re.escape(string) for string in special_tokens)
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pre_tokens = {}

    with open(input_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            # Run pre-tokenization on your chunk and store the counts for each pre-token
            """移除每个chunk中的special_token,分成更小的chunk
            """
            for chunk_small in re.split(PAT_special_token, chunk):
                for string in re.finditer(PAT, chunk_small):
                    string_encoding = string.group().encode("utf-8")
                    tuple_bytes = tuple(string_encoding[i : i + 1] for i in range(len(string_encoding)))
                    if tuple_bytes in pre_tokens:
                        pre_tokens[tuple_bytes] += 1
                    else:
                        pre_tokens[tuple_bytes] = 1

    return pre_tokens


def worker(
    input_path: str | os.PathLike,
    special_tokens: list[str],
    start: int,
    end: int,
) -> dict[tuple[bytes, ...], int]:
    worker_pre_tokens = {}
    PAT_special_token = "|".join(re.escape(string) for string in special_tokens)
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token
        """移除每个chunk中的special_token,分成更小的chunk
                    """
        for chunk_small in re.split(PAT_special_token, chunk):
            for string in re.finditer(PAT, chunk_small):
                string_encoding = string.group().encode("utf-8")
                tuple_bytes = tuple(string_encoding[i : i + 1] for i in range(len(string_encoding)))
                if tuple_bytes in worker_pre_tokens:
                    worker_pre_tokens[tuple_bytes] += 1
                else:
                    worker_pre_tokens[tuple_bytes] = 1
    return worker_pre_tokens


def pre_tokenization_parallel(
    input_path: str | os.PathLike,
    special_tokens: list[str],
) -> dict[tuple[bytes, ...], int]:

    pre_tokens = {}

    with open(input_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

        # # The following is a serial implementation, but you can parallelize this
        # # by sending each start/end pair to a set of processes.
        # for start, end in zip(boundaries[:-1], boundaries[1:]):
        #     f.seek(start)
        #     chunk = f.read(end - start).decode("utf-8", errors="ignore")
        #     # Run pre-tokenization on your chunk and store the counts for each pre-token
        #     """移除每个chunk中的special_token,分成更小的chunk
        #            """
        #     for chunk_small in re.split(PAT_special_token, chunk):
        #         for string in re.finditer(PAT, chunk_small):
        #             string_encoding = string.group().encode("utf-8")
        #             tuple_bytes = tuple(string_encoding[i : i + 1] for i in range(len(string_encoding)))
        #             if tuple_bytes in pre_tokens:
        #                 pre_tokens[tuple_bytes] += 1
        #             else:
        #                 pre_tokens[tuple_bytes] = 1
        with ProcessPoolExecutor(num_processes) as executor:
            future_list = []
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                future = executor.submit(worker, input_path, special_tokens, start, end)
                future_list.append(future)
            for future in future_list:
                delta_pre_tokens = future.result()
                for pre_token in delta_pre_tokens:
                    if pre_token in pre_tokens:
                        pre_tokens[pre_token] += delta_pre_tokens[pre_token]
                    else:
                        pre_tokens[pre_token] = delta_pre_tokens[pre_token]
    return pre_tokens
