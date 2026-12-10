import argparse
import json
import multiprocessing
import pathlib
import signal
import time
from datetime import datetime

import psutil

from cs336_basics.bpe import train_bpe


MIB = 1024**2
MEMORY_SAMPLE_INTERVAL = 1.0
PROGRESS_INTERVAL = 5.0


def write_log(log_path: pathlib.Path, message: str) -> None:
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    with log_path.open("a", encoding="utf-8") as log_file:
        print(line, file=log_file)
    print(line, flush=True)


def monitor_training(training_pid, log_path, started_at, stop_event, peak_rss) -> None:
    # The training process handles Ctrl+C and signals the monitor to stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    training_process = psutil.Process(training_pid)
    monitor_pid = psutil.Process().pid
    next_report = started_at + PROGRESS_INTERVAL

    while not stop_event.is_set():
        current_rss = 0
        for process in [training_process, *training_process.children(recursive=True)]:
            if process.pid == monitor_pid:
                continue
            try:
                current_rss += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                # A worker can exit between listing processes and reading its RSS.
                continue

        peak_rss.value = max(peak_rss.value, current_rss)
        now = time.perf_counter()
        if now >= next_report:
            write_log(
                log_path,
                f"Training | elapsed {now - started_at:.1f} s | "
                f"combined RSS {current_rss / MIB:.1f} MiB | "
                f"sampled peak {peak_rss.value / MIB:.1f} MiB",
            )
            next_report = now + PROGRESS_INTERVAL
        stop_event.wait(MEMORY_SAMPLE_INTERVAL)


def train(
    input_path="data/TinyStoriesV2-GPT4-train.txt",
    vocab_size=10000,
    special_tokens=["<|endoftext|>"],
    output_dir="artifacts/tokenizers/tinystories-10k",
) -> None:
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = output_dir / "vocab.json"
    merges_path = output_dir / "merges.json"
    log_path = output_dir / "train.log"

    write_log(log_path, f"Starting BPE | input {input_path} | target vocabulary {vocab_size:,}")
    training_process = psutil.Process()
    context = multiprocessing.get_context("spawn")
    stop_event = context.Event()
    peak_rss = context.RawValue("Q", training_process.memory_info().rss)
    started_at = time.perf_counter()
    monitor = context.Process(
        target=monitor_training,
        args=(training_process.pid, log_path, started_at, stop_event, peak_rss),
        daemon=True,
    )

    try:
        monitor.start()
        try:
            vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
        finally:
            training_seconds = time.perf_counter() - started_at
            stop_event.set()
            monitor.join()

        if monitor.exitcode != 0:
            write_log(log_path, f"Memory monitor exited with status {monitor.exitcode}. RSS samples may be incomplete.")
        write_log(log_path, "Training finished. Saving vocabulary and merges.")
        vocab_json = {str(token_id): token_bytes.hex() for token_id, token_bytes in vocab.items()}
        merges_json = [[token1.hex(), token2.hex()] for token1, token2 in merges]

        with vocab_path.open("w", encoding="utf-8") as f:
            json.dump(vocab_json, f, ensure_ascii=False, indent=2)

        with merges_path.open("w", encoding="utf-8") as f:
            json.dump(merges_json, f, ensure_ascii=False, indent=2)
    except KeyboardInterrupt:
        write_log(log_path, f"Run interrupted after {time.perf_counter() - started_at:.1f} s")
        raise
    except Exception as error:
        write_log(log_path, f"Run failed after {time.perf_counter() - started_at:.1f} s | {error!r}")
        raise

    longest_token = max(vocab.values(), key=len)
    write_log(
        log_path,
        f"Summary | training {training_seconds:.2f} s | sampled peak combined RSS {peak_rss.value / MIB:.1f} MiB",
    )
    write_log(log_path, f"Vocabulary {len(vocab):,} | merges {len(merges):,} | longest token {longest_token!r}")
    write_log(log_path, f"Vocabulary file {vocab_path} | merges file {merges_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-path",
        type=str,
        default="data/TinyStoriesV2-GPT4-train.txt",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=10000,
    )
    parser.add_argument(
        "--special-tokens",
        nargs="+",
        default=["<|endoftext|>"],
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/tokenizers/tinystories-10k",
    )

    args = parser.parse_args()

    train(
        input_path=args.input_path,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens,
        output_dir=args.output_dir,
    )

    return 0


if __name__ == "__main__":
    main()
