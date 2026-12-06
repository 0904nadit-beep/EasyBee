
import sys
import os
import time
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.phrase_matching import find_matching_phrases

process = psutil.Process(os.getpid())


def generate_document(section_count: int) -> str:
    sentence = (
        "Artificial intelligence is transforming modern "
        "technology through advanced machine learning systems "
        "and automated data processing methods."
    )

    sections = []

    for index in range(section_count):
        sections.append(
            f"Section {index}. {sentence} "
            "Additional information about technology and research."
        )

    return "\n".join(sections)


def generate_repeated_document(repetition_count: int) -> str:
    sentence = (
        "Artificial intelligence is transforming modern "
        "technology through advanced machine learning systems "
        "and automated data processing methods."
    )

    return "\n".join(
        [sentence] * repetition_count
    )


def run_benchmark(name: str, text_a: str, text_b: str) -> None:
    memory_before = process.memory_info().rss / (1024 * 1024)

    start_time = time.perf_counter()

    matches = find_matching_phrases(
        text_a,
        text_b,
        min_words=5,
        max_words=30,
        limit=50
    )

    elapsed_time = time.perf_counter() - start_time

    memory_after = process.memory_info().rss / (1024 * 1024)

    print("\n" + "=" * 45)
    print(f"Test: {name}")
    print(f"Document A characters: {len(text_a):,}")
    print(f"Document B characters: {len(text_b):,}")
    print(f"Processing time: {elapsed_time:.4f} seconds")
    print(f"Memory before: {memory_before:.2f} MB")
    print(f"Memory after: {memory_after:.2f} MB")
    print(f"Memory difference: {memory_after - memory_before:.2f} MB")
    print(f"Matches returned: {len(matches)}")
    print("=" * 45)


if __name__ == "__main__":

    print("EasyBee Phrase Matching Benchmark")
    print(f"Python version: {sys.version.split()[0]}")

    # Normal partial-overlap tests.
    for size in [10, 50, 100]:
        text_a = generate_document(size)
        text_b = generate_document(size // 2)

        unrelated = (
            "Environmental science studies ecosystems, "
            "climate patterns and biodiversity."
        )

        text_b += "\n" + (unrelated + " ") * size

        run_benchmark(
            f"Normal overlap - {size} sections",
            text_a,
            text_b
        )

    # Worst-case repeated-content tests.
    for repetitions in [10, 25, 50]:
        text_a = generate_repeated_document(repetitions)
        text_b = generate_repeated_document(repetitions)

        run_benchmark(
            f"Repeated content - {repetitions} repetitions",
            text_a,
            text_b
        )

    print("\nBenchmark completed.")
