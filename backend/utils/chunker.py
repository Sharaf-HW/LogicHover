"""
LogicHover — Smart Text Chunker
Splits large text into semantically meaningful chunks for FAISS indexing.
Uses modern langchain-text-splitters package path.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
)


def chunk_text(text: str) -> list[str]:
    """Split input text into clean, overlapping chunks for embedding.

    Args:
        text: Raw text to split.

    Returns:
        List of non-empty, stripped text chunks.
    """
    chunks = splitter.split_text(text)
    return [c.strip() for c in chunks if c.strip()]


if __name__ == "__main__":
    sample = (
        "Modern CPU architecture relies on a multi-level memory hierarchy to bridge the gap "
        "between fast processors and slower main memory. At the top of the hierarchy sits the "
        "register file, providing single-cycle access to a small number of values. Below that, "
        "L1 cache (typically 32-64 KB) offers 1-4 cycle latency and is split into instruction "
        "and data caches to avoid structural hazards.\n\n"
        "L2 cache (256 KB to 1 MB per core) serves as a unified backstop with 10-20 cycle "
        "latency. Many modern processors add an L3 cache (shared across cores, 8-64 MB) with "
        "30-50 cycle latency. Main memory (DRAM) provides gigabytes of capacity but at 100-300 "
        "cycle latency.\n\n"
        "Pipelining allows multiple instructions to overlap execution. A classic 5-stage pipeline "
        "includes Fetch, Decode, Execute, Memory Access, and Write Back. Hazards — data, control, "
        "and structural — threaten pipeline efficiency. Data forwarding (bypassing) resolves many "
        "data hazards without stalling. Branch prediction (dynamic predictors like two-level "
        "adaptive or TAGE) mitigates control hazards by speculating on branch outcomes.\n\n"
        "Out-of-order execution with Tomasulo's algorithm and a reorder buffer enables the CPU "
        "to exploit instruction-level parallelism (ILP). Reservation stations hold instructions "
        "until their operands are ready, while the ROB ensures in-order retirement for precise "
        "exceptions. Speculative execution extends this by allowing the CPU to execute past "
        "unresolved branches, rolling back if the prediction was wrong.\n\n"
        "Superscalar processors issue multiple instructions per cycle. Modern designs (e.g., ARM "
        "Cortex-X4, Intel Golden Cove) can decode 6-8 instructions and dispatch 10-12 micro-ops "
        "per cycle. SIMD extensions (AVX-512, SVE2) provide data-level parallelism for vectorized "
        "workloads like matrix multiplication and image processing.\n\n"
        "Cache coherence protocols (MESI, MOESI) maintain consistency across private caches in "
        "multicore systems. Directory-based coherence scales better than snooping for high core "
        "counts. Memory consistency models (TSO, relaxed) define the order in which memory "
        "operations become visible to other cores, impacting both performance and programmability."
    )

    chunks = chunk_text(sample)
    print(f"Total chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks, 1):
        print(f"  Chunk {i}: {chunk[:80]}...")
