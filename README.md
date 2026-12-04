# Agentic KV Cache Lab

A CPU-only study of prefix-cache retention under synthetic multi-agent workloads, alongside an attributed CacheScout reference implementation for vLLM.

## Implemented experiment

Six agents share four system blocks and each has eight agent-specific instruction blocks. Each request adds a unique suffix of 4–24 blocks. Compare standard least-recently-used (LRU) eviction against a heuristic that preferentially retains reusable anchor blocks. Both policies replay the same seeded trace from an empty cache; only contiguous prefix matches count as reuse.

```mermaid
flowchart LR
    T[Seeded agent trace] --> L[LRU replay]
    T --> A[Anchor-retention replay]
    L --> M[Prefix hits and evictions]
    A --> M
    M --> C[Compare by cache capacity]
```

## Reproduce the CPU study

Python 3.10+; standard library only.

```bash
git clone https://github.com/jureddy9706/agentic-kv-cache-lab.git
cd agentic-kv-cache-lab
python extensions/cache_sweep.py --self-test
python extensions/cache_sweep.py --seed 42 --requests 1000
```

The output is JSON with requested blocks, reused blocks, hit rates and eviction counts. See the [experiment methodology](extensions/README.md).

## Recorded results

1,000 requests, seed 42, agent reselection probability 0.9:

| Cache capacity (blocks) | LRU | Anchor retention | Difference (pp) |
|---:|---:|---:|---:|
| 24 | 8.88% | 27.25% | +18.37 |
| 48 | 24.52% | 41.43% | +16.91 |
| 96 | 31.93% | 45.35% | +13.42 |
| 192 | 40.06% | 45.35% | +5.29 |

Reselection chooses uniformly among all six agents, including the current one. The [methodology](extensions/README.md) includes the 0.1-reselection results. Hit rate means reused blocks divided by requested blocks, not request hit rate.

The synthetic workload favors anchor retention because suffixes never recur. Gains diminish at larger capacities. This is a serial abstract-block experiment, not a GPU benchmark; it does not measure TTFT, throughput, real KV memory, scheduling or active-request pinning. Only one seed is reported.

## CacheScout reference implementation

The included upstream replication contains transition learning, survival scoring, eviction policies, optional prefix warmup, vLLM scheduler integration and multi-agent replay.

```mermaid
flowchart LR
    Q[Agent requests] --> S[vLLM scheduler]
    S --> L[Transition learner]
    L --> B[Block survival scores]
    B --> E[Eviction policy]
    E --> K[Prefix cache]
    L --> W[Optional prefix warmup]
    W --> S
```

The original replication used Qwen2.5-1.5B-Instruct on an RTX 4060 Laptop GPU (8 GB). Its real-agent replay reported 5.7–6.5 percentage-point cache hit-rate gains, with small and inconsistent mean TTFT improvements. **These are upstream results, not new GPU measurements from this lab.**

See [synthetic workload report](docs/REPORT.md), [real-agent report](docs/REPORT_REAL_AGENTS.md) and the [upstream setup instructions](https://github.com/MostafaaElhadidy/Agentic-KV-Cache-Management).

| Path | Purpose |
|---|---|
| `extensions/` | Standalone CPU follow-up |
| `src/cachescout/core/` | Transition learning and block scoring |
| `src/cachescout/vllm_plugin/` | Scheduler integration |
| `src/cachescout/sim/` | Reference simulator |
| `src/cachescout/agents/` | Agent workload and tool execution |
| `configs/`, `scripts/` | Experiment configuration and drivers |
| `results/`, `docs/` | Upstream artifacts, methodology and limitations |

## Attribution and next steps

- Upstream code and results: [Mostafa Elhadidy — Agentic-KV-Cache-Management](https://github.com/MostafaaElhadidy/Agentic-KV-Cache-Management). Preserve original MIT licensing terms.
- Research paper: [Learning Agent Execution for KV-Cache Management in Agentic Serving](paper/README.md). The included PDF has separate CC BY 4.0 terms.
- The CPU follow-up was developed with AI assistance; see its [methodology](extensions/README.md).

Future work: recurring conversation suffixes, multiple seeds and held-out traces, comparisons against the reference simulator, and GPU validation. No new GPU performance claim is made.
