# Prefix retention under synthetic agent switching

A small CPU-only follow-up to the upstream CacheScout replication. The question here is whether a simple anchor-retention heuristic can improve contiguous prefix reuse before adding transition prediction.

## Reproduce

From the repository root, using Python 3.10 or newer (standard library only):

```sh
python extensions/cache_sweep.py --self-test
python extensions/cache_sweep.py --seed 42 --requests 1000 > cache_sweep.json
```

The workload has six agents, four shared system blocks, eight agent-specific anchor blocks, and a unique suffix of 4–24 blocks. Each request has a probability of reselecting an agent uniformly (including the current agent). A cache key includes the entire preceding block sequence; a hit must be part of a contiguous prefix. Both policies replay the identical trace from a cold cache. The anchor-retention policy evicts the oldest non-anchor block when possible, otherwise the oldest block.

## Initial CPU run

Seed 42, 1,000 requests per switching setting. Self-tests passed. Hit rate is reused blocks divided by requested blocks.

| Agent reselection probability | Capacity (blocks) | LRU | Anchor retention |
|---:|---:|---:|---:|
| 0.1 | 24 | 18.73% | 44.17% |
| 0.1 | 48 | 43.84% | 45.56% |
| 0.1 | 96 | 43.87% | 45.96% |
| 0.1 | 192 | 44.05% | 45.96% |
| 0.9 | 24 | 8.88% | 27.25% |
| 0.9 | 48 | 24.52% | 41.43% |
| 0.9 | 96 | 31.93% | 45.35% |
| 0.9 | 192 | 40.06% | 45.35% |

The heuristic is favored by construction: suffixes are unique while anchors are reused. The table illustrates sensitivity to cache capacity and agent switching, not a general advantage over LRU. A meaningful next test would include recurring conversation suffixes and held-out traces, and compare against the upstream simulator and CacheScout.

## Boundaries

This is a serial abstract-block simulation, not vLLM, a GPU benchmark, or an exact CacheScout reproduction. It does not model active-request pinning, scheduling, concurrent allocations, tokenization, actual KV bytes or TTFT. Only one seed was measured. No new GPU or real-agent results are claimed.

The upstream code and results belong to [Mostafa Elhadidy](https://github.com/MostafaaElhadidy/Agentic-KV-Cache-Management); see the original MIT license. This follow-up was developed with AI assistance and tested in a CPU environment.
