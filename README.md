# Agentic KV Cache Lab

A small research workspace for studying prefix reuse in agent-based LLM serving.

The question I wanted to start with was simple: if several agents keep sending the same system instructions and tool definitions, does it make sense to evict those cached prefixes just because they haven't been used recently?

This repository contains an existing CacheScout replication as a reference implementation, along with a separate CPU experiment that compares basic LRU against a simpler anchor-retention policy. The two sets of results are kept separate.

## Why look at this?

In an ordinary chat session, recent context is often a reasonable indicator of what will be used again. An agent workflow is different. A planner might run, hand off to another agent, and return several calls later. By then, parts of the planner's prefix may have been evicted.

Keeping useful prefixes in memory could reduce repeated prefill work. The difficulty is deciding what deserves space when the cache is full.

## Starting with a smaller experiment

Before running a model, I wanted to isolate the effect of cache capacity and agent switching. The standalone simulation in [extensions/cache_sweep.py](extensions/cache_sweep.py) uses six agents, each with a fixed prefix and a variable request suffix.

The comparison is between two policies:

- LRU: evict the oldest block.
- Anchor retention: prefer evicting non-anchor blocks; fall back to LRU when necessary.

Cache keys represent complete prefixes, so a matching block by itself is not enough to count as reusable. Only an uninterrupted cached prefix contributes to the hit rate.

Both policies receive the same sequence of requests and start with an empty cache.

### First results

The following values come from the standalone CPU simulation, with 1,000 requests and seed 42. The switching parameter is the probability of choosing an agent uniformly at each request, including the currently active agent.

| Agent reselection probability | Cache blocks | LRU | Anchor retention |
| ---: | ---: | ---: | ---: |
| 0.1 | 24 | 18.73% | 44.17% |
| 0.1 | 48 | 43.84% | 45.56% |
| 0.1 | 96 | 43.87% | 45.96% |
| 0.1 | 192 | 44.05% | 45.96% |
| 0.9 | 24 | 8.88% | 27.25% |
| 0.9 | 48 | 24.52% | 41.43% |
| 0.9 | 96 | 31.93% | 45.35% |
| 0.9 | 192 | 40.06% | 45.35% |

The gap is most noticeable when space is limited and agents change frequently. With a larger cache, the difference narrows.

There is an important catch: every suffix in this workload is unique, whereas the anchors recur. That makes the retention policy particularly well suited to this test. It would be premature to conclude that the same approach beats LRU on real conversations, where suffixes can recur as well.

These are block-reuse measurements, not latency measurements. No GPU, model execution or real serving workload is involved in this experiment.

### Run it locally

Python 3.10+ is enough. No model downloads or third-party packages are needed for this part.

```bash
git clone https://github.com/jureddy9706/agentic-kv-cache-lab.git
cd agentic-kv-cache-lab
python extensions/cache_sweep.py --self-test
python extensions/cache_sweep.py --seed 42 --requests 1000
```

The output is JSON, including requested blocks, reused blocks and eviction counts. See [experiment notes](extensions/README.md) for workload details and limitations.

## Beyond the simulator

CacheScout takes this idea further by learning transitions between agents and using those estimates to score cached blocks. The reference implementation includes a vLLM scheduler plugin, transition learning, synthetic workloads and recorded multi-agent GSM8K sessions.

The original replication reports higher cache hit rates on recorded sessions, but little consistent improvement in time to first token. Those GPU results were produced by the upstream author, not by this lab. They are useful context for deciding what to measure next.

| Directory | Contents |
| --- | --- |
| `extensions/` | Standalone follow-up simulation |
| `src/cachescout/` | Reference implementation, scheduler and workload drivers |
| `configs/` | Reference experiment and hardware configurations |
| `scripts/` | Reference benchmark and reporting utilities |
| `results/` | Original replication results |
| `docs/` | Original replication reports and setup notes |

For the GPU implementation, start with the [original experiment report](docs/REPORT.md), [recorded agent experiments](docs/REPORT_REAL_AGENTS.md) and [upstream setup instructions](https://github.com/MostafaaElhadidy/Agentic-KV-Cache-Management).

## What to try next

- Introduce reusable conversation history instead of always generating a unique suffix.
- Repeat the sweep across several seeds and different anchor lengths.
- Compare the simple heuristic with transition-aware eviction on identical traces.
- Validate selected cases with an actual vLLM deployment and measure TTFT, throughput and cache utilization.

The GPU validation remains future work.

## References and license

- [Learning Agent Execution for KV-Cache Management in Agentic Serving (CacheScout)](https://arxiv.org/abs/2608.14624).
- [Agentic KV-Cache Management](https://github.com/MostafaaElhadidy/Agentic-KV-Cache-Management), by Mostafa Elhadidy — original replication, code, documentation and GPU results.
- [vLLM](https://github.com/vllm-project/vllm).

The original MIT copyright and permission notice are preserved in [LICENSE](LICENSE). The standalone follow-up experiment was developed with AI assistance.
