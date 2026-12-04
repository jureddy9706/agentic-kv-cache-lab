# Agentic KV Cache Lab

**What happens to the KV cache when an LLM stops chatting and starts coordinating agents?**

A planner runs, hands a task to a worker, and comes back a few calls later. Its system prompt and tool definitions haven't changed. But if the cache is full, the blocks holding that prefix may already be gone.

This lab looks at that problem from two angles: a small CPU simulation of prefix retention, and an existing CacheScout implementation for vLLM that provides a reference for GPU validation.

[Experiment](#the-first-experiment) · [Results](#what-the-sweep-shows) · [Run locally](#try-it) · [GPU reference](#from-simulation-to-serving) · [References](#references)

---

## Where the cache gets interesting

Consider three agents that take turns on a task. The conversation changes on every call, while the instructions for each agent stay mostly fixed.

```mermaid
flowchart LR
    Q["Incoming task"] --> P["Planner"]
    P --> W["Worker"]
    W --> R["Reviewer"]
    R -->|Needs revision| P
    P --> C["Prefix cache"]
    W --> C
    R --> C
    C --> D{"Room for more blocks?"}
    D -->|Yes| A["Store new blocks"]
    D -->|No| E["Choose a block to evict"]
    style C fill:#176b66,color:#fff,stroke:#176b66
    style E fill:#976323,color:#fff,stroke:#976323
```

LRU is a sensible default: keep the blocks touched most recently. But recency and future reuse aren't necessarily the same thing. An idle agent's fixed instructions may be more valuable than a recently generated one-off suffix.

Here's a simplified example of the prompt layout:

```text
                     shared       agent-specific      changing
Planner / turn 1   [ system ] [ planner instructions ] [ task A ]
Worker  / turn 2   [ system ] [ worker instructions  ] [ result ]
Planner / turn 3   [ system ] [ planner instructions ] [ task B ]
                   |________ reusable prefix ________|
```

If the planner's prefix survives the worker call, some prefill work could be avoided. The question is how much reuse is lost when cache capacity gets tight.

## The first experiment

Before bringing in GPU scheduling, the standalone experiment isolates one variable: which blocks get evicted.

Six synthetic agents share a four-block system prefix. Each has eight blocks of its own instructions, followed by a unique suffix of 4–24 blocks. Agent selection and suffix length are generated using a fixed seed.

| | LRU | Anchor retention |
|---|---|---|
| Eviction decision | Oldest block | Oldest non-anchor block, if available |
| If only anchors remain | Oldest block | Oldest block |
| Knowledge of future requests | None | None |
| Input trace | Identical | Identical |

Both start with an empty cache. Keys include the full preceding block sequence: a matching block on its own does not count as prefix reuse.

```mermaid
flowchart TD
    T["Seeded agent request trace"] --> S["Same requests, same capacity"]
    S --> L["LRU"]
    S --> A["Anchor retention"]
    L --> M["Count contiguous prefix hits"]
    A --> M
    M --> O["Compare hit rate and evictions"]
    style T fill:#176b66,color:#fff,stroke:#176b66
    style O fill:#176b66,color:#fff,stroke:#176b66
```

## What the sweep shows

With frequent agent reselection, a small cache makes the difference between the policies especially visible.

| Capacity | LRU | Anchor retention | Difference |
|---:|---:|---:|---:|
| 24 blocks | 8.88% | 27.25% | +18.37 pp |
| 48 blocks | 24.52% | 41.43% | +16.91 pp |
| 96 blocks | 31.93% | 45.35% | +13.42 pp |
| 192 blocks | 40.06% | 45.35% | +5.29 pp |

```text
Prefix reuse rate                        0%                   50%
                                         |---------------------|
24 blocks     LRU       8.88%            ████
              Anchor   27.25%            ████████████

48 blocks     LRU      24.52%            ███████████
              Anchor   41.43%            ██████████████████

96 blocks     LRU      31.93%            ██████████████
              Anchor   45.35%            ████████████████████

192 blocks    LRU      40.06%            ██████████████████
              Anchor   45.35%            ████████████████████
```

*CPU simulation · 1,000 requests · seed 42 · agent reselection probability 0.9. Bars are approximate; the table contains the measured values.*

<details>
<summary>Expand: results with less frequent agent reselection (0.1)</summary>

| Capacity | LRU | Anchor retention |
|---:|---:|---:|
| 24 blocks | 18.73% | 44.17% |
| 48 blocks | 43.84% | 45.56% |
| 96 blocks | 43.87% | 45.96% |
| 192 blocks | 44.05% | 45.96% |

Reselection means choosing uniformly from the six agents, including the current one. It is not exactly the probability of switching to a different agent.

</details>

### The part worth paying attention to

The improvement shrinks as capacity grows. With enough room to retain frequently reused blocks, plain LRU has less trouble.

There is also a deliberate bias in this workload: fixed instructions recur, while every suffix is unique. Protecting anchors is therefore expected to help. Real agent conversations have repeated history, varying prompt lengths and overlapping requests, so this experiment isn't enough to justify replacing a production eviction policy.

The simulator measures block reuse, not GPU latency or throughput. The next question is whether the difference survives a less favorable workload.

## Try it

Python 3.10 or later is sufficient for the standalone experiment. No GPU, model weights or additional packages.

```bash
git clone https://github.com/jureddy9706/agentic-kv-cache-lab.git
cd agentic-kv-cache-lab

python extensions/cache_sweep.py --self-test
python extensions/cache_sweep.py --seed 42 --requests 1000
```

Try another seed or change the number of requests. The program outputs JSON with requested blocks, reused blocks, hit rates and evictions for every configuration.

[Experiment code](extensions/cache_sweep.py) · [Detailed methodology](extensions/README.md)

## From simulation to serving

CacheScout goes beyond fixed anchor retention. It learns which agent is likely to execute next and uses that information to help score cached blocks. The included reference implementation connects that logic to vLLM's scheduler and also supports prefetching.

```mermaid
flowchart LR
    A["Agent requests"] --> V["vLLM scheduler"]
    V --> K["Prefix lookup"]
    V --> T["Agent transition learner"]
    T --> S["Block survival scores"]
    S --> B["Eviction policy"]
    B --> K
    T --> W["Optional prefix warmup"]
    W --> V
    style V fill:#176b66,color:#fff,stroke:#176b66
    style S fill:#176b66,color:#fff,stroke:#176b66
```

The original replication used Qwen2.5-1.5B-Instruct on an RTX 4060 Laptop GPU (8 GB). Two of its published figures are useful for understanding what happens beyond a simplified cache model.

<table>
<tr>
<td width="50%"><img src="results/report/fig_cache_sweep.png" alt="Original CacheScout replication: cache hit rate across GPU cache budgets"><br><sub>Original replication — synthetic cache-size sweep</sub></td>
<td width="50%"><img src="results/report_real/fig_real_replay_gain.png" alt="Original CacheScout replication: recorded agent replay results"><br><sub>Original replication — recorded multi-agent replay</sub></td>
</tr>
</table>

The replay study reported cache hit-rate gains of 5.7–6.5 percentage points, but mean TTFT improvements were small and inconsistent. This is a useful reminder that a better cache metric does not automatically translate into faster serving.

**These figures and GPU results belong to the original replication, not a new run by this lab.** See the [synthetic workload report](docs/REPORT.md) and [real-agent report](docs/REPORT_REAL_AGENTS.md) for the hardware, baselines and raw-result references.

<details>
<summary>Expand: reference implementation and repository layout</summary>

| Path | Purpose |
|---|---|
| `extensions/` | Standalone CPU follow-up |
| `src/cachescout/core/` | Transition learning and block survival scoring |
| `src/cachescout/vllm_plugin/` | Integration with the vLLM scheduler |
| `src/cachescout/sim/` | Reference cache simulator |
| `src/cachescout/agents/` | Multi-agent workload and tool execution |
| `configs/` | Hardware, workload and experiment settings |
| `scripts/` | Benchmark drivers and report generation |
| `results/` | Original replication results and figures |
| `docs/` | Original replication methodology and limitations |

For the GPU setup, use the [reference repository's instructions](https://github.com/MostafaaElhadidy/Agentic-KV-Cache-Management).

</details>

## Open questions

- What changes if conversation suffixes are reusable too?
- How sensitive is the heuristic to anchor length, routing pattern and cache size?
- Does transition prediction offer anything beyond simple anchor retention?
- At what point does improved prefix reuse translate into lower p95 TTFT on a real server?

The GPU validation is still open. For now, the CPU experiment is a starting point rather than a serving-performance claim.

## References

[CacheScout paper — Learning Agent Execution for KV-Cache Management in Agentic Serving](https://arxiv.org/abs/2608.14624) · [Original replication by Mostafa Elhadidy](https://github.com/MostafaaElhadidy/Agentic-KV-Cache-Management) · [vLLM](https://github.com/vllm-project/vllm)

The original implementation, GPU figures and associated reports are retained under the upstream MIT license. The paper has its own licensing terms. The standalone CPU experiment was developed with AI assistance.

<details>
<summary>MIT copyright and permission notice</summary>

MIT License

Copyright (c) 2026 Mostafa Elhadidy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

</details>
