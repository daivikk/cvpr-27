# Does Visualization Help AI Scientists?

The paper, a short tour of the code, and real agent traces. Nothing here needs to be run.

```
paper/      LaTeX source
code/       core source files, for reading
TRACES.md   real agent decisions behind the results
```

## How it works

1. **Benchmark.** Seven hyperparameter search spaces (image classification, forecasting, RL) with 1,572 precomputed configurations, plus two open-ended code-editing tasks (NanoGPT, Autoresearch). Running a configuration returns its stored result.
2. **Presentation.** The same result is shown as a table (Text) or as plots (Vision). This is how the paper uses the benchmark; the benchmark itself doesn't depend on it.
3. **Agent.** Reads the history of results and picks the next experiment, with a short rationale.
4. **Metrics.** Choice quality (percentile rank), search efficiency (A_post), and how often Text and Vision choose differently (Δ_div).

## Code

| Folder | Contents |
|---|---|
| `code/benchmark/` | search spaces and bank loaders |
| `code/presentation/` | Text and Vision renderers |
| `code/agent/` | prompts and the agent's tool call |
| `code/experiments/` | matched-state replay (§3), complete searches (§4), open-ended research (§5) |
| `code/metrics/` | percentile, A_post, Δ_div |
| `code/examples/` | one real state shown both ways |

The files are copied from the full research codebase, so some imports point to modules that aren't included.
