<div align="center">

<img src="assets/teaser.png" alt="VisX: Do AI Scientists Need Visualization? Daivik Patel, Taiming Lu, Sachin Konan, Shrenik Patel, Zhuang Liu. Princeton University, University of Cambridge, University of Oxford. Claude Opus 5 sees the same 15 ConvNeXt results as tables (Text) or as plots (Vision). Text picks lr 0.002, wd 0.01 and reaches 70.60% accuracy; Vision picks lr 0.004, wd 0.05 and reaches 71.02%. Text and Vision pick different experiments 60% of the time, against 50% for repeated runs, with the same mean quality (70.7 vs 70.6 percentile). In complete searches, 43% of pairs find the same best configuration and 77% both reach the top 5%." width="100%">

<sub>Left: one replayed decision by Claude Opus 5. Right: averages over three models and seven search spaces.</sub>

[![Dataset](https://img.shields.io/badge/🤗_Dataset-VisX-ffcc4d)](https://huggingface.co/datasets/zlab-princeton/VisX)
[![Agent traces](https://img.shields.io/badge/🤗_Agent_traces-VisX--traces-ffcc4d)](https://huggingface.co/datasets/zlab-princeton/VisX-traces)

</div>

VisX is a benchmark of AI agents running experimental research. An agent picks an experiment, sees
its result, and decides what to try next. Seven search spaces cover image classification,
forecasting and reinforcement learning, with 1,572 configurations trained in advance, so running an
experiment returns its stored result in an instant. How the results are shown to the agent is up to
you. In the paper we show the same results either as tables (Text) or as plots (Vision).

Text and Vision pick a different next experiment in 60% of matched states, against 50% when the
same presentation is asked twice. The experiments they pick are equally good, and complete searches
end at similar configurations.

## How it works

1. **Search space.** A set of configurations, each with its full curves and final score.
2. **Presentation.** Each result reaches the agent as a table or as plots. The benchmark does not depend on this choice.
3. **Agent.** The agent reads every result so far and calls `run_experiment` with its next configuration and a short rationale.
4. **Metrics.** The percentile of each chosen configuration in its space, how early a search reaches the top of the space (A<sub>post</sub>), and how often two presentations lead to different choices (Δ<sub>div</sub>).

## Install

```bash
git clone https://github.com/zlab-princeton/VisX.git && cd VisX
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e .
```

## Quick start

**Reproduce the paper.** No API key, no GPU. This downloads the traces of every agent run in the
paper's search spaces, recomputes the main results (Tables 2–4, Figures 3b and 6, and the headline
numbers), and checks them against the paper.

```bash
visx reproduce
```

**Run a search.** One first experiment, then a Text and a Vision search of 15 more experiments each.

```bash
export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY, XAI_API_KEY
visx search --space traffic --model claude-opus-5
```

**Replay a decision.** Ask four times under each presentation from one of the paper's 315 frozen states.

```bash
visx replay --state traffic_grok-4.6_r0_mid
```

Runs are written to `runs/`. In the paper, one 15-step search averaged 0.4 to 0.5M input
tokens and 3k to 6k output tokens, most of the input being the conversation so far.

**Score a run.** The percentile compares each choice with every configuration in the space. 100 is the best.

```python
import json
from visx import oracle

run = json.load(open("runs/traffic_claude-opus-5_r0_vision_shown.json"))
scores = oracle.load("traffic")
print([scores[step["config_id"]]["percentile"] for step in run["steps"]])
```

## Use your own

**Your own way of showing results.** Edit `visx/present.py`, which draws the tables and plots. Each
result gives you the raw curves and the final score:

```python
from visx import SearchSpace

result = SearchSpace("traffic").run("cfg_000010")
result.evidence["panels"]       # every curve: x, mean, sd
result.objective                # the final score
```

**Your own model.** OpenAI, Anthropic and xAI models work out of the box. To add another provider,
write a class like the ones in `visx/providers.py` and add your model's name to `client_for`.

**Your own experiments.** Put your results in `my_data/data/my_space.parquet` and describe the task in
`my_data/spaces/my_space.json`. The files in our
[dataset](https://huggingface.co/datasets/zlab-princeton/VisX) show the format. Then run:

```bash
VISX_DATA=my_data visx search --space my_space --model claude-opus-5
```

## Search spaces

| Space | Domain | Configurations | Objective |
|---|---|---:|---|
| `convnext` | ConvNeXt-Atto on ImageNet-1K | 504 | final validation accuracy ↑ |
| `pedestrian` | forecasting, pedestrian counts | 72 | MASE ↓ |
| `electricity` | forecasting, electricity use | 36 | MASE ↓ |
| `traffic` | forecasting, road occupancy | 36 | MASE ↓ |
| `drone` | RL, PPO / Puffer-PPO / A2C | 252 | held-out return ↑ |
| `freeway` | RL, PPO / Puffer-PPO / A2C / Double DQN | 336 | held-out return ↑ |
| `tower` | RL, PPO / Puffer-PPO / A2C / Double DQN | 336 | held-out return ↑ |

Every ConvNeXt configuration has 3 seeds in the dataset. Searches use seed 0.
Drone has no DQN space because its actions are continuous. [`docs/search_spaces.md`](docs/search_spaces.md)
lists every hyperparameter and value.

## Open-ended research

In NanoGPT and Autoresearch the agent edits training code instead of picking from a grid. See
[`open_ended/`](open_ended).

## Layout

```
visx/
  space.py       SearchSpace: configurations and their stored results
  present.py     Text tables and Vision plots
  agent.py       prompts, the run_experiment tool, legal actions
  providers.py   OpenAI, Anthropic and xAI clients
  search.py      complete searches
  replay.py      matched-state replay
  metrics.py     A_post, Δ_div, bootstrap and sign-flip tests
  rationale.py   what a rationale refers to (Figure 3b)
  reproduce.py   the paper's main results, from the released traces
open_ended/      NanoGPT and Autoresearch
docs/            hyperparameters of every space, and how rationales are coded
tests/           offline tests, no key or network needed
```

## Tests

```bash
uv pip install -e ".[dev]"
python -m pytest tests -q
```

## Citation

```bibtex
@article{patel2026visx,
  title   = {VisX: Do AI Scientists Need Visualization?},
  author  = {Patel, Daivik and Lu, Taiming and Konan, Sachin and Patel, Shrenik and Liu, Zhuang},
  year    = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). `open_ended/nanogpt` adapts
[nanoGPT](https://github.com/karpathy/nanoGPT) ([MIT](open_ended/nanogpt/LICENSE-nanoGPT)). The
[dataset](https://huggingface.co/datasets/zlab-princeton/VisX) and
[agent traces](https://huggingface.co/datasets/zlab-princeton/VisX-traces) are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
