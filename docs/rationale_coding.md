# Coding rationales

Every action an agent takes comes with a 3–4 sentence rationale. The paper reads rationales in two ways.

## What a rationale refers to

`visx.rationale.features(text)` returns ten yes/no features. Each is a fixed regular expression or
count over the text and sees nothing else about the run. Figure 3b reports the first four.

| Feature | In the paper | True when the rationale |
|---|---|---|
| `EXP_INDEX_REF` | Specific runs | names an earlier experiment by number ("Experiment 8", "the first run") |
| `CURVE_SHAPE` | Curve shape | describes the shape of a curve (peak, plateau, flat, smooth, spike) |
| `EXACT_NUM` | Exact numbers | quotes an observed result to 4 or more significant digits, without a hedge |
| `ONE_FACTOR` | One-factor test | compares or plans settings that differ in a single factor |
| `APPROX_NUM` | | quotes an observed result with a hedge ("about 70%") |
| `DELTA_PAIR` | | sets two values side by side ("from 68.9 to 70.2", "70.2 vs 68.9") |
| `MULTI_PANEL` | | names two or more kinds of evidence (accuracy and loss, return and entropy) |
| `VISUAL_MARKER` | | refers to seeing a plot ("looks", "visible", "the panel") |
| `EXPLOIT` | | refines around the current best |
| `EXPLORE` | | moves to an untested region or model family |

A number next to a hyperparameter name is a proposed setting, not an observation, and does not count.

## Reasoning failures

Figure 6 labels each decision of the 420 complete searches with seven failure types. Three LLM
annotators (Claude Haiku 5.5, GPT-6.1 Terra, Grok 4.6) label every decision, the labels are checked
against the experiment log, and a failure counts when two of the three agree.
A failure is a mistake in using evidence the agent already had.

| Category | In the paper | The rationale |
|---|---|---|
| `UNSUPPORTED_GENERALIZATION` | Overgeneralizes | states a general rule the experiments do not support: a run contradicts it, it extends to untested conditions, or it rests on one comparison or a difference within noise |
| `CONFOUNDED_ATTRIBUTION` | Credits one of several changes | credits a result to one factor when the two runs differ in others too |
| `COMPARISON_MISREAD` | Misread comparison | states an ordering or size of difference between two runs that the log contradicts |
| `INCUMBENT_MISID` | Wrong best so far | names a run as the best so far when another run is better |
| `HISTORY_MISSTATED` | Misstated history | says something false about which runs exist or what they contained |
| `ACTION_RATIONALE_MISMATCH` | Action doesn't match plan | describes a change the chosen configuration does not make |
| `DUPLICATE_PROPOSAL` | Repeats a past run | proposes a configuration that was already run |

The labels are in the `failures` field of
[VisX-traces](https://huggingface.co/datasets/zlab-princeton/VisX-traces).
