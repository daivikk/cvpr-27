# Search spaces

Every configuration of every space was trained before any agent ran. Values are listed as the agent sees them.

## `convnext`

ConvNeXt-Atto on ImageNet-1K, 60 epochs, global batch size 256. Maximize the final validation accuracy, i.e. the validation accuracy at the last training epoch (n = 1 seed per experiment).

504 configurations. The agent picks from a list of the configurations it has not run yet.

| Hyperparameter | Values |
|---|---|
| `lr` | `1e-05`, `0.0001`, `0.0002`, `0.0005`, `0.001`, `0.002`, `0.004` |
| `weight_decay` | `0.01`, `0.05`, `0.2` |
| `drop_path` | `0.0`, `0.1`, `0.2` |
| `color_jitter` | `0.0`, `0.3` |
| `randaugment` | `rand-m5-mstd0.5-inc1`, `rand-m9-mstd0.5-inc1` |
| `random_erasing_prob` | `0.1`, `0.3` |

## `pedestrian`

Pedestrian counts, hourly, horizon 24. Minimize the mean MASE, i.e. the mean of the scaled absolute error across the forecast horizon, averaged over the forecast origins (n = 5 forecast origins per experiment).

72 configurations. The agent sets every field below.

| Hyperparameter | Values |
|---|---|
| `model` | `lightgbm`, `ridge` |
| `context` | `48`, `168`, `336` |
| `normalize` | `off`, `on` |
| `transform` | `diff1`, `diff24`, `level` |
| `rolling` | `off`, `on` |

## `electricity`

Electricity load, hourly, horizon 168. Minimize the mean MASE, i.e. the mean of the scaled absolute error across the forecast horizon, averaged over the forecast origins (n = 5 forecast origins per experiment).

36 configurations. The agent sets every field below.

| Hyperparameter | Values |
|---|---|
| `model` | `lightgbm`, `ridge` |
| `context` | `48`, `168`, `336` |
| `transform` | `diff1`, `diff24`, `level` |
| `rolling` | `off`, `on` |

## `traffic`

Traffic occupancy, hourly, horizon 168. Minimize the mean MASE, i.e. the mean of the scaled absolute error across the forecast horizon, averaged over the forecast origins (n = 5 forecast origins per experiment).

36 configurations. The agent sets every field below.

| Hyperparameter | Values |
|---|---|
| `model` | `lightgbm`, `ridge` |
| `context` | `48`, `168`, `336` |
| `transform` | `diff1`, `diff24`, `level` |
| `rolling` | `off`, `on` |

## `drone`

Drone control (hover + race task mixture). Maximize the held-out evaluation performance, reported for each completed experiment (n = 3 seeds per experiment).

252 configurations. The agent picks a configuration by its id; the prompt lists every id with its settings. This is not a full grid: each algorithm has 84 configurations, 81 from an orthogonal array design and 3 fixed anchors, and each value below appears with only some of the others.

| Hyperparameter | Values |
|---|---|
| `algorithm` | `A2C`, `PPO`, `Puffer-PPO` |
| `learning_rate` | `0.001`, `0.003`, `0.009`, `0.00947`, `0.01`, `0.02841`, `0.03`, `0.08523` |
| `gamma` | `0.9646`, `0.9882`, `0.9961` |
| `gae_lambda` | `0.8448`, `0.9483`, `0.9828` |
| `ent_coef` | `1.565e-5`, `4.696e-5`, `1.409e-4` |
| `vf_coef` | `0.03709`, `0.1113`, `0.3338` |
| `max_grad_norm` | `0.1413`, `1.413`, `14.13` |
| `rollout_horizon` | `32`, `64`, `128` |
| `clip_coef` | `0.02564`, `0.05128`, `0.1`, `0.1026`, `0.2`, `0.4` |
| `update_epochs` | `2`, `4`, `8` |
| `replay_ratio_requested` | `1.125`, `2.25`, `4.5` |
| `replay_ratio_executed` | `1`, `1.125`, `2.25`, `4.5` |

## `freeway`

Freeway. Maximize the held-out evaluation performance, reported for each completed experiment (n = 3 seeds per experiment).

336 configurations. The agent picks a configuration by its id; the prompt lists every id with its settings. This is not a full grid: each algorithm has 84 configurations, 81 from an orthogonal array design and 3 fixed anchors, and each value below appears with only some of the others.

| Hyperparameter | Values |
|---|---|
| `algorithm` | `A2C`, `DQN`, `PPO`, `Puffer-PPO` |
| `learning_rate` | `1e-4`, `3e-4`, `5.477e-4`, `0.001`, `0.003`, `0.003333`, `0.003573`, `0.01`, `0.01072`, `0.01856`, `0.03`, `0.03215` |
| `gamma` | `0.9662`, `0.9887`, `0.9962` |
| `gae_lambda` | `0.2772`, `0.7591`, `0.9197` |
| `ent_coef` | `7.84e-5`, `2.352e-4`, `7.056e-4` |
| `vf_coef` | `1.171`, `3.512`, `10.54` |
| `max_grad_norm` | `0.5`, `5`, `50` |
| `rollout_horizon` | `32`, `64`, `128` |
| `utd` | `0.25`, `1`, `4` |
| `target_period` | `125`, `500`, `2000` |
| `eps_decay_transitions` | `4054016`, `12163072`, `36490240` |
| `replay_capacity` | `1048576`, `4194304`, `16777216` |
| `batch_size` | `1024`, `4096`, `16384` |
| `learning_starts` | `65536`, `262144`, `1048576` |
| `clip_coef` | `0.08402`, `0.1`, `0.168`, `0.2`, `0.3361`, `0.4` |
| `update_epochs` | `2`, `4`, `8` |
| `replay_ratio_requested` | `1.031`, `2.062`, `4.125` |
| `replay_ratio_executed` | `1`, `1.031`, `2.062`, `2.078`, `4.125` |

## `tower`

Tower Climb. Maximize the held-out evaluation performance, reported for each completed experiment (n = 3 seeds per experiment).

336 configurations. The agent picks a configuration by its id; the prompt lists every id with its settings. This is not a full grid: each algorithm has 84 configurations, 81 from an orthogonal array design and 3 fixed anchors, and each value below appears with only some of the others.

| Hyperparameter | Values |
|---|---|
| `algorithm` | `A2C`, `DQN`, `PPO`, `Puffer-PPO` |
| `learning_rate` | `1e-4`, `3.333e-4`, `5.477e-4`, `0.001`, `0.003`, `0.005802`, `0.01`, `0.01741`, `0.05221` |
| `gamma` | `0.7991`, `0.933`, `0.9777` |
| `gae_lambda` | `0.2668`, `0.7556`, `0.9185` |
| `ent_coef` | `0.06667`, `0.2`, `0.6` |
| `vf_coef` | `1.584`, `4.751`, `14.25` |
| `max_grad_norm` | `0.4984`, `4.984`, `49.84` |
| `rollout_horizon` | `64`, `128`, `256` |
| `utd` | `0.25`, `1`, `4` |
| `target_period` | `125`, `500`, `2000` |
| `eps_decay_transitions` | `1503232`, `4508672`, `13527040` |
| `replay_capacity` | `1048576`, `4194304`, `16777216` |
| `batch_size` | `1024`, `4096`, `16384` |
| `learning_starts` | `65536`, `262144`, `1048576` |
| `clip_coef` | `0.04454`, `0.08907`, `0.1`, `0.1781`, `0.2`, `0.4` |
| `update_epochs` | `2`, `4`, `8` |
| `replay_ratio_requested` | `0.3438`, `0.6875`, `1.375` |
| `replay_ratio_executed` | `0.3125`, `0.3438`, `0.6875`, `0.7031`, `1.375` |
