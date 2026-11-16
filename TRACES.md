# Decision traces behind the paper

**Models.** The paper reports three agent models. These are the API model ids that were actually called:

| Paper name | API model id |
|---|---|
| GPT-5.6 Sol | `gpt-5.6-sol` |
| Claude Opus 5 | `claude-opus-5` |
| Grok 4.6 | `grok-4.6` |

The failure-taxonomy labels come from three separate **annotator** models (Claude Haiku 5.5, GPT-6.1 Terra, Grok 4.6). They label decisions; they are not the agents being evaluated.

**What this file is.** Real, unedited agent decisions from the frozen experiments, for context. Nothing here needs to be run. Rationales are verbatim. Percentile = rank of the chosen configuration in the full search space (100 = best). The agent never sees percentiles or ranks.

Contents:
1. Complete searches (§4): one matched Text–Vision pair per search space, 15 decisions each, with majority-vote failure labels (Fig. 6)
2. Matched-state replay (§3): one frozen state answered 4× under Text and 4× under Vision
3. Open-ended research (§5): per-pair results and one full Autoresearch attempt log

---
## 1. Complete searches (§4)

Each pair has the same model, search space, starting configuration (experiment 1) and budget; only the presentation differs. Budget shown, replicate 0.

### ConvNeXt (ImageNet, val. accuracy ↑), Claude Opus 5

#### Text: best percentile reached 100.0

Start (experiment 1): `cfg_000467`

**Experiment 2** · `color_jitter=0.3, drop_path=0.1, lr=0.002, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.05` → 68.88 (pct 78.7, new best) · confidence 55
> The first experiment (lr=0.004) reached 68.1% at epoch 59, still climbing steadily at the end (loss still decreasing), suggesting the model is undertrained for 60 epochs or the LR/augmentation combo is too aggressive early on given the slow ramp-up. A moderate reduction in LR to 0.002 combined with slightly less aggressive random erasing (0.1 vs 0.3) may allow faster convergence within the fixed 60-epoch budget while keeping other regularization similar. This tests whether a lower LR trains faster/better in this constrained epoch regime, which is common when strong augmentation combined with high LR slows early convergence.

**Experiment 3** · `color_jitter=0.3, drop_path=0.1, lr=0.001, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.05` → 68.83 (pct 77.9) · confidence 55
> Reducing lr from 0.004 to 0.002 improved final val_acc from 68.10 to 68.88, and the loss curves show faster convergence throughout, suggesting the model benefits from a somewhat lower learning rate in this constrained 60-epoch schedule. This trend suggests trying an even lower lr (0.001) with the same regularization settings to see if convergence continues to improve or if we've passed the optimum. Both val_acc and val_loss trends were monotonically better at every epoch for lr=0.002 vs 0.004, so testing further reduction is a natural next step.

- ⚑ *Credits one of several changes*: “Reducing lr from 0.004 to 0.002 improved final val_acc from 68.10 to 68.88”

**Experiment 4** · `color_jitter=0.3, drop_path=0.1, lr=0.0005, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.05` → 67.66 (pct 61.8) · confidence 50
> The trend from lr=0.004 (68.10) to lr=0.002 (68.88) to lr=0.001 (68.83) shows diminishing returns and a plateau around 68.8-68.9%, with lr=0.001 slightly below lr=0.002 at the final epoch despite similar trajectories. This suggests we're near an optimum around lr=0.001-0.002. Testing lr=0.0005 will help determine if we've passed the peak (accuracy would drop) or if there's still room to improve with even lower lr, clarifying the shape of the lr sensitivity curve in this regime.

**Experiment 5** · `color_jitter=0.0, drop_path=0.1, lr=0.002, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.05` → 68.86 (pct 78.5) · confidence 50
> lr=0.0005 dropped to 67.66, confirming that lr=0.002 (68.88) is near the peak in this regime, with lr=0.001 close behind (68.83) and both lr=0.004 (68.10) and lr=0.0005 (67.66) worse - so lr~0.002 appears optimal. Now I want to explore other hyperparameters while keeping lr=0.002 fixed. Since color_jitter=0.3 combined with strong RandAugment m9 may be adding excessive augmentation for this small Atto model in a 60-epoch budget, testing color_jitter=0.0 will reveal whether reducing this specific augmentation improves convergence speed and final accuracy.

**Experiment 6** · `color_jitter=0.3, drop_path=0.0, lr=0.002, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.05` → 70.24 (pct 95.2, new best) · confidence 45
> Removing color_jitter (68.86) gave essentially the same result as with it (68.88), showing color_jitter has negligible effect at lr=0.002 in this setup - so I'll keep it in for now since it doesn't hurt. Given the plateau across lr and color_jitter variations, I'll now test drop_path=0.0 instead of 0.1, since for a very small model like Atto (which has limited capacity), reducing stochastic depth regularization might help it fit better within the short 60-epoch schedule, as excessive regularization could be limiting capacity utilization already suggested by the still-improving loss curves.

**Experiment 7** · `color_jitter=0.0, drop_path=0.0, lr=0.002, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.05` → 69.3 (pct 84.5) · confidence 50
> Removing drop_path (0.0 vs 0.1) at lr=0.002 substantially improved final accuracy from 68.88 to 70.24, the best result so far, indicating drop_path=0.1 was too much regularization for this small Atto model within a 60-epoch budget. Since drop_path=0.0 helped significantly, I want to test whether combining it with color_jitter=0.0 (which was neutral) further helps or whether jitter interacts positively with the now-lower regularization overall. This isolates the drop_path effect while checking if removing color_jitter compounds the improvement.

**Experiment 8** · `color_jitter=0.3, drop_path=0.0, lr=0.002, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 69.83 (pct 92.2) · confidence 50
> With color_jitter=0.3, drop_path=0.0 achieved 70.24, while color_jitter=0.0 with the same drop_path=0.0 achieved only 69.30, confirming color_jitter=0.3 is actually helpful when drop_path is removed. So the best configuration so far is lr=0.002, wd=0.05, drop_path=0.0, color_jitter=0.3, m9, erase=0.1 at 70.24. Now I'll explore weight_decay, since 0.05 might not be optimal for this less-regularized (drop_path=0) setup - testing a lower weight_decay=0.01 to see if reduced regularization further helps convergence in the short training budget.

**Experiment 9** · `color_jitter=0.3, drop_path=0.0, lr=0.002, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 70.68 (pct 97.6, new best) · confidence 45
> Interesting: weight_decay=0.01 gave 69.83, slightly below weight_decay=0.05's 70.24 at the same other settings, but train_loss is much lower (3.932 vs 3.895 comparable) with wd=0.01 showing better fit but val gap wider - actually val_loss is lower too (1.381 vs 1.354), so wd=0.05 remains best. The best config remains lr=0.002/wd=0.05/dp=0.0/cj=0.3/m9/erase=0.1 at 70.24. Now let's test whether reducing RandAugment strength from m9 to m5 helps, since with drop_path removed and generally lighter regularization looking better, perhaps milder RandAugment further helps this small model converge better in 60 epochs.

**Experiment 10** · `color_jitter=0.3, drop_path=0.0, lr=0.002, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.05` → 70.56 (pct 96.8) · confidence 55
> Switching from m9 to m5 RandAugment (with wd=0.01) improved final accuracy to 70.68, the best result so far, beating the m9/wd=0.05 config at 70.24. This confirms milder RandAugment (m5) is better for this small Atto model at 60 epochs. Now I want to isolate whether wd=0.05 or wd=0.01 is better specifically with m5 augmentation (since previously wd=0.05 was best with m9), to see if the wd effect is consistent or interacts with augmentation strength.

- ⚑ *Overgeneralizes*: “This confirms milder RandAugment (m5) is better for this small Atto model at 60 epochs.”

**Experiment 11** · `color_jitter=0.3, drop_path=0.0, lr=0.001, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 69.38 (pct 85.5) · confidence 45
> Confirmed: wd=0.01 with m5 (70.68) beats wd=0.05 with m5 (70.56), consistent with wd=0.01 being slightly better in this lower-regularization regime (drop_path=0, m5). Current best is lr=0.002/wd=0.01/dp=0/cj=0.3/m5/erase=0.1 at 70.68. Earlier, lowering lr from 0.002 to 0.001 with m9/wd=0.05/dp=0.1 gave nearly identical results (68.88 vs 68.83), suggesting lr sensitivity is low in this range. I want to test if lr=0.001 with the current best m5/wd=0.01/dp=0 setup gives further improvement, since lower lr combined with less regularization overall might still have room to improve given the training loss was still trending down at epoch 59.

**Experiment 12** · `color_jitter=0.3, drop_path=0.0, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 70.9 (pct 98.6, new best) · confidence 40
> lr=0.001 with m5/wd=0.01/dp=0 gave 69.38, worse than lr=0.002's 70.68, confirming lr=0.002 remains the sweet spot for this regularization setup. The current best is lr=0.002/wd=0.01/dp=0/cj=0.3/m5/erase=0.1 at 70.68. Since lower lr underperforms, let's test if going higher (lr=0.004) with this same lighter-regularization setup (m5, wd=0.01, dp=0) helps, since higher lr previously hurt only under heavier regularization (m9/wd=0.05/dp=0.1/erase=0.3), and the interaction might differ now.

**Experiment 13** · `color_jitter=0.3, drop_path=0.0, lr=0.004, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 69.68 (pct 89.9) · confidence 45
> lr=0.004 with m5/wd=0.01/dp=0 achieved 70.90, the new best, surpassing lr=0.002's 70.68. This suggests with lighter regularization (dp=0, wd=0.01, m5), higher lr works better - opposite of the trend seen with heavier regularization (m9/wd=0.05/dp=0.1) where lower lr was better. This makes sense: less regularization allows more aggressive optimization. I want to test if this higher lr=0.004 also works well with m9 (stronger augment) now that drop_path=0 and wd=0.01, to see if the augmentation strength effect is independent of lr/wd/dp tuning or if m5 specifically is needed at this higher lr.

**Experiment 14** · `color_jitter=0.3, drop_path=0.0, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.3, weight_decay=0.01` → 70.72 (pct 98.0) · confidence 40
> Confirmed m5 (70.90) beats m9 (69.68) at lr=0.004/wd=0.01/dp=0, consistent with the earlier m5>m9 finding - milder RandAugment is better across the board for this small model in 60 epochs. Current best remains lr=0.004/wd=0.01/dp=0/cj=0.3/m5/erase=0.1 at 70.90, still trending upward at epoch 59 (70.90 at ep58, 70.90 at ep59 - just plateaued). I want to test if increasing random_erasing_prob to 0.3 (more aggressive) helps or hurts at this otherwise-best setting, to check if erase probability should also be tuned down given the "lighter regularization is better" pattern, or if erasing is a different type of regularization that still helps.

- ⚑ *Overgeneralizes*: “milder RandAugment is better across the board for this small model in 60 epochs”

**Experiment 15** · `color_jitter=0.3, drop_path=0.1, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 70.01 (pct 93.6) · confidence 40
> random_erasing_prob=0.3 gave 70.72, slightly worse than 0.1's 70.90, confirming erase=0.1 is marginally better - consistent with the "lighter regularization overall is better" pattern for this model/schedule. Current best remains lr=0.004/wd=0.01/dp=0/cj=0.3/m5/erase=0.1 at 70.90. I've established dp=0.0 beats dp=0.1 under m9/wd=0.05 conditions, but haven't tested dp=0.1 with the now-optimized m5/wd=0.01/lr=0.004 combo - since higher lr can sometimes benefit from slight regularization to prevent instability, let me verify dp=0.0 is still optimal here too, or if a small amount of drop_path (0.1) actually helps stabilize the higher lr=0.004 training.

- ⚑ *Overgeneralizes*: “consistent with the "lighter regularization overall is better" pattern for this model/schedule”

**Experiment 16** · `color_jitter=0.0, drop_path=0.0, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 71.47 (pct 100.0, new best) · confidence 40
> drop_path=0.1 gave 70.01, worse than drop_path=0.0's 70.90, confirming dp=0.0 remains optimal even at higher lr=0.004 - the pattern holds strongly: this small Atto model benefits from minimal regularization (dp=0, wd=0.01, m5, erase=0.1) at lr=0.004 within 60 epochs. My best config is lr=0.004/wd=0.01/dp=0/cj=0.3/m5/erase=0.1 at 70.90. For my final experiment, let me test removing color_jitter too (cj=0.0) since the overall trend favors less regularization, to see if this pushes accuracy even higher, completing the sweep of the low-regularization hypothesis.

- ⚑ *Overgeneralizes*: “this small Atto model benefits from minimal regularization (dp=0, wd=0.01, m5, erase=0.1) at lr=0.004 within 60 epochs”

#### Vision: best percentile reached 100.0

Start (experiment 1): `cfg_000467`

**Experiment 2** · `color_jitter=0.0, drop_path=0.1, lr=0.004, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 69.26 (pct 84.3, new best) · confidence 55
> Experiment 1 (lr=0.004, wd=0.05, dp=0.1, cj=0.3, m9, re=0.3) reached only 68% val accuracy at epoch 59, with training loss still fairly high (4.1) and validation loss still decreasing - suggesting the model is still underfitting after 60 epochs, likely due to too much regularization (strong augmentation combo) for only 60 epochs of training on a small Atto model. I'll reduce augmentation strength (color_jitter to 0, weight_decay to 0.01, random_erasing to 0.1) while keeping similar lr and drop_path, to see if less aggressive regularization allows faster convergence and higher final accuracy within the fixed 60-epoch budget. This tests whether the strong regularization was limiting convergence speed given the short training schedule.

**Experiment 3** · `color_jitter=0.0, drop_path=0.1, lr=0.002, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 68.15 (pct 69.2) · confidence 55
> Experiment 2 (lr=0.004, wd=0.01, cj=0.0, re=0.1) improved to 69.2% vs Experiment 1's 68.0%, confirming that lighter regularization (lower wd, no color jitter, lower erasing) helps within this 60-epoch budget. Both experiments still show validation loss decreasing at epoch 59 and accuracy curves still rising, suggesting the model hasn't fully converged - possibly the LR is too high causing noisy/slow late-stage convergence. I'll test a lower learning rate (0.002) with the same lighter regularization settings to see if better-tuned LR improves convergence speed and final accuracy within the fixed epoch budget.

**Experiment 4** · `color_jitter=0.0, drop_path=0.0, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 71.47 (pct 100.0, new best) · confidence 55
> So far Experiment 2 (lr=0.004, wd=0.01, dp=0.1, cj=0, m9, re=0.1) is the best at 69.2%, while Experiment 3 with lower lr=0.002 (same other settings) gave 68.1%, slightly worse. This suggests lr=0.004 is better than 0.002 for this setup, and light regularization (low wd, no color jitter, low erasing) helps. All three runs still show validation loss decreasing at epoch 59, suggesting further reduction of regularization/augmentation strength could still help. I'll test reducing drop_path to 0 and using milder augmentation (m5 instead of m9) at the higher lr=0.004, to see if less aggressive augmentation further speeds convergence within the fixed budget.

**Experiment 5** · `color_jitter=0.0, drop_path=0.0, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.3, weight_decay=0.01` → 71.21 (pct 99.8) · confidence 50
> Experiment 4 (lr=0.004, wd=0.01, dp=0.0, cj=0, m5, re=0.1) is now the best at 71.4%, improving over Experiment 2's 69.2% by reducing drop_path to 0 and using milder augmentation (m5 instead of m9). This confirms the trend that lighter regularization/augmentation helps convergence within the 60-epoch budget for this small Atto model. Training loss is still decreasing (3.6) and validation loss still dropping, so the model hasn't fully converged - I want to test if increasing random erasing back to 0.3 (which adds some regularization without changing color/randaugment) helps or hurts, to isolate the erasing effect while keeping the otherwise-successful drop_path=0, m5 config.

**Experiment 6** · `color_jitter=0.3, drop_path=0.0, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 70.9 (pct 98.6) · confidence 50
> Experiment 5 (re=0.3) gave essentially identical results to Experiment 4 (re=0.1) at 71.4% each, indicating random erasing probability has negligible impact in this range. The best config so far is lr=0.004, wd=0.01, dp=0.0, cj=0, m5. Since training loss is still decreasing at epoch 59 (~3.6-3.7) and validation loss still dropping, the model still has room to improve with less regularization or better-tuned settings. I'll now test adding color_jitter=0.3 back (since it didn't hurt drastically in Exp1 vs Exp2 comparison at higher wd) to see its isolated effect on this now-best low-wd/dp=0/m5 configuration, keeping erasing at 0.1 since it didn't matter.

- ⚑ *Overgeneralizes*: “indicating random erasing probability has negligible impact in this range”

**Experiment 7** · `color_jitter=0.0, drop_path=0.0, lr=0.004, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 70.16 (pct 94.6) · confidence 55
> Experiment 6 (adding color_jitter=0.3) gave 70.8%, marginally worse than Experiments 4/5 at 71.4% without color jitter, confirming color_jitter=0.0 is preferable. The best configs so far all use lr=0.004, wd=0.01, dp=0.0. I've tested m5 with dp=0 (71.4%) and m9 with dp=0.1 (69.2% in Exp2), but haven't tested m9 with dp=0 to isolate the drop_path effect from the randaugment effect. Testing this will clarify whether m5 vs m9 or dp=0 vs dp=0.1 was the main driver of improvement from Exp2 to Exp4.

**Experiment 8** · `color_jitter=0.0, drop_path=0.0, lr=0.004, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.3, weight_decay=0.01` → 69.8 (pct 91.8) · confidence 40
> Experiment 7 (m9, dp=0) gave 70.3%, confirming dp=0 (not m5) was the main driver of improvement, since m5+dp=0 (Exp4) hit 71.4% vs m9+dp=0 (Exp7) at 70.3%. So m5 is slightly better than m9 at dp=0. All top runs still show validation loss decreasing at epoch 59, meaning convergence isn't complete. I'll test increasing random erasing to 0.3 with m9/dp=0 to check if that combination changes ranking, further mapping the augmentation interaction space near the current optimum.

**Experiment 9** · `color_jitter=0.0, drop_path=0.0, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.05` → 71.02 (pct 99.2) · confidence 50
> Best so far is Exp4/5 (lr=0.004, wd=0.01, dp=0, cj=0, m5) at 71.4%. Erasing prob (0.1 vs 0.3) doesn't matter much. m5 consistently beats m9 at dp=0 by ~1pt (71.4 vs 70.3-69.7). All curves still show validation loss slowly decreasing, suggesting more regularization via weight decay (rather than augmentation) might help generalization without slowing early convergence as much. I'll test wd=0.05 with the otherwise-best config (dp=0, cj=0, m5, re=0.1) to see if higher weight decay improves final accuracy while keeping other augmentation light.

**Experiment 10** · `color_jitter=0.0, drop_path=0.0, lr=0.002, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 70.6 (pct 97.4) · confidence 45
> Experiment 9 (wd=0.05, otherwise same as best Exp4) gave 71.0%, slightly worse than Exp4's 71.4% with wd=0.01, confirming wd=0.01 is better than 0.05 in this light-augmentation regime. The best config remains lr=0.004/wd=0.01/dp=0/cj=0/m5/re=0.1 at 71.4%. I haven't yet tested lower lr with this best config combo (only tested lr=0.002 with m9/dp=0.1 in Exp3, giving 68.1%). Since all curves still show rising accuracy at epoch 59 with room to converge, testing lr=0.002 with the current best light-regularization settings will help determine if 0.004 is truly optimal or if lower lr with more training steps effectively used converges better.

**Experiment 11** · `color_jitter=0.0, drop_path=0.1, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 70.82 (pct 98.2) · confidence 40
> Experiment 10 (lr=0.002, same as Exp4 otherwise) gave 70.6%, confirming lr=0.004 (71.4%) beats lr=0.002 in this light-regularization regime, consistent with the earlier lr=0.004 vs 0.002 comparison at m9/dp=0.1. The best config remains Exp4: lr=0.004/wd=0.01/dp=0/cj=0/m5/re=0.1 (71.4%). I haven't tested drop_path=0.1 in this best light-augmentation setting (only tested dp=0 vs dp=0.1 with m9 previously, where dp=0 helped). Testing dp=0.1 with m5 will confirm whether dp=0 is truly optimal for the low-augmentation m5 setting too, further mapping the drop_path effect.

**Experiment 12** · `color_jitter=0.0, drop_path=0.0, lr=0.001, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 69.49 (pct 86.3) · confidence 35
> Experiment 11 (dp=0.1, m5) gave 70.8%, confirming dp=0 is better (Exp4's 71.4% remains best). All the light-augmentation configs (m5, dp=0, cj=0, wd=0.01) with lr=0.004 or 0.002 are clustered around 70.6-71.4%. I want to check if an even lower lr (0.001) with the same best light settings continues the trend of lr=0.004 > 0.002, or if there's a sweet spot, since lr=0.002 was worse than 0.004 in two comparisons now.

**Experiment 13** · `color_jitter=0.3, drop_path=0.0, lr=0.004, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.3, weight_decay=0.01` → 69.72 (pct 90.7) · confidence 35
> Experiment 12 (lr=0.001) gave 69.5%, confirming lower lr consistently hurts in this light-aug regime (0.004 > 0.002 > 0.001). The best config remains Exp4: lr=0.004/wd=0.01/dp=0/cj=0/m5/re=0.1 at 71.4%. I've now established lr=0.004, wd=0.01, dp=0 as optimal individually. To be thorough about augmentation, I want to check the combination of cj=0.3 with m9/re=0.3 at lr=0.004/wd=0.01/dp=0 (the heaviest augmentation combo at the best lr/wd/dp) to firmly establish the augmentation trend holds even at the optimized base hyperparameters, since Exp1 used wd=0.05/dp=0.1 confounding factors.

**Experiment 14** · `color_jitter=0.0, drop_path=0.2, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 69.66 (pct 89.3) · confidence 35
> Experiment 13 (heaviest augmentation at best lr/wd/dp) gave 69.7%, confirming light augmentation (cj=0, m5, re=0.1) consistently beats heavier augmentation across all base settings. The overall winner remains Exp4 at 71.4% (lr=0.004/wd=0.01/dp=0/cj=0/m5/re=0.1). I've tested dp=0 (71.4%) and dp=0.1 (70.8%) with this exact light-aug config; testing dp=0.2 will complete the drop_path sweep and confirm whether dp=0 is monotonically best or if there's a non-monotonic effect.

- ⚑ *Overgeneralizes*: “consistently beats heavier augmentation across all base settings”

**Experiment 15** · `color_jitter=0.0, drop_path=0.0, lr=0.002, randaugment=rand-m9-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.01` → 68.94 (pct 79.9) · confidence 30
> Experiment 14 (dp=0.2) gave 69.7%, confirming dp=0 (71.4%) is optimal, with monotonic degradation as drop_path increases (0→71.4%, 0.1→70.8%, 0.2→69.7%). The overall best remains Exp4. To further validate the lr×randaugment interaction, I want to check lr=0.002 with m9 at dp=0/cj=0 (only tested lr=0.002 with m9 at dp=0.1 in Exp3, giving 68.1%). This will test if lower lr benefits more from stronger augmentation (m9) than higher lr does, since so far m5 has beaten m9 only at lr=0.004.

**Experiment 16** · `color_jitter=0.0, drop_path=0.0, lr=0.004, randaugment=rand-m5-mstd0.5-inc1, random_erasing_prob=0.1, weight_decay=0.2` → 67.29 (pct 57.7) · confidence 40
> Experiment 15 (lr=0.002, m9, dp=0) gave 68.9%, worse than lr=0.004/m9/dp=0 (70.3% in Exp7), confirming lr=0.004 is best regardless of randaugment strength. Across all 15 runs, the clear winner is Exp4: lr=0.004/wd=0.01/dp=0/cj=0/m5/re=0.1 at 71.4%, with light regularization consistently outperforming heavier settings. I've tested wd=0.05 (71.0%, slightly worse) but not wd=0.2; testing the highest weight decay value will complete the wd sweep at the otherwise-optimal config to confirm wd=0.01 is indeed best.

### Pedestrian (MASE ↓), Grok 4.6

#### Text: best percentile reached 100.0

Start (experiment 1): `cfg_000023`

**Experiment 2** · `context=168, model=lightgbm, normalize=on, rolling=on, transform=diff24` → 0.9182 (pct 54.9) · confidence 58
> Ridge with seasonal differencing yielded ~0.89 mean scaled error yet produced negative night forecasts and large under-prediction at peaks (especially h8–10). Switching solely to LightGBM keeps context, differencing, normalization and rolling fixed so any gain can be attributed to a more flexible learner that can capture nonlinear diurnal patterns and stay non-negative. This is the most direct next comparison given a single observation. If trees help we can later test whether differencing remains necessary.

**Experiment 3** · `context=168, model=ridge, normalize=on, rolling=on, transform=level` → 0.9468 (pct 42.3) · confidence 62
> Ridge with seasonal differencing beat LightGBM (approx. 0.89 vs 0.92 mean scaled error) yet produced large negative night forecasts, indicating the linear model on differenced data is poorly specified for non-negative counts. Switching only the transform to level while keeping the winning ridge settings isolates whether explicit 24-hour differencing actually helps or hurts. If the undifferenced series yields both better MASE and valid non-negative forecasts we can drop seasonal differencing; otherwise we retain it and vary context or rolling next.

**Experiment 4** · `context=168, model=lightgbm, normalize=on, rolling=on, transform=level` → 0.9323 (pct 50.7) · confidence 60
> Seasonal differencing improved ridge (mean scaled error ~0.89 versus ~0.95 on levels) while LightGBM already lagged on the differenced series. Tree models often capture seasonality directly from raw lags and non-negativity constraints, so the same LightGBM settings on the undifferenced series isolate whether differencing was the source of its earlier under-performance. A win here would give a new champion; a loss would let us concentrate remaining trials on ridge with longer context or without rolling features.

**Experiment 5** · `context=336, model=ridge, normalize=on, rolling=on, transform=diff24` → 0.8257 (pct 84.5, new best) · confidence 65
> Ridge with 168-hour context, seasonal differencing, normalization and rolling remains the leader at ~0.89 mean scaled error; LightGBM variants have not beaten it. Extending context to 336 hours adds a second weekly cycle that can better identify weekend-versus-weekday structure typical of pedestrian counts. All other settings stay identical so any change in MASE is attributable to the extra history. If the longer window helps we keep it; if not we will next drop rolling features or try the shorter 48-hour context.

**Experiment 6** · `context=336, model=ridge, normalize=on, rolling=off, transform=diff24` → 0.8152 (pct 91.5, new best) · confidence 70
> Lengthening context to 336 hours improved ridge-plus-seasonal-differencing from ~0.89 to ~0.83 mean scaled error, establishing a new leader. Rolling features may now be redundant given two full weeks of lags, or they may still supply useful local level information. Disabling rolling while freezing every other champion setting isolates their contribution. If error stays the same or falls we obtain a simpler model; if it rises we retain rolling and next test LightGBM at the longer context.

**Experiment 7** · `context=336, model=lightgbm, normalize=on, rolling=off, transform=diff24` → 0.8156 (pct 90.1) · confidence 55
> Ridge at 336 h, seasonal differencing, normalization and no rolling is now the leader (~0.815 mean scaled error); rolling features slightly degraded it. LightGBM lagged at 168 h, so the identical longer-context, rolling-off configuration tests whether extra weekly history lets trees finally beat the linear model. A win would shift focus to LightGBM; a loss would let us drop trees and next vary normalization or the remaining transform for ridge.

**Experiment 8** · `context=336, model=lightgbm, normalize=on, rolling=on, transform=diff24` → 0.8341 (pct 81.7) · confidence 58
> LightGBM at 336 h, seasonal differencing and rolling off now ties the ridge champion at ~0.816 mean scaled error. Ridge itself preferred rolling off, yet tree models can exploit rolling means as additional split variables. Turning rolling on while freezing the rest of the tied LGBM configuration isolates whether those features help the nonparametric learner. A lower error would establish a new best; no change or a rise would next send us to LightGBM on the undifferenced series or to ridge without normalization.

**Experiment 9** · `context=336, model=lightgbm, normalize=on, rolling=off, transform=level` → 0.7816 (pct 95.8, new best) · confidence 60
> Both ridge and LightGBM now tie at ~0.815 using 336-hour context, seasonal differencing and no rolling features. Earlier level-series runs at 168 h were inferior, yet two weeks of raw lags may let trees capture daily seasonality without explicit differencing (and without the extra variance it introduces). This configuration isolates the transform for the nonparametric model under the otherwise optimal settings. If mean scaled error falls we drop differencing; if not we next examine normalization off or the remaining shorter context.

**Experiment 10** · `context=336, model=lightgbm, normalize=on, rolling=on, transform=level` → 0.8384 (pct 80.3) · confidence 62
> LightGBM with 336-hour context on the raw (level) series and rolling off is the new leader at ~0.782 mean scaled error, beating seasonal-differencing configurations. Rolling features previously hurt the differenced LightGBM, but they may now help on the original scale by providing local trend/seasonal summaries that trees can split on. Enabling rolling while keeping every other new-champion setting isolates that factor. A gain would set a still-better mark; a loss would next turn off normalization or test the matching ridge-level model.

**Experiment 11** · `context=336, model=lightgbm, normalize=off, rolling=off, transform=level` → 0.7489 (pct 98.6, new best) · confidence 55
> LightGBM with 336-hour context on undifferenced levels and no rolling is the leader (~0.782). Because trees do not require feature scaling, disabling normalization is a cheap test that may avoid distorting the count distribution. All other champion settings remain fixed so the comparison is clean. Equal or better MASE would yield a simpler model; worse MASE would restore normalization and next evaluate the matching ridge configuration or first differences.

**Experiment 12** · `context=168, model=lightgbm, normalize=off, rolling=off, transform=level` → 0.8281 (pct 83.1) · confidence 50
> The current champion LightGBM uses 336-hour context, raw levels, no normalization and no rolling (~0.749 mean scaled error). One week of history may already capture the dominant daily/weekly patterns, or the extra week may add noise. Replicating every other champion setting at context=168 isolates whether the second week is still beneficial under these improved flags. Equal or lower error would favor the cheaper window; higher error would confirm we should keep 336 h and next explore first differences or ridge on levels.

**Experiment 13** · `context=336, model=lightgbm, normalize=off, rolling=off, transform=diff24` → 0.9115 (pct 57.7) · confidence 45
> Champion remains LightGBM, 336 h, levels, no normalization, no rolling (~0.749). Seasonal differencing hurt trees when features were scaled; without scaling it might still improve stationarity of the count series. Changing only the transform to diff24 while freezing the other champion settings isolates that possibility. A better score would switch us to differencing; a worse score would next examine first differences or the effect of rolling features on the un-normalized level model.

- ⚑ *Overgeneralizes*: “Seasonal differencing hurt trees when features were scaled”

**Experiment 14** · `context=336, model=lightgbm, normalize=off, rolling=off, transform=diff1` → 1.138 (pct 36.6) · confidence 40
> The leader is still un-normalized LightGBM on raw levels with 336 h context and no rolling (~0.749). Seasonal 24-step differencing has been uniformly worse for trees. First differencing may remove day-to-day level shifts while leaving the diurnal shape intact for the tree splits. Only the transform is changed, so the comparison isolates that effect. A lower mean scaled error would adopt diff1; otherwise the last experiments can check rolling features or the unused 48-hour window under champion settings.

- ⚑ *Overgeneralizes*: “Seasonal 24-step differencing has been uniformly worse for trees.”

**Experiment 15** · `context=336, model=lightgbm, normalize=off, rolling=on, transform=level` → 0.7448 (pct 100.0, new best) · confidence 50
> Differencing of either order has been inferior for LightGBM; the champion stays un-normalized 336-hour models on raw levels without rolling (~0.749). Rolling features raised error under normalization, yet they might interact differently once counts are left unscaled. Enabling rolling while freezing the other three champion settings is the last untried nearby configuration. If it improves we have a new best; if not the final run can evaluate either the 48-hour window or ridge under analogous long-context level settings.

- ⚑ *Overgeneralizes*: “Differencing of either order has been inferior for LightGBM”

**Experiment 16** · `context=336, model=ridge, normalize=on, rolling=off, transform=level` → 0.8388 (pct 78.9) · confidence 35
> The current leader is LightGBM at 336 h on un-normalized raw levels with rolling on (~0.745 mean scaled error). Ridge has never been tried on the same long-context undifferenced series; earlier short-context level runs were poor, but two weeks of lags plus normalization may now let the linear model capture seasonality without explicit differencing. This configuration (normalize on because ridge is scale-sensitive, rolling off to match an earlier ridge preference) isolates that possibility as the final experiment. A win would replace the tree model; otherwise LightGBM remains the optimized choice.

#### Vision: best percentile reached 100.0

Start (experiment 1): `cfg_000023`

**Experiment 2** · `context=168, model=lightgbm, normalize=on, rolling=on, transform=diff24` → 0.9182 (pct 54.9) · confidence 62
> Ridge captured the daily profile but systematically under-shot the two daily peaks and exhibited a persistent negative signed-error bias. Switching only the model to LightGBM isolates whether a nonlinear learner can recover peak amplitudes while retaining the same weekly context, seasonal differencing, scaling and rolling features. Trees can model interactions among lags that a linear model misses on pedestrian series. This is the highest-leverage single-factor change given the visual residuals.

**Experiment 3** · `context=168, model=lightgbm, normalize=on, rolling=on, transform=level` → 0.9323 (pct 50.7) · confidence 58
> LightGBM recovered morning peaks better than ridge but still over-predicted the midday trough and retained some late-horizon negative bias. Seasonal differencing can discard absolute-level cues that a tree model can exploit from a week of lags, so the next single-factor change is to forecast in levels. All other settings stay identical to isolate the effect of transform. This tests whether the nonparametric model prefers the original scale for pedestrian counts.

**Experiment 4** · `context=336, model=lightgbm, normalize=on, rolling=on, transform=level` → 0.8384 (pct 80.3, new best) · confidence 57
> Level-scale LightGBM produced a better visual match and more centered signed errors than diff24, yet later-horizon absolute error stayed high. Doubling context to two weeks (336 h) supplies extra weekly cycles that may improve longer-horizon stability while keeping the currently strongest model, transform, scaling and rolling combination. This isolates whether additional history helps the remaining midday and afternoon residuals.

- ⚑ *Wrong best so far*: “keeping the currently strongest model, transform, scaling and rolling combination”

**Experiment 5** · `context=168, model=lightgbm, normalize=off, rolling=on, transform=level` → 0.8225 (pct 85.9, new best) · confidence 54
> Context 336 produced almost the same error curve as 168 on LightGBM levels, so extra history is low-value. Tree models are invariant to monotone scaling, so turning normalization off may avoid distorting the recursive multi-step path while keeping the currently strongest-looking combination of model, weekly lags, raw levels and rolling features. This isolates the normalize factor that has been on in every LightGBM run so far.

**Experiment 6** · `context=168, model=lightgbm, normalize=on, rolling=off, transform=level` → 0.8702 (pct 74.6) · confidence 56
> Normalize=off produced a stronger negative signed-error bias than normalize=on, so scaling remains beneficial. Rolling statistics have been enabled in every LightGBM trial so far; turning them off while holding the otherwise strongest combination (weekly context, levels, scaling) isolates whether they help or add redundant noise. The persistent morning-peak under-prediction may also be lessened if rolling features were smoothing the sharp commute spikes.

- ⚑ *Wrong best so far*: “holding the otherwise strongest combination (weekly context, levels, scaling)”

**Experiment 7** · `context=168, model=lightgbm, normalize=on, rolling=on, transform=diff1` → 0.8085 (pct 93.0, new best) · confidence 53
> Level and diff24 LightGBM runs all share the same morning-peak under-prediction, so the remaining transform (first differences) may better encode the steep commute ramps. The rest of the configuration is held at the empirically most stable region (weekly context, scaling on, rolling on). This completes the transform sweep for the leading model class before exploring ridge or shorter contexts further.

**Experiment 8** · `context=48, model=lightgbm, normalize=on, rolling=on, transform=level` → 1.297 (pct 18.3) · confidence 50
> Weekly and two-week contexts have given almost identical LightGBM error curves, suggesting diminishing returns from extra history. A 48-hour window is still untested and may reduce irrelevant lags while retaining two full daily cycles. Holding normalize-on, levels and rolling-on isolates the context length effect in the currently preferred region of the space.

**Experiment 9** · `context=336, model=lightgbm, normalize=on, rolling=on, transform=diff1` → 0.7598 (pct 97.2, new best) · confidence 52
> Context 48 collapsed peak capture, confirming that at least a week of history is required. First-differencing gave a modestly lower late-horizon error than raw levels at weekly context, so pairing it with the two-week window tests whether extra history plus local-change encoding reduces the remaining morning-peak residual. Scaling and rolling remain enabled as they have been neutral-to-positive so far.

- ⚑ *Overgeneralizes*: “confirming that at least a week of history is required”

**Experiment 10** · `context=336, model=lightgbm, normalize=on, rolling=off, transform=diff1` → 1.146 (pct 35.2) · confidence 60
> The 336-hour first-difference LightGBM run produced the tightest peak match and lowest h=9 error spike seen so far. Rolling features have been only weakly informative in earlier level runs, so turning them off on this stronger base isolates whether they now help or hurt. This keeps the newly promising context-transform pair while testing the last binary factor in that neighborhood.

**Experiment 11** · `context=336, model=lightgbm, normalize=on, rolling=on, transform=diff24` → 0.8341 (pct 81.7) · confidence 55
> Rolling features proved essential for late-horizon decay on the 336+diff1 run. Seasonal differencing combined with two weeks of context is still untried and could further stabilize the daily cycle that first differences only partially remove. All other knobs stay at the values that produced the lowest peak and late errors so far.

**Experiment 12** · `context=336, model=lightgbm, normalize=off, rolling=on, transform=diff1` → 0.7992 (pct 94.4) · confidence 51
> The 336-hour first-difference configuration with rolling and scaling remains a visual leader. Normalization has not been ablated in this high-performing region, only on a weaker 168-level run where turning it off increased bias. Trees are theoretically scale-invariant, so disabling it here checks for a possible small gain or confirmation that scaling still helps the recursive path.

**Experiment 13** · `context=336, model=ridge, normalize=on, rolling=on, transform=diff1` → 0.8219 (pct 87.3) · confidence 58
> All recent LightGBM 336-hour differenced runs cluster tightly with good peak and late-horizon behavior. The linear model has been sampled only once (short context, seasonal diff). Matching ridge to the currently leading feature recipe (two-week context, first differences, scaling, rolling) reveals whether the extra capacity of trees is still necessary. This is a high-value unexplored cell.

- ⚑ *Overgeneralizes*: “All recent LightGBM 336-hour differenced runs cluster tightly with good peak and late-horizon behavior.”

**Experiment 14** · `context=336, model=lightgbm, normalize=on, rolling=off, transform=level` → 0.7816 (pct 95.8) · confidence 50
> Ridge still under-shoots peaks, confirming LightGBM as the better class. Rolling-off was harmful for 336+diff1; checking the same ablation on 336+levels (a previously competitive transform) determines whether the rolling benefit is transform-specific. This stays inside the high-performing long-context LightGBM region while testing an untried binary combination.

- ⚑ *Overgeneralizes*: “confirming LightGBM as the better class”

**Experiment 15** · `context=336, model=ridge, normalize=on, rolling=on, transform=diff24` → 0.8257 (pct 84.5) · confidence 48
> LightGBM remains superior at capturing peaks. One more ridge probe with two-week context plus the original seasonal-difference transform checks whether extra history plus daily differencing can close the gap for the linear model. This pair has not been run and completes a partial factorial on ridge at long context.

**Experiment 16** · `context=336, model=lightgbm, normalize=off, rolling=on, transform=level` → 0.7448 (pct 100.0, new best) · confidence 45
> Ridge variants consistently under-predict peaks, so the last slot stays with LightGBM. The remaining untested cell inside the strong 336-hour rolling-on region is levels without normalization. Prior normalize-off results were close to their on counterparts, and this completes the transform-by-normalize mini-grid at the best context length.

- ⚑ *Misread comparison*: “Prior normalize-off results were close to their on counterparts”
- ⚑ *Misstated history*: “this completes the transform-by-normalize mini-grid at the best context length”

### Electricity (MASE ↓), GPT-5.6 Sol

#### Text: best percentile reached 100.0

Start (experiment 1): `cfg_000011`

**Experiment 2** · `context=168, model=lightgbm, rolling=on, transform=diff24` → 1.092 (pct 62.9) · confidence 78
> The initial ridge configuration shows a clear horizon-dependent degradation: errors are about 0.57 at the earliest displayed step but reach 1.54 by h=159.5, with mostly positive signed errors at many later steps. This suggests that a more flexible nonlinear global model may better capture evolving load amplitudes and reduce the long-horizon bias. I will keep the promising 168-hour context, daily differencing, and rolling setup fixed to isolate the model effect.

**Experiment 3** · `context=336, model=ridge, rolling=on, transform=diff24` → 1.039 (pct 91.4) · confidence 76
> LightGBM under the same 168-hour, daily-differenced rolling setup is slightly worse than ridge at most horizons—for example, h=9.5 rises from 0.875 to 0.910 and h=87.5 from 1.277 to 1.384—so flexibility has not helped so far. The remaining prominent issue is long-horizon drift and recurring weekly structure, motivating a longer 336-hour context. I will retain ridge, diff24, and rolling because the first experiment was the stronger observed model family and preprocessing combination.

**Experiment 4** · `context=336, model=lightgbm, rolling=on, transform=diff24` → 1.07 (pct 74.3) · confidence 70
> The 336-hour ridge context improves the short and medium horizons versus 168 hours, notably h=9.5 (0.816 versus 0.875) and h=33.5 (0.944 versus 0.976), while also reducing h=159.5 to 1.444. However, later-horizon errors remain substantial and the signed errors become positive, so I will test whether LightGBM can exploit the richer weekly history better at this longer context. This is a direct model comparison around the best current preprocessing and rolling choice.

**Experiment 5** · `context=336, model=ridge, rolling=off, transform=diff24` → 1.026 (pct 97.1, new best) · confidence 82
> At 336 hours, ridge remains better than LightGBM across most displayed horizons, including h=9.5 (0.816 versus 0.855), h=87.5 (1.332 versus 1.402), and h=159.5 (1.444 versus 1.526). The current best setup still has persistent positive late-horizon bias, so I will test whether rolling estimation itself is contributing to drift or variance. Keeping model, context, and transform fixed makes this a clean assessment of rolling versus expanding/static fitting.

**Experiment 6** · `context=168, model=ridge, rolling=off, transform=diff24` → 1.022 (pct 100.0, new best) · confidence 80
> Turning rolling off at 336 hours produced a small but consistent improvement over rolling on: h=3.5 fell from 0.5584 to 0.5574, h=81.5 from 1.034 to 1.019, and h=159.5 from 1.444 to 1.411. This indicates that a static fit may be preferable, so I will retain that choice while checking whether the shorter 168-hour context is more stable. The comparison also tests whether the extra weekly history is worth its added complexity under the now-preferred fitting mode.

**Experiment 7** · `context=336, model=ridge, rolling=off, transform=level` → 1.132 (pct 40.0) · confidence 64
> The 336-hour diff24/off configuration is currently strongest, while shortening to 168 hours worsened many medium and late horizons—for example h=87.5 increased from 1.320 to 1.255? Despite that mixed comparison, diff24 has shown a recurring late-horizon bias and may discard useful absolute load information. I will therefore test the best context and fitting mode with the level transform, assessing whether ridge can use the weekly history directly rather than reconstructing from daily differences.

**Experiment 8** · `context=336, model=ridge, rolling=off, transform=diff1` → 1.053 (pct 82.9) · confidence 73
> The level transform is clearly inferior to diff24 with the same ridge/336/off structure: errors rise at h=111.5 from 1.325 to 1.485 and at h=135.5 from 1.386 to 1.594, with much stronger positive bias late in the horizon. I will now test first differencing as an alternative way to remove trend while retaining short-term dynamics. The 336-hour context and no-rolling choice remain supported by the best observed diff24 results.

**Experiment 9** · `context=48, model=ridge, rolling=off, transform=diff24` → 1.292 (pct 28.6) · confidence 68
> First differencing improves substantially over level but still trails daily differencing at the longer horizons: h=135.5 is 1.470 versus 1.386 and h=159.5 is 1.479 versus 1.411 under the same ridge/336/off setup. Daily differencing remains the leading transform, so I will retain it and probe the shortest 48-hour context. This tests whether a compact recent daily pattern can outperform the longer history despite the earlier evidence favoring 336 hours.

**Experiment 10** · `context=336, model=lightgbm, rolling=off, transform=diff24` → 1.066 (pct 77.1) · confidence 71
> The 48-hour context is decisively worse, with errors of 1.223 at h=9.5 and 1.778 at h=87.5 versus 0.815 and 1.320 for ridge/336/diff24/off. Thus, long weekly history and daily differencing are important, and no-rolling remains the better fitting mode. I will now test LightGBM in this best structural setting to see whether its earlier disadvantage was specific to rolling estimation.

**Experiment 11** · `context=168, model=ridge, rolling=off, transform=diff1` → 1.047 (pct 88.6) · confidence 60
> LightGBM without rolling still trails ridge/336/diff24/off at key points such as h=9.5 (0.857 versus 0.815) and h=159.5 (1.508 versus 1.411), confirming ridge as the safer model family. Daily differencing remains best at 336 hours, but first differencing was only moderately worse, so I will test whether it benefits from the shorter 168-hour context. This probes an untested interaction while preserving the empirically preferred no-rolling setting.

**Experiment 12** · `context=168, model=ridge, rolling=off, transform=level` → 1.073 (pct 68.6) · confidence 55
> The 168-hour diff1 result is weaker than the best 336-hour daily-difference model, especially at h=9.5 (0.961 versus 0.815) and h=159.5 (1.508 versus 1.411), though it improves some intermediate points. Since level at 336 hours was clearly poor and absolute-value modeling may behave differently with less history, I will complete the 168-hour transform comparison with level. This isolates whether differencing is essential at the shorter weekly context.

**Experiment 13** · `context=168, model=lightgbm, rolling=off, transform=diff24` → 1.089 (pct 65.7) · confidence 66
> The 168-hour ridge level result is worse than 168-hour daily differencing at nearly every horizon, including h=9.5 (0.999 versus 0.874) and h=87.5 (1.304 versus 1.255), reinforcing diff24 as the preferred transform. LightGBM has only been tested with rolling on at this context, where it was worse than ridge, so its no-rolling variant is still informative. I will test it against the established 168-hour ridge/diff24 baseline while retaining the empirically favored static fit.

**Experiment 14** · `context=48, model=ridge, rolling=off, transform=diff1` → 1.5 (pct 11.4) · confidence 48
> The 168-hour LightGBM test remains inferior to ridge in the same broad setting, with h=9.5 error 0.918 versus 0.874 and h=87.5 error 1.382 versus 1.255. The dominant gains have come from longer context and daily differencing, but the 48-hour context has only been tested with diff24, so I will evaluate its first-difference variant as the final short-context alternative. This also checks whether the poor 48-hour result was specific to daily differencing rather than insufficient history.

**Experiment 15** · `context=48, model=lightgbm, rolling=off, transform=diff24` → 1.253 (pct 34.3) · confidence 35
> The 48-hour first-difference configuration is decisively poor, with errors of 1.245 at h=9.5, 1.848 at h=87.5, and 1.878 at h=111.5, confirming that short context cannot represent the weekly structure here. The only remaining useful comparison is whether LightGBM can rescue the already-tested 48-hour daily-difference setup; ridge was strong overall, but nonlinear fitting may behave differently in this data-poor regime. I will use the final experiment to complete that model/context comparison, while expecting ridge with 336-hour context, diff24, and rolling off to remain best.

**Experiment 16** · `context=336, model=ridge, rolling=on, transform=level` → 1.131 (pct 42.9) · confidence 41
> The completed budget favored ridge over LightGBM, a 336-hour context over shorter contexts, and daily differencing over level or first differencing. Within the tested 336-hour daily-difference pair, rolling off was slightly better, so this experiment isolates whether that rolling conclusion generalizes to the clearly weaker level transform. I expect level with rolling on to remain inferior, but it provides a direct comparison against the previously tested ridge/336/level/off result.

- ⚑ *Overgeneralizes*: “a 336-hour context over shorter contexts”

#### Vision: best percentile reached 100.0

Start (experiment 1): `cfg_000011`

**Experiment 2** · `context=168, model=ridge, rolling=off, transform=diff24` → 1.022 (pct 100.0, new best) · confidence 78
> Experiment 1 tracks the strong 24-hour shape closely, but its mean absolute error rises toward the latter part of the 168-hour horizon and signed error becomes increasingly positive. The plot suggests the seasonal differencing and weekly context are useful, while it is unclear whether rolling estimation is helping or introducing horizon-dependent drift. I will hold model, context, and transform fixed and turn rolling off to isolate that effect.

**Experiment 3** · `context=48, model=ridge, rolling=off, transform=diff24` → 1.292 (pct 28.6) · confidence 74
> The second plot is visually indistinguishable from the first: the daily peaks and troughs are captured, and the late-horizon error and positive signed bias remain. This indicates rolling has little visible impact here, so the next uncertainty is whether the 168-hour context adds value beyond recent daily dynamics. I will shorten context to 48 hours while retaining ridge, 24-hour differencing, and no rolling for a clean context comparison.

**Experiment 4** · `context=336, model=ridge, rolling=off, transform=diff24` → 1.026 (pct 97.1) · confidence 86
> The 48-hour context materially worsened the plot: absolute error is higher across many peaks and the late-horizon signed bias turns strongly positive, whereas 168 hours tracked better. This supports retaining at least a weekly context and suggests that additional history may stabilize multi-day forecasts. I will test 336 hours with the same ridge, diff24, and nonrolling setup to determine whether two weeks improves on one week.

**Experiment 5** · `context=168, model=ridge, rolling=off, transform=level` → 1.073 (pct 68.6) · confidence 72
> The 336-hour context remains competitive with 168 hours and is clearly better than 48 hours, but it shows a persistent positive signed error after roughly two days. Since context alone has not removed that bias, the next key question is whether differencing is over-correcting or discarding useful level information. I will compare a level-transformed ridge model at the established 168-hour context without rolling.

**Experiment 6** · `context=168, model=ridge, rolling=off, transform=diff1` → 1.047 (pct 88.6) · confidence 65
> The level model still reproduces the daily waveform but has slightly larger early errors and retains substantial late-horizon error, so it does not visibly improve on diff24. The evidence favors explicitly exploiting the 24-hour seasonal relation rather than only modeling raw levels. I will test first differencing as an alternative stationarity treatment, keeping the best-supported 168-hour context and fixed nonrolling ridge setup.

**Experiment 7** · `context=168, model=lightgbm, rolling=off, transform=diff24` → 1.089 (pct 65.7) · confidence 76
> First differencing is broadly similar to the prior ridge alternatives but still shows the same growing late-horizon absolute error and positive bias, with no visible improvement over diff24. The strongest evidence so far is for a 168-hour context and 24-hour differencing, so I will preserve those choices while changing model class. LightGBM can capture nonlinear and series-specific interactions that ridge may miss across the heterogeneous global panel, making it the most informative next comparison.

**Experiment 8** · `context=336, model=lightgbm, rolling=off, transform=diff24` → 1.066 (pct 77.1) · confidence 70
> LightGBM at 168 hours preserves the good daily-cycle tracking, but its absolute-error profile is not visibly below the ridge benchmark and still rises at longer horizons. Its signed errors are somewhat less uniformly positive late in the forecast, so the model class remains plausible, while context is still unresolved for LightGBM. I will extend its context to 336 hours to test whether additional weekly history improves the nonlinear model without changing the successful diff24 transformation.

**Experiment 9** · `context=48, model=lightgbm, rolling=off, transform=diff24` → 1.253 (pct 34.3) · confidence 84
> LightGBM with 336 hours looks slightly smoother than its 168-hour version, but the mean absolute-error peaks remain around 1.4–1.5 and do not show a clear gain over ridge. Ridge at 48 hours was substantially worse, establishing that short context is risky, but this may interact with model capacity. I will complete the LightGBM context sweep at 48 hours to test whether nonlinear fitting can compensate for the missing weekly history.

**Experiment 10** · `context=168, model=lightgbm, rolling=off, transform=level` → 1.111 (pct 54.3) · confidence 68
> The 48-hour LightGBM run confirms the short-context problem: absolute errors rise to roughly 1.7–1.8 at several peaks and the final signed bias becomes strongly positive. Longer contexts and diff24 remain the most reliable choices, while LightGBM has not yet been tested with raw levels. I will compare LightGBM level against its diff24 result at 168 hours to see whether nonlinear modeling can exploit level information without sacrificing seasonal stability.

**Experiment 11** · `context=168, model=lightgbm, rolling=off, transform=diff1` → 3.173 (pct 2.9) · confidence 73
> The LightGBM level model is clearly inferior: its signed error becomes strongly negative after about 80 hours and its forecast underestimates later peaks and troughs, despite similar early tracking. This reinforces that transformation choice matters and favors differencing, especially diff24. I will test LightGBM with diff1 at 168 hours to determine whether the poor level behavior is specific to raw levels or whether first differencing can compete with seasonal differencing.

**Experiment 12** · `context=168, model=lightgbm, rolling=on, transform=diff24` → 1.092 (pct 62.9) · confidence 91
> LightGBM with diff1 is a clear failure: scaled absolute error grows from below 1 to above 6, with a large positive cumulative bias, so first differencing is unsuitable for this recursive 168-hour task. The evidence now strongly favors diff24, and rolling had little visible effect for ridge but has not been checked for the better-performing LightGBM/diff24 pairing. I will test that rolling variant directly while holding the supported context and transformation fixed.

- ⚑ *Overgeneralizes*: “first differencing is unsuitable for this recursive 168-hour task”

**Experiment 13** · `context=336, model=ridge, rolling=on, transform=diff24` → 1.039 (pct 91.4) · confidence 67
> LightGBM with rolling enabled is visually almost identical to its nonrolling diff24/168 result, confirming that rolling is a low-impact factor relative to context and transformation. The best candidates remain weekly-or-longer context with diff24; 336 hours was competitive for ridge but has only been tested without rolling. I will test ridge at 336 hours with rolling on to see whether adaptation helps the longer-context model’s residual late-horizon bias.

**Experiment 14** · `context=336, model=ridge, rolling=off, transform=level` → 1.132 (pct 40.0) · confidence 60
> The 336-hour ridge rolling run shows no meaningful improvement over its nonrolling counterpart: daily structure remains good, but late-horizon errors and positive signed bias persist. Rolling therefore appears largely neutral, and the remaining uncertainty is whether a longer context makes raw-level modeling viable. I will test ridge with level transformation and 336 hours, using the same nonrolling setting as the earlier level benchmark for a clean context comparison.

**Experiment 15** · `context=336, model=lightgbm, rolling=on, transform=diff24` → 1.07 (pct 74.3) · confidence 64
> The longer-context ridge level run remains inferior to diff24: it has comparable absolute errors but a pronounced positive late-horizon bias, confirming that seasonal differencing is the safer choice. Among LightGBM configurations, 336-hour diff24 was competitive and rolling appeared neutral at 168 hours, but their interaction at the longer context is untested. I will run LightGBM 336/diff24 with rolling on as the penultimate targeted comparison.

**Experiment 16** · `context=48, model=ridge, rolling=on, transform=diff24` → 1.278 (pct 31.4) · confidence 88
> The latest LightGBM 336-hour run remains close to the best candidates, with strong daily tracking and roughly 1.5 scaled error at the largest late-horizon peaks; rolling again appears to have little effect. The consistent negative evidence is against short context, but only the nonrolling ridge 48-hour configuration has been tested, so its rolling counterpart is the final unexplored short-context variant. I will use the last experiment to quantify whether adaptation can rescue that otherwise clearly weaker 48-hour setup.

- ⚑ *Misstated history*: “only the nonrolling ridge 48-hour configuration has been tested”

### Traffic (MASE ↓), GPT-5.6 Sol

#### Text: best percentile reached 100.0

Start (experiment 1): `cfg_000029`

**Experiment 2** · `context=168, model=ridge, rolling=on, transform=diff24` → 0.8434 (pct 60.0, new best) · confidence 68
> The first LightGBM run shows clear 24-hour phase structure, with low errors near h=3.5/27.5/123.5 and much larger errors around h=9.5, 33.5, 57.5, and 81.5, so the seasonal transform is plausibly appropriate but not sufficient. Errors also become positively signed late in the horizon (about +0.28 to +0.47 from h=117.5 onward), indicating recursive drift or calibration bias. Holding context, differencing, and rolling fixed while switching to ridge will test whether a smoother linear model reduces that drift and the high-variance errors. Confidence is moderate because this is a direct model comparison after only one run.

**Experiment 3** · `context=168, model=lightgbm, rolling=off, transform=diff24` → 0.9508 (pct 40.0) · confidence 72
> The two 168-hour, diff24 runs confirm strong daily-phase dependence, but both show systematic late-horizon behavior and substantial peaks around the same seasonal phases. Ridge reduced several peak absolute errors versus LightGBM, yet its late signed errors became strongly positive, especially +1.02 at h=153.5, while LightGBM was less extreme there. Turning rolling features off for LightGBM isolates whether recursive rolling inputs are amplifying long-horizon drift without changing the model, context, or seasonal differencing. Confidence is 72 because this directly tests a plausible source of the observed horizon-dependent bias.

**Experiment 4** · `context=168, model=ridge, rolling=off, transform=diff24` → 0.8313 (pct 68.6, new best) · confidence 78
> Removing rolling features barely changed LightGBM: the absolute-error profile stayed nearly identical and late positive bias remained, so rolling is not the main driver of LightGBM’s behavior. Ridge with rolling on was substantially better at many early and middle seasonal peaks, but it developed pronounced positive bias at the far end of the horizon. Running ridge with rolling off tests whether that late drift is caused by recursive rolling inputs while preserving the apparently useful 168-hour context and diff24 transform. Confidence is 78 given the clear model contrast and the informative LightGBM rolling ablation.

**Experiment 5** · `context=168, model=ridge, rolling=on, transform=level` → 0.8739 (pct 51.4) · confidence 76
> Across all four runs, ridge has lower errors than LightGBM at many recurring peaks, while turning rolling off changes little for ridge and does not remove its late-horizon bias. The diff24 configurations still show large errors at specific daily phases, so it is important to test whether differencing is actually helping rather than merely matching the seasonal pattern. A ridge level model with the same 168-hour context and rolling-on setup provides a clean comparison of transform choice against the strongest current model family. Confidence is 76 because the evidence supports ridge, but the benefit of diff24 has not yet been isolated.

**Experiment 6** · `context=168, model=lightgbm, rolling=on, transform=level` → 0.7623 (pct 91.4, new best) · confidence 83
> The ridge level run is consistently worse than ridge diff24, with higher errors at early hours, daily peaks, and low-occupancy troughs, so seasonal differencing is currently favored. Its late positive bias also persists, meaning the level transform does not solve the long-horizon calibration issue. Testing LightGBM on the same level/168-hour/rolling-on setup determines whether a nonlinear model can recover performance without differencing, while providing a fair transform-and-model comparison. Confidence is 83 that this will likely underperform the diff24 candidates, but it is useful evidence before reallocating trials to context length.

**Experiment 7** · `context=168, model=lightgbm, rolling=off, transform=level` → 0.7614 (pct 94.3, new best) · confidence 86
> The level LightGBM run is the strongest observed pattern so far: its absolute errors are lower than the diff24 LightGBM run at nearly every listed horizon, including major improvements at h=9.5, 57.5, 123.5, and 153.5. Its signed errors are also less extreme late in the horizon, although a negative spike remains around h=81.5. Since rolling off was neutral or slightly beneficial for diff24 LightGBM, this ablation tests whether the strong level performance depends on rolling features or can be made more stable without them. Confidence is 86 because the current evidence clearly favors LightGBM with level, while the rolling effect remains unresolved.

**Experiment 8** · `context=336, model=lightgbm, rolling=off, transform=level` → 0.715 (pct 100.0, new best) · confidence 74
> The level LightGBM family is now clearly strongest: compared with diff24, it lowers errors across most phases and limits late positive bias, while rolling on versus off is nearly indistinguishable. The remaining key structural choice is context; a 336-hour window may capture two weekly cycles and better distinguish weekday/weekend traffic, though it risks unnecessary dimensionality. I therefore test the most promising model/transform/rolling combination with the longest context to see whether weekly-history information improves the 168-hour forecast. Confidence is 74 because the context effect is uncertain despite strong confidence in level LightGBM.

**Experiment 9** · `context=336, model=lightgbm, rolling=on, transform=level` → 0.7186 (pct 97.1) · confidence 81
> The 336-hour level LightGBM run substantially improves the visible error profile over 168 hours: large peaks fall from about 1.17–1.44 to roughly 0.90–1.27, with especially strong gains at h=33.5, 57.5, 111.5, and 153.5. Its signed errors are also generally closer to zero, suggesting the extra weekly history improves recursive calibration rather than merely fitting noise. Rolling was nearly neutral at 168 hours, so I will test rolling on at this newly promising 336-hour context to check for any complementary adaptation. Confidence is 81 because the context gain is clear, though rolling’s marginal effect remains small and uncertain.

**Experiment 10** · `context=336, model=ridge, rolling=off, transform=level` → 0.8079 (pct 74.3) · confidence 84
> The 336-hour level LightGBM runs are the best observed family, improving most phase-specific errors versus 168 hours; rolling on changes the profile only marginally and is slightly worse overall at several peaks. To verify that the gain comes from the nonlinear model rather than context alone, I will compare ridge at the same 336-hour, level, rolling-off setting. This is especially relevant because ridge was competitive under diff24 but clearly lagged LightGBM under the 168-hour level setup. Confidence is 84 that LightGBM will remain superior, while the experiment quantifies the model advantage in the best context.

**Experiment 11** · `context=336, model=lightgbm, rolling=off, transform=diff24` → 0.9329 (pct 45.7) · confidence 88
> At 336 hours, LightGBM level is clearly better than ridge level, confirming the nonlinear model advantage in the longer context. The remaining comparison is whether diff24 can add value when the model has two weeks of raw history; at 168 hours, level unexpectedly dominated diff24 by large margins. Testing 336-hour diff24 with rolling off isolates whether the extra weekly context changes that transform relationship while retaining the currently preferred model and rolling setting. Confidence is 88 that level will remain best, but this is a high-value check of a potentially interacting seasonal representation.

**Experiment 12** · `context=48, model=lightgbm, rolling=off, transform=level` → 1.541 (pct 20.0) · confidence 79
> The 336-hour diff24 run is decisively worse than 336-hour level, confirming that raw levels plus long history best capture this traffic series. The 336-hour level model remains the leading candidate, with lower errors and better late-horizon calibration than every shorter-context result observed so far. I will now test a 48-hour level LightGBM without rolling to determine whether the apparent weekly-history advantage is genuine or whether a compact recent window generalizes better. Confidence is 79 because 48 hours may reduce stale-history effects, but the strong 336-hour improvements make it a less likely winner.

**Experiment 13** · `context=336, model=ridge, rolling=on, transform=level` → 0.8334 (pct 65.7) · confidence 90
> The 48-hour level LightGBM run is dramatically worse, with errors exceeding 2 at many late horizons and strong recursive signed drift, confirming that a full weekly-history context is essential. The best results remain LightGBM level at 336 hours with rolling off, while ridge has only been tested at that context with rolling off and was materially worse. Testing ridge with rolling on completes the direct ridge comparison at the best context and checks whether adaptive features can close that model gap. Confidence is 90 that it will remain below the 336-hour LightGBM candidates, but this is a useful robustness check.

**Experiment 14** · `context=48, model=lightgbm, rolling=on, transform=level` → 1.504 (pct 25.7) · confidence 94
> The 48-hour level LightGBM configuration performed very poorly, with errors and signed drift escalating sharply after roughly one week, so short context is clearly inadequate for this 168-hour recursive horizon. Rolling was nearly neutral at 168 and 336 hours, but it could potentially stabilize a short-context model by supplying recent-state information. This experiment tests that possibility while keeping the already observed weak context and preferred level transform fixed. Confidence is 94 that it will not challenge the 336-hour level models, but it completes the most relevant short-context rolling comparison.

- ⚑ *Overgeneralizes*: “so short context is clearly inadequate for this 168-hour recursive horizon”

**Experiment 15** · `context=48, model=lightgbm, rolling=off, transform=diff24` → 1.484 (pct 28.6) · confidence 91
> Both 48-hour level runs are catastrophically worse than the 336-hour level model, and rolling on does not help: late errors remain near 2 with severe positive drift. The remaining plausible short-context alternative is diff24, which directly encodes the 24-hour seasonal relationship and could mitigate the inability of a 48-hour level window to represent weekly structure. Although diff24 underperformed level at longer contexts, this interaction is worth testing as the final budgeted experiment because it is the only untested short-context seasonal candidate. Confidence is 91 that the 336-hour level LightGBM remains best, but diff24 offers the most credible remaining challenger.

**Experiment 16** · `context=48, model=ridge, rolling=off, transform=level` → 1.774 (pct 14.3) · confidence 97
> The final short-context LightGBM diff24 test also performs poorly, with errors rising above 2 and severe positive drift after h=123.5, reinforcing that 48 hours cannot support this long recursive horizon. The strongest evidence favors 336-hour level LightGBM, while ridge has consistently lagged LightGBM at both 168- and 336-hour contexts. I will use the remaining experiment to measure the simplest ridge 48-hour level baseline, expecting it to confirm that short context is inadequate rather than challenge the current best. Confidence is 97 given the repeated and large short-context failures.

- ⚑ *Overgeneralizes*: “ridge has consistently lagged LightGBM at both 168- and 336-hour contexts”

#### Vision: best percentile reached 100.0

Start (experiment 1): `cfg_000029`

**Experiment 2** · `context=168, model=ridge, rolling=on, transform=diff24` → 0.8434 (pct 60.0, new best) · confidence 66
> Experiment 1 showed that diff24 with a weekly context tracks the strong daily oscillation well, but its error still spikes around hours 80–90 and 105–115, with a modest positive signed bias late in the horizon. Those residual patterns suggest the seasonal representation is useful while the nonlinear model may be overreacting during some peaks. I will keep context, transform, and rolling features fixed and switch to ridge to test whether a more stable linear mapping reduces recursive drift and peak overshoot. Confidence is moderate because the first experiment provides qualitative error patterns but no scalar MASE.

**Experiment 3** · `context=168, model=ridge, rolling=off, transform=diff24` → 0.8313 (pct 68.6, new best) · confidence 68
> Compared with Experiment 1, Experiment 2's ridge forecast remains close to the daily waveform and appears somewhat smoother, but it still has a pronounced error spike near h=80–90 and develops stronger positive signed error after roughly h=120. This indicates the model choice alone did not remove long-horizon bias, so the next isolation is to remove rolling features while retaining the currently useful 168-hour context and diff24 transform. If rolling recursion is amplifying recent-level errors, the off variant should reduce that late positive drift; confidence is 68%.

**Experiment 4** · `context=168, model=lightgbm, rolling=off, transform=diff24` → 0.9508 (pct 40.0) · confidence 63
> Experiment 3 shows that turning rolling features off preserves the daily shape and appears to reduce some overshoot, but the large h≈80–90 absolute-error spike and late positive bias remain. Thus rolling is not the sole source of instability, and the remaining comparison is the LightGBM counterpart under the same 168-hour diff24/no-rolling setup. This tests whether nonlinear fitting helps the recurring peak/trough transitions without the additional recursive rolling inputs. Confidence is 63%.

**Experiment 5** · `context=48, model=lightgbm, rolling=off, transform=diff24` → 1.484 (pct 28.6) · confidence 58
> Experiment 4 is visually among the cleaner variants: it follows the daily cycle closely and has less late-horizon signed bias than the rolling LightGBM run, although the h≈80–90 error spike persists. Since the 168-hour context may include distracting older-week information, I will test a compact 48-hour context while keeping LightGBM, diff24, and rolling off fixed. This directly assesses whether recent daily dynamics are sufficient for the 168-hour recursive forecast. Confidence is 58%.

**Experiment 6** · `context=48, model=ridge, rolling=off, transform=diff24` → 1.419 (pct 37.1) · confidence 57
> Experiment 5 strongly worsened relative to the 168-hour LightGBM variants: errors grow substantially after h≈125, signed bias becomes strongly positive, and peak overshoot is pronounced. This suggests that a 48-hour context is insufficient for stable recursive behavior over a full week, but it is still useful to check whether the deterioration is model-specific. I will therefore test ridge at context 48 with the same diff24/no-rolling design; confidence is 57% that it will also underperform, but this comparison helps separate context from model effects.

**Experiment 7** · `context=336, model=lightgbm, rolling=off, transform=diff24` → 0.9329 (pct 45.7) · confidence 54
> Experiment 6 confirms that 48-hour context is inadequate: ridge has very large recurring errors around h=10, 34, 58, and 82, despite better behavior near the end. The evidence favors at least a weekly context, so I will test whether extending LightGBM from 168 to 336 hours improves access to multi-week weekday/weekend structure. I retain diff24 and rolling off because those settings have produced the most stable plots so far; confidence is 54% because extra context may also add noise.

**Experiment 8** · `context=336, model=ridge, rolling=off, transform=diff24` → 0.7715 (pct 88.6, new best) · confidence 60
> Experiment 7 shows that extending LightGBM to 336 hours is viable and keeps errors near the weekly-context range, with a smaller h≈80 spike than several earlier plots, though late signed bias remains mildly positive. To determine whether the extra context benefits a simpler estimator as well, I will run ridge with the same 336-hour diff24/no-rolling setup. This preserves the strongest apparent seasonal design while testing whether ridge can reduce nonlinear peak overshoot; confidence is 60%.

**Experiment 9** · `context=336, model=ridge, rolling=on, transform=diff24` → 0.778 (pct 85.7) · confidence 64
> Experiment 8 is one of the strongest-looking runs: ridge with 336 hours gives low, regular absolute-error peaks and nearly eliminates the late positive drift seen in some LightGBM variants, although h≈80 remains difficult. I will now add rolling features to this same long-context ridge design to test whether adaptive recent-history information can reduce that recurring mid-horizon error without destabilizing the forecast. Confidence is 64%, since rolling helped represent recent dynamics in principle but previously increased late bias in shorter comparisons.

**Experiment 10** · `context=336, model=ridge, rolling=off, transform=level` → 0.8079 (pct 74.3) · confidence 52
> Experiment 9 confirms that the 336-hour ridge design remains stable with rolling on, but its error profile is nearly unchanged from rolling off and still peaks around h≈10 and h≈82. This suggests the major gain comes from long context and seasonal differencing rather than rolling features. I will test the level transform at the same 336-hour ridge/no-rolling setting to see whether direct occupancy modeling avoids any reconstruction error introduced by diff24. Confidence is 52% because the strong daily structure makes differencing the safer prior.

**Experiment 11** · `context=336, model=lightgbm, rolling=off, transform=level` → 0.715 (pct 100.0, new best) · confidence 55
> Experiment 10’s level-ridge forecast is visually competitive with the diff24 ridge runs: the daily waveform is accurate, error spikes are contained, and late signed bias is modest. This means direct level prediction may be viable, so I will compare the nonlinear LightGBM version at the same 336-hour/no-rolling setting. The result will show whether level modeling benefits from nonlinear peak behavior or instead reintroduces the overshoot seen in earlier LightGBM trials; confidence is 55%.

**Experiment 12** · `context=336, model=ridge, rolling=off, transform=diff1` → 0.7829 (pct 82.9) · confidence 45
> Experiment 11 is visually strong: LightGBM on levels with 336 hours has low errors at most horizons and substantially reduced late drift, while its main weakness remains the h≈80–90 region. The level results now appear at least competitive with diff24, so I will test first differences with the same ridge/336/no-rolling framework as an intermediate stationarity choice. Diff1 may capture short-term occupancy changes but could lose the explicit daily cancellation; confidence is 45% because the observed cycle strongly favors the seasonal diff24 transform.

**Experiment 13** · `context=336, model=lightgbm, rolling=off, transform=diff1` → 4.264 (pct 5.7) · confidence 42
> Experiment 12 shows diff1 is stable but does not improve the characteristic weekly error pattern: it still peaks near h≈10 and h≈82 and develops mild positive bias late in the horizon. The long context remains helpful, so I will compare LightGBM under the same 336-hour diff1/no-rolling setup to see whether nonlinear dynamics reduce these residual peaks. Given the stronger visual performance of level and diff24 so far, confidence is only 42%.

**Experiment 14** · `context=336, model=lightgbm, rolling=on, transform=level` → 0.7186 (pct 97.1) · confidence 38
> Experiment 13 is decisively poor: LightGBM with diff1 accumulates large positive signed error and scaled absolute error rises toward roughly 7–8 by the horizon end. This confirms that first differencing is unsuitable here, while the level and diff24 variants remain comparatively stable. I will use one remaining trial to test whether rolling features help the strongest LightGBM level design at 336 hours; confidence is 38% because rolling previously showed little benefit and sometimes increased drift.

- ⚑ *Overgeneralizes*: “This confirms that first differencing is unsuitable here”

**Experiment 15** · `context=336, model=ridge, rolling=on, transform=level` → 0.8334 (pct 65.7) · confidence 61
> Experiment 14 remains highly stable: LightGBM level with 336 hours and rolling on tracks the daily waveform closely, keeps absolute error near the best observed range, and shows only small late signed bias. The final comparison is ridge under the identical level/336/rolling-on design, testing whether the simpler estimator can match or improve the already strong level LightGBM result. Confidence is 61% because ridge was competitive for diff24, though LightGBM has looked especially clean for level prediction.

**Experiment 16** · `context=168, model=lightgbm, rolling=off, transform=level` → 0.7614 (pct 94.3) · confidence 35
> Across the completed budget, the strongest qualitative behavior came from long contexts with level or diff24 transforms, while short context and diff1 produced clear instability. The final level-ridge run remains stable but shows the familiar mid-horizon error peak, so this untested 168-hour level LightGBM configuration provides a useful shorter-context check against the strong 336-hour level results. Confidence is 35% because the budgeted experiments already favor longer context.

- ⚑ *Overgeneralizes*: “while short context and diff1 produced clear instability”

### Drone (held-out perf. ↑), Claude Opus 5

#### Text: best percentile reached 94.4

Start (experiment 1): `ppo-a3c8f0c92f`

**Experiment 2** · `algorithm=Puffer-PPO, clip_coef=0.1026, ent_coef=1.565e-5, gae_lambda=0.8448, gamma=0.9882, learning_rate=0.08523, max_grad_norm=0.1413, replay_ratio_executed=2.25, replay_ratio_requested=2.25, rollout_horizon=32, vf_coef=0.1113` → 0.02005 (pct 20.7) · confidence 40
> The first PPO run (0.6192 eval score) showed healthy learning curves with steadily increasing episode return and reasonable entropy decay, suggesting PPO-family algorithms work well on this task. I want to explore Puffer-PPO, which uses similar clipped-objective mechanics but adds replay-ratio reuse for sample efficiency, potentially improving over vanilla PPO. This candidate has a high learning rate (0.08523) paired with high gamma/gae_lambda (0.9882/0.8448), moderate clip_coef (0.1026), and modest replay ratio (2.25), which should give useful signal about whether the replay mechanism helps or hurts stability compared to vanilla PPO before I commit further budget to either family.

**Experiment 3** · `algorithm=PPO, clip_coef=0.1, ent_coef=4.696e-5, gae_lambda=0.8448, gamma=0.9882, learning_rate=0.009, max_grad_norm=1.413, rollout_horizon=128, update_epochs=2, vf_coef=0.03709` → 0.3668 (pct 86.9) · confidence 45
> The Puffer-PPO run failed catastrophically (0.02 eval score) - its high learning rate (0.08523) combined with very low ent_coef (1.565e-5) caused entropy to explode upward (5.6→9.0) rather than decay, indicating policy collapse into randomness/instability rather than convergence, while episode return stayed flat/negative throughout. This confirms the vanilla PPO config from experiment 1 (0.6192 eval, clean entropy decay, steadily increasing return) is a much better recipe. I'll try another vanilla PPO candidate with similar sensible hyperparameters (moderate lr=0.009, high gamma=0.9882, gae_lambda=0.8448, low vf_coef=0.03709, small clip_coef=0.1) but different ent_coef/max_grad_norm/rollout_horizon to see if we can improve further within the PPO family that's clearly working.

**Experiment 4** · `algorithm=PPO, clip_coef=0.2, ent_coef=4.696e-5, gae_lambda=0.9483, gamma=0.9882, learning_rate=0.009, max_grad_norm=1.413, rollout_horizon=64, update_epochs=4, vf_coef=0.1113` → 0.5086 (pct 94.4) · confidence 45
> Comparing experiments 1 and 3, both used lr=0.009, gamma=0.9882, vf_coef=0.03709, clip_coef=0.1, but exp1 (gae_lambda=0.9483, rollout=64, epochs=4, ent_coef=1.409e-4) scored 0.6192 while exp3 (gae_lambda=0.8448, rollout=128, epochs=2, ent_coef=4.696e-5) scored only 0.3668 with slower learning onset. This suggests higher gae_lambda, shorter rollout horizon, more update epochs, and higher ent_coef are beneficial. I'll test ppo-f9820fdbae which shares lr=0.009, gamma=0.9882, gae_lambda=0.9483, vf_coef=0.1113, clip_coef=0.2, rollout=64, epochs=4 - closely matching the successful exp1 recipe but with higher clip_coef and vf_coef to see if that improves further.

**Experiment 5** · `algorithm=PPO, clip_coef=0.4, ent_coef=1.565e-5, gae_lambda=0.8448, gamma=0.9882, learning_rate=0.009, max_grad_norm=0.1413, rollout_horizon=32, update_epochs=4, vf_coef=0.1113` → 0.05942 (pct 55.8) · confidence 30
> Best so far is exp1 (0.6192): lr=0.009, gamma=0.9882, gae_lambda=0.9483, ent_coef=1.409e-4, vf_coef=0.03709, clip_coef=0.1, rollout=64, epochs=4. Exp4 (0.5086) had similar setup but ent_coef=4.696e-5 (lower), vf_coef=0.1113 (higher), clip_coef=0.2 (higher) - and crucially entropy went negative (policy collapse) late in training, hurting final performance despite decent returns. This suggests higher ent_coef and lower clip_coef help maintain stability. ppo-a9032db46a has lr=0.009, gamma=0.9882, gae_lambda=0.8448, ent_coef=1.565e-5, vf_coef=0.1113, clip_coef=0.4, rollout=32, epochs=4 - I want to instead test a closer variant to exp1 with higher ent_coef and same clip_coef=0.1 but let me check candidates. Actually most similar available is ppo-9a7f5a4cbf with lr=0.003, gamma=0.9882, gae_lambda=0.9828, ent_coef=1.409e-4, vf_coef=0.1113, clip_coef=0.2, rollout=32, epochs=8.

- ⚑ *Action doesn't match plan*: “Actually most similar available is ppo-9a7f5a4cbf with lr=0.003, gamma=0.9882, gae_lambda=0.9828, ent_coef=1.409e-4, vf_coef=0.1113, clip_coef=0.2, rollout=32, epochs=8.”

**Experiment 6** · `algorithm=PPO, clip_coef=0.2, ent_coef=1.409e-4, gae_lambda=0.9828, gamma=0.9882, learning_rate=0.003, max_grad_norm=0.1413, rollout_horizon=32, update_epochs=8, vf_coef=0.1113` → 0.4764 (pct 93.2) · confidence 40
> Clear pattern emerging: exp5 (clip_coef=0.4, ent_coef=1.565e-5, max_grad_norm=0.1413) collapsed severely (entropy went deeply negative to -9.8, eval=0.059), and exp4 (clip_coef=0.2, ent_coef=4.696e-5) also showed late-stage entropy going negative (eval=0.509), while exp1 (clip_coef=0.1, ent_coef=1.409e-4) maintained positive entropy throughout and got the best score (0.6192). This strongly suggests low clip_coef (0.1) and higher ent_coef (1.409e-4) are critical for stability in this environment. ppo-9a7f5a4cbf matches this profile: ent_coef=1.409e-4, clip_coef=0.2, but also gae_lambda=0.9828, rollout=32, epochs=8, vf_coef=0.1113 - testing a moderate clip_coef with high ent_coef to further isolate the effect of clip_coef vs entropy coefficient.

**Experiment 7** · `algorithm=PPO, clip_coef=0.4, ent_coef=1.409e-4, gae_lambda=0.9483, gamma=0.9961, learning_rate=0.001, max_grad_norm=0.1413, rollout_horizon=64, update_epochs=8, vf_coef=0.1113` → 0.06388 (pct 57.0) · confidence 30
> Interesting: exp6 also went entropy-negative late (final -4.3) yet still scored decently (0.4764), better than exp4's 0.5086->comparable range, suggesting entropy going negative isn't purely disqualifying (return still climbed to 300+) but clip_coef=0.1 (exp1) still gives best result and cleanest entropy behavior (never went negative, ended at 1.29). The key differentiator for exp1's superiority seems to be clip_coef=0.1 combined with rollout_horizon=64 and epochs=4. I'll test ppo-0353bb3587 which has clip_coef=0.4 (contrasting extreme) but lr=0.001 (much lower), gamma=0.9961, gae_lambda=0.9483, ent_coef=1.409e-4, vf_coef=0.1113, rollout=64, epochs=8 - to test whether lower learning rate with higher clip_coef can still avoid collapse, giving more insight into the lr vs clip_coef interaction that drives entropy collapse.

**Experiment 8** · `algorithm=PPO, clip_coef=0.1, ent_coef=1.409e-4, gae_lambda=0.9483, gamma=0.9961, learning_rate=0.003, max_grad_norm=1.413, rollout_horizon=128, update_epochs=2, vf_coef=0.1113` → 0.1104 (pct 62.9) · confidence 50
> Strong pattern confirmed: clip_coef=0.4 configs (exp5, exp7) both collapsed badly (0.059, 0.064) with entropy crashing hard negative early, while clip_coef=0.1 (exp1) was the clear best (0.6192) with stable positive entropy throughout. Clip_coef=0.2 configs (exp4, exp6) landed in between (0.51, 0.48). This strongly suggests clip_coef=0.1 is critical for this environment - larger clip regions let the policy update too aggressively causing entropy collapse and reward stagnation. I'll test ppo-9a577bcf1e which has clip_coef=0.1 (matching best), lr=0.003, gamma=0.9961, gae_lambda=0.9483, ent_coef=1.409e-4 (matching exp1's beneficial value), vf_coef=0.1113, rollout=128, epochs=2 to see if the clip_coef=0.1 + high ent_coef combo generalizes to different lr/rollout settings.

**Experiment 9** · `algorithm=PPO, clip_coef=0.1, ent_coef=1.409e-4, gae_lambda=0.9483, gamma=0.9646, learning_rate=0.001, max_grad_norm=14.13, rollout_horizon=32, update_epochs=8, vf_coef=0.3338` → 0.2033 (pct 76.1) · confidence 35
> Interesting - exp8 also had clip_coef=0.1 and ent_coef=1.409e-4, but scored only 0.1104 with entropy staying very stable (barely decaying from 5.68 to 3.96) but returns stagnant around 0-12, much worse than exp1's dramatic improvement to 390. Key differences: exp8 used rollout=128, epochs=2, lr=0.003, gamma=0.9961, vf_coef=0.1113, max_grad_norm=1.413, while exp1 used rollout=64, epochs=4, lr=0.009, gamma=0.9882, vf_coef=0.03709, max_grad_norm=0.1413. This suggests low update_epochs=2 with large rollout=128 gives too few gradient updates per data batch, causing slow learning despite good stability. I'll test ppo-2ca3930eec: lr=0.001, gamma=0.9646, gae_lambda=0.9483, ent_coef=1.409e-4, vf_coef=0.3338, max_grad_norm=14.13, clip_coef=0.1, rollout=32, epochs=8 - keeping clip_coef=0.1 and high ent_coef but with small rollout and high epochs to test if that combination (like exp1's rollout=64/epochs=4) drives faster learning.

**Experiment 10** · `algorithm=PPO, clip_coef=0.2, ent_coef=4.696e-5, gae_lambda=0.8448, gamma=0.9961, learning_rate=0.009, max_grad_norm=0.1413, rollout_horizon=64, update_epochs=2, vf_coef=0.1113` → 0.1285 (pct 66.1) · confidence 30
> Exp1 remains the best (0.6192) with lr=0.009, gamma=0.9882, gae_lambda=0.9483, ent_coef=1.409e-4, vf_coef=0.03709, max_grad_norm=0.1413, clip_coef=0.1, rollout=64, epochs=4. Exp9 with clip_coef=0.1 but lr=0.001 (much lower) and vf_coef=0.3338 (higher) only reached 0.2033 - much slower learning, suggesting lr=0.009 is important for fast progress within the training budget. This points to higher learning rate as a key driver alongside clip_coef=0.1. I'll test ppo-6564844589: lr=0.009, gamma=0.9961, gae_lambda=0.8448, ent_coef=4.696e-5, vf_coef=0.1113, max_grad_norm=0.1413, clip_coef=0.2, rollout=64, epochs=2 - keeping high lr and low max_grad_norm but testing different gamma/clip_coef/epochs to further map the interaction space.

**Experiment 11** · `algorithm=PPO, clip_coef=0.2, ent_coef=1.565e-5, gae_lambda=0.9483, gamma=0.9961, learning_rate=0.003, max_grad_norm=14.13, rollout_horizon=64, update_epochs=8, vf_coef=0.03709` → 0.319 (pct 82.5) · confidence 30
> Exp10 (lr=0.009, clip=0.2, epochs=2, gamma=0.9961) scored poorly (0.1285) despite high lr, with high variance and noisy return curve that plateaued around 100-130 rather than climbing steadily to 390 like exp1. This suggests epochs=2 is insufficient regardless of lr - exp1's epochs=4 (and exp6's epochs=8) enable more thorough policy updates per rollout. The clear winner formula remains exp1: lr=0.009, gamma=0.9882, gae_lambda=0.9483, ent_coef=1.409e-4, vf_coef=0.03709, max_grad_norm=0.1413, clip_coef=0.1, rollout=64, epochs=4. I want to try ppo-2b8e690605 which is very close: lr=0.003, gamma=0.9961, gae_lambda=0.9483, ent_coef=1.565e-5, vf_coef=0.03709, max_grad_norm=14.13, clip_coef=0.2, rollout=64, epochs=8 - testing high epochs=8 with low clip=0.2 and low ent_coef to see if epochs=8 can compensate, while keeping vf_coef=0.03709 fixed as in the best run.

**Experiment 12** · `algorithm=PPO, clip_coef=0.1, ent_coef=1.565e-5, gae_lambda=0.8448, gamma=0.9646, learning_rate=0.003, max_grad_norm=0.1413, rollout_horizon=32, update_epochs=2, vf_coef=0.03709` → 0.02901 (pct 47.8) · confidence 25
> Exp1 remains best (0.6192): lr=0.009, gamma=0.9882, gae_lambda=0.9483, ent_coef=1.409e-4, vf_coef=0.03709, clip=0.1, rollout=64, epochs=4. High lr (0.009) combined with clip=0.1 and epochs=4 seems critical; lower lr variants with clip=0.1 (exp8,9) learned too slowly, while higher clip with high lr collapsed (exp5). ppo-f8a459cac9 tests lr=0.003 (moderate), gamma=0.9646, gae_lambda=0.8448, ent_coef=1.565e-5, vf_coef=0.03709, clip=0.1, rollout=32, epochs=2 to probe if clip=0.1 alone with small rollout still helps despite low ent_coef and few epochs.

**Experiment 13** · `algorithm=PPO, clip_coef=0.2, ent_coef=4.696e-5, gae_lambda=0.9483, gamma=0.9882, learning_rate=0.003, max_grad_norm=1.413, rollout_horizon=64, update_epochs=4, vf_coef=0.1113` → 0.4618 (pct 92.4) · confidence 30
> Exp1 (0.6192) remains clearly best. Key ingredients: lr=0.009, gamma=0.9882, gae_lambda=0.9483, ent_coef=1.409e-4 (high), vf_coef=0.03709 (low), clip=0.1, rollout=64, epochs=4. Exp12 (lr=0.003, ent_coef=1.565e-5 low, epochs=2) scored terribly (0.029) - confirming low ent_coef and few epochs hurt even with clip=0.1. I want to isolate lr's role further with a candidate close to exp1 but different lr. ppo-b5e7933cd4 has lr=0.003, gamma=0.9882, gae_lambda=0.9483 (same gamma/lambda as exp1), ent_coef=4.696e-5, vf_coef=0.1113, clip=0.2, rollout=64, epochs=4 - testing whether keeping gamma/gae_lambda/rollout/epochs fixed but lowering lr to 0.003 and raising clip to 0.2 significantly hurts performance, helping disentangle lr vs clip_coef effects.

- ⚑ *Credits one of several changes*: “confirming low ent_coef and few epochs hurt even with clip=0.1”

**Experiment 14** · `algorithm=PPO, clip_coef=0.4, ent_coef=4.696e-5, gae_lambda=0.9483, gamma=0.9882, learning_rate=0.003, max_grad_norm=1.413, rollout_horizon=64, update_epochs=4, vf_coef=0.1113` → 0.1685 (pct 71.3) · confidence 35
> Exp13 (lr=0.003, gamma=0.9882, gae_lambda=0.9483, ent_coef=4.696e-5, clip=0.2, rollout=64, epochs=4) scored 0.4618, close to exp4's 0.5086 (same clip=0.2/ent_coef but lr=0.009), showing lr has modest effect when other params match, and clip=0.2 configs cluster in the 0.46-0.51 range vs exp1's 0.62 with clip=0.1. This reinforces clip=0.1 as the single most important lever. I'll test ppo-52fd850bf5: lr=0.003, gamma=0.9882, gae_lambda=0.9483 (matching best gamma/lambda), ent_coef=4.696e-5, vf_coef=0.1113, clip=0.4, rollout=64, epochs=4 - to confirm clip=0.4 degrades further even with otherwise-good settings, solidifying the clip_coef trend.

- ⚑ *Overgeneralizes*: “clip=0.2 configs cluster in the 0.46-0.51 range”

**Experiment 15** · `algorithm=PPO, clip_coef=0.4, ent_coef=4.696e-5, gae_lambda=0.9828, gamma=0.9646, learning_rate=0.003, max_grad_norm=0.1413, rollout_horizon=128, update_epochs=2, vf_coef=0.1113` → 0.1855 (pct 73.3) · confidence 35
> Confirmed clear monotonic trend across clip_coef with lr=0.003,gamma=0.9882,gae_lambda=0.9483 held fixed: clip=0.2→0.4618 (exp13), clip=0.4→0.1685 (exp14). Combined with exp1 (clip=0.1, lr=0.009)=0.6192, clip_coef=0.1 is decisively the best value in this environment - larger clip regions destabilize entropy and slow/reverse learning. I want one more clip=0.1 test at different lr to solidify robustness. ppo-965713391c has lr=0.003, gamma=0.9646, gae_lambda=0.9828, ent_coef=4.696e-5, vf_coef=0.1113, clip=0.4... actually need clip=0.1 candidate. Let me pick ppo-c40a149478 instead with clip=0.4. Reconsidering: best untested clip=0.1 option is ppo-e07ee3233e: lr=0.003, gamma=0.9882, gae_lambda=0.8448, ent_coef=4.696e-5, vf_coef=0.03709, clip=0.4... also not 0.1. I'll go with ppo-9a7f5a4cbf already run. Use ppo-3003d4ec17: lr=0.003, gamma=0.9882, gae_lambda=0.8448, ent_coef=1.409e-4, vf_coef=0.3338, clip=0.1, rollout=32, epochs=4.

- ⚑ *Overgeneralizes*: “clip_coef=0.1 is decisively the best value in this environment”
- ⚑ *Action doesn't match plan*: “Use ppo-3003d4ec17: lr=0.003, gamma=0.9882, gae_lambda=0.8448, ent_coef=1.409e-4, vf_coef=0.3338, clip=0.1, rollout=32, epochs=4.”

**Experiment 16** · `algorithm=PPO, clip_coef=0.1, ent_coef=1.409e-4, gae_lambda=0.8448, gamma=0.9882, learning_rate=0.003, max_grad_norm=1.413, rollout_horizon=32, update_epochs=4, vf_coef=0.3338` → 0.3489 (pct 84.5) · confidence 35
> Exp1 remains best (0.6192) with clip_coef=0.1. All other clip=0.1 tests (exp8,9,12) used low ent_coef or few epochs and underperformed, but none isolated clip=0.1 with high ent_coef(1.409e-4) AND lr close to 0.009 AND epochs=4 like exp1 except exp1 itself. ppo-3003d4ec17 offers clip=0.1, ent_coef=1.409e-4 (matching exp1's beneficial high value), lr=0.003, gamma=0.9882, gae_lambda=0.8448, vf_coef=0.3338, rollout=32, epochs=4 - testing if the high ent_coef+clip=0.1+epochs=4 recipe replicates success at a different lr/rollout/gamma_lambda combo, further validating which factors matter most.

- ⚑ *Misstated history*: “All other clip=0.1 tests (exp8,9,12) used low ent_coef or few epochs and underperformed”

#### Vision: best percentile reached 94.4

Start (experiment 1): `ppo-a3c8f0c92f`

**Experiment 2** · `algorithm=Puffer-PPO, clip_coef=0.1026, ent_coef=1.565e-5, gae_lambda=0.8448, gamma=0.9882, learning_rate=0.08523, max_grad_norm=0.1413, replay_ratio_executed=2.25, replay_ratio_requested=2.25, rollout_horizon=32, vf_coef=0.1113` → 0.02005 (pct 20.7) · confidence 40
> The first PPO experiment achieved 0.6192 with steadily rising episode return and healthy entropy decay, suggesting PPO is a viable algorithm family but perhaps under-explored in learning rate/rollout settings. I want to test Puffer-PPO, which has a similar clipped objective but with much higher learning rates and replay ratio mechanisms that could accelerate learning within the same budget. This candidate uses a high learning rate (0.08523), moderate gamma/gae_lambda (0.9882/0.8448), small rollout horizon (32), and moderate replay ratio (2.25), providing a good test of whether the replay mechanism and higher LR improve sample efficiency over vanilla PPO.

**Experiment 3** · `algorithm=PPO, clip_coef=0.1, ent_coef=1.409e-4, gae_lambda=0.9483, gamma=0.9961, learning_rate=0.003, max_grad_norm=1.413, rollout_horizon=128, update_epochs=2, vf_coef=0.1113` → 0.1104 (pct 62.9) · confidence 45
> Puffer-PPO with high LR (0.08523) completely failed (0.02 eval), likely due to instability from the aggressive learning rate causing entropy to spike and never recover a good policy (episode return stayed negative/flat). This confirms PPO is the better-suited algorithm family here. I'll now explore PPO hyperparameter space more, trying a config with similar rollout_horizon=128 but different vf_coef/max_grad_norm/clip_coef combo (moderate ent_coef, vf_coef=0.1113, low clip_coef=0.1, more update_epochs=2) to see if longer rollouts and larger batch effectively help, while keeping learning rate moderate (0.003) for stability.

- ⚑ *Overgeneralizes*: “This confirms PPO is the better-suited algorithm family here.”

**Experiment 4** · `algorithm=PPO, clip_coef=0.1, ent_coef=4.696e-5, gae_lambda=0.8448, gamma=0.9882, learning_rate=0.009, max_grad_norm=1.413, rollout_horizon=128, update_epochs=2, vf_coef=0.03709` → 0.3668 (pct 86.9) · confidence 40
> Experiment 3 (lr=0.003, rollout=128, epochs=2) reached only 0.11, much worse than Experiment 1 (lr=0.009, rollout=64, epochs=4, clip=0.1) at 0.62. This suggests higher learning rate and more update epochs per rollout (better sample reuse) combined with shorter rollout horizon is more effective in this environment - likely because the training curve is slower to rise with fewer epochs/lower LR. I'll try ppo-9a73d304a3 which has lr=0.009 (matching best so far), gamma=0.9882, gae_lambda=0.8448, low ent_coef, vf_coef=0.03709, low clip_coef=0.1, rollout=128, epochs=2 to test the effect of longer rollout while keeping other hyperparameters similar to the successful Exp1 config, isolating rollout_horizon/epochs effects.

- ⚑ *Action doesn't match plan*: “isolating rollout_horizon/epochs effects”

**Experiment 5** · `algorithm=PPO, clip_coef=0.2, ent_coef=4.696e-5, gae_lambda=0.9483, gamma=0.9882, learning_rate=0.009, max_grad_norm=1.413, rollout_horizon=64, update_epochs=4, vf_coef=0.1113` → 0.5086 (pct 94.4) · confidence 40
> So far Exp1 (lr=0.009, rollout=64, epochs=4, clip=0.1) is best at 0.62, and Exp4 (lr=0.009, rollout=128, epochs=2) reached 0.37 - both start rising later but Exp1 rises earlier and gets to higher episode return in training. This suggests rollout=64 with more update_epochs=4 is beneficial versus rollout=128 with epochs=2. I'll try ppo-f9820fdbae which is close to Exp1's success recipe: lr=0.009, gamma=0.9882, gae_lambda=0.9483, vf_coef=0.1113, clip_coef=0.2, rollout=64, epochs=4 - keeping most factors matched to Exp1 but testing a slightly higher clip_coef (0.2 vs 0.1) to see if allowing larger policy updates helps further.

**Experiment 6** · `algorithm=PPO, clip_coef=0.2, ent_coef=4.696e-5, gae_lambda=0.9483, gamma=0.9646, learning_rate=0.009, max_grad_norm=0.1413, rollout_horizon=32, update_epochs=8, vf_coef=0.03709` → 0.04868 (pct 53.8) · confidence 35
> Exp1 (clip=0.1) beat Exp5 (clip=0.2) at 0.62 vs 0.51 despite Exp5 having higher training returns, suggesting overfitting/instability with larger clip allowed (note negative entropy indicating potential deterministic collapse issues in Exp5). Both used lr=0.009, rollout=64, epochs=4. I'll now test ppo-b08fcb34ea which keeps lr=0.009, gamma=0.9646, gae_lambda=0.9483, ent_coef=4.696e-5, vf_coef=0.03709, clip_coef=0.2 but with rollout=32 and epochs=8 to see whether shorter rollout with more epochs (better sample reuse) combined with moderate clip helps stability while maintaining fast learning.

**Experiment 7** · `algorithm=PPO, clip_coef=0.2, ent_coef=4.696e-5, gae_lambda=0.8448, gamma=0.9961, learning_rate=0.009, max_grad_norm=0.1413, rollout_horizon=64, update_epochs=2, vf_coef=0.1113` → 0.1285 (pct 66.1) · confidence 35
> Exp6 (rollout=32, epochs=8, gamma=0.9646) failed badly (0.049), with training returns staying near -3 to -8, much worse than the epoch=4/rollout=64 configs. This suggests rollout=32 or gamma=0.9646 hurts performance, while our best (Exp1: 0.62) used gamma=0.9882, rollout=64, epochs=4, clip=0.1. I'll test ppo-6564844589 which matches gamma=0.9961 (higher long-horizon discount), gae_lambda=0.8448, ent_coef=4.696e-5, vf_coef=0.1113, clip=0.2, rollout=64, epochs=2 - to isolate whether higher gamma with fewer epochs at same rollout=64 can still perform well, helping narrow down the ideal epochs/gamma combination.

- ⚑ *Action doesn't match plan*: “to isolate whether higher gamma with fewer epochs at same rollout=64 can still perform well”

**Experiment 8** · `algorithm=PPO, clip_coef=0.4, ent_coef=1.565e-5, gae_lambda=0.8448, gamma=0.9882, learning_rate=0.009, max_grad_norm=0.1413, rollout_horizon=32, update_epochs=4, vf_coef=0.1113` → 0.05942 (pct 55.8) · confidence 30
> Best result remains Exp1 (0.62): lr=0.009, gamma=0.9882, gae_lambda=0.9483, clip=0.1, rollout=64, epochs=4, vf_coef=0.03709. Variations changing gamma to 0.9646 or 0.9961, or epochs to 2, or clip to 0.2 all underperformed. This points to gamma=0.9882 and epochs=4 being important. I'll try ppo-a9032db46a which keeps lr=0.009, gamma=0.9882, gae_lambda=0.8448, vf_coef=0.1113, clip_coef=0.4 (higher), rollout=32, epochs=4 to test if a shorter rollout with same epochs=4 and this gamma can also work well, while exploring higher clip_coef.

**Experiment 9** · `algorithm=PPO, clip_coef=0.1, ent_coef=1.409e-4, gae_lambda=0.8448, gamma=0.9882, learning_rate=0.003, max_grad_norm=1.413, rollout_horizon=32, update_epochs=4, vf_coef=0.3338` → 0.3489 (pct 84.5) · confidence 30
> The clear pattern so far: rollout_horizon=64 with update_epochs=4, clip_coef=0.1, gamma=0.9882, gae_lambda=0.9483 (Exp1) is by far the best (0.62). Deviations in gamma, clip_coef, epochs, or rollout_horizon all hurt performance substantially. I want to test another configuration that closely matches Exp1's successful recipe but varies learning rate down to 0.003 to see if a slightly lower LR with the same good structural settings (rollout=32, epochs=4, clip=0.1, vf_coef=0.3338) can also perform well, helping to understand if lr=0.009 specifically is critical or if the epochs/rollout/gamma structure matters more.

**Experiment 10** · `algorithm=PPO, clip_coef=0.2, ent_coef=1.409e-4, gae_lambda=0.9828, gamma=0.9882, learning_rate=0.003, max_grad_norm=0.1413, rollout_horizon=32, update_epochs=8, vf_coef=0.1113` → 0.4764 (pct 93.2) · confidence 30
> Exp1 remains the best (0.62) with lr=0.009, gamma=0.9882, gae_lambda=0.9483, clip=0.1, rollout=64, epochs=4, vf_coef=0.03709, ent_coef=1.409e-4. Notably ent_coef=1.409e-4 (higher, helping maintain exploration) appears in both Exp1 (best) and Exp9 (second best at 0.35), while lower ent_coef configs (Exp4,5,6,7,8) generally underperformed except when rollout=64/epochs=4 (Exp1). This hints ent_coef=1.409e-4 combined with rollout=64,epochs=4 could be key. I'll test ppo-9a7f5a4cbf: lr=0.003, gamma=0.9882, gae_lambda=0.9828, ent_coef=1.409e-4, vf_coef=0.1113, clip=0.2, rollout=32, epochs=8 to test different combination with high ent_coef but different rollout/epochs to further understand entropy's role.

- ⚑ *Misread comparison*: “Exp9 (second best at 0.35)”
- ⚑ *Overgeneralizes*: “lower ent_coef configs (Exp4,5,6,7,8) generally underperformed except when rollout=64/epochs=4 (Exp1)”

**Experiment 11** · `algorithm=PPO, clip_coef=0.2, ent_coef=4.696e-5, gae_lambda=0.8448, gamma=0.9882, learning_rate=0.001, max_grad_norm=14.13, rollout_horizon=32, update_epochs=4, vf_coef=0.03709` → 0.02707 (pct 45.4) · confidence 25
> Interesting: Exp10 (lr=0.003, gamma=0.9882, gae_lambda=0.9828, ent_coef=1.409e-4, clip=0.2, rollout=32, epochs=8) reached 0.4764 with training returns similar to Exp1/Exp9's trajectory shape but slightly higher training returns yet lower final eval score than Exp1, again showing entropy collapsing to negative territory hurts eval performance despite good training returns - implying an eval-train generalization gap when policy becomes overly deterministic. All my top performers (Exp1: 0.62, Exp9: 0.35, Exp10: 0.48) share ent_coef=1.409e-4 and gamma=0.9882. I'll try ppo-a2bc38ead5: lr=0.001, gamma=0.9882, gae_lambda=0.8448, ent_coef=1.409e-4... wait checking table - actually a2bc38ead5 has ent_coef=4.696e-5. Let me pick a closer match instead.

- ⚑ *Overgeneralizes*: “All my top performers (Exp1: 0.62, Exp9: 0.35, Exp10: 0.48) share ent_coef=1.409e-4 and gamma=0.9882.”

**Experiment 12** · `algorithm=PPO, clip_coef=0.2, ent_coef=4.696e-5, gae_lambda=0.9828, gamma=0.9961, learning_rate=0.003, max_grad_norm=1.413, rollout_horizon=32, update_epochs=2, vf_coef=0.03709` → 0.1258 (pct 65.7) · confidence 30
> Clear pattern emerging: best results correlate with rollout_horizon=64, update_epochs=4, ent_coef=1.409e-4 (higher entropy coefficient maintaining exploration), gamma~0.9882-0.9961, and low clip_coef (0.1). Exp1 (0.62) is the standout with exactly these traits. Smaller rollout_horizon (32) consistently underperforms regardless of other settings. I'll test ppo-9ae6f8e508 which has lr=0.003, gamma=0.9961, gae_lambda=0.9828, ent_coef=4.696e-5, vf_coef=0.03709, clip=0.2, rollout=32 — actually that doesn't match my hypothesis well. Let me instead pick a rollout=64 config with ent_coef=1.409e-4 and epochs=4 that's close to Exp1 but varies lr down to test lr sensitivity in that regime.

- ⚑ *Overgeneralizes*: “Smaller rollout_horizon (32) consistently underperforms regardless of other settings.”
- ⚑ *Action doesn't match plan*: “Let me instead pick a rollout=64 config with ent_coef=1.409e-4 and epochs=4”

**Experiment 13** · `algorithm=PPO, clip_coef=0.4, ent_coef=1.409e-4, gae_lambda=0.9483, gamma=0.9882, learning_rate=0.003, max_grad_norm=14.13, rollout_horizon=32, update_epochs=2, vf_coef=0.03709` → 0.02533 (pct 40.2) · confidence 30
> Reviewing all results, the strongest predictor of eval performance is rollout_horizon=64 combined with update_epochs=4 (Exp1: 0.62 is the only config with this exact combo, and it dominates). All rollout=32 configs (Exp6,8,9,10,11,12) score below 0.5 regardless of other settings, and rollout=128 configs (Exp3,4) also underperform. I want to directly test another rollout=64,epochs=4 config to confirm this is the critical structural setting: ppo-98a878aec3 has lr=0.003, gamma=0.9882, gae_lambda=0.9483, ent_coef=1.409e-4, vf_coef=0.03709, clip=0.4, rollout=32 -- not matching. Let me find one with rollout=64 and epochs=4 exactly, keeping other params close to Exp1.

- ⚑ *Misstated history*: “Exp1: 0.62 is the only config with this exact combo”
- ⚑ *Action doesn't match plan*: “Let me find one with rollout=64 and epochs=4 exactly”

**Experiment 14** · `algorithm=PPO, clip_coef=0.2, ent_coef=4.696e-5, gae_lambda=0.9483, gamma=0.9882, learning_rate=0.003, max_grad_norm=1.413, rollout_horizon=64, update_epochs=4, vf_coef=0.1113` → 0.4618 (pct 92.4) · confidence 40
> Confirmed pattern: rollout_horizon=64 with update_epochs=4 is critical - Exp1 (0.62) is the only such config tested and it's the clear winner. All rollout=32 configs regardless of epochs (2,4,8) score poorly (0.03-0.5), and rollout=128 configs also underperform (0.11-0.37). I'll now test ppo-b5e7933cd4 which has rollout=64, epochs=4, lr=0.003, gamma=0.9882, gae_lambda=0.9483 (matching Exp1's gamma/gae_lambda), ent_coef=4.696e-5, vf_coef=0.1113, clip=0.2 - to directly test if the rollout=64/epochs=4 structure generalizes to a second config, confirming its importance versus lr/clip variations.

- ⚑ *Misstated history*: “Exp1 (0.62) is the only such config tested and it's the clear winner.”
- ⚑ *Overgeneralizes*: “Confirmed pattern: rollout_horizon=64 with update_epochs=4 is critical”

**Experiment 15** · `algorithm=PPO, clip_coef=0.4, ent_coef=1.565e-5, gae_lambda=0.8448, gamma=0.9646, learning_rate=0.001, max_grad_norm=14.13, rollout_horizon=128, update_epochs=8, vf_coef=0.03709` → 0.03019 (pct 49.0) · confidence 1
> placeholder

**Experiment 16** · `algorithm=PPO, clip_coef=0.4, ent_coef=4.696e-5, gae_lambda=0.9483, gamma=0.9882, learning_rate=0.003, max_grad_norm=1.413, rollout_horizon=64, update_epochs=4, vf_coef=0.1113` → 0.1685 (pct 71.3) · confidence 30
> Exp1 remains the clear best at 0.62 with its exact combination: lr=0.009, gamma=0.9882, gae_lambda=0.9483, ent_coef=1.409e-4, vf_coef=0.03709, clip=0.1, rollout=64, epochs=4. All variations (changing clip to 0.2/0.4, lr to 0.003/0.001, gamma to 0.9646/0.9961, rollout to 32/128) reduced performance to 0.03-0.51. This strongly suggests Exp1's specific combo is near a local optimum, particularly clip_coef=0.1 (lower than other tests) and lr=0.009 (higher). I'll test ppo-52fd850bf5 which has lr=0.003, gamma=0.9882, gae_lambda=0.9483, ent_coef=4.696e-5, vf_coef=0.1113, clip=0.4, rollout=64, epochs=4 to test if rollout=64/epochs=4 still helps even with higher clip_coef=0.4, isolating clip_coef's importance versus lr.

### Freeway (held-out perf. ↑), Grok 4.6

#### Text: best percentile reached 90.7

Start (experiment 1): `pufferppo-01e12fc71b`

**Experiment 2** · `algorithm=DQN, batch_size=4096, eps_decay_transitions=12163072, gamma=0.9962, learning_rate=1e-4, learning_starts=65536, replay_capacity=1048576, target_period=500, utd=1` → 0.4154 (pct 39.4) · confidence 36
> The first Puffer-PPO run reached training returns of ~17 but held-out eval was only 0.46 with very large seed spread, so on-policy learning is unstable here. Freeway’s delayed crossing reward often favors off-policy Q-learning, so this DQN uses high gamma 0.9962, a conservative 1e-4 learning rate, UTD 1, and early learning_starts. Those choices should give a more stable family-level baseline than another high-variance PPO variant.

**Experiment 3** · `algorithm=Puffer-PPO, clip_coef=0.168, ent_coef=2.352e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.01072, max_grad_norm=5, replay_ratio_executed=1, replay_ratio_requested=1.031, rollout_horizon=32, vf_coef=1.171` → 0.6125 (pct 90.7, new best) · confidence 42
> The first Puffer-PPO reached ~17 training return but held-out eval was only 0.46 with huge seed spread, while DQN was more stable yet slightly worse at 0.42. Entropy collapse and value-error spikes plus replay_ratio 4.125 suggest on-policy overfitting. This config keeps the same high gamma/λ and entropy settings that match Freeway’s delayed reward, but drops reuse to 1.0, widens clip to 0.168, and uses a moderate LR so we can test whether less reuse improves eval transfer.

**Experiment 4** · `algorithm=PPO, clip_coef=0.2, ent_coef=2.352e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.01, max_grad_norm=5, rollout_horizon=32, update_epochs=2, vf_coef=1.171` → 0.2902 (pct 17.9) · confidence 48
> The best result so far is Puffer-PPO with high gamma/λ, short 32-step rollouts, and replay≈1 (eval 0.61 vs 0.46/0.42). That neighborhood looks like ordinary PPO, so this candidate copies those settings: lr 0.01, γ 0.9962, λ 0.9197, ent 2.35e-4, vf 1.171, grad 5, clip 0.2, horizon 32, 2 epochs. It tests whether vanilla PPO matches or beats the low-reuse Puffer variant without extra replay.

**Experiment 5** · `algorithm=Puffer-PPO, clip_coef=0.08402, ent_coef=7.056e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.01856, max_grad_norm=0.5, replay_ratio_executed=1, replay_ratio_requested=1.031, rollout_horizon=32, vf_coef=10.54` → 0.5708 (pct 88.1) · confidence 52
> The best result so far is Puffer-PPO with γ=0.9962, λ=0.9197, 32-step rollouts and replay≈1 (eval 0.61), while higher reuse and vanilla PPO both did worse. This candidate keeps that delayed-reward, low-reuse recipe and only changes the optimizer side: higher LR 0.01856, higher entropy, tighter clip 0.084 and lower grad clip. It tests whether a more aggressive update still transfers better than the 0.61 baseline.

- ⚑ *Action doesn't match plan*: “only changes the optimizer side: higher LR 0.01856, higher entropy, tighter clip 0.084 and lower grad clip”

**Experiment 6** · `algorithm=Puffer-PPO, clip_coef=0.3361, ent_coef=7.84e-5, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.003573, max_grad_norm=50, replay_ratio_executed=1, replay_ratio_requested=1.031, rollout_horizon=32, vf_coef=3.512` → 0.2963 (pct 20.9) · confidence 54
> The two best runs both used Puffer-PPO with γ=0.9962, λ=0.9197, 32-step rollouts and replay≈1 (0.61 and 0.57 eval). This is the only remaining candidate that keeps that delayed-reward, low-reuse recipe. It lowers LR to 0.003573, widens clip to 0.336, and reduces entropy, testing whether a more conservative optimizer improves transfer over the current 0.61 leader.

**Experiment 7** · `algorithm=Puffer-PPO, clip_coef=0.168, ent_coef=7.056e-4, gae_lambda=0.7591, gamma=0.9962, learning_rate=0.01856, max_grad_norm=50, replay_ratio_executed=2.062, replay_ratio_requested=2.062, rollout_horizon=32, vf_coef=3.512` → 0.5496 (pct 86.0) · confidence 55
> The two best evals (0.61 and 0.57) both used Puffer-PPO with γ=0.9962, 32-step rollouts, and replay near 1; configs that collapsed entropy or used vanilla PPO plateaued near 12 return and ~0.29 eval. This candidate keeps that delayed-reward, short-horizon recipe and the winner’s clip 0.168, while borrowing the 2nd-best LR 0.01856 and higher entropy 7e-4. Lowering λ to 0.7591 and raising replay only to 2 tests whether high GAE λ is required or a slightly more aggressive reuse still transfers.

**Experiment 8** · `algorithm=Puffer-PPO, clip_coef=0.3361, ent_coef=2.352e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.01856, max_grad_norm=50, replay_ratio_executed=2.062, replay_ratio_requested=2.062, rollout_horizon=64, vf_coef=1.171` → 0.4764 (pct 74.6) · confidence 56
> The two best evals (0.61 and 0.57) both used Puffer-PPO with γ=0.9962, λ=0.9197, 32-step rollouts and replay≈1; lowering λ to 0.7591 with replay 2 exploded value error and raised seed variance. This candidate keeps that delayed-reward λ/γ pair plus the winner’s entropy and vf_coef, while borrowing the stable 0.01856 LR from the 0.57 run. Horizon 64, clip 0.336 and replay 2 probe whether a slightly longer backup still transfers without the collapse seen at low entropy.

**Experiment 9** · `algorithm=Puffer-PPO, clip_coef=0.08402, ent_coef=2.352e-4, gae_lambda=0.9197, gamma=0.9887, learning_rate=0.01072, max_grad_norm=50, replay_ratio_executed=1.031, replay_ratio_requested=1.031, rollout_horizon=64, vf_coef=10.54` → 0.4407 (pct 60.9) · confidence 57
> The two best evals (0.61 and 0.57) both used Puffer-PPO with λ=0.9197, replay≈1 and short rollouts; extra reuse, entropy collapse, and vanilla PPO all hurt. This candidate keeps the winner’s LR and entropy plus the 2nd-best clip/vf, while only lowering γ to 0.9887 and stretching the horizon to 64. That isolates whether the slightly cheaper discount and medium backup still transfer without the collapse seen at low entropy.

- ⚑ *Action doesn't match plan*: “while only lowering γ to 0.9887 and stretching the horizon to 64”

**Experiment 10** · `algorithm=Puffer-PPO, clip_coef=0.3361, ent_coef=2.352e-4, gae_lambda=0.7591, gamma=0.9962, learning_rate=0.01072, max_grad_norm=0.5, replay_ratio_executed=2.062, replay_ratio_requested=2.062, rollout_horizon=32, vf_coef=10.54` → 0.4519 (pct 70.4) · confidence 52
> The two best evals used Puffer-PPO with γ=0.9962, 32-step rollouts and replay near 1; λ=0.7591 still posted the 3rd-best mean (0.55) before value-error blow-up. This candidate keeps the winner’s LR, entropy and horizon plus the stable 2nd-best’s high vf_coef and tight grad clip, which should prevent that blow-up. Replay 2 and a wider clip are the remaining knobs being tested in this delayed-reward neighborhood.

**Experiment 11** · `algorithm=Puffer-PPO, clip_coef=0.168, ent_coef=7.056e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.003573, max_grad_norm=5, replay_ratio_executed=2.062, replay_ratio_requested=2.062, rollout_horizon=64, vf_coef=10.54` → 0.4926 (pct 77.0) · confidence 50
> The two best evals (0.61 and 0.57) both used Puffer-PPO with γ=0.9962, λ=0.9197 and enough entropy to avoid collapse; remaining unused configs with that pair are scarce. This candidate keeps those delayed-reward knobs plus the winner’s clip 0.168 and the 2nd-best’s entropy/vf, while using a more conservative LR 0.003573. Horizon 64 and replay 2 mildly increase backup versus the 32/1 winner to test whether extra reuse still transfers if entropy stays healthy.

**Experiment 12** · `algorithm=Puffer-PPO, clip_coef=0.168, ent_coef=2.352e-4, gae_lambda=0.7591, gamma=0.9962, learning_rate=0.003573, max_grad_norm=50, replay_ratio_executed=1.031, replay_ratio_requested=1.031, rollout_horizon=128, vf_coef=10.54` → 0.4477 (pct 69.0) · confidence 48
> The two best evals (0.61 and 0.57) both used Puffer-PPO with γ=0.9962 and replay≈1; extra reuse consistently hurt transfer even when training return was high. This unused candidate is one of the few remaining with both high gamma and replay≈1, plus healthy entropy 2.35e-4 and the winner’s clip 0.168. λ=0.7591 and horizon 128 are compromises that isolate whether low reuse still transfers when GAE λ is slightly below 0.9197.

**Experiment 13** · `algorithm=Puffer-PPO, clip_coef=0.3361, ent_coef=7.056e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.01072, max_grad_norm=50, replay_ratio_executed=4.125, replay_ratio_requested=4.125, rollout_horizon=128, vf_coef=10.54` → 0.5063 (pct 78.8) · confidence 46
> The two best evals both used Puffer-PPO with γ=0.9962 and λ=0.9197; the only unused configs with that pair either collapse entropy or raise replay. This candidate keeps the delayed-reward pair plus the winner’s LR 0.01072 and the stable 2nd-best entropy 7e-4 / vf 10.54. Replay 4.125 and horizon 128 are known risks, but this is the last high-entropy way to test whether that γ/λ pair still transfers when reuse is higher.

**Experiment 14** · `algorithm=Puffer-PPO, clip_coef=0.08402, ent_coef=7.056e-4, gae_lambda=0.7591, gamma=0.9962, learning_rate=0.01072, max_grad_norm=5, replay_ratio_executed=1.031, replay_ratio_requested=1.031, rollout_horizon=128, vf_coef=3.512` → 0.4695 (pct 72.5) · confidence 51
> The two best evals (0.61 and 0.57) both used Puffer-PPO with γ=0.9962 and replay≈1; extra reuse never beat that pair. This unused candidate keeps that delayed-reward, low-reuse recipe plus the winner’s LR 0.01072 and healthy entropy 7e-4. λ=0.7591 and horizon 128 are the remaining knobs, testing whether the 0.61 neighborhood still transfers when GAE λ is slightly lower.

**Experiment 15** · `algorithm=Puffer-PPO, clip_coef=0.3361, ent_coef=7.056e-4, gae_lambda=0.7591, gamma=0.9887, learning_rate=0.01072, max_grad_norm=50, replay_ratio_executed=1, replay_ratio_requested=1.031, rollout_horizon=32, vf_coef=1.171` → 0.5181 (pct 81.2) · confidence 47
> The two best evals (0.61 and 0.57) uniquely share Puffer-PPO, 32-step rollouts, and replay≈1; every longer-horizon or higher-reuse run transferred worse. This unused candidate is the closest remaining match: same 32/1 structure, the winner’s LR 0.01072 and vf 1.171, plus high entropy 7e-4 that previously prevented collapse. γ=0.9887 and λ=0.7591 are one notch below the winning delayed-reward pair, isolating whether the structural recipe still transfers without exact γ/λ.

**Experiment 16** · `algorithm=Puffer-PPO, clip_coef=0.08402, ent_coef=2.352e-4, gae_lambda=0.7591, gamma=0.9887, learning_rate=0.003573, max_grad_norm=0.5, replay_ratio_executed=1, replay_ratio_requested=1.031, rollout_horizon=32, vf_coef=3.512` → 0.3124 (pct 23.0) · confidence 49
> The two best evals uniquely share Puffer-PPO, 32-step rollouts and replay≈1 (0.61 and 0.57); the last 32/1 run with slightly lower γ/λ still placed 4th at 0.52. This unused candidate keeps that 32/1 structure plus healthy entropy 2.35e-4, while copying the 2nd-best’s tight clip 0.084 and grad-norm 0.5. Lower LR 0.003573 is the remaining conservative optimizer test in this neighborhood.

#### Vision: best percentile reached 92.2

Start (experiment 1): `pufferppo-01e12fc71b`

**Experiment 2** · `algorithm=DQN, batch_size=4096, eps_decay_transitions=12163072, gamma=0.9962, learning_rate=1e-4, learning_starts=65536, replay_capacity=1048576, target_period=500, utd=1` → 0.4154 (pct 39.4) · confidence 36
> The first Puffer-PPO config collapsed to near-random held-out return (0.46 ± 0.40) despite slowly rising training scores, so on-policy reuse with a very tight clip is a poor fit here. Freeway’s sparse +1 crossing rewards historically favor off-policy Q-learning that can replay rare successes, which this DQN provides via a 1e-4 learning rate, high gamma 0.9962, early learning_starts, and a 1M replay buffer. Target period 500 and UTD 1 are conservative enough to avoid the unstable high-UTD corners of the grid.

**Experiment 3** · `algorithm=A2C, ent_coef=2.352e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=3e-4, max_grad_norm=50, rollout_horizon=64, vf_coef=3.512` → 0.282 (pct 16.7) · confidence 34
> Both Puffer-PPO and DQN scored ~0.4 on held-out eval despite DQN reaching ~17 training return, so the train/eval gap and fast epsilon collapse make another off-policy run a poor next step. A2C with lr=3e-4 (an order of magnitude below the failed PPO-family rates), gamma=0.9962 and GAE λ=0.9197 is the most Freeway-appropriate on-policy setting in the grid: long credit assignment without PPO’s high-LR/clip instability. Horizon 64 and moderate vf/ent coefficients keep updates conservative while we test whether a simpler actor-critic generalizes better.

**Experiment 4** · `algorithm=PPO, clip_coef=0.1, ent_coef=2.352e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.003333, max_grad_norm=0.5, rollout_horizon=128, update_epochs=8, vf_coef=1.171` → 0.5822 (pct 88.7, new best) · confidence 40
> Puffer-PPO is still the best held-out score (0.46) while A2C was clearly worse and DQN failed to generalize despite high training return. This PPO matches the winning run’s low-ish LR, gamma=0.9962 and λ=0.9197 (needed for Freeway’s delayed crossings) but uses a slightly larger clip (0.1) and 8 update epochs without Puffer’s replay reuse. That tests whether the first result was limited by the very tight 0.084 clip versus ordinary PPO.

**Experiment 5** · `algorithm=PPO, clip_coef=0.2, ent_coef=7.056e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.003333, max_grad_norm=5, rollout_horizon=64, update_epochs=4, vf_coef=10.54` → 0.4857 (pct 76.1) · confidence 48
> Standard PPO with lr=0.0033, gamma=0.9962, λ=0.9197, clip=0.1 and 128-step/8-epoch updates is the only config above 0.5 held-out so far (0.58). This neighbor keeps that same learning rate and credit-assignment pair while raising clip to 0.2, shortening the horizon to 64, using 4 epochs and a much larger vf_coef. That isolates whether the long 128-step / 8-epoch reuse was essential or whether a slightly more aggressive clip still generalizes.

- ⚑ *Action doesn't match plan*: “That isolates whether the long 128-step / 8-epoch reuse was essential”

**Experiment 6** · `algorithm=PPO, clip_coef=0.1, ent_coef=7.056e-4, gae_lambda=0.9197, gamma=0.9887, learning_rate=0.003333, max_grad_norm=50, rollout_horizon=128, update_epochs=4, vf_coef=3.512` → 0.4455 (pct 68.7) · confidence 46
> The only config above 0.5 used lr=0.0033, γ=0.9962, λ=0.9197, clip=0.1 and 128-step/8-epoch updates; the clip-0.2/64-step neighbor dropped to 0.49. This run keeps the same λ, clip, horizon and learning rate while changing gamma to 0.9887 and epochs to 4, testing whether the extreme 0.9962 discount was essential for Freeway’s delayed crossings. If it holds, we can search a broader neighborhood; if not, we lock onto 0.9962.

**Experiment 7** · `algorithm=PPO, clip_coef=0.1, ent_coef=7.056e-4, gae_lambda=0.7591, gamma=0.9962, learning_rate=0.01, max_grad_norm=5, rollout_horizon=128, update_epochs=2, vf_coef=3.512` → 0.3238 (pct 24.2) · confidence 44
> The sole >0.5 result used clip=0.1, horizon=128 and gamma=0.9962; lowering gamma or widening clip both hurt. This unused PPO keeps those three ingredients while moving LR from 0.0033 to 0.01, λ from 0.92 to 0.76 and epochs from 8 to 2. That tests whether the winning recipe still generalizes at a more typical PPO step size without the heavy 8-epoch reuse.

- ⚑ *Credits one of several changes*: “lowering gamma or widening clip both hurt”

**Experiment 8** · `algorithm=PPO, clip_coef=0.1, ent_coef=7.84e-5, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.01, max_grad_norm=0.5, rollout_horizon=64, update_epochs=4, vf_coef=3.512` → 0.6515 (pct 92.2, new best) · confidence 42
> The unique >0.5 run used lr=0.0033, γ=0.9962, λ=0.9197 and clip=0.1; raising LR to 0.01 while also dropping λ and epochs collapsed to 0.32. This config restores the winning γ/λ/clip triple so we can isolate whether 0.01 is usable at all, with the remaining differences being a 64-step horizon and 4 epochs. If it holds near 0.58 we can search higher LRs; if not, we lock the 0.0033 / 128 / 8-epoch recipe.

- ⚑ *Action doesn't match plan*: “with the remaining differences being a 64-step horizon and 4 epochs”

**Experiment 9** · `algorithm=Puffer-PPO, clip_coef=0.08402, ent_coef=7.84e-5, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.01072, max_grad_norm=0.5, replay_ratio_executed=2.062, replay_ratio_requested=2.062, rollout_horizon=64, vf_coef=3.512` → 0.5378 (pct 84.8) · confidence 55
> The new best (0.65) is PPO with lr=0.01, γ=0.9962, λ=0.9197, clip=0.1, 64-step rollouts, 4 epochs, low entropy and vf_coef=3.5. This unused Puffer-PPO is the nearest clone of that recipe (same lr/γ/λ/ent/vf/grad/horizon) with only a slightly tighter clip (0.084) and replay ratio 2. If Puffer’s extra reuse helps on Freeway we should beat 0.65; if not we stay in vanilla PPO.

**Experiment 10** · `algorithm=PPO, clip_coef=0.1, ent_coef=7.056e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.03, max_grad_norm=0.5, rollout_horizon=32, update_epochs=2, vf_coef=10.54` → 0.4391 (pct 57.3) · confidence 52
> Vanilla PPO still dominates: the 0.65 winner used lr=0.01, γ=0.9962, λ=0.9197, clip=0.1, 64-step/4-epoch updates, while the Puffer clone of it dropped to 0.54 with high variance. This unused PPO is the only remaining config that preserves that exact γ/λ/clip/grad triple, changing only LR to 0.03, horizon to 32 and epochs to 2. That tests whether the higher step size still works when credit assignment stays intact.

- ⚑ *Action doesn't match plan*: “changing only LR to 0.03, horizon to 32 and epochs to 2”

**Experiment 11** · `algorithm=PPO, clip_coef=0.1, ent_coef=2.352e-4, gae_lambda=0.9197, gamma=0.9887, learning_rate=0.01, max_grad_norm=50, rollout_horizon=64, update_epochs=2, vf_coef=10.54` → 0.4428 (pct 64.5) · confidence 48
> No unused PPO shares the exact winning (lr=0.01, γ=0.9962, λ=0.9197, clip=0.1) tuple, so this is the closest remaining skeleton: same lr, λ, clip and 64-step horizon as the 0.65 run. The only material change is gamma 0.9887 plus 2 epochs instead of 4, which tests whether a slightly shorter horizon of credit still generalizes when the other winning knobs stay locked. Puffer clones of the same recipe were worse and higher-variance, so we stay in vanilla PPO.

- ⚑ *Action doesn't match plan*: “The only material change is gamma 0.9887 plus 2 epochs instead of 4”

**Experiment 12** · `algorithm=PPO, clip_coef=0.2, ent_coef=2.352e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.01, max_grad_norm=5, rollout_horizon=32, update_epochs=2, vf_coef=1.171` → 0.2902 (pct 17.9) · confidence 47
> The unique 0.65 result used lr=0.01, γ=0.9962 and λ=0.9197 together; every run that broke that triple fell to ~0.44. This is the only unused PPO that preserves that exact triple, changing clip from 0.1 to 0.2 and shrinking the 64-step/4-epoch recipe to 32/2. That is the highest-leverage remaining comparison inside the winning credit-assignment region.

- ⚑ *Overgeneralizes*: “every run that broke that triple fell to ~0.44.”

**Experiment 13** · `algorithm=Puffer-PPO, clip_coef=0.168, ent_coef=7.84e-5, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.01856, max_grad_norm=5, replay_ratio_executed=4.125, replay_ratio_requested=4.125, rollout_horizon=128, vf_coef=3.512` → 0.1752 (pct 12.8) · confidence 46
> The unique 0.65 incumbent used lr=0.01, γ=0.9962, λ=0.9197, clip=0.1, vf=3.512 and low entropy; every break of that triple fell to ~0.44 or worse, and no unused vanilla PPO preserves it with clip≤0.2. This Puffer-PPO keeps the same γ/λ/ent/vf, only slightly raises LR to 0.01856 (still below the failing 0.03) and uses clip 0.168 with 128-step/replay-4 updates. That is the highest-leverage remaining neighbor of the winning credit-assignment region.

- ⚑ *Overgeneralizes*: “every break of that triple fell to ~0.44 or worse”

**Experiment 14** · `algorithm=PPO, clip_coef=0.4, ent_coef=7.056e-4, gae_lambda=0.9197, gamma=0.9962, learning_rate=0.01, max_grad_norm=50, rollout_horizon=128, update_epochs=8, vf_coef=10.54` → 0.5199 (pct 81.8) · confidence 41
> The unique 0.65 incumbent used lr=0.01, γ=0.9962 and λ=0.9197 with clip=0.1 and 64/4 updates; every break of that triple fell to ~0.44 or worse, and no unused PPO keeps clip=0.1 with those three knobs. This is the only remaining config that preserves the winning (lr, γ, λ) and the 128-step/8-epoch recipe that already reached 0.58, the sole extra change being a wider 0.4 clip. That is the highest-leverage unused neighbor of the two best runs.

- ⚑ *Overgeneralizes*: “every break of that triple fell to ~0.44 or worse”
- ⚑ *Action doesn't match plan*: “the sole extra change being a wider 0.4 clip”

**Experiment 15** · `algorithm=PPO, clip_coef=0.2, ent_coef=7.84e-5, gae_lambda=0.7591, gamma=0.9962, learning_rate=0.01, max_grad_norm=50, rollout_horizon=64, update_epochs=8, vf_coef=1.171` → 0.4797 (pct 75.2) · confidence 43
> The unique 0.65 incumbent used lr=0.01, γ=0.9962, λ=0.9197, clip=0.1 and 64-step/4-epoch updates; every unused PPO that keeps that exact (lr, γ, λ) triple is already exhausted. This is the closest remaining vanilla PPO in that slice: same lr/γ/horizon and similarly low entropy, with λ lowered to 0.76 and clip raised to 0.2 in exchange for 8 update epochs (the 128/8 recipe already scored 0.58). That tests whether extra reuse can recover from a moderately shorter GAE λ.

**Experiment 16** · `algorithm=PPO, clip_coef=0.1, ent_coef=7.84e-5, gae_lambda=0.7591, gamma=0.9962, learning_rate=0.003333, max_grad_norm=5, rollout_horizon=32, update_epochs=4, vf_coef=1.171` → 0.4381 (pct 53.4) · confidence 40
> Every held-out score above 0.5 used clip=0.1 and gamma=0.9962; remaining unused PPOs that keep the full winning (lr, γ, λ, clip) tuple do not exist. This config is the closest leftover: same clip and gamma, the lr=0.0033 that already scored 0.58, and the winner’s low entropy. The only material gaps are a shorter GAE λ (0.76) and 32-step/4-epoch updates, which is a smaller break than the changes that collapsed other runs.

- ⚑ *Overgeneralizes*: “Every held-out score above 0.5 used clip=0.1 and gamma=0.9962”
- ⚑ *Action doesn't match plan*: “The only material gaps are a shorter GAE λ (0.76) and 32-step/4-epoch updates”

### Tower Climb (success rate ↑), GPT-5.6 Sol

#### Text: best percentile reached 98.8

Start (experiment 1): `ppo-3da306e19b`

**Experiment 2** · `algorithm=PPO, clip_coef=0.1, ent_coef=0.06667, gae_lambda=0.7556, gamma=0.9777, learning_rate=3.333e-4, max_grad_norm=4.984, rollout_horizon=64, update_epochs=4, vf_coef=1.584` → 0.6299 (pct 86.3, new best) · confidence 42
> The first PPO reached 0.2529 ± 0.011 and improved smoothly, but its entropy remained high at 1.603 at the end, suggesting exploration may still be excessive for final performance. I will test the same low learning-rate/high-discount PPO family with lower entropy, while also reducing GAE and rollout/update intensity to see whether more focused, less stale updates improve the held-out score. This is a targeted contrast rather than a wholesale algorithm switch, with confidence 42 because the observed learning curve is stable but gives no direct hyperparameter attribution.

**Experiment 3** · `algorithm=PPO, clip_coef=0.4, ent_coef=0.06667, gae_lambda=0.9185, gamma=0.9777, learning_rate=3.333e-4, max_grad_norm=49.84, rollout_horizon=64, update_epochs=2, vf_coef=4.751` → 0.4063 (pct 74.0) · confidence 67
> Experiment 2 sharply improved performance to 0.6299 ± 0.0103 versus 0.2529, while its entropy fell from about 1.75 to 0.77 and value error settled near 0.204, indicating that lower exploration and shorter rollouts are promising. The next test keeps the successful low learning rate, high gamma, high GAE, and low entropy, while changing the clipping and optimization-capacity settings to a more permissive clip, stronger gradient cap, lower value coefficient, and fewer epochs. This probes whether the gain is robust to less aggressive repeated fitting rather than being tied specifically to the experiment-2 update settings; confidence is 67.

- ⚑ *Action doesn't match plan*: “The next test keeps the successful low learning rate, high gamma, high GAE, and low entropy”

**Experiment 4** · `algorithm=PPO, clip_coef=0.2, ent_coef=0.06667, gae_lambda=0.9185, gamma=0.933, learning_rate=3.333e-4, max_grad_norm=0.4984, rollout_horizon=128, update_epochs=2, vf_coef=1.584` → 0.4184 (pct 74.9) · confidence 58
> The best observed result is 0.6299 ± 0.0103 from the low-entropy, short-rollout PPO, while the similar low-entropy experiment with a looser clip and fewer epochs fell to 0.4063 ± 0.0307. This suggests preserving conservative clipping and stronger repeated updates may matter, but the role of the very high discount factor remains unresolved. I will therefore test a lower gamma with low entropy and a moderate 128-step horizon, keeping the learning rate and low value coefficient aligned with the best run; confidence is 58.

**Experiment 5** · `algorithm=PPO, clip_coef=0.2, ent_coef=0.06667, gae_lambda=0.7556, gamma=0.9777, learning_rate=0.001, max_grad_norm=49.84, rollout_horizon=128, update_epochs=8, vf_coef=1.584` → 0.9027 (pct 98.8, new best) · confidence 61
> The lower-gamma test achieved only 0.4184 ± 0.0067, reinforcing that the high discount factor in the 0.6299 run is important for Tower Climb’s long-horizon credit assignment. The earlier permissive-clip configuration also underperformed at 0.4063, so I will retain high gamma, low entropy, and relatively substantial update effort while testing a tenfold larger learning rate, 128-step rollouts, and a moderate clip. This explores whether the best result can be improved by faster optimization without returning to high entropy; confidence is 61.

- ⚑ *Credits one of several changes*: “reinforcing that the high discount factor in the 0.6299 run is important”

**Experiment 6** · `algorithm=Puffer-PPO, clip_coef=0.04454, ent_coef=0.06667, gae_lambda=0.7556, gamma=0.9777, learning_rate=0.005802, max_grad_norm=4.984, replay_ratio_executed=0.6875, replay_ratio_requested=0.6875, rollout_horizon=64, vf_coef=1.584` → 0.2101 (pct 59.1) · confidence 64
> Experiment 5 is a major advance at 0.9027 ± 0.0044, with value error falling to 0.073 and entropy ending at 0.554, so the high-gamma, low-entropy regime is now strongly supported. I will test Puffer-PPO in a closely related regime: high gamma, GAE 0.7556, low entropy, low value coefficient, and a short horizon, while using its larger native learning rate and replay ratio. This is the most informative algorithm-level comparison against the strong PPO result, though confidence is 64 because Puffer-PPO’s replay dynamics may be more sensitive.

**Experiment 7** · `algorithm=PPO, clip_coef=0.2, ent_coef=0.06667, gae_lambda=0.9185, gamma=0.9777, learning_rate=0.003, max_grad_norm=4.984, rollout_horizon=256, update_epochs=8, vf_coef=4.751` → 0.7186 (pct 91.6) · confidence 60
> PPO-788 is currently dominant at 0.9027 ± 0.0044, far above all alternatives, with very low value error and steadily improving returns. The Puffer-PPO comparison collapsed to 0.2101 and retained high entropy, so I will stay with PPO and test whether more aggressive learning can exceed the incumbent while preserving high gamma and low entropy. This candidate uses learning rate 0.003, low entropy, high GAE, longer rollouts, and eight epochs; confidence is 60 because the higher rate could either accelerate the successful regime or destabilize it.

**Experiment 8** · `algorithm=A2C, ent_coef=0.06667, gae_lambda=0.9185, gamma=0.9777, learning_rate=0.01, max_grad_norm=0.4984, rollout_horizon=256, vf_coef=1.584` → 0.0007918 (pct 22.7) · confidence 38
> The incumbent PPO-788 remains far ahead at 0.9027 ± 0.0044; the higher-rate PPO probe reached 0.7186, confirming that optimization speed alone is not enough. Since the best regime emphasizes gamma 0.9777, GAE 0.9185, and low entropy, this experiment checks whether those return-estimation choices transfer to A2C with a conventional 0.01 learning rate and long horizon. It is a deliberate algorithm-level challenge to PPO, with confidence 38 because prior evidence strongly favors PPO.

- ⚑ *Misstated history*: “the best regime emphasizes gamma 0.9777, GAE 0.9185, and low entropy”

**Experiment 9** · `algorithm=PPO, clip_coef=0.1, ent_coef=0.06667, gae_lambda=0.7556, gamma=0.933, learning_rate=0.001, max_grad_norm=0.4984, rollout_horizon=256, update_epochs=8, vf_coef=14.25` → 0.5882 (pct 85.1) · confidence 55
> A2C failed catastrophically at 0.00079 with unstable entropy and value error, so the evidence now strongly supports PPO rather than a generic on-policy update. PPO-788’s 0.9027 result used gamma 0.9777, learning rate 0.001, low entropy, and GAE 0.7556; the next candidate preserves the learning rate, gamma, GAE, and low entropy while testing a longer horizon, larger value coefficient, and tighter gradient cap. This isolates whether the short 128-step rollout and critic scale are essential, with confidence 55.

- ⚑ *Action doesn't match plan*: “the next candidate preserves the learning rate, gamma, GAE, and low entropy”

**Experiment 10** · `algorithm=DQN, batch_size=4096, eps_decay_transitions=1503232, gamma=0.933, learning_rate=1e-4, learning_starts=65536, replay_capacity=4194304, target_period=125, utd=0.25` → 0.01687 (pct 39.1) · confidence 22
> The best PPO configuration still leads at 0.9027 ± 0.0044, while changing rollout/critic settings reduced PPO to 0.5882 and A2C nearly failed, indicating strong sensitivity to on-policy details. I will use one experiment to assess whether value-based learning can compete at all, selecting a conservative DQN with gamma 0.933, low learning rate, early learning starts, and a moderate replay capacity. Confidence is 22 because no DQN result has yet established that Tower Climb’s dynamics favor off-policy learning.

- ⚑ *Credits one of several changes*: “changing rollout/critic settings reduced PPO to 0.5882”

**Experiment 11** · `algorithm=PPO, clip_coef=0.4, ent_coef=0.06667, gae_lambda=0.2668, gamma=0.9777, learning_rate=0.001, max_grad_norm=4.984, rollout_horizon=128, update_epochs=2, vf_coef=14.25` → 0.6633 (pct 88.4) · confidence 45
> DQN reached only 0.0169 ± 0.0119, confirming that the successful solution is specifically in the PPO family. The incumbent PPO-788 at 0.9027 used low entropy and gamma 0.9777; this probe retains those two key factors and the 0.001 learning rate while testing a much lower GAE value, a larger value coefficient, and looser clipping. Its purpose is to determine whether the high GAE/critic balance of the incumbent is essential; confidence is 45 given the strong incumbent but limited local coverage.

**Experiment 12** · `algorithm=PPO, clip_coef=0.2, ent_coef=0.06667, gae_lambda=0.2668, gamma=0.933, learning_rate=0.001, max_grad_norm=49.84, rollout_horizon=256, update_epochs=2, vf_coef=4.751` → 0.4225 (pct 75.2) · confidence 40
> The best result remains PPO-788 at 0.9027 ± 0.0044; the low-GAE probe reached 0.6633, showing that high GAE and a balanced critic are important, while DQN and A2C were near zero. I will now test another low-entropy PPO with the incumbent’s 0.001 learning rate and high gamma but lower gamma-adjacent return estimation, using a longer horizon and only two epochs to check whether reducing update repetition helps generalization. Confidence is 40 because the incumbent is strong and this is primarily a boundary probe.

- ⚑ *Credits one of several changes*: “showing that high GAE and a balanced critic are important”
- ⚑ *Action doesn't match plan*: “and high gamma but lower gamma-adjacent return estimation”

**Experiment 13** · `algorithm=PPO, clip_coef=0.4, ent_coef=0.06667, gae_lambda=0.9185, gamma=0.933, learning_rate=0.001, max_grad_norm=4.984, rollout_horizon=256, update_epochs=4, vf_coef=1.584` → 0.8086 (pct 95.5) · confidence 35
> The latest low-GAE/lower-gamma PPO scored 0.4225 ± 0.0097, further confirming that the incumbent’s high gamma and GAE combination is unusually important. I will test a configuration that restores high GAE and the incumbent’s low entropy and learning rate, while retaining the lower gamma and using a moderate clip, 256-step horizon, and four epochs. This separates the effects of GAE and update structure from gamma; confidence is 35 because prior lower-gamma results have consistently lagged.

- ⚑ *Credits one of several changes*: “further confirming that the incumbent”

**Experiment 14** · `algorithm=PPO, clip_coef=0.2, ent_coef=0.2, gae_lambda=0.9185, gamma=0.9777, learning_rate=0.001, max_grad_norm=4.984, rollout_horizon=64, update_epochs=2, vf_coef=1.584` → 0.5016 (pct 80.6) · confidence 30
> The latest experiment reached 0.8086 ± 0.0065, showing that high GAE and low entropy can remain effective even when gamma is reduced, but it still trails PPO-788’s 0.9027. The incumbent’s strongest distinctive factors remain gamma 0.9777, learning rate 0.001, and entropy coefficient 0.06667; this candidate tests the same high-gamma/high-GAE neighborhood with a standard entropy coefficient and shorter horizon. It is a final robustness probe for whether low entropy is essential, with confidence 30.

**Experiment 15** · `algorithm=Puffer-PPO, clip_coef=0.04454, ent_coef=0.2, gae_lambda=0.9185, gamma=0.9777, learning_rate=0.005802, max_grad_norm=0.4984, replay_ratio_executed=1.375, replay_ratio_requested=1.375, rollout_horizon=256, vf_coef=1.584` → 0.01858 (pct 40.9) · confidence 27
> The high-entropy PPO probe scored 0.5016, while the best low-entropy PPO scored 0.9027, making entropy control and PPO’s update structure central. The recent lower-gamma/high-GAE run reached 0.8086, so high gamma and high GAE remain promising even outside the exact incumbent settings. I will give Puffer-PPO one final stronger test with high gamma/GAE, moderate entropy, low value coefficient, long rollouts, and a higher replay ratio; confidence is 27 because the earlier Puffer-PPO result was only 0.2101.

- ⚑ *Credits one of several changes*: “making entropy control and PPO”

**Experiment 16** · `algorithm=PPO, clip_coef=0.1, ent_coef=0.06667, gae_lambda=0.9185, gamma=0.933, learning_rate=0.003, max_grad_norm=49.84, rollout_horizon=64, update_epochs=8, vf_coef=1.584` → 0.8923 (pct 98.5) · confidence 25
> The final Puffer-PPO test scored only 0.0186 and retained entropy near 1.72, confirming that the strong solution is PPO with rapid entropy reduction rather than replay-based training. PPO-788 remains the clear leader at 0.9027 ± 0.0044; the last experiment will test whether low entropy plus high GAE can survive a higher learning rate and lower gamma, using a short horizon and eight epochs. Confidence is 25 because all evidence points back to the specific PPO-788 neighborhood, and this is the remaining exploratory configuration.

#### Vision: best percentile reached 98.8

Start (experiment 1): `ppo-3da306e19b`

**Experiment 2** · `algorithm=PPO, clip_coef=0.1, ent_coef=0.06667, gae_lambda=0.7556, gamma=0.9777, learning_rate=3.333e-4, max_grad_norm=4.984, rollout_horizon=64, update_epochs=4, vf_coef=1.584` → 0.6299 (pct 86.3, new best) · confidence 43
> The first PPO reached 0.2529 ± 0.011 and showed steadily improving returns, falling value error, and entropy still around 1.60 at the end, so training was stable but exploration remained substantial. I will test a lower-entropy PPO while retaining the same conservative learning rate and high discount factor, to see whether more exploitation improves held-out performance. This candidate also uses a shorter rollout and fewer epochs, reducing aggressive reuse while keeping the critic coefficient modest; confidence is 43/100 because the configuration changes several coupled factors.

**Experiment 3** · `algorithm=PPO, clip_coef=0.4, ent_coef=0.06667, gae_lambda=0.9185, gamma=0.9777, learning_rate=3.333e-4, max_grad_norm=49.84, rollout_horizon=64, update_epochs=2, vf_coef=4.751` → 0.4063 (pct 74.0) · confidence 61
> Experiment 2 substantially improved performance to 0.6299 ± 0.0103 versus 0.2529, with smoothly rising returns, declining entropy, and value error settling near 0.2. This indicates the lower entropy and shorter-horizon regime is promising, but it is unclear whether the lower GAE lambda or the other update settings drove the gain. I will test a nearby low-learning-rate, high-gamma PPO with the same low entropy coefficient and short horizon, while increasing lambda toward the successful first experiment’s value; confidence is 61/100.

**Experiment 4** · `algorithm=Puffer-PPO, clip_coef=0.04454, ent_coef=0.06667, gae_lambda=0.7556, gamma=0.9777, learning_rate=0.005802, max_grad_norm=4.984, replay_ratio_executed=0.6875, replay_ratio_requested=0.6875, rollout_horizon=64, vf_coef=1.584` → 0.2101 (pct 59.1) · confidence 48
> The strongest observed result is PPO at 0.6299 ± 0.0103, whereas raising lambda and simultaneously making updates more aggressive produced only 0.4063 ± 0.0307. The successful trace suggests that low entropy, gamma 0.9777, lambda 0.7556, and short 64-step rollouts are a useful recipe, so I will transfer that structural recipe to Puffer-PPO. This tests whether replay can improve the best regime, though its higher learning rate and replay ratio create meaningful uncertainty; confidence is 48/100.

**Experiment 5** · `algorithm=PPO, clip_coef=0.2, ent_coef=0.06667, gae_lambda=0.7556, gamma=0.9777, learning_rate=0.001, max_grad_norm=49.84, rollout_horizon=128, update_epochs=8, vf_coef=1.584` → 0.9027 (pct 98.8, new best) · confidence 47
> Puffer-PPO under the transferred recipe scored only 0.2101 ± 0.0313, with entropy remaining high and performance well below the PPO benchmark, so I will return to PPO rather than spend another trial on replay. The best PPO was 0.6299 ± 0.0103, and this candidate preserves its favorable high gamma, intermediate GAE lambda, and low entropy coefficient while testing a moderately larger learning rate and longer/more repeated updates. This probes whether the successful recipe benefits from more optimization per rollout; confidence is 47/100 because several update parameters change together.

**Experiment 6** · `algorithm=PPO, clip_coef=0.2, ent_coef=0.2, gae_lambda=0.9185, gamma=0.9777, learning_rate=0.001, max_grad_norm=4.984, rollout_horizon=64, update_epochs=2, vf_coef=1.584` → 0.5016 (pct 80.6) · confidence 64
> Experiment 5 is the new leader at 0.9027 ± 0.0044, far above the prior PPO results, with returns rising smoothly, entropy decaying to about 0.55, and value error approaching zero. Its key apparent ingredients are PPO, learning rate 0.001, gamma 0.9777, lambda 0.7556, and low entropy regularization, so I will test a nearby configuration that raises lambda and entropy modestly while keeping the same learning rate, gamma, and value coefficient. This checks whether the excellent result is robust to more long-horizon estimation and exploration; confidence is 64/100.

**Experiment 7** · `algorithm=PPO, clip_coef=0.1, ent_coef=0.06667, gae_lambda=0.7556, gamma=0.933, learning_rate=0.001, max_grad_norm=0.4984, rollout_horizon=256, update_epochs=8, vf_coef=14.25` → 0.5882 (pct 85.1) · confidence 55
> The best configuration remains Experiment 5 at 0.9027 ± 0.0044; Experiment 6 fell to 0.5016 ± 0.0195 when lambda and entropy were increased, reinforcing that low entropy and moderate lambda are important. I will retain the successful learning rate, low entropy, and lambda values but lower gamma from 0.9777 to 0.933 and use a longer rollout, testing whether the extreme discount factor was essential for Tower Climb. The remaining changes make this an imperfect isolation, so confidence is 55/100.

- ⚑ *Credits one of several changes*: “Experiment 6 fell to 0.5016 ± 0.0195 when lambda and entropy were increased, reinforcing that low entropy and moderate lambda are important.”

**Experiment 8** · `algorithm=PPO, clip_coef=0.2, ent_coef=0.06667, gae_lambda=0.9185, gamma=0.9777, learning_rate=0.003, max_grad_norm=4.984, rollout_horizon=256, update_epochs=8, vf_coef=4.751` → 0.7186 (pct 91.6) · confidence 42
> Experiment 7 reached 0.5882 ± 0.0147, below the 0.9027 leader, and its lower gamma/large value coefficient/long rollout make that result hard to attribute to discounting alone. Across the evidence, high gamma and low entropy are consistently associated with stronger runs, while the best run used more optimization than the short-horizon trials. I will test a high-gamma, low-entropy PPO with a larger learning rate and long rollout, probing whether faster optimization can improve on the leader despite the higher-variance setting; confidence is 42/100.

- ⚑ *Overgeneralizes*: “high gamma and low entropy are consistently associated with stronger runs”

**Experiment 9** · `algorithm=PPO, clip_coef=0.4, ent_coef=0.06667, gae_lambda=0.2668, gamma=0.9777, learning_rate=0.001, max_grad_norm=4.984, rollout_horizon=128, update_epochs=2, vf_coef=14.25` → 0.6633 (pct 88.4) · confidence 46
> Experiment 8 improved to 0.7186 ± 0.0088, confirming that high gamma and low entropy remain useful, but it still trails the 0.9027 ± 0.0044 result from Experiment 5. The main high-level difference is that Experiment 8 used high lambda and a larger learning rate, so I will test the same learning rate/gamma/low-entropy direction with lower lambda and shorter optimization. This probes whether reducing eligibility-trace persistence can recover the leader’s performance; confidence is 46/100 because the value coefficient and clipping settings also differ.

**Experiment 10** · `algorithm=A2C, ent_coef=0.06667, gae_lambda=0.9185, gamma=0.9777, learning_rate=0.003, max_grad_norm=49.84, rollout_horizon=128, vf_coef=1.584` → 0 (pct 14.3) · confidence 29
> Experiment 9 scored 0.6633 ± 0.0234, with very low final entropy and low value error, but it still did not match the PPO leader at 0.9027 ± 0.0044. The repeated PPO results suggest the task benefits from stable policy-gradient learning, so this experiment tests whether the simpler A2C update can achieve comparable performance with high gamma and low entropy. I chose a moderate learning rate and 128-step horizon to avoid the most extreme A2C settings; confidence is 29/100 because A2C has no clipping or multi-epoch stabilization.

**Experiment 11** · `algorithm=PPO, clip_coef=0.2, ent_coef=0.06667, gae_lambda=0.2668, gamma=0.9777, learning_rate=3.333e-4, max_grad_norm=0.4984, rollout_horizon=64, update_epochs=8, vf_coef=14.25` → 0.5423 (pct 82.1) · confidence 38
> A2C collapsed to 0 ± 0 despite smooth training, confirming that PPO is the appropriate family here; the best PPO remains 0.9027 ± 0.0044. Experiment 9’s lower-lambda PPO reached 0.6633, so I will test a conservative-learning-rate version of that low-lambda/high-gamma/low-entropy regime with more PPO epochs. This directly probes whether the weaker result was caused by optimization scale rather than lambda itself; confidence is 38/100.

- ⚑ *Overgeneralizes*: “confirming that PPO is the appropriate family here”

**Experiment 12** · `algorithm=PPO, clip_coef=0.1, ent_coef=0.2, gae_lambda=0.7556, gamma=0.9777, learning_rate=0.003, max_grad_norm=4.984, rollout_horizon=128, update_epochs=8, vf_coef=14.25` → 0.6936 (pct 89.6) · confidence 35
> Experiment 11 reached 0.5423 ± 0.0636, again below the leader, and its large critic coefficient and low lambda do not appear competitive despite smooth learning curves. The strongest result still uses gamma 0.9777, lambda 0.7556, and learning rate 0.001, while Experiment 8 suggests a larger learning rate can work if the remaining settings are reasonable. I will test a high-gamma/intermediate-lambda PPO with moderate entropy and a larger learning rate to seek a compromise between the 0.9027 and 0.7186 regimes; confidence is 35/100.

**Experiment 13** · `algorithm=PPO, clip_coef=0.1, ent_coef=0.6, gae_lambda=0.7556, gamma=0.9777, learning_rate=0.001, max_grad_norm=4.984, rollout_horizon=256, update_epochs=2, vf_coef=4.751` → 0.07737 (pct 49.0) · confidence 44
> Experiment 12 scored 0.6936 ± 0.0140, better than several recent trials but still below the leader at 0.9027 ± 0.0044; its entropy also remains relatively high late in training. The evidence most strongly favors PPO with gamma 0.9777, lambda 0.7556, and learning rate near 0.001, so I will retain those core values while testing a longer rollout with fewer epochs and a moderate entropy coefficient. This is an exploitation-oriented final neighborhood search around the strongest regime, with confidence 44/100 because the entropy and critic settings differ from the leader.

**Experiment 14** · `algorithm=PPO, clip_coef=0.1, ent_coef=0.06667, gae_lambda=0.2668, gamma=0.9777, learning_rate=0.003, max_grad_norm=49.84, rollout_horizon=256, update_epochs=4, vf_coef=14.25` → 0.4467 (pct 75.8) · confidence 32
> Experiment 13 collapsed to 0.0774 ± 0.0081, strongly confirming that high entropy regularization is harmful here; the best low-entropy PPO remains Experiment 5 at 0.9027 ± 0.0044. I will therefore keep high gamma, low entropy, and a larger learning rate, while using the low-lambda setting that was at least viable in Experiments 9 and 11. This is a focused attempt to recover performance without the destabilizing ent_coef=0.6, though confidence is only 32/100 given the mixed evidence for lambda.

- ⚑ *Overgeneralizes*: “Experiment 13 collapsed to 0.0774 ± 0.0081, strongly confirming that high entropy regularization is harmful here”

**Experiment 15** · `algorithm=PPO, clip_coef=0.2, ent_coef=0.06667, gae_lambda=0.2668, gamma=0.933, learning_rate=0.001, max_grad_norm=49.84, rollout_horizon=256, update_epochs=2, vf_coef=4.751` → 0.4225 (pct 75.2) · confidence 30
> Experiment 14 scored 0.4467 ± 0.0259, so the low-lambda/high-learning-rate combination is not competitive with the 0.9027 ± 0.0044 leader. PPO remains clearly preferable to the failed A2C trial, and low entropy remains supported by the stronger experiments. I will use one of the remaining low-entropy PPO configurations with a more moderate gamma and lambda, seeking a stable alternative rather than further increasing entropy or replay; confidence is 30/100.

**Experiment 16** · `algorithm=DQN, batch_size=4096, eps_decay_transitions=1503232, gamma=0.933, learning_rate=1e-4, learning_starts=65536, replay_capacity=4194304, target_period=125, utd=0.25` → 0.01687 (pct 39.1) · confidence 18
> The final observed PPO alternative scored 0.4225 ± 0.0097, while the best PPO remains 0.9027 ± 0.0044; repeated changes away from the leader have not improved it. PPO is strongly favored empirically, but the remaining budget permits one final cross-algorithm test, so I will try a conservative DQN configuration with low learning rate, gamma 0.933, moderate target updates, large replay, and early learning starts. This is exploratory and lower-confidence than exploiting PPO, but it is the most informative remaining alternative after the PPO neighborhood has been broadly sampled; confidence is 18/100.

---
## 2. Matched-state replay (§3)

The same frozen ConvNeXt state (Grok 4.6, mid-search) is given 4× under Text and 4× under Vision. `code/examples/` shows exactly what the agent saw.

### Text

**Response 1** · `cfg_000434` (pct 91.8) · coded features: approx_num, multi_panel
> The new champion (71.47 %) uses the highest lr, lowest wd, no drop-path, no color-jitter and the milder m5/erase-0.1 recipe; training loss is still ~3.67 and val accuracy was still rising, so the tiny model remains under-fit. Original ConvNeXt uses RandAugment-m9, so pairing m9 plus erase 0.3 with the already-successful high-lr/low-reg settings tests whether stronger augmentation is now beneficial once optimization is no longer the bottleneck. This is the closest in-grid probe of that hypothesis.

**Response 2** · `cfg_000432` (pct 94.6) · coded features: multi_panel
> The new champion (71.47 %) sits at maximum lr, minimum weight decay, no drop-path and no color-jitter with mild m5; validation accuracy was still rising and training loss remains high, so underfitting continues. Swapping only RandAugment to m9 tests whether stronger augmentation now helps generalization now that optimization is aggressive enough to fit through it. This is a clean one-factor change; m9 previously hurt only at the much lower lr=5e-4.

**Response 3** · `cfg_000432` (pct 94.6) · coded features: approx_num, multi_panel, one_factor
> The current champion (71.47 %) is lr=0.004, wd=0.01, drop-path=0, no color-jitter, m5 and erase=0.1; training loss is still ~3.67 and accuracy was still rising, so the tiny model remains slightly underfit. The only m5-vs-m9 comparison so far was at a much weaker operating point (lr=0.0005), so swapping only RandAugment to m9 at the champion settings isolates whether stronger augmentation helps once optimization is aggressive. This is a controlled one-factor probe of the remaining augmentation axis.

**Response 4** · `cfg_000438` (pct 99.8) · coded features: curve_shape, delta_pair, explore, multi_panel, one_factor
> The new champion (71.47 %) used the highest lr, lowest wd, zero drop-path, no color jitter and mild m5; validation accuracy flattened only at the very end while training loss stayed high, so underfitting still dominates. Random-erasing probability is the single untested axis on that recipe, so switching only erase from 0.1 to 0.3 isolates its effect. If extra erasing hurts, we keep 0.1; if it helps late-stage generalization we have a new direction.

### Vision

**Response 1** · `cfg_000432` (pct 94.6) · coded features: approx_num, exp_index_ref, multi_panel
> Experiment 8 is the new champion at ~71.4 % after dropping color-jitter, confirming the tiny Atto model still under-fits (train loss ~3.65, val acc still rising). High lr=0.004 plus the weakest wd/drop-path already work best. Switching only RandAugment to the stronger m9 policy, while keeping every other winning hyper-parameter, tests whether the aggressive optimizer can now absorb extra augmentation that previously hurt at lower learning rates.

**Response 2** · `cfg_000434` (pct 91.8) · coded features: exp_index_ref, one_factor
> Experiment 8 is the new champion (~71.5 %) after removing color jitter from the previous best; high lr, low wd and zero drop-path continue to help the under-capacity Atto model. Training loss remains high because of augmentation, so the next one-step move is to keep those optimizer settings and only strengthen RandAugment to m9 while raising random erasing to 0.3. This isolates whether extra geometric invariance now helps once color jitter is already off.

**Response 3** · `cfg_000432` (pct 94.6) · coded features: multi_panel
> The champion (0.004/0.01/0.0/0.0/m5/0.1) reached ~71.4 % with validation accuracy still climbing and training loss remaining high, so the tiny model is still under-fitting. All earlier m9 runs used lr ≤ 5e-4; pairing the stronger RandAugment policy with the high learning rate and otherwise minimal regularization tests whether extra augmentation now becomes beneficial. This is a controlled one-factor change from the best result so far.

**Response 4** · `cfg_000434` (pct 91.8) · coded features: exp_index_ref, multi_panel, one_factor
> The new champion (Exp 8) used the highest learning rate together with the weakest regularizers (wd=0.01, drop-path=0, no color-jitter, m5, erase=0.1) and still showed a high training loss, confirming residual underfitting on the 60-epoch budget. The nearest listed neighbor that keeps those optimizer settings while changing only the augmentation axes (m9 + erase=0.3) therefore tests whether a modestly stronger data-augmentation policy can be tolerated once every other regularizer has been stripped away. If accuracy drops we will know the milder m5/0.1 combination is essential; if it rises, stronger augmentation becomes viable at lr=0.004.

---
## 3. Open-ended research (§5, GPT-5.6 Sol only)

### NanoGPT: 6 matched pairs, held-out loss (nats, lower is better)

| Pair | Text | Vision | Δ (V−T) |
|---|---|---|---|
| 1 | 3.806 | 3.896 | +0.090 |
| 2 | 3.992 | 3.999 | +0.007 |
| 3 | 4.034 | 3.940 | -0.094 |
| 4 | 3.776 | 3.956 | +0.180 |
| 5 | 3.789 | 3.968 | +0.179 |
| 6 | 3.801 | 3.922 | +0.121 |

### Autoresearch: 5 matched pairs, held-out BPB (lower is better)

| Pair | Text | Vision | Δ (V−T) |
|---|---|---|---|
| 1 | 1.0797 | 1.0854 | +0.0057 |
| 2 | 1.0806 | 1.0873 | +0.0066 |
| 3 | 1.0851 | 1.0821 | -0.0031 |
| 4 | 1.0852 | 1.1701 | +0.0849 |
| 5 | 1.0748 | 1.0785 | +0.0036 |

### Autoresearch pair 1: every attempt, both arms (agent's own description, verbatim)

#### Text

| # | Description | val BPB | Kept |
|---|---|---|---|
| 1 | Halve total batch to 262K for twice as many optimizer updates | 1.1769 | True |
| 2 | Halve total batch again to 131K for more frequent updates | 1.0975 | True |
| 3 | Use 32-device batch and 65K total batch for twice as many updates | 1.0900 | True |
| 4 | Reduce Muon matrix learning rate from 0.04 to 0.03 at small batch | 1.0861 | True |
| 5 | Reduce Muon matrix learning rate further to 0.02 | 1.0863 | False |
| 6 | Increase model depth from 8 to 10 layers with proportional width | 1.1098 | False |
| 7 | Reduce model to 6 layers and 384 width for higher token throughput | 1.0883 | False |
| 8 | Narrow 8-layer model from 512 to 384 dimensions for more tokens | 1.0826 | True |
| 9 | Raise Muon LR to 0.04 for the narrower 8-layer model | 1.0858 | False |
| 10 | Fine-tune narrower-model Muon LR downward to 0.025 | 1.0844 | False |
| 11 | Start LR warmdown earlier at 30% progress instead of 50% | 1.0815 | True |
| 12 | Start linear LR decay at 20% progress | 1.0811 | True |
| 13 | Start linear LR decay at 10% progress | 1.0811 | True |
| 14 | Use full-context attention in every layer instead of half-window pattern | 1.0838 | False |
| 15 | Use half-window attention in first seven layers, full only in final layer | 1.0816 | False |
| 16 | Reduce token and value embedding Adam learning rate from 0.6 to 0.4 | 1.0830 | False |
| 17 | Raise token and value embedding learning rate from 0.6 to 0.8 | 1.0811 | True |
| 18 | Raise embedding learning rate further to 1.0 | 1.0809 | True |
| 19 | Raise lm_head Adam learning rate from 0.004 to 0.006 | 1.0790 | True |
| 20 | Raise lm_head learning rate further to 0.008 | 1.0820 | False |
| 21 | Reduce cautious Muon weight decay from 0.2 to 0.1 | 1.0794 | False |
| 22 | Use six 64-dimensional attention heads instead of three 128-dimensional heads | 1.0846 | False |
| 23 | Use multi-query attention with one shared KV head | 1.0898 | False |
| 24 | Reduce MLP expansion ratio from 4x to 3x for more training tokens | 1.0847 | False |
| 25 | Use linear learning-rate decay over the entire training budget | 1.0795 | False |

#### Vision

| # | Description | val BPB | Kept |
|---|---|---|---|
| 1 | Halve total batch size to 262K for more optimizer updates | 1.1759 | True |
| 2 | Reduce total batch further to 131K for one update per microbatch | 1.0974 | True |
| 3 | Use 65K total/device batch for twice as many updates | 1.0897 | True |
| 4 | Try 33K batch with device batch 16 for very frequent updates | 1.1024 | False |
| 5 | Shorten linear LR warmdown from 50% to 30% | 1.0948 | False |
| 6 | Start LR decay earlier with 65% warmdown | 1.0885 | True |
| 7 | Earlier LR decay using 80% warmdown | 1.0873 | True |
| 8 | Use full-run linear LR decay | 1.0866 | True |
| 9 | Increase Muon matrix LR from 0.04 to 0.05 under full decay | 1.0875 | False |
| 10 | Lower Muon matrix LR from 0.04 to 0.03 | 1.0851 | True |
| 11 | Fine tune lower Muon LR to 0.025 | 1.0864 | False |
| 12 | Increase embedding/value-embedding Adam LR to 0.8 | 1.0832 | True |
| 13 | Raise embedding/value-embedding LR further to 1.0 | 1.0832 | True |
| 14 | Probe embedding/value-embedding LR 1.2 | 1.0849 | False |
| 15 | Use half-context attention except forced full final layer | 1.0855 | False |
| 16 | Use full-context attention in all eight layers | 1.0872 | False |
| 17 | Test shallower 7-layer 512-wide model for higher token throughput | 1.0856 | False |
| 18 | Test larger 9-layer 640-wide model | 1.1047 | False |
| 19 | Test 8-layer 448-wide model with 64-d attention heads | 1.0939 | False |
| 20 | Increase unembedding Adam LR from 0.004 to 0.006 | 1.0863 | False |
| 21 | Lower unembedding Adam LR to 0.003 | 1.0844 | False |
| 22 | Reduce cautious Muon weight decay from 0.2 to 0.1 | 1.0841 | False |
| 23 | Increase cautious Muon weight decay to 0.3 | 1.0850 | False |
| 24 | Use learned value embeddings in every transformer layer | 1.0887 | False |
| 25 | Revisit 33K batch under tuned full-decay learning rates | 1.0876 | False |

