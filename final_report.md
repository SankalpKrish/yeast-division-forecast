# Forecasting yeast cell division

Can microscope video warn of a budding yeast division in the next 15 minutes? On the held-out DetecDiv view, the frozen VideoMAE scored higher with multiple images than with one repeated image. The shuffled input scored highest, and the confidence intervals leave the benefit of chronological order open. On three Swain views, the strongest tested model combined an image sequence with estimates of bud growth. It warned about **358 of 478 divisions** at a **10.0% false-alarm rate** using cutoffs set on separate annotated cells. Its median warning for detected divisions was **12.5 minutes**.

## What the model forecasts

An annotated generation boundary is the transition from a large-budded cell to an unbudded or small-budded cell. A forecast is positive if the boundary falls after the current frame and within the next 15 minutes. Recording cadence limits the time resolution to five minutes for DetecDiv and 2.5 minutes for Swain. DetecDiv clips contain eight frames spanning 35 minutes. The Swain sequence begins issuing scores after 35 minutes and uses causal image history. Models score images, and the annotations supply the training targets and evaluation outcomes.

The DetecDiv comparison reserves a full imaging position for validation and uses the published test position. For Swain, each of three folds holds out a full view. Training and reference cells come from the other two views. The reference cells supply the fusion weights and alert cutoffs. Swain evaluation covers 14,704 eligible forecast windows across 86 cells and 478 distinct divisions. [DetecDiv methods](https://elifesciences.org/articles/79519) · [Swain dataset](https://zenodo.org/records/7018296) · [Swain split code](swain_transfer.py)

## Does video help?

| DetecDiv input | Held-out average precision |
| --- | ---: |
| Constant score | 0.142 |
| Image size and growth | 0.111 |
| Frozen VideoMAE, repeated last frame | 0.292 |
| Frozen VideoMAE, ordered video | 0.326 |
| Frozen VideoMAE, shuffled video | 0.360 |
| Masked-reconstruction adaptation, ordered video | 0.323 |

The held-out position contributes 600 sampled windows from 50 cells. Shuffled video gained 0.068 average precision (AP) over the repeated last frame, with a 95% cell-bootstrap interval of −0.041 to +0.174. Against ordered video the gain was 0.034, with an interval of −0.057 to +0.125. Masked adaptation reduced reconstruction error by 8.6%, while forecast AP changed by −0.003 versus the frozen ordered model (95% interval −0.013 to +0.011). [Baseline results](results/detecdiv/metrics.json) · [Paired audit](results/forecast-audit/local.json) · [Adaptation results](results/detecdiv-adapted/metrics.json)

Across microscopes, the frozen shuffled model with its DetecDiv cutoff warned about 2 of 161 sampled Swain divisions. Its AP was 0.195 against a positive-window fraction of 0.175. This transfer check led to models trained on Swain footage. [Transfer audit](results/forecast-audit/transfer.json)

## Results on held-out Swain views

| Model | Mean AP across views | Divisions warned at matched 10% false alarms | Alert precision | Median warning |
| --- | ---: | ---: | ---: | ---: |
| Event-trained bud-stage baseline | 0.225 | 215/478 | 25.7% | 10 min |
| Early-stopped causal sequence | 0.441 | 317/478 | 47.8% | 12.5 min |
| Causal sequence with time-to-division head | 0.463 | 339/478 | 49.8% | 12.5 min |
| Bud-shape and growth features | 0.442 | 325/478 | 47.3% | 12.5 min |
| Time-to-division model plus bud-shape and growth features | **0.517** | **363/478** | **53.1%** | **12.5 min** |

The matched comparison uses held-out labels to set each model’s cutoff at the same false-alarm rate. The combined model gained 5.0 percentage points of division coverage over the time-to-division model in that comparison (95% paired cell-bootstrap interval +1.3 to +8.7 points). The combined model also improved AP in all three views, from 0.455 to 0.485, 0.411 to 0.475, and 0.525 to 0.591. [Event-trained baseline](results/swain-transfer/metrics.json) · [Sequence results](results/swain-release/metrics.json) · [Combined model results](results/swain-shape-hazard/metrics.json)

With cutoffs chosen before scoring each held-out view, the combined model warned about 358 of 478 divisions at 10.0% false alarms and 52.9% alert precision. The time-to-division model warned about 356 at 11.0% false alarms and 48.2% alert precision. With the cutoff chosen from unlabeled reference scores, the combined model warned about 263 divisions at 4.4% false alarms. A false-alarm rate is the fraction of no-division windows that triggered an alert. Each alert counts toward window precision, while each division counts once toward division coverage. Warning time uses the first correct alert for each detected division. [Combined model results](results/swain-shape-hazard/metrics.json)

These improvements are exploratory because model variants were compared on the same three Swain views. The final fusion still needs a fresh recording for confirmation. In a supplementary 60× microscope check, the time-to-division model without fusion had AP of 0.187 against a positive-window fraction of 0.154 and warned about 66 of 211 divisions at a retrospective 10% false-alarm rate. [60× check](results/swain-external-60x/metrics.json)

## Day 10 demo

Open the [standalone replay](results/final-day/demo.html) in a browser and select either clip. Both examples come from held-out view `raw_pos002_2` and use the same reference cutoff of 0.399. The model for that view used the other two views for training and calibration.

- **Correct warning, cell 38.** At frame 50 the combined model scored 0.482 and issued its first correct alert, 10 minutes before the annotated division at frame 54.
- **Missed division, cell 14.** The combined model stayed below cutoff in all six forecast windows before frame 178. Its score first crossed the cutoff at the annotated division, too late to warn.

## Reproduce the final comparison

From the project root, use a Python environment with NumPy, SciPy, Pillow, scikit-learn, and PyTorch. Use `swain_div_1.zip` from the archive linked above. The commands use the saved Swain fold checkpoints and bud-shape checkpoint. The Day 10 CPU rerun reproduced the saved metrics and row-level forecasts byte for byte.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python yeast_video/swain_shape.py evaluate \
    --archive /path/to/swain_div_1.zip --hazard --extended \
    --checkpoints yeast_video/results/swain-hazard \
    --shape-checkpoint yeast_video/results/swain-shape/shape_model.pt \
    --output /tmp/yeast-day10-reproduction

python yeast_video/build_demo.py --archive /path/to/swain_div_1.zip
```

[Combined-model code](swain_shape.py) · [Time-to-division model](swain_hazard.py) · [Saved held-out scores](results/swain-shape-hazard/predictions.csv) · [Replay builder](build_demo.py)
