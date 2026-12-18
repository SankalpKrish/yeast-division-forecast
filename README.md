# Yeast division forecast

The current experiment uses DetecDiv brightfield footage to forecast the next annotated generation boundary for a tracked budding yeast cell. It compares frozen VideoMAE on ordered, shuffled, and repeated-last-frame clips with a size-and-growth baseline. Each model uses a logistic regression head.

[Day 10 report](final_report.md) · [Held-out footage replay](results/final-day/demo.html)

## Run the presentation and live forecast

The 13-slide presentation includes microscope footage, a live forecast on slide 11 and a separate presenter window. The included model files and sample cells let you run it locally without downloading the training archives.

Clone the repository into a folder called `yeast_video` so the research commands below also work. From its parent folder, run the following in a terminal with Python 3.14.

```bash
git clone https://github.com/SankalpKrish/yeast-division-forecast.git yeast_video
cd yeast_video
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python present.py
```

Open [the slides](http://127.0.0.1:8765/) or [the demo](http://127.0.0.1:8765/#11). Use arrow keys to move between slides, N for notes and F for full screen. Press Ctrl+C in the terminal to stop the server. The older replay linked above uses saved scores.

The demo loads a Python pickle containing sample data and fitted classifiers. Only load trusted copies. To rebuild it, run `python prepare_talk.py` from this folder with the Swain archive at `../tmp/detecdiv/swain_timeseries.zip`.

### Data credit

Microscopy frames and annotations in the presentation are derived from the Swain Lab footage in [Aspert, Hentsch and Charvin’s DetecDiv archive](https://doi.org/10.5281/zenodo.7018296), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images have been cropped and resized. The segmentation overlays and forecasts are model outputs. See the [original paper](https://doi.org/10.7554/eLife.79519) for acquisition details.

Run the research commands below from the parent of `yeast_video`. Some experiments require additional packages and the original datasets.

## Days 1–2. Dataset and forecast

DetecDiv provides 250 annotated mother-cell tracks. Its paper reports a five-minute brightfield cadence. Eight frames span 35 minutes of history, and a 15-minute forecast covers the next three frames. The target is the transition from large-budded to unbudded or small-budded that the authors use to identify a new generation. The loader matches each annotated state to its image frame and uses the first continuously observed lifespan. A window has to contain all eight input frames and three follow-up frames while the mother cell is observable. A transition on the decision frame is outside the forecast horizon.

The published 50-track test position is held out. The development position with the most tracks supplies validation, with position ID breaking ties. The other development positions supply training. The Swain lab companion archive was set aside for an independent test. Its 2.5-minute acquisition cadence requires matching the input history and forecast horizon in minutes when testing across labs.

| Split | Imaging positions | Tracks with eligible clips | Sampled clips | Distinct forecast events |
| --- | ---: | ---: | ---: | ---: |
| Train | 5 | 149 | 1,788 | 229 |
| Validation | 1 | 50 | 600 | 70 |
| Test | 1 | 50 | 600 | 84 |

One training track had insufficient continuous observation for a complete window. The [data audit](results/detecdiv/data_audit.json) records track counts, frame counts, eligible windows, and sampled events by imaging position.

[DetecDiv dataset](https://zenodo.org/records/6078462) · [Event definition and imaging methods](https://elifesciences.org/articles/79519) · [Swain lab archive](https://zenodo.org/records/7018296)

## Days 3–4. Run the comparisons

Use a Python environment with NumPy, SciPy, Pillow, scikit-learn, PyTorch, and Transformers. Download `lifespanAnnotation.zip` from the DetecDiv record. The script checks its published MD5 before opening it.

```bash
python yeast_video/detecdiv.py --archive /path/to/lifespanAnnotation.zip
```

The script draws up to 12 windows uniformly without replacement per track. All comparisons use the same windows and the middle brightfield focal plane. The size-and-growth baseline uses the area and radial spread of the image outline near the trap center and their changes across the input window. These are image-derived proxies for size and growth. The annotations supply the targets and observation boundaries.

| Input | Validation average precision | Test average precision |
| --- | ---: | ---: |
| Ordered video | 0.240 | 0.326 |
| Shuffled video | 0.269 | 0.360 |
| Last frame repeated | 0.202 | 0.292 |
| Size and growth | 0.113 | 0.111 |
| Constant score | 0.118 | 0.142 |

The completed local CPU run evaluated 2,988 windows. Both versions with multiple images scored above the last-frame control on the held-out position. The shuffled version scored highest, so whether chronological order improves forecasting remains open. The test windows span 84 distinct events in a single imaging position. The [metrics](results/detecdiv/metrics.json) and [predictions](results/detecdiv/predictions.csv) record the result.

[VideoMAE checkpoint](https://huggingface.co/MCG-NJU/videomae-base)

## Days 5–6. Masked video adaptation

```bash
python yeast_video/adapt.py --archive /path/to/lifespanAnnotation.zip
```

The adaptation updates the last VideoMAE encoder block, about 8.2% of the encoder parameters. The pretrained decoder reconstructs masked patches during training. The run masks the same 44 of 49 spatial patches in every two-frame block and visits 768 training-position clips once. The job took 121 seconds on the local CPU. On 64 validation clips with fixed masks, reconstruction MSE fell from 1.017 to 0.929.

The forecast stage reloads the [adapted encoder block](results/detecdiv-adapted/encoder_last_block.safetensors) into the original base encoder and fits the same logistic regression on the day 3–4 windows. The comparison pairs forecasts by imaging position, cell, and decision frame. Its uncertainty intervals resample cells within each evaluation position. The Swain lab recordings remained reserved throughout adaptation. [Training settings and reconstruction results](results/detecdiv-adapted/training.json)

| VideoMAE input | Validation average precision | Test average precision |
| --- | ---: | ---: |
| Frozen, ordered | 0.240 | 0.326 |
| Adapted, ordered | 0.234 | 0.323 |
| Frozen, shuffled | 0.269 | 0.360 |

The adaptation improved reconstruction by 8.6%. Forecast AP was essentially unchanged against the matching frozen ordered model. The paired test change was −0.003 AP, with a 95% track-bootstrap interval from −0.013 to +0.011. The 2,988-clip encoding pass took about ten minutes, compared with two minutes for masked training. Keep the frozen model as the benchmark and reserve the AWS budget. This run covers one adapted block, one seed, and one test position. [Verified comparison](results/detecdiv-adapted/metrics.json) · [Paired prediction windows](results/detecdiv-adapted/predictions.csv)

## Forecast accuracy and bias audit

The audit independently reconstructs the outcome of each validation and test window from the original annotations. It selects each model's alert cutoff on validation with a false-alarm limit of 10% of no-event windows. The Swain test uses the frozen shuffled-video model, which ranked highest on DetecDiv validation, and carries over its cutoff. Swain inputs use every second image to match DetecDiv's 35-minute history. Both datasets use a 15-minute forecast. Each cell contributes up to 12 sampled windows.

The local subgroup checks use the held-out view's median number of prior annotated events as a proxy for recorded cell age and its median edge sharpness to group images. The uncertainty intervals resample cells within the view. A lead time is measured from the earliest correctly alerted sampled window for each event. These measurements cover sampled windows and annotations. A continuous microscope run would be needed to measure alarms per cell-hour.

The shuffled model warned about 45 of 84 sampled DetecDiv events. It gave 45 correct alerts and 112 false alarms. The false-alarm rate rose from 9.8% on validation to 21.7% on the held-out view. On that view, the rate was 29.4% before 16 prior annotated events and 15.7% afterward. Validation showed the same direction (14.3% and 6.0%). The held-out age gap was 13.7 percentage points, with a 95% cell-bootstrap interval from 6.2 to 21.5 points. The sharpness gap was inconclusive for the shuffled model.

On Swain footage, the same cutoff warned about 2 of 161 sampled events. Only 3 of 13 alerts were right. The ranking score was 0.195 versus 0.175 for a constant score, with a 95% cell-bootstrap interval for the difference of −0.006 to +0.061. In a separate check rotating the six DetecDiv development views, mean average precision fell from 0.801 on training windows to 0.264 on unseen views. That gap is consistent with overfitting and may also reflect differences between views.

```bash
python yeast_video/audit.py --archive /path/to/lifespanAnnotation.zip
python yeast_video/audit_transfer.py --swain-archive /path/to/swain_div_1.zip \
    --detecdiv-archive /path/to/lifespanAnnotation.zip
```

[Interactive results](results/forecast-audit/forecast-accuracy.html) · [DetecDiv audit](results/forecast-audit/local.json) · [Swain audit](results/forecast-audit/transfer.json) · [Swain source data](https://zenodo.org/records/7018296)

## Model refinement

The regularized VideoMAE experiment combines 32 principal components of the frozen video features with measurements of image appearance and motion. It discourages score shifts associated with recorded age among no-event windows in the same training view. The average training-to-held-out ranking gap across six development folds fell from 0.537 to 0.084, and the mean absolute age gap at the matched false-alarm budget fell from 4.8 to 3.6 percentage points. That model caught fewer events on the original DetecDiv test view at the same budget, so it remains a comparison.

The bud-stage model uses the eight input images to learn visible bud stages alongside the 15-minute forecast. It trains on 8,465 windows from 177 cells across the original and supplementary 60× imaging setups. Recorded age is used to discourage unequal false alarms during training. The saved model scores images alone. Two full 60× microscope views with 17 cells were frozen out of training and validation.

At a matched 10% false-alarm rate, the bud-stage model caught 35 of 84 DetecDiv events versus 33 for the original model. The age gap was 5.1 percentage points versus 8.2. The paired age-gap estimate at the validation cutoff still has uncertainty. On the fresh 60× views, the bud-stage model caught 8 of 25 events versus 2, and average precision rose from 0.135 to 0.266. On Swain, matched-budget detection was nearly unchanged. These comparisons cover sampled windows.

Applying the DetecDiv validation cutoff directly to Swain produced 37.4% false alarms with the bud-stage model. A replay setting a 10% alert budget from unlabeled windows in the other two Swain views lowered the false-alarm rate to 9.8% and caught 24 of 161 sampled events. Using the same reference procedure, the original model gave 12.0% false alarms and also caught 24 events. The reference procedure sets the fraction of alerts in the reference footage. The measured false-alarm rate uses the held-out annotations.

```bash
python yeast_video/refine.py select
python yeast_video/refine.py evaluate
python yeast_video/phase_forecast.py prepare --archive-60x /path/to/div_n60b_1.zip
python yeast_video/phase_forecast.py train
python yeast_video/phase_forecast.py evaluate
python yeast_video/phase_forecast.py predict --clips clips.npy --predictions predictions.csv
```

The prediction command takes raw grayscale `uint8` clips of shape `(N, 8, height, width)`, ordered from oldest to newest and spaced five minutes apart. Supply `--calibration-clips reference.npy` to set the alert cutoff from unlabeled clips from the same microscope setup.

[Interactive comparison](results/refinement/model-comparison.html) · [Bud-stage checkpoint](results/refinement/phase_model.pt) · [Bud-stage results](results/refinement/phase_evaluation.json) · [Regularized model results](results/refinement/evaluation.json) · [60× source data](https://zenodo.org/records/7018296)

## Swain adaptation

Each fold holds out one of the three Swain microscope views. The model fine-tunes on labeled cells from the other two views. A separate set of cells from those views supplies unlabeled scores for choosing an alert cutoff. The comparison uses all 14,704 eligible windows from 86 tracks and keeps the same 35 minutes of history and 15-minute forecast.

Fine-tuning on individual windows increased mean held-out average precision from 0.190 to 0.239, with nearly identical scores at five-minute sampling and Swain's native 2.5-minute cadence. At a matched 10% false-alarm rate it caught 177 of 478 distinct events at five-minute sampling, versus 172 for the frozen model. Event-level training pools the preceding windows for each annotated event and compares them with no-event windows from the same cell. It caught 215 events at the same false-alarm rate and improved the count in all three views. The paired cell-bootstrap interval for the gain was 3.1 to 15.1 percentage points. Median warning was 10 minutes, versus 11.25 with the frozen model.

Using only the separate unlabeled reference clips to set cutoffs, event-level training warned about 201 of 478 events with 9.2% false alarms. The frozen model warned about 156 events with 9.1% false alarms. These are exploratory results from the three available Swain views. A newly recorded Swain view can test whether the gain carries over.

~~~bash
python yeast_video/swain_transfer.py --archive /path/to/swain_div_1.zip
~~~

[Interactive comparison](results/swain-transfer/comparison.html) · [Swain adaptation results](results/swain-transfer/metrics.json) · [Forecasts for every eligible window](results/swain-transfer/predictions.csv) · [Swain source archive](https://zenodo.org/records/7018296)

## Causal sequence model for Swain

The sequence model reads all three recorded image channels. It measures how the image changes within a cell and uses a causal temporal network, with visible phase and recent events as auxiliary training targets. It still forecasts events within the next 15 minutes. A perturbation test confirmed that changing future frames leaves earlier scores unchanged.

In three whole-view holdouts, the released early-stopped configuration warned about 317 of 478 events at a matched 10% false-alarm rate, compared with 215 for the previous event model. Alert precision rose from 25.7% to 47.8% and median warning from 10 to 12.5 minutes. Unseen-view average precision rose from 0.225 to 0.441. Early stopping selected epochs 18, 18, and 20 from separate reference cells, reducing the training-to-unseen average-precision gap from 0.052 to 0.045 relative to the fixed-epoch sequence model. The ensemble reached 321 events at the matched rate and had a larger generalization gap of 0.056.

Choosing the cutoff using separate annotated reference cells warned about 328 events at a measured 10.7% false-alarm rate. Using unlabeled reference clips instead warned about 236 events at 5.5% false alarms. A 60% precision target on reference cells yielded 49.6% precision on the held-out views. The evaluation covers all eligible windows. Repeated alerts count separately for window-level precision and once per event for coverage. The frozen checkpoint was fitted on available Swain training cells from all three views. The cross-view results apply to the training procedure. Its next confirmation requires a new recording.

~~~bash
python yeast_video/swain_sequence.py
python yeast_video/swain_sequence.py --stronger-regularization --output yeast_video/results/swain-sequence-regularized
python yeast_video/swain_sequence.py --early-stop --output yeast_video/results/swain-sequence-early
python yeast_video/swain_release.py compare
python yeast_video/swain_release.py freeze --variant early_stop
python yeast_video/swain_release.py predict --track cell.npy --predictions forecast.csv
~~~

The `predict` step consumes a chronological `uint8` NPY array of shape `(time, height, width, 3)` sampled every 2.5 minutes. It starts issuing scores after 35 minutes of history. Its default cutoff uses annotated reference cells. Use `--cutoff reference` for the cutoff chosen from unlabeled reference scores.

[Frozen Swain checkpoint](results/swain-release/swain_model.pt) · [Interactive comparison](results/swain-release/comparison.html) · [Evaluation metrics](results/swain-release/metrics.json) · [Cross-view predictions](results/swain-release/predictions.csv)

## Days 9–10. Final report and demo

The strongest tested Swain model combines the causal time-to-division score with bud-shape and growth estimates. With thresholds set on separate annotated reference cells, it warned about 358 of 478 divisions across three held-out views at a 10.0% false-alarm rate. The offline replay shows a correct warning 10 minutes before division and a missed division from held-out view `raw_pos002_2`.

[Final results and reproduction commands](final_report.md) · [Playable replay](results/final-day/demo.html)

## Original Cell-ACDC pilot on Kaggle

With the Kaggle CLI authenticated, run these commands from the project root. Use your Kaggle username in place of `OWNER`.

```bash
python3 yeast_video/submit.py OWNER
kaggle kernels status OWNER/yeast-division-forecast-poc
kaggle kernels logs OWNER/yeast-division-forecast-poc
kaggle kernels output OWNER/yeast-division-forecast-poc -p yeast_video/results
```

The launcher submits a private CPU job with Internet access and a 45-minute runtime limit. To request a T4, pass `--accelerator NvidiaTeslaT4`. The job downloads the official ZIP and checks its published checksum before loading clips. If Zenodo blocks the hosted download, attach a Kaggle dataset containing the original `test_data_budding_yeast.zip` with `--dataset OWNER/DATASET`.

The outputs are `metrics.json` with split coverage, average precision, and the positive fraction, and `predictions.csv` with validation and test predictions. Inspect the per-movie scores and number of positive clips alongside pooled AP. Windows from one movie share information, so the effective sample size is much smaller than the row count.

## Original Cell-ACDC pilot results

The CPU run processed 784 clips. The held-out group contributed 224 clips, including 18 positive windows covering 13 distinct divisions. Average precision on that group was 0.092 for ordered VideoMAE, 0.114 for shuffled VideoMAE, 0.159 for the last-frame control, and 0.103 for morphology. The positive fraction was 0.080. These results support keeping the next run on free compute and testing temporal adaptation on additional recordings before spending the AWS budget.

The checked outputs are [metrics.json](results/metrics.json) and [predictions.csv](results/predictions.csv). The [private Kaggle script](https://www.kaggle.com/code/sankalpkrish/yeast-division-forecast-poc) uses the same experiment.

## Run the original Cell-ACDC pilot locally

Use a Python environment with PyTorch, Transformers, NumPy, Pillow, and scikit-learn. To run the morphology baseline alone, NumPy and scikit-learn suffice.

```bash
python yeast_video/forecast.py --morphology-only --output yeast_video/baseline
python yeast_video/forecast.py --archive /path/to/test_data_budding_yeast.zip --output yeast_video/results
```

The encoder uses eight frames resized to 112 × 112 and the original VideoMAE Base weights. The pilot establishes the forecast and controls. The subsequent experiment would continue masked-video training on the training recordings, then repeat the same frozen-head comparison against the original checkpoint on a larger independent holdout.

## AWS fallback under ₹3,000

Run the pilot and short follow-ups on Kaggle. If you need a paid run, reuse the script on one On-Demand EC2 `g4dn.xlarge` in Mumbai with a 100 GB gp3 volume. The T4 has 16 GiB of GPU memory. The L4 on `g6.xlarge` has 24 GB and is worth a short benchmark if the run is limited by GPU time or memory.

The December 11 public price check puts eight running hours at about ₹874 on the T4 and ₹1,225 on the L4 under the storage, address, exchange-rate and tax assumptions below. With the same storage, the L4 needs about 1.66 times the measured throughput to match the T4's runtime cost for the same work. A paid GPU would shorten iteration time. The adaptation result gives no evidence that this project needs more GPU memory or that a larger run would improve forecasting.

| Mumbai option | USD per GPU-hour | 24 hours, estimated INR incl. GST |
| --- | ---: | ---: |
| EC2 `g4dn.xlarge` (T4) | 0.5790 | 1,932 |
| SageMaker Training `ml.g4dn.xlarge` (T4) | 0.8110 | 2,241 |
| EC2 `g6.xlarge` (L4) | 0.9664 | 2,985 |
| SageMaker Training `ml.g6.xlarge` (L4) | 1.3530 | 3,714 |

The Dec 8, 2026 estimate uses public On-Demand rates, ₹96/USD as a budgeting assumption, and 18% GST. EC2 includes 100 GB gp3 for ten days and one billed IPv4 address during instance runtime. SageMaker has an allowance for 5 GB S3 storage, requests, and up to 50 GB of training storage where separately billed. The instance has local storage on the SageMaker G4dn option. Account discounts and other AWS workload charges can change your bill.

Allow up to 32 total running hours on EC2 T4 (about ₹2,461) or 18 hours on L4 (about ₹2,325). Count setup and idle running time. Stop the VM between jobs and remove the volume after copying results. Treat billing alerts as notifications because AWS refreshes them periodically.

For a later run that can resume from a checkpoint, EC2 L4 Spot is another option. The December 8 Mumbai sample was $0.4220–$0.4781/hour across the zones offering it. At the upper sampled rate, 24 hours would be about ₹1,658 with the same storage and tax assumptions. Spot prices and capacity change. [EC2 Spot pricing and interruptions](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances.html)

Kaggle uses the public download and kernel output storage. EC2 can download directly to EBS and copy results back to your machine. S3 is optional for EC2 checkpoints and required for the standard SageMaker training job's managed output. Its usual input channel also uses S3. SageMaker provides per-job runtime limits and managed cleanup. For this single script, EC2 keeps the setup simpler and gives the lowest quoted T4 rate. A hosted inference endpoint adds no value to the offline demo.

[EC2 Mumbai prices](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/ap-south-1/index.csv) · [SageMaker Mumbai prices](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/ap-south-1/index.csv) · [SageMaker output storage](https://docs.aws.amazon.com/sagemaker/latest/dg/model-train-storage.html) · [AWS Budgets update cadence](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html)
