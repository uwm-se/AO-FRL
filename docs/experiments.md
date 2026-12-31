# Comparing an AO-FRL run with the paper

[Overview](../README.md) · [Paper](https://doi.org/10.1109/COMPSAC69091.2026.00016) · [Table II](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf#page=7) · [Published numbers](table-ii.csv)

## Reading the results

A round limit, the round of the highest score and the last round executed can all differ. For example, 8 is the best accuracy round for AO-FRL at σ = 0.02. The 1,694 MB entry in Table II is communication at convergence. It cannot be assigned to round 8 without the per-round log.

| Source | Budget | FedAvg | FedProx (μ = 1.0) | FedAdam |
|:---|---:|---:|---:|---:|
| [Previous README](https://github.com/uwm-se/AO-FRL/blob/b5e583b5243be81f55a51957ffa8bde4163ec118/README.md) | 60 rounds | 56.60% at 60 | 54.98% at 60 | 61.19% at 60 |
| Paper, Table II | Up to 80 rounds | 59.09% at 80 | 57.99% at 80 | 65.85% at 80 |

The reference rows come from separate documents. Whether the 60-round figures came from the same training trajectories would require the original logs. Use one source consistently when quoting differences. The published gap between AO-FRL at σ = 0.02 and FedAvg is 7.57 percentage points at their respective best checkpoints. Equal-round or equal-byte comparisons require additional measurements.

## Compare Table II entries

The [comparison script](../examples/table_ii.py) reads [Table II as CSV](table-ii.csv). It uses Python 3.8+ and the standard library. Run it from the repository root. No environment setup, downloads or training are needed for these commands.

```bash
python3 examples/table_ii.py
python3 examples/table_ii.py --baseline FedAvg
python3 examples/table_ii.py --sigma 0.05 --baseline FedAdam
python3 examples/table_ii.py --check
```

Choose `--sigma` from `0`, `0.005`, `0.02` or `0.05`. The reference can be `FedAdam`, `FedAvg`, `FedProx` (μ = 1.0) or `Centralized`. The script subtracts the reference peak from the selected AO-FRL peak. A negative result means the selected AO-FRL score was lower. For example, at σ = 0.05 the accuracy gap against FedAdam is −2.64 percentage points.

Each metric has its own peak round. Report the setting, reference, metric and rounds when quoting a difference. The published summary alone cannot establish statistical significance, wall-clock speedup or performance at the same byte budget.

The `--check` command regenerates the [figure](assets/table-ii.svg) in memory and compares it to the committed SVG. This checks the figure against the CSV. To check the transcription itself, compare the CSV to [Table II in the paper](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf#page=7). The value 66.127% for σ = 0.005 preserves the published precision.

To export a new copy of the figure, write the SVG to a fresh file.

```bash
python3 examples/table_ii.py --svg > table-ii-copy.svg
```

## Setup

From the repository root, use a dedicated Python environment with compatible PyTorch and torchvision builds. The following commands list the main dependencies. They do not pin the original environment.

```bash
python -m pip install torch torchvision scikit-learn matplotlib numpy
python run_experiment.py --help
```

The driver downloads the dataset under `data/` and may fetch ImageNet weights. A frozen ResNet-18 produces 512-dimensional normalized embeddings. The server trains an MLP head (512 → 256 → 100 for CIFAR-100) with LayerNorm, ReLU and dropout. The simulation caches embeddings in one process. The paper reports an NVIDIA L4 with 24 GB of memory.

## Choose a run

**Full comparison.** Start in a clean working copy. The launcher reuses paths under `results/full_compare/` and can overwrite earlier outputs.

```bash
bash run_full_comparison.sh
```

[The launcher](../run_full_comparison.sh) runs the centralized reference and three federated baselines, then AO-FRL at σ = 0, 0.005, 0.02 and 0.05. It selects the frozen ImageNet encoder and skips decoder evaluation via missing checkpoint paths. It sets a cap of 80 rounds, 10 local epochs for the federated baselines, FedProx μ = 1.0, 50 centralized epochs and patience 10. Early stopping can shorten a run. The centralized loop maps epochs to the round axis.

**One AO-FRL setting.** This example uses the medium-noise configuration in a fresh output directory. Run it separately from the full launcher.

```bash
python run_experiment.py --dataset cifar100 --methods ao-frl \
  --rounds 80 --n_clients 20 --alpha 0.3 --seed 42 \
  --sigma 0.02 --per_class_target 500 --early_stop_patience 10 \
  --encoder_weights /nonexistent_e --decoder_weights /nonexistent_d \
  --inversion_n_samples 0 --results_dir "results/ao-$(date +%Y%m%d-%H%M%S)"
```

The launcher and example describe the public implementation. Matching the settings alone does not establish the provenance of the original table.

### Driver defaults

| Flag | Default in [run_experiment.py](../run_experiment.py) | Meaning |
|:---|:---|:---|
| `--rounds` | 100 | Upper limit before any launcher override |
| `--local_epochs` | 3 | Local epochs for the federated baselines |
| `--fedprox_mu` | 0.01 | Proximal coefficient |
| `--sigma` | Derived if omitted | Supply the desired σ explicitly for a paper row |
| `--per_class_target` | 500 | Total requested per class across clients. `--upload_budget` is a legacy option |
| `--clients_per_round` | -1 | All clients upload on the default AO-FRL path |
| `--head_sync_every` | 5 | Feedback interval in rounds |
| `--replay_max` / `--replay_decay` | 500000 / 0.995 | Buffer size and age decay |
| `--server_lr_decay` | 0.98 | Server learning-rate multiplier |
| `--methods` | fedavg, ao-frl, centralized | The launcher explicitly adds the other baselines |
| `--results_dir` | results | Output directory |

### Code map

| What to inspect | Where to start |
|:---|:---|
| Cached client embeddings, baselines and metric tracking | [run_experiment.py](../run_experiment.py) |
| Head training, replay and feedback updates | [agents/server_agent.py](../agents/server_agent.py) |
| Client partition and budget allocation | [utils.py](../utils.py) |
| In-process task messages | [a2a/bus.py](../a2a/bus.py) and [a2a/protocol.py](../a2a/protocol.py) |
| Full-encoder client and evaluator | [agents/client_agent.py](../agents/client_agent.py) and [agents/evaluator_agent.py](../agents/evaluator_agent.py) |
| Class-level analysis | [analyze_bottom_classes.py](../analyze_bottom_classes.py) |
| Representation decoder | [models/decoder.py](../models/decoder.py) |

## Evaluation protocol

The observations below apply to [the public driver at b5e583b](https://github.com/uwm-se/AO-FRL/blob/b5e583b5243be81f55a51957ffa8bde4163ec118/run_experiment.py). The historical experiment revision and logs are needed to establish which protocol produced Table II.

- **Client feedback.** The [paper's budget update](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf#page=5) describes local validation embeddings. The public driver calls `evaluate_per_class_on_train` on clean client training embeddings at synchronization. These measurements inform target updates.
- **Client sample pools.** CIFAR-100 has 50,000 training images. A class-balanced holdout of 5,000 leaves 45,000 for the client partition. The public AO-FRL path uses all assigned samples. FedAvg, FedProx and FedAdam split off roughly 10% per client by default. The splitter reserves at least one example even if the ratio is zero.
- **Stopping and selection.** The driver uses the global test set for per-round accuracy, early stopping and best-round reporting. The best observed value can be optimistic. For a new controlled comparison, match client training pools, use validation data to choose checkpoints and evaluate the selected models on an untouched test set. Label this as a new protocol.
- **Communication.** The counters estimate selected tensor and message sizes. The AO-FRL loop counts embedding payloads and selected coordination messages. Its upload counter omits the label tensor. Report the accounting rules alongside MB values, especially for new comparisons.

## Compare logs by byte budget

Choose a cap before inspecting the scores. After the full launcher has produced both CSVs, run this example from the repository root. It uses a cap of one billion bytes. For a quick check without any logs, use the [offline demo](../README.md#compare-logs-at-a-common-byte-budget).

```bash
python3 examples/compare_at_budget.py \
  --budget-bytes 1000000000 \
  results/full_compare/aofrl_medium_sigma0.02/AO-FRL_rounds.csv \
  results/full_compare/baselines/FedAdam_rounds.csv
```

The [script](../examples/compare_at_budget.py) requires four columns. Use strictly increasing integer values for `round` and nondecreasing integer byte counts for `cumulative_comm_bytes`. Store `accuracy` and `macro_f1` as fractions from 0 to 1.

It selects the last recorded round within the cap, even if an earlier round scored higher. It reports actual logged bytes without interpolation. If no row fits, the script says so. Check [what the counters include](#evaluation-protocol), client splits, evaluation and stopping rules before comparing methods. In particular, the public AO-FRL upload counter omits label bytes.

## Inspect saved results

Keep the commit, command, actual dataset partition, seed, dependency versions, hardware and `experiment.log` for each run. The launcher writes baselines under `results/full_compare/baselines/` and σ = 0.02 under `results/full_compare/aofrl_medium_sigma0.02/`.

- Read `*_rounds.csv` for the recorded round, accuracy, macro-F1 and communication in bytes. The file stores fractions for accuracy and F1. Multiply by 100 for percentages.
- Select the maximum of each metric independently. The current `final_summary.json` stores the macro-F1 at peak accuracy in `best_macro_f1`. In Table II, the centralized accuracy peaks at round 24 and macro-F1 at round 16.
- Inspect `*_per_class.npy` for per-class accuracy, `aofrl_history.csv` for upload counts and `a2a_communication.json` for the simulation task log. Review run artifacts before sharing them.

This read-only example uses Python 3 and the standard library. Run it from the root if you have the original per-round CSVs or a new comparison. It summarizes the CSVs already on disk. It neither trains a model nor checks that runs used the same settings.

```bash
python3 - <<'PY'
import csv
from pathlib import Path

paths = sorted(Path("results/full_compare").glob("*/*_rounds.csv"))
if not paths:
    print("No round CSVs found in results/full_compare/. No runs checked.")
for path in paths:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        print(path, "has no rows")
        continue
    print(path)
    for metric in ("accuracy", "macro_f1"):
        peak = max(rows, key=lambda r: float(r[metric]))
        score = round(100 * float(peak[metric]), 3)
        print(metric, score, "% at round", peak["round"])
    print("Last round", rows[-1]["round"], "cumulative MB",
          round(float(rows[-1]["cumulative_comm_bytes"]) / 1e6, 3))
PY
```

## Noise and reconstruction

`bash run_dp_sweep.sh --rounds 80` runs AO-FRL at three nonzero noise levels. Supplying `--sigma` overrides the driver's noise calculation. The default epsilon printed alongside an explicit sigma is an input setting. Do not interpret it as a measured guarantee for that release or the entire run. Report the records, labels, histograms and feedback exposed, the release count and accounting assumptions. Reconstruction PSNR measures the specified decoder under the chosen setup.

The repository includes `models/decoder_frozen_enc.pt`. The classification comparison can run without retraining it. The optional experiments have additional prerequisites.

- [Decoder training](../train_autoencoder.py) supports `--freeze_encoder`, `--epochs` and `--decoder_out`. Choose fresh output paths so that the tracked checkpoint stays intact.
- [Scheme A](../train_encoder_supervised.py) and [Scheme B](../train_encoder_supcon.py) train alternate encoders. Before running [the PSNR sweep](../eval_psnr_sweep.py), check that CIFAR-100 is already downloaded and that both alternate checkpoints exist. Missing encoder paths can silently fall back to ImageNet weights.
- [The normalization ablation](../eval_normalize_ablation.py) also requires `models/decoder_frozen_enc_no_normalize.pt`, which is absent from the published tree. The decoder trainer supports `--no_normalize`.
- CIFAR-10 and SVHN are separate experiments. Use `--dataset cifar10` or `--dataset svhn` with a distinct results directory. The earlier README references local plotting scripts that are outside the public tree.
