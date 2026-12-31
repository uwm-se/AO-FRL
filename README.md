# AO-FRL

**Agent-Orchestrated Federated Representation Learning for Non-IID Data**

Lei Yao and Tian Zhao · IEEE COMPSAC 2026 · pp. 22–31

[Paper](https://doi.org/10.1109/COMPSAC69091.2026.00016) · [Open PDF](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf) · [Results](#published-results) · [Compare scores](#compare-published-scores) · [Log demo](#compare-logs-at-a-common-byte-budget) · [Run guide](docs/experiments.md) · [BibTeX](#citation) · [中文](docs/overview-zh.md)

**Which examples should clients upload next?** Clients send labeled image features to a server that trains a classifier. AO-FRL uses per-class accuracy to request more examples of the classes the classifier struggles with.

On CIFAR-100, AO-FRL (σ = 0.02) peaked at **66.66% accuracy in round 8**. FedAdam peaked at **65.85% in round 80**. Round counts alone do not measure elapsed time.

![Clients send labeled vectors and feedback to a server. In this example, accuracies of 20%, 50% and 80% shift three upload targets from 100 each to 120, 100 and 80.](docs/assets/ao-frl.svg)

*Illustrative example.* The server shifts 20 requests from class C to class A. [How the update works](#how-the-server-allocates-uploads)

## Published results

[Table II](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf#page=7) · [CSV with rounds and communication](docs/table-ii.csv) · [Figure source](examples/table_ii.py)

![CIFAR-100 peak scores across eight settings. AO-FRL at σ = 0.02 reached 66.66% accuracy and 66.44% macro-F1. FedAdam reached 65.85% and 65.66%. Full values and rounds follow.](docs/assets/table-ii.svg)

<details>
<summary>Show all eight settings, peak rounds and communication at convergence</summary>

| Setting | Accuracy (round) | Macro-F1 (round) | MB at convergence |
|:---|---:|---:|---:|
| Centralized | 67.25% (24) | 67.33% (16) | 0 |
| AO-FRL, σ = 0 | 66.08% (2) | 66.14% (3) | 1,132 |
| AO-FRL, σ = 0.005 | 66.13% (3) | 66.127% (3) | 1,223 |
| **AO-FRL, σ = 0.02** | **66.66% (8)** | **66.44% (8)** | **1,694** |
| AO-FRL, σ = 0.05 | 63.21% (40) | 62.88% (40) | 4,684 |
| FedAdam | 65.85% (80) | 65.66% (80) | 2,017 |
| FedAvg | 59.09% (80) | 58.58% (80) | 2,017 |
| FedProx, μ = 1.0 | 57.99% (80) | 57.39% (80) | 2,017 |

The numbers in parentheses give the best round for each metric. For example, centralized accuracy peaked at round 24 and macro-F1 at round 16 on the mapped round axis. Communication is measured at convergence. The 1,694 MB for AO-FRL (σ = 0.02) cannot be attributed to round 8 from this table.

[Earlier 60-round results and comparison notes](docs/experiments.md#reading-the-results)

</details>

**Before replicating.** The paper describes client feedback from validation data. The public driver computes it on client training embeddings. Review the [evaluation protocol](docs/experiments.md#evaluation-protocol) before comparing a new run with Table II.

## Compare published scores

Run this command from the repository root with Python 3.8+. It reads the published CSV offline and needs only the standard library.

```bash
python3 examples/table_ii.py
```

AO-FRL (σ = 0.02) exceeded FedAdam by **0.81 percentage points in peak accuracy** and **0.78 points in peak macro-F1**. Each method can peak at a different round. To compare at the same byte limit, [use per-round logs](#compare-logs-at-a-common-byte-budget).

[Change the reference method or σ and check the figure](docs/experiments.md#compare-table-ii-entries)

## How the server allocates uploads

Clients use a frozen encoder to turn images into feature vectors. They upload clipped vectors and labels. The server trains a classifier and periodically sends it back so clients can report accuracy by class.

In the [three-class example](docs/assets/ao-frl.svg), each class starts with a target of 100 examples across all clients. With `--feedback_alpha 1`, the weight is `1 + (1 - accuracy)`. Class A has 20% accuracy, so its weight is 1.8. The mean weight is 1.5. Its new target is `100 × 1.8 / 1.5 = 120`. The server rounds each target and allocates requests across clients. Actual uploads depend on local availability.

[Target and allocation functions](utils.py) · [Server implementation](agents/server_agent.py) · [Paper, Eq. 8](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf#page=5)

## Compare logs at a common byte budget

Which checkpoint fits if both runs have the same communication limit? This [offline demo](examples/compare_at_budget.py) uses two synthetic logs. Try two caps from the repository root.

```bash
python3 examples/compare_at_budget.py
python3 examples/compare_at_budget.py --budget-bytes 650000
```

| Byte limit | Last round for A | Last round for B |
|---:|---:|---:|
| 1,000,000 | 2 | 1 |
| 650,000 | 1 | 1 |

A needs 700,000 bytes to finish round 2. B needs 600,000 bytes for round 1, so it still fits under the lower cap. [Compare your own logs](docs/experiments.md#compare-logs-by-byte-budget)

## Run a comparison

1. [Set up the environment](docs/experiments.md#setup). The full experiment downloads data and pretrained weights.
2. [Choose one setting or the full comparison](docs/experiments.md#choose-a-run). The [driver](run_experiment.py) simulates clients and server in one process. The [launcher](run_full_comparison.sh) runs all eight settings.
3. [Inspect the saved results](docs/experiments.md#inspect-saved-results). Check metric selection and communication accounting before reporting a baseline.

For noise and reconstruction experiments, see the [privacy evaluation notes](docs/experiments.md#noise-and-reconstruction). A reconstruction score describes the specific evaluation used. Repeated uploads require separate privacy accounting.

## Citation

If you build on the method or published results, cite the conference paper. For code reuse, also record the commit, settings and dataset partition.

[BibTeX file](docs/ao-frl.bib) · [CITATION.cff](CITATION.cff) · [Earlier software citation](https://github.com/uwm-se/AO-FRL/blob/b5e583b5243be81f55a51957ffa8bde4163ec118/README.md)

```bibtex
@inproceedings{Yao2026AOFRL,
  author    = {Yao, Lei and Zhao, Tian},
  title     = {{Agent-Orchestrated Federated Representation
                Learning for Non-IID Data}},
  booktitle = {2026 IEEE 50th Annual Computers, Software,
               and Applications Conference (COMPSAC)},
  year      = {2026},
  pages     = {22--31},
  publisher = {IEEE},
  doi       = {10.1109/COMPSAC69091.2026.00016},
  url       = {https://doi.org/10.1109/COMPSAC69091.2026.00016}
}
```

## License

This project is released for academic research purposes.
