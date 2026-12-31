# AO-FRL

**Agent-Orchestrated Federated Representation Learning for Non-IID Data**

Lei Yao and Tian Zhao · IEEE COMPSAC 2026 · pp. 22–31

[Paper](https://doi.org/10.1109/COMPSAC69091.2026.00016) · [Open PDF](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf) · [Table II as CSV](docs/table-ii.csv) · [Offline example](#compare-logs-at-a-common-byte-budget) · [Run guide](docs/experiments.md) · [BibTeX](#citation)

**Which examples should clients upload when some classes are harder to learn?** AO-FRL uses a frozen image encoder on each client. Clients share clipped feature vectors with their labels. A server trains a classifier and adjusts how many examples to request per class using client feedback.

On CIFAR-100, AO-FRL with σ = 0.02 reached **66.66% accuracy at round 8**. In the same paper, FedAdam reached **65.85% at round 80**. Each number is the best accuracy for that method. Table II reports communication at convergence separately. These checkpoints do not establish a tenfold speedup.

**Before replicating.** The paper describes validation feedback. The linked public driver uses client training embeddings for feedback. See [protocol differences](docs/experiments.md#evaluation-protocol) before treating a new run as a reproduction.

## Compare logs at a common byte budget

Which checkpoint can each method reach under the same byte limit? Try the [offline example](examples/compare_at_budget.py) with Python 3.8+ and no extra packages.

```bash
python3 examples/compare_at_budget.py
```

At 1,000,000 bytes, synthetic run A fits through round 2 and B through round 1. Both logs are invented for this example. To analyze real logs, supply paths to per-round CSVs from your runs.

```bash
python3 examples/compare_at_budget.py --budget-bytes 1000000000 path/to/a_rounds.csv path/to/b_rounds.csv
```

Required columns are `round`, `cumulative_comm_bytes`, `accuracy` and `macro_f1`. Use integer byte counts and metric fractions from 0 to 1. The script selects the last logged round within the cap, even when an earlier score is higher. It displays actual bytes used and never interpolates. Decide on the cap before looking at results. Compare runs only after checking byte accounting, data splits, evaluation and stopping rules. See the [protocol notes](docs/experiments.md#evaluation-protocol). Table II alone cannot supply this comparison.

## Published results

[Table II](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf#page=7) · CIFAR-100 · 20 clients · Dirichlet α = 0.3 · up to 80 communication rounds.

| Method | Best accuracy | Round of best accuracy | Communication at convergence |
|:---|---:|---:|---:|
| Centralized | 67.25% | 24 | 0 MB |
| AO-FRL, σ = 0 | 66.08% | 2 | 1,132 MB |
| AO-FRL, σ = 0.005 | 66.13% | 3 | 1,223 MB |
| **AO-FRL, σ = 0.02** | **66.66%** | **8** | **1,694 MB** |
| AO-FRL, σ = 0.05 | 63.21% | 40 | 4,684 MB |
| FedAdam | 65.85% | 80 | 2,017 MB |
| FedAvg | 59.09% | 80 | 2,017 MB |
| FedProx, μ = 1.0 | 57.99% | 80 | 2,017 MB |

The table transcribes the paper. The [CSV](docs/table-ii.csv) also gives the best macro-F1 and its round. The centralized reference uses a mapped round axis. See [how to compare runs](docs/experiments.md#reading-the-results) for the earlier 60-round figures, evaluation choices and limits of the comparison.

## How the server allocates uploads

Suppose three classes start with a target of 100 examples each. What changes after clients report per-class accuracy?

| Illustrative class | Feedback accuracy | Initial target | Updated target |
|:---|---:|---:|---:|
| A | 20% | 100 | 120 |
| B | 50% | 100 | 100 |
| C | 80% | 100 | 80 |

In this toy example, the server shifts 20 requests from C to A. With `--feedback_alpha 1`, the weight for each class is `1 + (1 - accuracy)`. The server divides each weight by the mean weight, scales by the base target and rounds. Actual uploads depend on how many examples clients have. See [the target and allocation functions](utils.py) and [the server](agents/server_agent.py).

## Run a comparison

1. [Set up the environment and select a run](docs/experiments.md#setup). The full experiment downloads data and pretrained weights.
2. Inspect [the 80-round launcher](run_full_comparison.sh) and [the Python driver](run_experiment.py). The driver simulates client and server roles in one process.
3. [Check the evaluation protocol](docs/experiments.md#evaluation-protocol) before using the results as a baseline. The current public implementation and paper describe different sources of client feedback.

For noise and reconstruction experiments, see [the privacy evaluation notes](docs/experiments.md#noise-and-reconstruction). A reconstruction score describes the specific evaluation used. Repeated uploads require separate privacy accounting.

## Citation

If you build on the method or published results, cite the conference paper. For code reuse, also record the commit, settings and dataset partition.

```bibtex
@inproceedings{Yao2026AOFRL,
  author = {Yao, Lei and Zhao, Tian},
  title = {{Agent-Orchestrated Federated Representation Learning for Non-IID Data}},
  booktitle = {2026 IEEE 50th Annual Computers, Software, and Applications Conference (COMPSAC)},
  year = {2026},
  pages = {22--31},
  publisher = {IEEE},
  doi = {10.1109/COMPSAC69091.2026.00016},
  url = {https://doi.org/10.1109/COMPSAC69091.2026.00016}
}
```

[Machine-readable citation](CITATION.cff) · [Earlier README and software citation](https://github.com/uwm-se/AO-FRL/blob/b5e583b5243be81f55a51957ffa8bde4163ec118/README.md)

## License

This project is released for academic research purposes.
