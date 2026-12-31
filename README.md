# AO-FRL

**Agent-Orchestrated Federated Representation Learning for Non-IID Data**

Lei Yao and Tian Zhao · IEEE COMPSAC 2026 · pp. 22–31

[Paper](https://doi.org/10.1109/COMPSAC69091.2026.00016) · [Open PDF](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf) · [Results](#published-results) · [Offline demo](#compare-logs-at-a-common-byte-budget) · [Run guide](docs/experiments.md) · [BibTeX](#citation) · [中文](docs/overview-zh.md)

**Which examples should clients upload next?** Clients send labeled image features to a server that trains a classifier. When clients report lower accuracy for a class, AO-FRL requests more examples of that class.

On CIFAR-100, AO-FRL (σ = 0.02) peaked at **66.66% accuracy in round 8**. FedAdam peaked at **65.85% in round 80**. These rounds alone cannot tell us how much time or bandwidth each method used.

![Clients send labeled vectors and feedback to a server. In this example, accuracies of 20%, 50% and 80% shift three upload targets from 100 each to 120, 100 and 80.](docs/assets/ao-frl.svg)

*Illustrative example.* The server shifts 20 requests from class C to class A. [How the update works](#how-the-server-allocates-uploads)

## Published results

[Table II](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf#page=7) · CIFAR-100 · 20 clients · Dirichlet α = 0.3 · up to 80 rounds · [CSV with macro-F1](docs/table-ii.csv)

| Method | Peak accuracy | Peak round | MB at convergence |
|:---|---:|---:|---:|
| Centralized | 67.25% | 24 | 0 |
| AO-FRL, σ = 0 | 66.08% | 2 | 1,132 |
| AO-FRL, σ = 0.005 | 66.13% | 3 | 1,223 |
| **AO-FRL, σ = 0.02** | **66.66%** | **8** | **1,694** |
| AO-FRL, σ = 0.05 | 63.21% | 40 | 4,684 |
| FedAdam | 65.85% | 80 | 2,017 |
| FedAvg | 59.09% | 80 | 2,017 |
| FedProx, μ = 1.0 | 57.99% | 80 | 2,017 |

**Reading the table.** Peak round is the round of highest accuracy. The last column measures communication at convergence, which may occur at a different round. The centralized reference maps epochs to rounds. [Earlier 60-round results and comparison notes](docs/experiments.md#reading-the-results)

**Before replicating.** The paper describes client feedback from validation data. The public driver computes it on client training embeddings. Review the [evaluation protocol](docs/experiments.md#evaluation-protocol) before comparing a new run with Table II.

## How the server allocates uploads

Clients use a frozen encoder to turn images into feature vectors. They upload clipped vectors and labels. The server trains a classifier and periodically sends it back so clients can report accuracy by class.

In the figure, each class starts with a target of 100 examples across all clients. With `--feedback_alpha 1`, the weight is `1 + (1 - accuracy)`. Class A has 20% accuracy, so its weight is 1.8. The mean weight is 1.5. Its new target is `100 × 1.8 / 1.5 = 120`. The server rounds each target and allocates requests across clients. Actual uploads depend on local availability.

[Target and allocation functions](utils.py) · [Server implementation](agents/server_agent.py) · [Paper, Eq. 8](https://boyang.cs.uwm.edu/publication/compsac2026_AO_FRL.pdf#page=5)

## Compare logs at a common byte budget

Which checkpoint fits if both runs have the same communication limit? Try two caps from the repository root with Python 3.8+. The [demo](examples/compare_at_budget.py) uses synthetic logs and the standard library. It runs offline without a GPU.

```bash
python3 examples/compare_at_budget.py
python3 examples/compare_at_budget.py --budget-bytes 650000
```

| Byte limit | Last round for A | Last round for B |
|---:|---:|---:|
| 1,000,000 | 2 | 1 |
| 650,000 | 1 | 1 |

A needs 700,000 bytes to finish round 2. B needs 600,000 bytes for round 1, so it still fits under the lower cap. To compare actual methods, [use per-round logs](docs/experiments.md#compare-logs-by-byte-budget). Table II alone cannot answer this question.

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
