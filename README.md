![Symbol](docs/logo.svg)
# MetaAdapt

A lightweight meta-learning framework featuring prototypical networks, gradient-based task adaptation, episodic training, and reproducible few-shot learning benchmarks.

## Install

Tested locally on Windows 11 x64 with CPython 3.12.16. Python 3.10 and 3.11 are targets only. Use a dedicated environment.

```sh
python -m pip install "git+https://github.com/waybe123/MetaAdapt.git@v1.0.0"
metaadapt --help
```

For experiments clone the repository and run `python -m pip install -e ".[dev,extras]"`. See [API](docs/API.md), [dependency notes](THIRD_PARTY.md) and [raw measurements](benchmarks/summary.json). Reproduce tests with `pytest --cov=metaadapt`.

## Python example

```python
import torch

from metaadapt import EpisodicTrainer, ProtoNet, dataset, split

torch.manual_seed(42)
train, validation, test = split(dataset())
trainer = EpisodicTrainer(ProtoNet(), k_shot=1)
trainer.fit(train, episodes=5)
print(trainer.evaluate(test, episodes=5))
```

## Episode flow

```mermaid
flowchart LR
 Classes --> Support --> Adaptation
 Classes --> Query --> Loss
 Adaptation --> Loss --> Update
 Update --> Encoder --> Adaptation
```

ProtoNet averages support embeddings per class and scores queries by negative squared Euclidean distance. MAML differentiates through two gradient steps. FOMAML drops the Hessian term. Reptile interpolates toward support-adapted parameters, without a query gradient. During evaluation query labels enter metrics only.

Run `metaadapt episode`, `metaadapt benchmark` or `python benchmarks/run.py` then `python benchmarks/plot.py`. For train, adapt and evaluate use `--config configs/example.json`. Use matching trainer settings for checkpoint resume. Only load trusted checkpoints. Python inputs are (image tensor, NumPy labels) with grayscale 8×8 images. The optional torchvision readers assume local prepared data and have not been validated here. CNN and Conv4 shape tests use CPU. Experiments use the MLP.

## Digits results

![Accuracy curves](docs/adaptation.png)

Train on 0–3, validate on 4–6, test on 7–9. Twenty paired test episodes, three classes and five queries per class. Seed 42, 40 updates, single CPU run with two Torch threads. Random and supervised use frozen embeddings and nearest prototypes. Supervised and fine-tuned models see global train labels in batches matching episode size, with a temporary four-class head. Fine-tuning adapts the full model with a new three-class head. Reptile uses fewer labels for updates. Parameter counts include the three-class head even for centroid methods. Timing includes support processing and query inference.

| Method | 1 shot | 5 shots |
|---|---:|---:|
| Random | .667 | .820 |
| Supervised | .533 | .693 |
| Fine-tune | .560 | .663 |
| ProtoNet | .447 | .653 |
| FOMAML | .590 | .650 |
| Reptile | .573 | .590 |
| MAML | .583 | .383 |

The random encoder wins here. Short training and the particular class split preclude broad comparisons. Percentile intervals resample episodes as independent draws conditional on this pool and model. Shared images and classes limit generalization. See JSON for per-update losses, macro F1, validation and bootstrap estimates.
