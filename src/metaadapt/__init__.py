"""Episodic classification on grayscale 8 by 8 tensors."""

from time import perf_counter

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import f1_score
from torch import nn
from torch.func import functional_call
from torch.nn.functional import cross_entropy


def dataset(source: str = "digits", path: str = "", seed: int = 42):
    if source == "digits":
        x, y = load_digits(return_X_y=True)
        return torch.tensor(
            x.reshape(-1, 1, 8, 8) / 16, dtype=torch.float32
        ), np.asarray(y)
    if source == "synthetic":
        rng = np.random.default_rng(seed)
        y = np.repeat(np.arange(20), 40)
        return torch.tensor(
            rng.normal(size=(20, 1, 8, 8))[y] + rng.normal(size=(800, 1, 8, 8)),
            dtype=torch.float32,
        ), y
    from torchvision import datasets, transforms

    transform = transforms.Compose(
        [transforms.Grayscale(), transforms.Resize((8, 8)), transforms.ToTensor()]
    )
    data = {
        "folder": datasets.ImageFolder,
        "cifar100": datasets.CIFAR100,
        "omniglot": datasets.Omniglot,
    }[source](path, transform=transform)
    x, y = zip(*(data[j] for j in range(len(data))))
    return torch.stack(x), np.array(y)


def split(data, sizes=(4, 3, 3)):
    x, y = data
    if sum(sizes) > len(np.unique(y)):
        raise ValueError("Too few classes")
    parts = np.split(np.unique(y)[: sum(sizes)], np.cumsum(sizes)[:-1])
    return [(x[np.isin(y, p)], y[np.isin(y, p)]) for p in parts]


def episode(
    data,
    way: int = 3,
    shot: int = 1,
    query: int = 5,
    seed: int = 42,
    device: str = "cpu",
):
    x, y = data
    if min(way, shot, query) < 1:
        raise ValueError("Positive episode sizes required")
    rng = np.random.default_rng(seed)
    ids = np.stack(
        [
            rng.choice(np.flatnonzero(y == c), shot + query, replace=False)
            for c in rng.choice(np.unique(y), way, replace=False)
        ]
    )

    def part(indices):
        return x[indices.flatten()].to(device), torch.arange(
            way, device=device
        ).repeat_interleave(indices.shape[1])

    return (*part(ids[:, :shot]), *part(ids[:, shot:]))


def prototypes(x, y):
    return torch.stack([x[y == i].mean(0) for i in y.unique(sorted=True)])


def encoder(kind: str, dim: int, width: int = 48):
    if kind == "mlp":
        return nn.Sequential(
            nn.Flatten(), nn.Linear(64, width), nn.ReLU(), nn.Linear(width, dim)
        )
    if kind not in ("cnn", "conv4"):
        raise ValueError("Unknown encoder")
    layers = []
    for i in range(4 if kind == "conv4" else 2):
        layers.extend([nn.Conv2d(16 if i else 1, 16, 3, padding=1), nn.ReLU()])
        if i < 2:
            layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64, dim))


class ProtoNet(nn.Module):
    def __init__(self, encoder: str = "mlp", embedding_dim: int = 24, n_way: int = 3):
        super().__init__()
        self.encoder = make_encoder(encoder, embedding_dim)
        self.head = nn.Linear(embedding_dim, n_way)

    def forward(self, x):
        return self.head(self.encoder(x))

    def classify(self, x, y, q):
        return -torch.cdist(self.encoder(q), prototypes(self.encoder(x), y)).square()


make_encoder = encoder


def adapt(
    model,
    x,
    y,
    steps: int = 2,
    lr: float = 0.3,
    second: bool = False,
    frozen: bool = False,
):
    params = dict(model.named_parameters())
    keys = [k for k in params if not frozen or k.startswith("head.")]
    losses = []
    for _ in range(steps):
        loss = cross_entropy(functional_call(model, params, (x,)), y)
        losses.append(loss.detach().item())
        grads = torch.autograd.grad(
            loss, [params[k] for k in keys], create_graph=second
        )
        params.update({k: params[k] - lr * g for k, g in zip(keys, grads)})
    return params, losses


@torch.no_grad()
def reptile(model, params, rate: float):
    for k, w in model.named_parameters():
        w.lerp_(params[k], rate)


class EpisodicTrainer:
    def __init__(
        self,
        model: ProtoNet,
        n_way: int = 3,
        k_shot: int = 1,
        method: str = "proto",
        seed: int = 42,
        device: str = "cpu",
        optimizer: str = "adamw",
        lr: float = 0.003,
        inner_lr: float = 0.3,
        steps: int = 2,
        meta_rate: float = 0.2,
    ):
        self.model = model.to(device)
        self.way, self.shot, self.method, self.seed, self.device = (
            n_way,
            k_shot,
            method,
            seed,
            device,
        )
        self.opt = {"adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[optimizer](
            model.parameters(), lr=lr
        )
        self.schedule = torch.optim.lr_scheduler.StepLR(self.opt, 30, 0.8)
        self.inner, self.steps, self.rate = inner_lr, steps, meta_rate
        self.index = 0

    def save(self, path: str):
        torch.save(
            dict(
                weights=self.model.state_dict(),
                opt=self.opt.state_dict(),
                scheduler=self.schedule.state_dict(),
                index=self.index,
            ),
            path,
        )

    def resume(self, path: str):
        state = torch.load(path, weights_only=True, map_location=self.device)
        self.model.load_state_dict(state["weights"])
        self.opt.load_state_dict(state["opt"])
        self.schedule.load_state_dict(state["scheduler"])
        self.index = state["index"]

    def fit(self, data, episodes: int = 40):
        history = []
        start = perf_counter()
        m = self.model.train()
        for _ in range(episodes):
            x, y, q, t = episode(
                data,
                self.way,
                self.shot,
                seed=self.seed + self.index,
                device=self.device,
            )
            self.index += 1
            self.opt.zero_grad()
            losses = []
            if self.method == "proto":
                loss = cross_entropy(m.classify(x, y, q), t)
            elif self.method in ("maml", "fomaml", "reptile"):
                weights, losses = adapt(
                    m, x, y, self.steps, self.inner, self.method == "maml"
                )
                loss = cross_entropy(functional_call(m, weights, (q,)), t)
            else:
                raise ValueError("Unknown algorithm")
            if self.method == "reptile":
                reptile(m, weights, self.rate)
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 5)
                self.opt.step()
                self.schedule.step()
            history.append(dict(query_loss=loss.item(), support_loss=losses))
        return dict(history=history, seconds=perf_counter() - start)

    def evaluate(self, data, episodes: int = 20, steps: int | None = None):
        m = self.model.eval()
        scores = []
        times = []
        for j in range(episodes):
            x, y, q, t = episode(
                data,
                self.way,
                self.shot,
                seed=10000 + self.seed + j,
                device=self.device,
            )
            start = perf_counter()
            if self.method in ("proto", "random", "supervised"):
                pred = m.classify(x, y, q)
            else:
                weights, _ = adapt(
                    m,
                    x,
                    y,
                    self.steps if steps is None else steps,
                    self.inner,
                    frozen=self.method == "frozen",
                )
                pred = functional_call(m, weights, (q,))
            yhat = pred.argmax(1).cpu().numpy()
            times.append(perf_counter() - start)
            ref = t.cpu().numpy()
            scores.append([np.mean(yhat == ref), f1_score(ref, yhat, average="macro")])
        a, b = np.asarray(scores).T
        boot = np.random.default_rng(self.seed).choice(a, (1000, len(a))).mean(1)
        return dict(
            accuracy=float(a.mean()),
            macro_f1=float(b.mean()),
            sd=float(a.std()),
            ci=np.quantile(boot, [0.025, 0.975]).tolist(),
            adapt_and_predict_ms=float(np.mean(times) * 1000),
        )


def study(seed: int = 42, episodes: int = 40):
    import psutil

    train, val, test = split(dataset())
    rows = {}
    for shot in (1, 5):
        for method in (
            "random",
            "supervised",
            "finetune",
            "proto",
            "fomaml",
            "reptile",
            "maml",
        ):
            torch.manual_seed(seed)
            m = ProtoNet()
            trainer = EpisodicTrainer(m, k_shot=shot, method=method, seed=seed)
            trace = dict(history=[], seconds=0)
            if method in ("supervised", "finetune"):
                start = perf_counter()
                net = nn.Sequential(m.encoder, nn.Linear(24, 4))
                opt = torch.optim.AdamW(net.parameters(), lr=0.003)
                x, y = train
                for _ in range(episodes):
                    ids = torch.randperm(len(y))[: 3 * (shot + 5)]
                    loss = cross_entropy(
                        net(x[ids]), torch.tensor(y[ids], dtype=torch.long)
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    trace["history"].append(loss.item())
                trace["seconds"] = perf_counter() - start
            elif method != "random":
                trace = trainer.fit(train, episodes)
            validation = trainer.evaluate(val, 5)["accuracy"]
            result = trainer.evaluate(test)
            curve = (
                []
                if method in ("random", "supervised", "proto")
                else [trainer.evaluate(test, steps=s)["accuracy"] for s in (0, 1, 2)]
            )
            rows[f"{shot}/{method}"] = dict(
                **result,
                validation=validation,
                steps=curve,
                delta=curve[-1] - curve[0] if curve else None,
                training=trace,
                updates_per_second=episodes / trace["seconds"]
                if trace["seconds"]
                else None,
                parameters=sum(p.numel() for p in m.parameters()),
            )
    return dict(
        rows=rows,
        peak_ram_mb=getattr(psutil.Process().memory_info(), "peak_wset", 0) / 1e6,
    )


def command(action: str, seed: int = 42, **options):
    if action in ("compare", "benchmark"):
        return study(seed, **options)
    torch.manual_seed(seed)
    train, _, test = split(dataset())
    if action == "episode":
        return [list(x.shape) for x in episode(train, seed=seed, **options)]
    epochs = options.pop("episodes", 20)
    path = options.pop("checkpoint", None)
    trainer = EpisodicTrainer(
        ProtoNet(n_way=options.get("n_way", 3)), seed=seed, **options
    )
    if path and action != "train":
        trainer.resume(path)
    if action == "train":
        result = trainer.fit(train, epochs)
        if path:
            trainer.save(path)
        return result
    if action == "adapt":
        x, y, _, _ = episode(
            test, trainer.way, trainer.shot, seed=seed, device=trainer.device
        )
        return adapt(trainer.model, x, y, trainer.steps, trainer.inner)[1]
    return trainer.evaluate(test, epochs)
