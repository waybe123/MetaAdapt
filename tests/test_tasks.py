import numpy as np
import torch
from torch.func import functional_call

from metaadapt import (
    EpisodicTrainer,
    ProtoNet,
    adapt,
    dataset,
    episode,
    prototypes,
    reptile,
    split,
)


def test_sets():
    train, val, test = split(dataset())
    assert not set(train[1]) & set(val[1]) and not set(test[1]) & set(val[1])
    x, _, q, _ = episode((torch.arange(90), np.arange(90) % 3))
    assert not set(x.tolist()) & set(q.tolist())
    assert torch.equal(
        prototypes(torch.tensor([[1.0], [3.0], [9.0]]), torch.tensor([0, 0, 1])),
        torch.tensor([[2.0], [9.0]]),
    )


def test_meta():
    x, y, q, t = episode(dataset("synthetic"))
    m = ProtoNet()
    grads = []
    for second in [True, False]:
        state, _ = adapt(m, x, y, 1, second=second)
        loss = torch.nn.functional.cross_entropy(functional_call(m, state, (q,)), t)
        grads.append(torch.autograd.grad(loss, m.head.weight)[0])
    assert not torch.allclose(*grads)
    expected = (m.head.weight + state["head.weight"]) / 2
    reptile(m, state, 0.5)
    assert torch.allclose(m.head.weight, expected, atol=1e-6)


def test_resume(tmp_path):
    train, _, test = split(dataset())
    trainer = EpisodicTrainer(ProtoNet())
    trainer.fit(train, 2)
    path = tmp_path / "state.pt"
    trainer.save(path)
    trainer.fit(train, 1)
    ref = trainer.evaluate(test, 2)
    trainer.resume(path)
    trainer.fit(train, 1)
    assert ref["accuracy"] == trainer.evaluate(test, 2)["accuracy"]


def test_encoders():
    x, y, q, _ = episode(dataset())
    for arch in ["cnn", "conv4"]:
        m = ProtoNet(arch)
        assert m.classify(x, y, q).shape == (15, 3)
