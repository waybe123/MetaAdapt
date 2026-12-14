import torch

from metaadapt import EpisodicTrainer, ProtoNet, dataset, split

torch.manual_seed(42)
train, validation, test = split(dataset())
trainer = EpisodicTrainer(ProtoNet(), k_shot=1)
trainer.fit(train, episodes=5)
print(trainer.evaluate(test, episodes=5))
