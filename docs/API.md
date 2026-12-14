# Call signatures

## cli

- `main()` 

## __init__

- `dataset(source: str='digits', path: str='', seed: int=42)` 

- `split(data, sizes=(4, 3, 3))` 

- `episode(data, way: int=3, shot: int=1, query: int=5, seed: int=42, device: str='cpu')` 

- `prototypes(x, y)` 

- `encoder(kind: str, dim: int, width: int=48)` 

- `ProtoNet.__init__(self, encoder: str='mlp', embedding_dim: int=24, n_way: int=3)` 

- `ProtoNet.forward(self, x)` 

- `ProtoNet.classify(self, x, y, q)` 

- `adapt(model, x, y, steps: int=2, lr: float=0.3, second: bool=False, frozen: bool=False)` 

- `reptile(model, params, rate: float)` 

- `EpisodicTrainer.__init__(self, model: ProtoNet, n_way: int=3, k_shot: int=1, method: str='proto', seed: int=42, device: str='cpu', optimizer: str='adamw', lr: float=0.003, inner_lr: float=0.3, steps: int=2, meta_rate: float=0.2)` 

- `EpisodicTrainer.save(self, path: str)` 

- `EpisodicTrainer.resume(self, path: str)` 

- `EpisodicTrainer.fit(self, data, episodes: int=40)` 

- `EpisodicTrainer.evaluate(self, data, episodes: int=20, steps: int | None=None)` 

- `study(seed: int=42, episodes: int=40)` 

- `command(action: str, seed: int=42, **options)`
