# PH_DeepSDF

This repository provides a lightweight auto-decoder implementation inspired by
[DeepSDF](https://arxiv.org/abs/1901.05103). The auto-decoder associates each
training instance with a learned latent code and uses a configurable MLP to
predict signed distance values for query points.

## Installation

The project depends on [PyTorch](https://pytorch.org/) and pytest for testing.
Install the required packages with:

```bash
pip install torch pytest
```

## Usage

```python
import torch
from ph_deepsdf.models import AutoDecoder, AutoDecoderConfig

config = AutoDecoderConfig(num_embeddings=100, latent_dim=64)
model = AutoDecoder(config)

shape_indices = torch.randint(0, config.num_embeddings, (1024,))
query_points = torch.randn(1024, config.point_dim)

sdf_values = model(shape_indices, query_points)
regularizer = model.regularization_loss(shape_indices)
```

## Testing

Tests are written with `pytest` and can be executed with:

```bash
pytest
```
