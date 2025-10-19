"""Auto-decoder implementation for DeepSDF-style shape reconstruction.

This module implements an auto-decoder similar to the one proposed in the
original DeepSDF paper. Each training instance is associated with a latent
code (learned embedding) which is concatenated with spatial sample points and
passed through a multi-layer perceptron to predict the signed distance value.

The implementation is intentionally lightweight yet configurable so that it
can be easily reused across experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Type

import math

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class AutoDecoderConfig:
    """Configuration container for :class:`AutoDecoder`.

    Attributes
    ----------
    num_embeddings:
        Number of latent codes (typically equal to the number of training
        shapes).
    latent_dim:
        Dimensionality of each latent vector.
    point_dim:
        Dimensionality of the input sample coordinates (``3`` for ``xyz``
        points, ``4`` if an additional feature like time is used, etc.).
    hidden_dims:
        Sequence of hidden layer sizes for the decoder MLP.
    activation:
        Activation function to use between linear layers. ``nn.ReLU`` by
        default.
    latent_init_std:
        Standard deviation of the Gaussian distribution used to initialize the
        latent codes.
    geometric_init:
        When ``True`` the final layer is initialized according to the
        ``geometric initialization`` heuristic from DeepSDF which biases the
        network towards predicting an identity SDF at the start of training.
    skip_in:
        Positions of hidden layers that should receive skip connections of the
        raw latent+point input (following the original DeepSDF MLP).
    """

    num_embeddings: int
    latent_dim: int = 256
    point_dim: int = 3
    hidden_dims: Sequence[int] = (512, 512, 512, 512)
    activation: Type[nn.Module] = nn.ReLU
    latent_init_std: float = 0.01
    geometric_init: bool = True
    skip_in: Sequence[int] = (4,)


class AutoDecoder(nn.Module):
    """Auto-decoder architecture used by DeepSDF.

    Parameters
    ----------
    config:
        :class:`AutoDecoderConfig` specifying architectural details.

    Notes
    -----
    The ``forward`` method expects a batch of latent indices identifying which
    latent code to use for each sample along with the corresponding spatial
    points. The method returns the predicted signed distance values.
    """

    def __init__(self, config: AutoDecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.latent_codes = nn.Embedding(config.num_embeddings, config.latent_dim)
        self._init_latent_codes()

        mlp_layers: List[nn.Module] = []
        in_dim = config.latent_dim + config.point_dim
        skip_in = set(config.skip_in)

        for layer_idx, hidden_dim in enumerate(config.hidden_dims, start=1):
            mlp_layers.append(nn.Linear(in_dim, hidden_dim))
            mlp_layers.append(config.activation())

            if layer_idx in skip_in:
                in_dim = hidden_dim + config.latent_dim + config.point_dim
            else:
                in_dim = hidden_dim

        mlp_layers.append(nn.Linear(in_dim, 1))
        self.decoder = nn.ModuleList(mlp_layers)

        if config.geometric_init:
            self._apply_geometric_initialization()

    def _init_latent_codes(self) -> None:
        with torch.no_grad():
            self.latent_codes.weight.data.normal_(mean=0.0, std=self.config.latent_init_std)

    def _apply_geometric_initialization(self) -> None:
        """Apply geometric initialization to the decoder layers."""

        for layer in self.decoder:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

        final_linear = self.decoder[-1]
        if isinstance(final_linear, nn.Linear):
            nn.init.normal_(final_linear.weight, mean=math.sqrt(2.0), std=1e-5)
            nn.init.zeros_(final_linear.bias)

    def forward(self, latent_indices: Tensor, points: Tensor) -> Tensor:
        """Decode signed distance values for the provided points.

        Parameters
        ----------
        latent_indices:
            Tensor of shape ``(batch,)`` containing the indices of the latent
            codes to be used for each point sample.
        points:
            Tensor of shape ``(batch, point_dim)`` representing the spatial
            samples.

        Returns
        -------
        Tensor
            Signed distance predictions with shape ``(batch, 1)``.
        """

        if latent_indices.dim() != 1:
            raise ValueError("latent_indices must be a 1D tensor of shape (batch,)")
        if points.dim() != 2 or points.size(-1) != self.config.point_dim:
            raise ValueError(
                "points must be a 2D tensor with shape (batch, point_dim)"
            )
        if latent_indices.shape[0] != points.shape[0]:
            raise ValueError("latent_indices and points must share the batch dimension")

        latent = self.latent_codes(latent_indices)
        x = torch.cat([latent, points], dim=-1)

        skip_in = set(self.config.skip_in)
        input_copy = x
        current_layer = 0
        for layer in self.decoder:
            if isinstance(layer, nn.Linear):
                out = layer(x)
                current_layer += 1
                if current_layer in skip_in:
                    x = torch.cat([out, input_copy], dim=-1)
                else:
                    x = out
            else:
                x = layer(x)
        return x

    def regularization_loss(self, latent_indices: Tensor | None = None) -> Tensor:
        """Compute L2 regularization on the latent codes.

        Parameters
        ----------
        latent_indices:
            Optional tensor specifying which latent codes to regularize. When
            ``None`` all codes are regularized.
        """

        if latent_indices is None:
            codes = self.latent_codes.weight
        else:
            codes = self.latent_codes(latent_indices)
        return torch.mean(codes.pow(2))

    def decode_shape(self, latent_index: int, points: Tensor, chunk_size: int = 4096) -> Tensor:
        """Decode an entire shape in chunks to avoid GPU memory spikes."""

        outputs: List[Tensor] = []
        device = next(self.parameters()).device
        latent_idx_tensor = torch.full((chunk_size,), latent_index, device=device, dtype=torch.long)

        for start in range(0, points.shape[0], chunk_size):
            end = min(start + chunk_size, points.shape[0])
            batch_indices = latent_idx_tensor[: end - start]
            batch_points = points[start:end].to(device)
            outputs.append(self.forward(batch_indices, batch_points))
        return torch.cat(outputs, dim=0)
