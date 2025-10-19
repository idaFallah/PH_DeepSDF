import pytest
import torch

from ph_deepsdf.models import AutoDecoder, AutoDecoderConfig


def test_forward_output_shape():
    config = AutoDecoderConfig(
        num_embeddings=4,
        latent_dim=16,
        point_dim=3,
        hidden_dims=(32, 32),
    )
    model = AutoDecoder(config)

    indices = torch.randint(0, config.num_embeddings, (7,), dtype=torch.long)
    points = torch.randn(7, config.point_dim)

    output = model(indices, points)
    assert output.shape == (7, 1)


def test_regularization_loss_subset():
    config = AutoDecoderConfig(num_embeddings=3, latent_dim=8)
    model = AutoDecoder(config)

    subset_indices = torch.tensor([0, 2], dtype=torch.long)
    loss_subset = model.regularization_loss(subset_indices)
    loss_all = model.regularization_loss()

    assert loss_subset >= 0
    assert loss_all >= 0
    assert loss_all != loss_subset


def test_invalid_input_shapes_raise():
    config = AutoDecoderConfig(num_embeddings=2)
    model = AutoDecoder(config)

    with pytest.raises(ValueError):
        model(torch.zeros((2, 1), dtype=torch.long), torch.zeros((2, 3)))

    with pytest.raises(ValueError):
        model(torch.zeros((2,), dtype=torch.long), torch.zeros((2, 4)))

    with pytest.raises(ValueError):
        model(torch.zeros((2,), dtype=torch.long), torch.zeros((3, 3)))
