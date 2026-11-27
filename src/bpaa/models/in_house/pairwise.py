"""in_house inference components."""
import torch
from torch import nn

class PairwiseBiasProjection(nn.Module):
    """Project the sequence lookup to all heads or one recurrent channel."""

    def __init__(self, config):
        super().__init__()
        self.num_channels = config.num_attention_heads if config.pairwise_bias_mode == 'all' else 1
        width = config.num_attention_heads // 2
        if width < 1:
            raise ValueError('An injected pairing prior requires at least two attention heads.')
        self.dense1 = nn.Linear(1, width)
        self.activation = nn.GELU()
        self.dense2 = nn.Linear(width, self.num_channels)
        a, c, g, u = config.pairwise_base_token_ids
        lookup = torch.zeros(config.vocab_size, config.vocab_size)
        for left, right, value in ((a, u, 2.0), (u, a, 2.0), (c, g, 3.0), (g, c, 3.0), (g, u, config.pairwise_alpha), (u, g, config.pairwise_alpha)):
            lookup[left, right] = value
        self.register_buffer('pairwise_bias_map', lookup, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        prior = self.pairwise_bias_map[input_ids.unsqueeze(2), input_ids.unsqueeze(1)]
        hidden = self.dense1(prior.unsqueeze(-1).to(self.dense1.weight.dtype))
        return self.dense2(self.activation(hidden)).permute(0, 3, 1, 2)
