"""QAM mapping, demapping, and the AWGN channel.

Input: bits or received symbols.
Output: symbols or log-likelihood ratios.
"""

import numpy as np
import torch

from sionna.phy.mapping import Mapper, Demapper


MODULATION_ORDER = {
    "4QAM":  2,
    "16QAM": 4,
}


def constellation_map(bits_tensor: torch.Tensor, mapper: Mapper) -> torch.Tensor:
    """Constellation mapping (QAM)."""
    return mapper(bits_tensor)


def awgn_channel(symbols: torch.Tensor, no: float) -> torch.Tensor:
    """Complex AWGN channel."""
    noise_std = np.sqrt(no / 2)
    noise = noise_std * (
        torch.randn_like(symbols.real) + 1j * torch.randn_like(symbols.imag)
    )
    return symbols + noise


def constellation_demap(
    rx_symbols: torch.Tensor, no: float, demapper: Demapper, device: torch.device
) -> torch.Tensor:
    """Soft constellation demapping to log-likelihood ratios."""
    return demapper(rx_symbols, torch.tensor(no, device=device))
