"""5G NR polar encoder and CRC-aided SCL decoder.

Input: information bits or log-likelihood ratios.
Output: codewords or decoded bits with the CRC status.
"""

import torch

from sionna.phy.fec.polar import Polar5GEncoder
from sionna.phy.fec.polar.decoding import Polar5GDecoder


def polar5g_encode(bits_tensor: torch.Tensor, encoder: Polar5GEncoder) -> torch.Tensor:
    """Polar 5G NR channel encoding."""
    return encoder(bits_tensor)


def polar5g_decode(llrs: torch.Tensor, decoder: Polar5GDecoder) -> torch.Tensor:
    """Polar 5G NR SCL decoding with CRC."""
    result = decoder(llrs)
    return result[0] if isinstance(result, (tuple, list)) else result


def polar5g_decode_with_crc(llrs: torch.Tensor, decoder: Polar5GDecoder):
    """Same as polar5g_decode(), but also returns the CRC pass/fail of each codeword."""
    result = decoder(llrs)
    if not isinstance(result, (tuple, list)):
        raise RuntimeError(
            "polar5g_decode_with_crc() requires a decoder created with "
            "return_crc_status=True."
        )
    bits_hat, crc_status = result
    return bits_hat, crc_status.bool()
