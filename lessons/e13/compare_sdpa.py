import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import math

from dataclasses import dataclass

class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embed % config.n_head == 0 
        self.attn = nn.Linear(config.n_embed, 3*config.n_embed, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embed, config.n_embed, bias=config.bias)
        self.n_embed = config.n_embed
        self.n_head = config.n_head
        self.dropout = config.dropout
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.register_buffer("mask_bias", torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B,T,C = x.size()
        q, k, v = self.attn(x).split(self.n_embed, dim=2)
        q = q.view(B, T, self.n_head, self.n_embed // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.n_embed // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.n_embed // self.n_head).transpose(1, 2)
        att = q @ k.transpose(-1, -2) / (1.0 * math.sqrt(k.size(-1)))
        att = att.masked_fill(self.mask_bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim = -1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))

        return y

class FlashAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = nn.Linear(config.n_embed, 3*config.n_embed, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embed, config.n_embed, bias=config.bias)
        self.n_embed = config.n_embed
        self.n_head = config.n_head
        self.dropout = config.dropout
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.flash_attn = F.scaled_dot_product_attention
        # self.register_buffer("mask_bias", torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.attn(x).split(self.n_embed, dim=2)
        q = q.view(B, T, self.n_head, self.n_embed // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.n_embed // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.n_embed // self.n_head).transpose(1, 2)
        y = self.flash_attn(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True, scale=None, enable_gqa=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))

        return y

@dataclass
class GPTConfig:
    block_size: int = 8
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 2
    n_embed: int = 16
    dropout: float = 0.0
    bias: bool = True

def main():
    config = GPTConfig()
    mha = MultiHeadAttention(config)
    flash = FlashAttention(config)
    res = flash.load_state_dict(mha.state_dict(), strict=False)
    assert len(res.missing_keys) == 0, f"Weight Not Loaded {res.missing_keys}"

    torch.manual_seed(67)
    x = torch.randn(2, 4, 16)

    mha.eval()
    flash.eval()
    with torch.no_grad():
        output_mha = mha(x)
        output_flash = flash(x)
        assert output_mha.shape == output_flash.shape == x.shape
        assert torch.isfinite(output_mha).all()
        print(f"The maxium abs  difference between 2 model is {(output_mha - output_flash).abs().max()}")
        print(f"Allclose between 2 model is {torch.allclose(output_mha, output_flash, atol=1e-6, rtol=1e-5)}")

if __name__ == "__main__":
    main()