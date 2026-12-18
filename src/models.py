import torch
from torch import nn
import math

class LSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden=64, layers=2):
        super().__init__()
        self.net = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                           dropout=0.1 if layers > 1 else 0)
        self.head = nn.Linear(hidden, n_features)
    def forward(self, x):
        y, _ = self.net(x)
        return self.head(y[:, -1])

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0)/d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerForecaster(nn.Module):
    def __init__(self, n_features, hidden=64, heads=4, layers=2):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden_size должен делиться на transformer_heads")
        self.proj = nn.Linear(n_features, hidden)
        self.pos = PositionalEncoding(hidden)
        enc = nn.TransformerEncoderLayer(hidden, heads, hidden*4, batch_first=True,
                                         dropout=0.1, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(hidden, n_features)
    def forward(self, x):
        z = self.encoder(self.pos(self.proj(x)))
        return self.head(z[:, -1])
