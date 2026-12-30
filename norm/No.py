import torch
from torch import nn


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

    def loss(self, Y_t_stat, Y_t_non, true):
        return 0

    def normalize(self, X_t):
        return X_t, 0

    def denormalize(self, Y_t_stat, Y_t_non):
        return Y_t_stat
