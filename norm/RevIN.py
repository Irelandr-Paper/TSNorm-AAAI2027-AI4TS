import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.channels = configs.enc_in  # C
        self.gamma = nn.Parameter(torch.ones(self.channels))
        self.beta = nn.Parameter(torch.zeros(self.channels))

    def loss(self, Y_t_stat, Y_t_non, true):
        return 0

    def normalize(self, X_t):
        means = X_t.mean(1, keepdim=True).detach()
        stdev = (X_t.std(dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        X_t_stat = ((X_t - means) / stdev) * self.gamma + self.beta
        return X_t_stat, [means, stdev]

    def denormalize(self, Y_t_stat, Y_t_non):
        means, stdev = Y_t_non[0], Y_t_non[1]
        return ((Y_t_stat - self.beta) / self.gamma) * stdev + means
