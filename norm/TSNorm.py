import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np


def max_min_norm(data, dim, epsilon=1e-5):
    data_max = data.max(dim=dim, keepdim=True)[0].detach()  # [B, 1, 1]
    data_min = data.min(dim=dim, keepdim=True)[0].detach()  # [B, 1, 1]
    data_norm = (data - data_min) / (data_max - data_min + epsilon)  # [0, 1)
    return data_norm


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.setting = configs.setting
        self.seq_len = configs.seq_len  # L
        self.pred_len = configs.pred_len  # H
        self.channels = configs.enc_in  # C
        self.K = self.channels // 2 + 1  # K
        self.epsilon = 1e-5
        # Non-stationary frequency components filtering
        self.window_len = configs.window_len  # W
        self.sliding = ComplexGaussianMovingAvg(K=self.K, kernel_size=self.window_len)
        self.prob_fre_mask = ProbFrequencyMask(gumbel_temp=1., epsilon=self.epsilon, hard=False, trainable=True)
        self.fre_mask = None
        # Non-stationary frequency components forecast (Real and Imag parts are processed separately)
        self.layers = configs.n_layers
        self.hidden = configs.n_hidden
        self.dropout = configs.n_drop
        self.nonf_real = NonForecast(self.seq_len, self.pred_len, self.layers, self.hidden, self.dropout)
        self.nonf_imag = NonForecast(self.seq_len, self.pred_len, self.layers, self.hidden, self.dropout)
        self.gamma = nn.Parameter(torch.ones(self.K, dtype=torch.complex64))  # Frequency non-stationary factors
        self.beta = nn.Parameter(torch.zeros(self.K, dtype=torch.complex64))

    def normalize(self, X_t):
        # Instance Norm
        means = X_t.mean(1, keepdim=True).detach()
        stdev = (X_t.std(dim=1, keepdim=True, unbiased=False) + self.epsilon).detach()
        X_t = (X_t - means) / stdev

        B, L, C = X_t.shape
        X_f = torch.fft.rfft(X_t, dim=-1, norm="ortho")  # Convert to frequency domain [B, L, K]

        # Non-stationary frequency components filtering
        self.fre_mask = self.non_filter(X_f)  # [B, 1, K]
        X_f_non = X_f * self.fre_mask  # Non-stationary frequency components for non_forecast
        X_t_non = torch.fft.irfft(X_f_non, n=C, dim=-1, norm="ortho")  # Convert to time domain [B, L, C]
        X_t_stat = X_t - X_t_non  # Stationary frequency components for backbone

        # Non-stationary frequency components forecast
        Y_f_non = self.non_forecast(X_f_non, X_f)  # MLP
        Y_t_non = torch.fft.irfft(Y_f_non, n=C, dim=-1, norm="ortho")  # Convert to time domain
        return X_t_stat, (Y_t_non, [means, stdev])

    def non_filter(self, X_f):
        # Adaptive smoothing
        X_f = self.sliding(X_f)

        # Calculate the coefficient of variation of the amplitude (CV = std/mean)
        amplitudes = torch.abs(X_f)  # [B, L, K] K = C//2 + 1
        amp_mean = amplitudes.mean(dim=1, keepdim=True)
        amp_std = amplitudes.std(dim=1, keepdim=True)
        amp_cv = torch.where(amp_mean > self.epsilon, amp_std / amp_mean, torch.zeros_like(amp_mean))  # [0, +∞)

        # Max-min normalization + Mask generating
        amp_cv_norm = max_min_norm(amp_cv, -1, self.epsilon)  # [0, 1)
        fre_mask = self.prob_fre_mask(amp_cv_norm)
        return fre_mask  # [B, 1, K]

    def non_forecast(self, non, ori):
        non = non.transpose(1, 2)  # B, L, K -> B, K, L
        ori = ori.transpose(1, 2)
        real = self.nonf_real(non.real, ori.real)  # forecast in real & imag
        imag = self.nonf_imag(non.imag, ori.imag)
        Y_f_non = torch.view_as_complex(torch.stack([real, imag], dim=-1))
        Y_f_non = Y_f_non.transpose(1, 2) * self.gamma + self.beta  # B, K, H -> B, H, K
        return Y_f_non

    def denormalize(self, Y_t_stat, Y_t_non):
        # Inverse Instance Norm
        means, stdev = Y_t_non[1]
        Y_t = Y_t_stat + Y_t_non[0]
        return Y_t * stdev + means

    def loss(self, Y_t_stat, Y_t_non, true):
        Y_t = self.denormalize(Y_t_stat, Y_t_non)

        # Variable dimension rFFT [B, H, K]
        Y_f = torch.fft.rfft(Y_t, dim=-1, norm="ortho")
        true_f = torch.fft.rfft(true, dim=-1, norm="ortho")

        # Constraining cross-variable dependency
        loss_non = ((Y_f - true_f).abs()).mean()
        return loss_non


class ProbFrequencyMask(nn.Module):
    def __init__(self, gumbel_temp=1., epsilon=1e-5, hard=False, trainable=True):
        super(ProbFrequencyMask, self).__init__()
        # Learnable gumbel temperature
        self.log_gumbel_temp = nn.Parameter(torch.log(torch.tensor(gumbel_temp)), requires_grad=trainable)
        self.hard = hard
        self.epsilon = epsilon

    @property
    def gumbel_temp(self):
        return torch.exp(self.log_gumbel_temp)  # Ensure positive value

    def forward(self, P):
        """
        Input: P - amp_cv_norm [B, 1, K] (K = C//2 +1)
        Output: mask [B, 1, K]
        """
        b, t, k = P.shape
        P = torch.clamp(P, self.epsilon, 1 - self.epsilon)  # (0, 1)

        # Frequency independent sampling
        flatten_matrix = rearrange(P, 'b t k -> (b t k) 1')
        r_flatten_matrix = 1 - flatten_matrix

        # log odds (-∞, +∞)
        log_flatten_matrix = torch.log(flatten_matrix / r_flatten_matrix)
        log_r_flatten_matrix = torch.log(r_flatten_matrix / flatten_matrix)
        logits = torch.concat([log_flatten_matrix, log_r_flatten_matrix], dim=-1)  # [B*1*K, 2]

        # Gumbel-Softmax soft mask
        resample_matrix = F.gumbel_softmax(logits, tau=self.gumbel_temp, hard=self.hard)
        mask = rearrange(resample_matrix[..., 0], '(b t k) -> b t k', b=b, t=t, k=k)
        return mask  # [B, 1, K]


class ComplexGaussianMovingAvg(nn.Module):
    def __init__(self, K, kernel_size, padding_mode='replicate', stride=1, sigma=None, trainable=True):
        super(ComplexGaussianMovingAvg, self).__init__()
        self.K = K
        self.kernel_size = kernel_size
        self.stride = stride
        self.trainable = trainable

        # Gaussian window
        if sigma is None:
            sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
        x = torch.arange(kernel_size).float() - (kernel_size - 1) / 2.0
        gauss_kernel = torch.exp(-x.pow(2) / (2 * sigma ** 2))
        gauss_kernel = gauss_kernel / gauss_kernel.sum()

        real = gauss_kernel.repeat(K, 1, 1)
        complex_weight = torch.complex(
            real,  # Real part
            torch.zeros_like(real)  # Imag part 0
        )
        self.weight = nn.Parameter(complex_weight, requires_grad=trainable)  # Real & Imag

        self.padding = (kernel_size - 1) // 2
        self.padding_mode = padding_mode

    def forward(self, x):
        """
        Input: x: Complex tensor，shape [B, L, K]
        Output: Smoothing result，shape [B, L, K]
        """
        x = x.permute(0, 2, 1)  # [B, K, L]

        if self.padding_mode != 'none':
            x = F.pad(x, (self.padding, self.padding), mode=self.padding_mode)

        x_smoothed = F.conv1d(
            x,
            weight=self.weight,
            groups=self.K,
            stride=self.stride
        )

        return x_smoothed.permute(0, 2, 1)  # [B, L, K]


class NonForecast(nn.Module):
    def __init__(self, seq_len, pred_len, layers, hidden, dropout):
        super(NonForecast, self).__init__()
        self.embed_non = nn.Linear(seq_len, hidden)
        self.embed_ori = nn.Linear(seq_len, hidden)
        self.act = nn.LeakyReLU()
        self.ffn = nn.Sequential(*[MLP(hidden * 2, dropout) for _ in range(layers)])
        self.pred = nn.Linear(hidden * 2, pred_len)

    def forward(self, non, ori):  # Real or Imag MLP forecast  B, K, L
        input_embed = torch.cat([self.embed_non(non), self.embed_ori(ori)], dim=-1)
        Y_f_non = self.pred(self.ffn(self.act(input_embed)))
        return Y_f_non


class MLP(nn.Module):
    def __init__(self, hidden, dropout=0.15):
        super(MLP, self).__init__()
        self.linear1 = nn.Linear(hidden, hidden)
        self.linear2 = nn.Linear(hidden, hidden)
        self.act = nn.LeakyReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # shape: B, C, D
        hidden = self.linear2(self.drop(self.act(self.linear1(x))))
        return hidden + x  # res
