import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

class StdConv2d(nn.Conv2d):

    def forward(self, x):
        w = self.weight
        (v, m) = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-05)
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)

def conv3x3(cin, cout, stride=1, groups=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=bias, groups=groups)

def conv1x1(cin, cout, stride=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=1, stride=stride, padding=0, bias=bias)

class PreActBottleneck(nn.Module):

    def __init__(self, cin, cout=None, cmid=None, stride=1):
        super().__init__()
        cout = cout or cin
        cmid = cmid or cout // 4
        self.gn1 = nn.GroupNorm(16, cmid, eps=1e-06)
        self.conv1 = conv1x1(cin, cmid, bias=False)
        self.gn2 = nn.GroupNorm(16, cmid, eps=1e-06)
        self.conv2 = conv3x3(cmid, cmid, stride, bias=False)
        self.gn3 = nn.GroupNorm(16, cout, eps=1e-06)
        self.conv3 = conv1x1(cmid, cout, bias=False)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or cin != cout:
            self.downsample = conv1x1(cin, cout, stride, bias=False)
            self.gn_proj = nn.GroupNorm(cout, cout)

    def forward(self, x):
        residual = x
        if hasattr(self, 'downsample'):
            residual = self.downsample(x)
            residual = self.gn_proj(residual)
        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))
        return y + residual

class GaussianAnchorPrior(nn.Module):

    def __init__(self, gridH: int, gridW: int, sigma: float=0.18):
        super().__init__()
        self.gridH = gridH
        self.gridW = gridW
        self.K = gridH * gridW
        self.sigma = sigma
        self.defaultNegativeValue = -20

    def forward(self, H: int, W: int, device):
        (yy, xx) = torch.meshgrid(torch.linspace(0, 1, H, device=device), torch.linspace(0, 1, W, device=device), indexing='ij')
        coords = torch.stack([xx, yy], dim=0)
        cy = torch.linspace(0, 1, self.gridH, device=device)
        cx = torch.linspace(0, 1, self.gridW, device=device)
        (cYY, cXX) = torch.meshgrid(cy, cx, indexing='ij')
        centers = torch.stack([cXX, cYY], dim=0).view(2, self.K, 1, 1)
        diff = coords.unsqueeze(1) - centers
        dist2 = (diff * diff).sum(dim=0)
        A_anchor = -dist2 / (2.0 * self.sigma ** 2 + 1e-08)
        return A_anchor

def LogSoftmaxToProb(A: torch.Tensor):
    return F.softmax(A, dim=1)

def ProbToLog(P: torch.Tensor):
    return torch.log(P.clamp_min(1e-08))

class ProbabilityExchangeModule(nn.Module):

    def __init__(self, freeCh: int):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(16, freeCh, eps=1e-06), nn.ReLU(inplace=True), nn.Conv2d(freeCh, freeCh // 4, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(freeCh // 4, 9, 1, bias=True))

    def forward(self, freeFeat: torch.Tensor):
        w = self.net(freeFeat)
        w = F.softmax(w, dim=1)
        return w

class ProbabilityBiasModule(nn.Module):

    def __init__(self, freeCh: int, K: int):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(16, freeCh, eps=1e-06), nn.ReLU(inplace=True), nn.Conv2d(freeCh, freeCh // 2, 3, padding=1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(freeCh // 2, K, 1, bias=True))

    def forward(self, freeFeat: torch.Tensor):
        return self.net(freeFeat)

class ProbabilitySpaceUpdateBlock(nn.Module):

    def __init__(self, freeCh: int, K: int, bias: bool=True, enablePEM: bool=True):
        super().__init__()
        self.K = K
        self.bias = bias
        self.enablePEM = enablePEM
        if enablePEM:
            self.weightNet = ProbabilityExchangeModule(freeCh)
            self.diffuseScale = nn.Parameter(torch.tensor(-3.0))
        if bias:
            self.unaryNet = ProbabilityBiasModule(freeCh, K)
            self.unaryScale = nn.Parameter(torch.tensor(-3.0))

    def forward(self, A: torch.Tensor, freeFeat: torch.Tensor):
        (B, K, H, W) = A.shape
        assert K == self.K
        if self.enablePEM:
            neigh = F.unfold(A, kernel_size=3, padding=1)
            neigh = neigh.view(B, K, 9, H, W)
            w = self.weightNet(freeFeat)
            A_diff = (neigh * w.unsqueeze(1)).sum(dim=2)
            A = A + torch.sigmoid(self.diffuseScale) * (A_diff - A)
        if self.bias:
            b = self.unaryNet(freeFeat)
            A = A + torch.sigmoid(self.unaryScale) * b
        return A

class FeatureProbabilityCoUpdateStage(nn.Module):

    def __init__(self, freeInChannel, freeOutChannel, K, stride, repeat, bias=True, enablePEM=True):
        super().__init__()
        self.repeat = repeat
        self.freeFeatureCNNBlock = nn.Sequential(PreActBottleneck(freeInChannel, freeOutChannel, stride=stride), *[PreActBottleneck(freeOutChannel) for _ in range(repeat - 1)])
        self.probabilityUpdateBlock = nn.Sequential(*[ProbabilitySpaceUpdateBlock(freeOutChannel, K, bias=bias, enablePEM=enablePEM) for _ in range(repeat)])

    def forward(self, freeFeat: torch.Tensor, A: torch.Tensor):
        for i in range(self.repeat):
            freeFeat = self.freeFeatureCNNBlock[i](freeFeat)
            A = self.probabilityUpdateBlock[i](A, freeFeat)
        return (freeFeat, A)

class UnifiedProbabilityExplanationHead(nn.Module):

    def __init__(self, K: int):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(K, 64, 3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm2d(64), nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm2d(32), nn.Conv2d(32, 1, 1))

    def forward(self, P):
        return self.head(P)

def UpsampleProb(P: torch.Tensor, scale: int):
    P = F.interpolate(P, scale_factor=scale, mode='bilinear', align_corners=False)
    return P / P.sum(dim=1, keepdim=True).clamp_min(1e-08)

class Conv2dReLU(nn.Sequential):

    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, use_batchnorm=True):
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=not use_batchnorm)
        relu = nn.ReLU(inplace=True)
        bn = nn.BatchNorm2d(out_channels)
        super(Conv2dReLU, self).__init__(conv, bn, relu)

class DecoderConv(nn.Module):

    def __init__(self, inDim, outDim):
        super().__init__()
        self.convBlock = nn.Sequential(Conv2dReLU(in_channels=inDim, out_channels=outDim, kernel_size=3, padding=1), Conv2dReLU(in_channels=outDim, out_channels=outDim, kernel_size=3, padding=1))

    def forward(self, x):
        x = self.convBlock(x)
        return x

class ProbabilityReasoningModule(nn.Module):

    def __init__(self, K=64, embededDim=64, blockSize=2, numHeads=4):
        super().__init__()
        assert embededDim % numHeads == 0
        assert embededDim % 4 == 0
        self.K = K
        self.blockSize = blockSize
        self.embededDim = embededDim
        self.numHeads = numHeads
        self.headDim = embededDim // numHeads
        self.probEmbed = nn.Sequential(nn.LayerNorm(K), nn.Linear(K, embededDim))
        self.qProj = nn.Linear(embededDim, embededDim)
        self.kProj = nn.Linear(embededDim, embededDim)
        self.vProj = nn.Linear(embededDim, embededDim)
        self.outProj = nn.Linear(embededDim, K)
        self.resScale = nn.Parameter(torch.tensor(-2.0))

    def _build_rope(self, H, W, device, dtype):
        dim = self.headDim
        half = dim // 2
        quarter = half // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(quarter, device=device, dtype=dtype) / quarter)
        (yy, xx) = torch.meshgrid(torch.arange(H, device=device, dtype=dtype), torch.arange(W, device=device, dtype=dtype), indexing='ij')
        pos_x = xx.reshape(-1, 1) * freq
        pos_y = yy.reshape(-1, 1) * freq
        (sin_x, cos_x) = (pos_x.sin(), pos_x.cos())
        (sin_y, cos_y) = (pos_y.sin(), pos_y.cos())
        sin = torch.cat([sin_x, sin_y], dim=1)
        cos = torch.cat([cos_x, cos_y], dim=1)
        return (sin, cos)

    def _apply_rope(self, x, sin, cos):
        (x1, x2) = (x[..., :sin.shape[-1]], x[..., sin.shape[-1]:])
        x_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return x_rot

    def forward(self, A: torch.Tensor, G: torch.Tensor=None):
        (B, K, H, W) = A.shape
        bs = self.blockSize
        assert K == self.K and H % bs == 0 and (W % bs == 0)
        P = torch.softmax(A, dim=1)
        if G is None:
            G = torch.ones((B, 1, H, W), device=A.device, dtype=A.dtype)
        else:
            G = torch.sigmoid(G)
        (Hb, Wb) = (H // bs, W // bs)
        Pblk = P.view(B, K, Hb, bs, Wb, bs)
        Gblk = G.view(B, 1, Hb, bs, Wb, bs)
        Z = Gblk.sum(dim=(3, 5), keepdim=True) + 1e-06
        Gblk = Gblk / Z
        Pblock = (Pblk * Gblk).sum(dim=(3, 5))
        Pblock = Pblock.permute(0, 2, 3, 1).reshape(B, Hb * Wb, K)
        probTok = self.probEmbed(torch.log(Pblock + 1e-08))
        q = self.qProj(probTok)
        k = self.kProj(probTok)
        v = self.vProj(probTok)

        def split(x):
            return x.view(B, -1, self.numHeads, self.headDim).transpose(1, 2)
        (q, k, v) = (split(q), split(k), split(v))
        (sin, cos) = self._build_rope(Hb, Wb, A.device, A.dtype)
        sin = sin.view(1, 1, Hb * Wb, -1)
        cos = cos.view(1, 1, Hb * Wb, -1)
        q = self._apply_rope(q, sin, cos)
        k = self._apply_rope(k, sin, cos)
        attn = q @ k.transpose(-2, -1) / math.sqrt(self.headDim)
        attn = torch.softmax(attn, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, Hb * Wb, self.embededDim)
        deltaBlk = self.outProj(out).view(B, Hb, Wb, K).permute(0, 3, 1, 2)
        delta = deltaBlk.repeat_interleave(bs, dim=2).repeat_interleave(bs, dim=3)
        return A + torch.sigmoid(self.resScale) * delta

@dataclass
class PANetConfig:
    K: int = 64
    baseChannel: int = 64
    encRepeat: List[int] = field(default_factory=lambda : [2, 3, 4, 5])
    encSARepeat: List[int] = field(default_factory=lambda : [2, 3])
    decRepeat: List[int] = field(default_factory=lambda : [2, 2, 2])

class PANet(nn.Module):

    def __init__(self, config: PANetConfig):
        super().__init__()
        self.config = config
        self.root = nn.Sequential(OrderedDict([('conv', StdConv2d(3, self.config.baseChannel, kernel_size=5, stride=1, bias=False, padding=2)), ('gn', nn.GroupNorm(16, self.config.baseChannel, eps=1e-06)), ('relu', nn.ReLU(inplace=True))]))
        grid = int(math.sqrt(self.config.K))
        assert grid * grid == self.config.K, 'K must be a perfect square.'
        self.anchorPrior = GaussianAnchorPrior(gridH=grid, gridW=grid, sigma=0.18)
        self.enc112 = FeatureProbabilityCoUpdateStage(freeInChannel=self.config.baseChannel, freeOutChannel=self.config.baseChannel * 2, K=self.config.K, stride=2, repeat=self.config.encRepeat[0], bias=False, enablePEM=True)
        self.enc56 = FeatureProbabilityCoUpdateStage(freeInChannel=self.config.baseChannel * 2, freeOutChannel=self.config.baseChannel * 4, K=self.config.K, stride=2, repeat=self.config.encRepeat[1], bias=False, enablePEM=True)
        self.enc28 = FeatureProbabilityCoUpdateStage(freeInChannel=self.config.baseChannel * 4, freeOutChannel=self.config.baseChannel * 8, K=self.config.K, stride=2, repeat=self.config.encRepeat[2], bias=False, enablePEM=True)
        self.sa28 = nn.Sequential(*[ProbabilityReasoningModule(K=self.config.K, embededDim=self.config.K, blockSize=2, numHeads=4) for _ in range(self.config.encSARepeat[0])])
        self.enc14 = FeatureProbabilityCoUpdateStage(freeInChannel=self.config.baseChannel * 8, freeOutChannel=self.config.baseChannel * 8, K=self.config.K, stride=2, repeat=self.config.encRepeat[3], bias=False, enablePEM=True)
        self.sa14 = nn.Sequential(*[ProbabilityReasoningModule(K=self.config.K, embededDim=self.config.K, blockSize=2, numHeads=4) for _ in range(self.config.encSARepeat[1])])
        self.evidenceConcactConvPre28 = DecoderConv(inDim=self.config.baseChannel * 16, outDim=self.config.baseChannel * 8)
        self.dec28 = FeatureProbabilityCoUpdateStage(freeInChannel=self.config.baseChannel * 8, freeOutChannel=self.config.baseChannel * 4, K=self.config.K, stride=1, repeat=self.config.decRepeat[0], bias=False, enablePEM=True)
        self.evidenceConcactConvPre56 = DecoderConv(inDim=self.config.baseChannel * 8, outDim=self.config.baseChannel * 4)
        self.dec56 = FeatureProbabilityCoUpdateStage(freeInChannel=self.config.baseChannel * 4, freeOutChannel=self.config.baseChannel * 2, K=self.config.K, stride=1, repeat=self.config.decRepeat[1], bias=False, enablePEM=True)
        self.evidenceConcactConvPre112 = DecoderConv(inDim=self.config.baseChannel * 4, outDim=self.config.baseChannel * 2)
        self.dec112 = FeatureProbabilityCoUpdateStage(freeInChannel=self.config.baseChannel * 2, freeOutChannel=self.config.baseChannel, K=self.config.K, stride=1, repeat=self.config.decRepeat[2], bias=False, enablePEM=True)
        self.unifiedSegHead = UnifiedProbabilityExplanationHead(K=self.config.K)
        self.finalHead = nn.Sequential(nn.Conv2d(self.config.baseChannel, 16, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm2d(16), nn.Conv2d(16, 1, kernel_size=3, padding=1))

    def load_state_dict(self, state_dict, strict: bool=True, assign: bool=False):
        remapped = {}
        for (key, value) in state_dict.items():
            key = key.replace('.manifoldProbUpdateBlock.', '.probabilityUpdateBlock.')
            remapped[key] = value
        return super().load_state_dict(remapped, strict=strict, assign=assign)

    def forwardInternal(self, x: torch.Tensor):
        if x.shape[1] != 3:
            x = x.repeat(1, 3, 1, 1)
        (B, C, H, W) = x.shape
        device = x.device
        freeFeat224 = self.root(x)
        A224 = self.anchorPrior(H, W, device).repeat(B, 1, 1, 1)
        P224 = LogSoftmaxToProb(A224)
        P112 = F.avg_pool2d(P224, kernel_size=2, stride=2)
        A112 = ProbToLog(P112)
        (freeFeat112, A112) = self.enc112(freeFeat224, A112)
        P112 = LogSoftmaxToProb(A112)
        P56 = F.avg_pool2d(P112, kernel_size=2, stride=2)
        A56 = ProbToLog(P56)
        (freeFeat56, A56) = self.enc56(freeFeat112, A56)
        P56 = LogSoftmaxToProb(A56)
        P28 = F.avg_pool2d(P56, kernel_size=2, stride=2)
        A28 = ProbToLog(P28)
        (freeFeat28, A28) = self.enc28(freeFeat56, A28)
        for i in range(self.config.encSARepeat[0]):
            P28 = LogSoftmaxToProb(A28)
            EncSeg28 = self.unifiedSegHead(P28).detach()
            A28 = self.sa28[i](A28, EncSeg28)
        P28 = LogSoftmaxToProb(A28)
        P14 = F.avg_pool2d(P28, kernel_size=2, stride=2)
        A14 = ProbToLog(P14)
        (embed, A14) = self.enc14(freeFeat28, A14)
        for i in range(self.config.encSARepeat[1]):
            P14 = LogSoftmaxToProb(A14)
            EncSeg14 = self.unifiedSegHead(P14).detach()
            A14 = self.sa14[i](A14, EncSeg14)
        P14 = LogSoftmaxToProb(A14)
        seg14 = self.unifiedSegHead(P14)
        P28D = UpsampleProb(P14, scale=2)
        A28D = ProbToLog(P28D)
        embed = F.interpolate(embed, scale_factor=2, mode='bilinear', align_corners=False)
        embed = self.evidenceConcactConvPre28(torch.cat([freeFeat28, embed], dim=1))
        (embed, A28D) = self.dec28(embed, A28D)
        P28D = LogSoftmaxToProb(A28D)
        seg28 = self.unifiedSegHead(P28D)
        P56D = UpsampleProb(P28D, scale=2)
        A56D = ProbToLog(P56D)
        embed = F.interpolate(embed, scale_factor=2, mode='bilinear', align_corners=False)
        embed = self.evidenceConcactConvPre56(torch.cat([freeFeat56, embed], dim=1))
        (embed, A56D) = self.dec56(embed, A56D)
        P56D = LogSoftmaxToProb(A56D)
        seg56 = self.unifiedSegHead(P56D)
        P112D = UpsampleProb(P56D, scale=2)
        A112D = ProbToLog(P112D)
        embed = F.interpolate(embed, scale_factor=2, mode='bilinear', align_corners=False)
        embed = self.evidenceConcactConvPre112(torch.cat([freeFeat112, embed], dim=1))
        (embed, A112D) = self.dec112(embed, A112D)
        P112D = LogSoftmaxToProb(A112D)
        seg112 = self.unifiedSegHead(P112D)
        P224D = F.interpolate(P112D, scale_factor=2, mode='bilinear', align_corners=False)
        finalSeg = self.finalHead(P224D)
        return [seg14, seg28, seg56, seg112, finalSeg]

    def forward(self, x: torch.Tensor):
        segs = self.forwardInternal(x)
        if torch.is_grad_enabled():
            return segs
        else:
            return segs[-1]

PEM = ProbabilityExchangeModule
PBM = ProbabilityBiasModule
PRM = ProbabilityReasoningModule
UPEHead = UnifiedProbabilityExplanationHead
ManifoldOnlySegNetConfig = PANetConfig
ManifoldOnlySegNet = PANet
