"""
EGRA-Net: Edge-Gated Reverse-Attention Network for breast ultrasound lesion segmentation.

Reference implementation of the architecture described in the paper (under review).
The network couples a lightweight ImageNet-pretrained hierarchical encoder (PVTv2-B2) with
two complementary boundary-focused mechanisms:
  * an explicitly-supervised edge stream whose learned boundary features gate feature
    fusion at every decoder scale (Edge-Gated Fusion, EGF), and
  * a reverse-attention cascade that refines the prediction from coarse to fine and
    suppresses the false positives responsible for over-segmentation.
Training additionally uses a boundary-aware objective with deep supervision.

Requirements: torch >= 1.12, timm >= 0.9
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


def _up(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class DSConv(nn.Module):
    """Depthwise-separable conv + BN + ReLU (keeps the decoder lightweight)."""
    def __init__(self, ci, co, k=3, s=1):
        super().__init__()
        self.dw = nn.Conv2d(ci, ci, k, s, k // 2, groups=ci, bias=False)
        self.pw = nn.Conv2d(ci, co, 1, bias=False)
        self.bn = nn.BatchNorm2d(co)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class ECA(nn.Module):
    """Efficient Channel Attention (parameter-free channel re-weighting)."""
    def __init__(self, k=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        y = x.mean((2, 3), keepdim=True)                       # B,C,1,1
        y = self.conv(y.squeeze(-1).transpose(1, 2)).transpose(1, 2).unsqueeze(-1)
        return x * self.sig(y)


class EGF(nn.Module):
    """Edge-Gated Fusion: gate = feat * (1 + sigmoid(conv([feat, reduce(edge)]))).

    The learned edge map amplifies boundary-consistent features and suppresses
    features in the surrounding tissue, at every decoder scale.
    """
    def __init__(self, c):
        super().__init__()
        self.reduce = nn.Conv2d(1, c, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(2 * c, c, 3, padding=1), nn.BatchNorm2d(c), nn.Sigmoid())

    def forward(self, feat, edge):
        e = self.reduce(_up(edge, feat.shape[2:]))
        g = self.gate(torch.cat([feat, e], 1))
        return feat * (1 + g)


class DilatedContext(nn.Module):
    """Lightweight ASPP-style bottleneck (depthwise-separable dilated convs) that
    enlarges the receptive field for lesions of widely varying scale."""
    def __init__(self, ci, co, rates=(1, 6, 12, 18)):
        super().__init__()
        def branch(r):
            if r == 1:
                return nn.Sequential(nn.Conv2d(ci, co, 1, bias=False),
                                     nn.BatchNorm2d(co), nn.ReLU(inplace=True))
            return nn.Sequential(
                nn.Conv2d(ci, ci, 3, padding=r, dilation=r, groups=ci, bias=False),  # depthwise
                nn.Conv2d(ci, co, 1, bias=False),                                     # pointwise
                nn.BatchNorm2d(co), nn.ReLU(inplace=True))
        self.branches = nn.ModuleList([branch(r) for r in rates])
        self.project = nn.Sequential(
            nn.Conv2d(co * len(rates), co, 1, bias=False),
            nn.BatchNorm2d(co), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.project(torch.cat([b(x) for b in self.branches], 1))


class ReverseAttention(nn.Module):
    """Reverse attention: attend to the complement of the current prediction to
    erase false positives and sharpen the boundary, refining coarse -> fine."""
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Sequential(DSConv(c, c), DSConv(c, c))
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, feat, coarse):
        coarse = _up(coarse, feat.shape[2:])
        rev = 1 - torch.sigmoid(coarse)          # reverse (background) attention
        x = self.conv(feat * rev)
        return self.out(x) + coarse              # residual refinement


class DecoderBlock(nn.Module):
    """Upsample -> edge-gated fusion -> skip fusion -> channel attention."""
    def __init__(self, ci, cskip, co):
        super().__init__()
        self.reduce = DSConv(ci, co)
        self.egf = EGF(co)
        self.fuse = DSConv(co + cskip, co)
        self.eca = ECA()

    def forward(self, x, skip, edge):
        x = _up(self.reduce(x), skip.shape[2:])
        x = self.egf(x, edge)
        x = self.fuse(torch.cat([x, skip], 1))
        return self.eca(x)


class EGRANet(nn.Module):
    """Edge-Gated Reverse-Attention Network.

    Args:
        num_classes: number of output channels (1 for binary lesion segmentation).
        encoder:     any timm hierarchical model with features_only support.
        pretrained:  load ImageNet weights for the encoder.

    Forward returns a dict during training:
        {'out': main logits, 'edge': edge logits, 'aux': [deep-supervision logits]}
    Use .predict(x) for a probability map at inference.
    """
    def __init__(self, num_classes=1, encoder='pvt_v2_b2', pretrained=True):
        super().__init__()
        self.encoder = timm.create_model(encoder, features_only=True, pretrained=pretrained)
        c1, c2, c3, c4 = self.encoder.feature_info.channels()   # e.g. [64,128,320,512]

        # explicitly-supervised edge stream (from the two shallowest features)
        self.edge_reduce1 = nn.Conv2d(c1, 32, 1)
        self.edge_reduce2 = nn.Conv2d(c2, 32, 1)
        self.edge_head = nn.Sequential(DSConv(64, 32), nn.Conv2d(32, 1, 1))

        self.bottleneck = DilatedContext(c4, 256)

        self.d3 = DecoderBlock(256, c3, 128)
        self.d2 = DecoderBlock(128, c2, 64)
        self.d1 = DecoderBlock(64, c1, 32)

        self.coarse = nn.Conv2d(128, 1, 1)          # coarse prediction at stride 16
        self.ra2 = ReverseAttention(64)             # refine at stride 8
        self.ra1 = ReverseAttention(32)             # refine at stride 4 (finest)

    def forward(self, x):
        size = x.shape[2:]
        s1, s2, s3, s4 = self.encoder(x)            # strides 4, 8, 16, 32

        # edge stream at stride 4
        e1 = self.edge_reduce1(s1)
        e2 = _up(self.edge_reduce2(s2), s1.shape[2:])
        edge = self.edge_head(torch.cat([e1, e2], 1))

        b = self.bottleneck(s4)
        d3 = self.d3(b, s3, edge)
        p3 = self.coarse(d3)                         # coarse map
        d2 = self.d2(d3, s2, edge)
        p2 = self.ra2(d2, p3)                        # reverse-attention refine
        d1 = self.d1(d2, s1, edge)
        p1 = self.ra1(d1, p2)                        # finest refined map

        return {'out': _up(p1, size),
                'edge': _up(edge, size),
                'aux': [_up(p3, size), _up(p2, size)]}

    @torch.no_grad()
    def predict(self, x):
        self.eval()
        return torch.sigmoid(self.forward(x)['out'])


def build_egranet(num_classes=1, pretrained=True):
    return EGRANet(num_classes=num_classes, pretrained=pretrained)


if __name__ == '__main__':
    model = EGRANet(pretrained=False)
    n = sum(p.numel() for p in model.parameters()) / 1e6
    x = torch.randn(2, 3, 352, 352)
    out = model(x)
    print(f'EGRA-Net parameters: {n:.2f} M')
    print(f"out {tuple(out['out'].shape)} | edge {tuple(out['edge'].shape)} | aux {len(out['aux'])}")
    print(f'prob map {tuple(model.predict(x[:1]).shape)}')
