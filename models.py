"""All models map [B, 2, 192, 192] (FLAIR, T1ce) -> logits [B, 3, 192, 192] (WT, TC, ET).
`python models.py` prints params / GFLOPs / peak training memory and checks the cross-fusion attention maps."""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- U-Net / Attention U-Net (ported from legacy/) ----------
def double_conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class AttentionGate(nn.Module):  # Oktay et al. 2018 additive gate; g = upsampled decoder feature, same size as skip x
    def __init__(self, c, ci):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(c, ci, 1), nn.BatchNorm2d(ci))
        self.wx = nn.Sequential(nn.Conv2d(c, ci, 1), nn.BatchNorm2d(ci))
        self.psi = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(ci, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        return x * self.psi(self.wg(g) + self.wx(x))


class UNet(nn.Module):
    def __init__(self, attention=False, feats=(32, 64, 128, 256)):
        super().__init__()
        self.downs = nn.ModuleList(double_conv(i, o) for i, o in zip((2,) + feats[:-1], feats))
        self.bottleneck = double_conv(feats[-1], 2 * feats[-1])
        self.ups = nn.ModuleList(nn.ConvTranspose2d(2 * f, f, 2, 2) for f in reversed(feats))
        self.decs = nn.ModuleList(double_conv(2 * f, f) for f in reversed(feats))
        self.gates = nn.ModuleList(AttentionGate(f, f // 2) for f in reversed(feats)) if attention else None
        self.head = nn.Conv2d(feats[0], 3, 1)

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for i, (up, dec) in enumerate(zip(self.ups, self.decs)):
            x, skip = up(x), skips[-1 - i]
            if self.gates:
                skip = self.gates[i](x, skip)
            x = dec(torch.cat([skip, x], 1))
        return self.head(x)


# ---------- Dual-encoder UX-Net (Tang et al. 2025, adapted to 2D FLAIR + T1ce) ----------
class LN2d(nn.LayerNorm):  # LayerNorm over the channels of [B, C, H, W]
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class UXBlock(nn.Module):  # x + PW2(GELU(PW1(LN(DWConv7x7(x))))), 4x expansion
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))

    def forward(self, x):
        return x + self.mlp(self.dw(x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def ux_encoder(C):  # stem 7x7/2 then 2x2/2 downsampling; 2 UX blocks per stage -> [C[i], 96 / 2^i, 96 / 2^i]
    return nn.ModuleList(nn.Sequential(*([nn.Conv2d(1, C[0], 7, 2, 3), LN2d(C[0])] if i == 0 else
                                         [LN2d(C[i - 1]), nn.Conv2d(C[i - 1], C[i], 2, 2)]), UXBlock(C[i]), UXBlock(C[i]))
                         for i in range(len(C)))


class ResBlock(nn.Module):  # two Conv3x3-InstanceNorm(-LeakyReLU), 1x1 conv shortcut when channels change
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm2d(cout, affine=True),
                                  nn.LeakyReLU(0.01), nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                                  nn.InstanceNorm2d(cout, affine=True))
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x):
        return F.leaky_relu(self.body(x) + self.skip(x), 0.01)


class CrossAttention(nn.Module):  # channel-wise cross-attention A <- B: Q from A, K and V from B; attn is [C/h x C/h]
    def __init__(self, c, heads):
        super().__init__()
        self.heads, self.norm_a, self.norm_b = heads, LN2d(c), LN2d(c)
        self.q = nn.Sequential(nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 3, padding=1, groups=c))
        self.kv = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c))
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, a, b):
        B, C, H, W = a.shape
        q, (k, v) = self.q(self.norm_a(a)), self.kv(self.norm_b(b)).chunk(2, 1)
        q, k, v = (t.reshape(B, self.heads, C // self.heads, H * W) for t in (q, k, v))
        attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1) * self.temperature).softmax(-1)
        return self.proj((attn @ v).reshape(B, C, H, W)) + a, attn


class CrossFusion(nn.Module):  # FLAIR <- T1ce and T1ce <- FLAIR, concat, 1x1 conv
    def __init__(self, c, heads):
        super().__init__()
        self.f_from_t, self.t_from_f, self.out = CrossAttention(c, heads), CrossAttention(c, heads), nn.Conv2d(2 * c, c, 1)

    def forward(self, f, t):
        (a, attn_a), (b, attn_b) = self.f_from_t(f, t), self.t_from_f(t, f)
        return self.out(torch.cat([a, b], 1)), [attn_a, attn_b]


class ConcatFusion(nn.Module):  # parameter-matched to CrossFusion, no attention: 1x1 conv + residual pointwise MLP
    def __init__(self, c, heads):
        super().__init__()
        self.out = nn.Conv2d(2 * c, c, 1)
        self.mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))

    def forward(self, f, t):
        x = self.out(torch.cat([f, t], 1))
        return x + self.mlp(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), []


class DualUXNet(nn.Module):
    def __init__(self, fusion='cross', C=(48, 96, 192, 384), heads=(1, 2, 4, 8)):
        super().__init__()
        self.enc_f, self.enc_t = ux_encoder(C), ux_encoder(C)  # FLAIR / T1ce, no weight sharing
        self.fuse = nn.ModuleList({'cross': CrossFusion, 'concat': ConcatFusion}[fusion](c, h) for c, h in zip(C, heads))
        self.e0 = ResBlock(2, 32)  # full-resolution skip from the raw inputs (paper eq. 20)
        D = (32,) + C  # channels of e0..e4
        self.ups = nn.ModuleList(nn.ConvTranspose2d(D[i + 1], D[i], 2, 2) for i in reversed(range(4)))
        self.decs = nn.ModuleList(ResBlock(2 * D[i], D[i]) for i in reversed(range(4)))
        self.head = nn.Conv2d(32, 3, 1)
        self.keep_attn, self.last_attn = False, []

    def forward(self, x):
        f, t, skips, attn = x[:, :1], x[:, 1:], [self.e0(x)], []
        for enc_f, enc_t, fuse in zip(self.enc_f, self.enc_t, self.fuse):
            f, t = enc_f(f), enc_t(t)
            e, a = fuse(f, t)
            skips.append(e)
            attn += a
        if self.keep_attn:
            self.last_attn = [a.detach() for a in attn]
        d = skips.pop()  # d4 = e4
        for up, dec in zip(self.ups, self.decs):
            d = dec(torch.cat([skips.pop(), up(d)], 1))
        return self.head(d)


MODELS = {'unet': lambda: UNet(), 'attn_unet': lambda: UNet(attention=True),
          'uxnet_concat': lambda: DualUXNet('concat'), 'uxnet_cross': lambda: DualUXNet('cross')}


def get_model(name):
    return MODELS[name]()


if __name__ == '__main__':
    from torch.utils.flop_counter import FlopCounterMode
    torch.manual_seed(42)
    print(f"{'model':14}{'params (M)':>11}{'GFLOPs/slice':>14}  {'output':18}{'peak GPU mem, fwd+bwd bs8 AMP':>30}")
    params = {}
    for name in MODELS:
        m = get_model(name).cuda()
        params[name] = sum(p.numel() for p in m.parameters()) / 1e6
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            out = m.eval()(torch.zeros(1, 2, 192, 192, device='cuda'))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda', dtype=torch.float16):
            loss = m.train()(torch.randn(8, 2, 192, 192, device='cuda')).float().mean()
        loss.backward()
        print(f'{name:14}{params[name]:11.2f}{fc.get_total_flops() / 1e9:14.2f}  '
              f'{str(tuple(out.shape)):18}{torch.cuda.max_memory_allocated() / 2**30:26.2f} GiB')
        del m, out, loss
    pc, px = params['uxnet_concat'], params['uxnet_cross']
    print(f'param match: uxnet_concat {pc:.3f}M vs uxnet_cross {px:.3f}M, difference {px - pc:+.3f}M ({100 * (px - pc) / px:+.2f}% of uxnet_cross)')
    assert abs(px - pc) / px < 0.03, 'uxnet_concat and uxnet_cross params differ by >= 3%'

    concat, cross = get_model('uxnet_concat'), get_model('uxnet_cross').cuda()
    same = lambda m: {k for k in m.state_dict() if not k.startswith('fuse.')}
    assert same(concat) == same(cross), 'uxnet_concat and uxnet_cross differ outside the fusion blocks'
    print('uxnet_concat vs uxnet_cross: identical parameters outside fuse.* -> differ only in the fusion block')
    with torch.no_grad():
        cross.eval()(torch.zeros(2, 2, 192, 192, device='cuda'))
        assert cross.last_attn == [], 'attention stored although keep_attn is False'
        cross.keep_attn = True
        cross(torch.randn(2, 2, 192, 192, device='cuda'))
    shapes = [tuple(a.shape) for a in cross.last_attn]
    expected = [(2, h, c // h, c // h) for c, h in zip((48, 96, 192, 384), (1, 2, 4, 8)) for _ in range(2)]
    assert shapes == expected, shapes
    assert all(torch.allclose(a.sum(-1), torch.ones(())) for a in cross.last_attn), 'attention rows do not sum to 1'
    print(f'attention check OK: {len(shapes)} tensors (2 directions x 4 stages), rows sum to 1, shapes {shapes}')
