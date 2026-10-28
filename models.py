"""All models map [B, 2, 192, 192] (FLAIR, T1ce) -> logits [B, 3, 192, 192] (WT, TC, ET).
`python models.py` prints params / GFLOPs / peak training memory and checks the cross-fusion attention maps."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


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


class UXBlock(nn.Module):  # x + DropPath(gamma * PW2(GELU(PW1(LN(DWConv7x7(x)))))), 4x expansion, LayerScale init 1e-6
    def __init__(self, c, drop_path=0.0):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))
        self.gamma, self.drop_path = nn.Parameter(torch.full((c,), 1e-6)), drop_path

    def forward(self, x):
        y = (self.gamma * self.mlp(self.dw(x).permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        if self.training and self.drop_path > 0:  # stochastic depth: drop the whole residual branch per sample
            y = y * x.new_empty(x.shape[0], 1, 1, 1).bernoulli_(1 - self.drop_path) / (1 - self.drop_path)
        return x + y


def ux_encoder(C, drop_path=0.1):  # stem 7x7/2 then 2x2/2 downsampling; 2 UX blocks per stage -> [C[i], 96 / 2^i, 96 / 2^i]
    dp = torch.linspace(0, drop_path, 2 * len(C)).tolist()  # linearly increasing over the encoder's 8 UX blocks
    return nn.ModuleList(nn.Sequential(*([nn.Conv2d(1, C[0], 7, 2, 3), LN2d(C[0])] if i == 0 else
                                         [LN2d(C[i - 1]), nn.Conv2d(C[i - 1], C[i], 2, 2)]),
                                       UXBlock(C[i], dp[2 * i]), UXBlock(C[i], dp[2 * i + 1])) for i in range(len(C)))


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
    def __init__(self, c, heads, cats=1):  # cats=1: plain cross; cats=4: category-aware (CACF)
        super().__init__()
        self.heads, self.norm_a, self.norm_b = heads, LN2d(c), LN2d(c)
        self.q = nn.Sequential(nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 3, padding=1, groups=c))
        self.kv = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c))
        self.temperature = nn.Parameter(torch.ones(heads, 1, cats, 1))  # per head, per category
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, a, b, p=None):  # p: [B, K, H, W] category probabilities; None = one category covering everything
        B, C, H, W = a.shape
        h, c, N = self.heads, C // self.heads, H * W
        q, (k, v) = self.q(self.norm_a(a)), self.kv(self.norm_b(b)).chunk(2, 1)
        q, k, v = (t.reshape(B, h, c, N) for t in (q, k, v))
        p = (a.new_ones(B, 1, N) if p is None else p.flatten(2)).to(q.dtype)  # [B, K, N]
        K, p2 = p.shape[1], p.square()
        # A_k = softmax(norm(Q*P_k) @ norm(K*P_k)^T * tau_k), all K categories batched, without materialising Q*P_k:
        # (Q*P_k)(K*P_k)^T = Q (K*P_k^2)^T  and  ||X*P_k||^2 = X^2 @ P_k^2 (norms over N, clamped like F.normalize)
        norm = lambda x: (x.square().reshape(B, h * c, N) @ p2.transpose(1, 2)).sqrt().clamp_min(1e-12).reshape(B, h, c, K)
        kp = (k[:, :, None] * p2[:, None, :, None]).reshape(B, h, K * c, N)
        attn = (q @ kp.transpose(-2, -1)).reshape(B, h, c, K, c)  # [B, heads, i, k, j]
        attn = (attn / (norm(q)[..., None] * norm(k).transpose(-1, -2)[:, :, None]) * self.temperature).softmax(-1)
        # sum_k P_k * (A_k @ V) = sum_k A_k @ (V*P_k): one matmul over the stacked (k, j) axis
        o = attn.reshape(B, h, c, K * c) @ (v[:, :, None] * p[:, None, :, None]).reshape(B, h, K * c, N)
        return self.proj(o.reshape(B, C, H, W)) + a, attn.permute(0, 3, 1, 2, 4)  # attn: [B, K, heads, C/h, C/h]


class CrossFusion(nn.Module):  # FLAIR <- T1ce and T1ce <- FLAIR, concat, 1x1 conv; 'cross_ds'/'cacf' add a region head
    def __init__(self, c, heads, mode='cross'):
        super().__init__()
        cats = 4 if mode == 'cacf' else 1
        self.f_from_t, self.t_from_f, self.out = CrossAttention(c, heads, cats), CrossAttention(c, heads, cats), nn.Conv2d(2 * c, c, 1)
        self.region = nn.Conv2d(2 * c, 4, 1) if mode in ('cross_ds', 'cacf') else None  # bg / edema / necrotic / enhancing
        self.mode = mode

    def forward(self, f, t):
        r = self.region(torch.cat([f, t], 1)) if self.region is not None else None
        p = r.softmax(1) if self.mode == 'cacf' else None  # 'cross_ds': region head trained by the aux loss only
        (a, attn_a), (b, attn_b) = self.f_from_t(f, t, p), self.t_from_f(t, f, p)
        return self.out(torch.cat([a, b], 1)), r, [attn_a, attn_b]


class ConcatFusion(nn.Module):  # parameter-matched to CrossFusion, no attention: 1x1 conv + residual pointwise MLP
    def __init__(self, c):
        super().__init__()
        self.out = nn.Conv2d(2 * c, c, 1)
        self.mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))

    def forward(self, f, t):
        x = self.out(torch.cat([f, t], 1))
        return x + self.mlp(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), None, []


class DualUXNet(nn.Module):  # fusion: concat | cross | cross_ds | cacf
    def __init__(self, fusion='cross', C=(48, 96, 192, 384), heads=(1, 2, 4, 8)):
        super().__init__()
        self.enc_f, self.enc_t = ux_encoder(C), ux_encoder(C)  # FLAIR / T1ce, no weight sharing
        self.fuse = nn.ModuleList(ConcatFusion(c) if fusion == 'concat' else CrossFusion(c, h, fusion) for c, h in zip(C, heads))
        self.e0 = ResBlock(2, 32)  # full-resolution skip from the raw inputs (paper eq. 20)
        D = (32,) + C  # channels of e0..e4
        self.ups = nn.ModuleList(nn.ConvTranspose2d(D[i + 1], D[i], 2, 2) for i in reversed(range(4)))
        self.decs = nn.ModuleList(ResBlock(2 * D[i], D[i]) for i in reversed(range(4)))
        self.head = nn.Conv2d(32, 3, 1)
        self.keep_attn, self.last_attn, self.last_p = False, [], []
        self.checkpoint = fusion == 'cacf'  # recompute fusion blocks in backward: memory only, numerically identical

    def forward(self, x):  # -> logits, or (logits, [region logits per stage]) in training mode for region-head models
        f, t, skips, attn, regions = x[:, :1], x[:, 1:], [self.e0(x)], [], []
        for enc_f, enc_t, fuse in zip(self.enc_f, self.enc_t, self.fuse):
            f, t = enc_f(f), enc_t(t)
            e, r, a = checkpoint(fuse, f, t, use_reentrant=False) if self.checkpoint and self.training else fuse(f, t)
            skips.append(e)
            attn += a
            regions += [] if r is None else [r]
        if self.keep_attn:
            self.last_attn, self.last_p = [a.detach() for a in attn], [r.softmax(1).detach() for r in regions]
        d = skips.pop()  # d4 = e4
        for up, dec in zip(self.ups, self.decs):
            d = dec(torch.cat([skips.pop(), up(d)], 1))
        return (self.head(d), regions) if regions and self.training else self.head(d)


MODELS = {'unet': lambda: UNet(), 'attn_unet': lambda: UNet(attention=True),
          'uxnet_concat': lambda: DualUXNet('concat'), 'uxnet_cross': lambda: DualUXNet('cross'),
          'uxnet_cross_ds': lambda: DualUXNet('cross_ds'), 'uxnet_cacf': lambda: DualUXNet('cacf')}


def get_model(name):
    return MODELS[name]()


if __name__ == '__main__':
    from torch.utils.flop_counter import FlopCounterMode
    torch.manual_seed(42)
    print(f"{'model':16}{'params (M)':>11}{'GFLOPs/slice':>14}  {'output':18}{'peak GPU mem, fwd+bwd bs16 bf16':>32}")
    params = {}
    for name in MODELS:
        m = get_model(name).cuda()
        params[name] = sum(p.numel() for p in m.parameters()) / 1e6
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            out = m.eval()(torch.zeros(1, 2, 192, 192, device='cuda'))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = m.train()(torch.randn(16, 2, 192, 192, device='cuda'))
        (y[0] if isinstance(y, tuple) else y).float().mean().backward()
        print(f'{name:16}{params[name]:11.3f}{fc.get_total_flops() / 1e9:14.2f}  '
              f'{str(tuple(out.shape)):18}{torch.cuda.max_memory_allocated() / 2**30:28.2f} GiB')
        del m, out, y
    ux = [n for n in MODELS if n.startswith('uxnet')]
    for n in ux:
        print(f"param match: {n:16}{params[n]:.4f}M  vs uxnet_cacf {100 * (params[n] - params['uxnet_cacf']) / params['uxnet_cacf']:+.2f}%")
    spread = max(params[n] for n in ux) / min(params[n] for n in ux) - 1
    assert spread < 0.03, f'UX variants differ by {100 * spread:.2f}% params (>= 3%)'
    print(f'largest param gap between UX variants: {100 * spread:.2f}% (< 3%)')

    ms = {n: get_model(n) for n in ux}
    same = lambda m: {k for k in m.state_dict() if not k.startswith('fuse.')}
    assert all(same(ms[n]) == same(ms['uxnet_cross']) for n in ux), 'UX variants differ outside the fusion blocks'
    print(f'{", ".join(ux)}: identical parameters outside fuse.* -> differ only in the fusion block')
    C, H, x = (48, 96, 192, 384), (1, 2, 4, 8), torch.randn(2, 2, 192, 192, device='cuda')
    for n in ux:
        m = ms[n].cuda()
        regions = m.train()(x)
        assert isinstance(regions, tuple) == (n in ('uxnet_cross_ds', 'uxnet_cacf')), f'{n}: wrong training output type'
        if isinstance(regions, tuple):
            assert [tuple(r.shape) for r in regions[1]] == [(2, 4, 96 // 2**i, 96 // 2**i) for i in range(4)]
    print('training output: (logits, 4 region logits [B, 4, 96/48/24/12]) for uxnet_cross_ds and uxnet_cacf; logits only otherwise')
    for n, cats in (('uxnet_cross', 1), ('uxnet_cacf', 4)):
        m = ms[n].eval()
        with torch.no_grad():
            m(x)
            assert m.last_attn == [], 'attention stored although keep_attn is False'
            m.keep_attn = True
            assert m(x).shape == (2, 3, 192, 192), 'eval mode must return logits only'
        shapes = [tuple(a.shape) for a in m.last_attn]
        assert shapes == [(2, cats, h, c // h, c // h) for c, h in zip(C, H) for _ in range(2)], shapes
        assert all(torch.allclose(a.sum(-1), torch.ones(())) for a in m.last_attn), 'attention rows do not sum to 1'
        print(f'{n}: {len(shapes)} attention tensors (2 directions x 4 stages), {cats} matrices each, rows sum to 1, shapes {shapes}')
    assert [tuple(p.shape) for p in ms['uxnet_cacf'].last_p] == [(2, 4, 96 // 2**i, 96 // 2**i) for i in range(4)]
    assert all(torch.allclose(p.sum(1), torch.ones(())) for p in ms['uxnet_cacf'].last_p), 'P does not sum to 1'
    print(f"uxnet_cacf: P stored for 4 stages, shapes {[tuple(p.shape) for p in ms['uxnet_cacf'].last_p]}, sums to 1 over the 4 categories")
