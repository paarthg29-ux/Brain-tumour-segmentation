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
    def __init__(self, c, heads, cats=1, attn=True):  # cats=1: plain cross; cats=4: category-aware (CACF)
        super().__init__()                            # attn=False ('noattn'): attention = identity, out = Proj(V) + A
        self.heads, self.norm_b = heads, LN2d(c)
        if attn:  # (construction order kept as before, so the seeded init of the attention models is unchanged)
            self.norm_a = LN2d(c)
            self.q = nn.Sequential(nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 3, padding=1, groups=c))
            self.kv = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c))
            self.temperature = nn.Parameter(torch.ones(heads, 1, cats, 1))  # per head, per category
        else:  # no Q, K, temperature (nor the LN on A, which only fed Q): V = DWConv3x3(Conv1x1(LN(B)))
            self.q, self.v = None, nn.Sequential(nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 3, padding=1, groups=c))
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, a, b, p=None):  # p: [B, K, H, W] category probabilities; None = one category covering everything
        if self.q is None:  # 'noattn'
            return self.proj(self.v(self.norm_b(b))) + a, None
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
    def __init__(self, c, heads, mode='cross'):  # mode: cross | cross_ds | cacf | noattn (attention replaced by the identity)
        super().__init__()
        cats, attn = 4 if mode == 'cacf' else 1, mode != 'noattn'
        self.f_from_t, self.t_from_f = CrossAttention(c, heads, cats, attn), CrossAttention(c, heads, cats, attn)
        self.out = nn.Conv2d(2 * c, c, 1)
        self.region = nn.Conv2d(2 * c, 4, 1) if mode in ('cross_ds', 'cacf') else None  # bg / edema / necrotic / enhancing
        self.mode = mode

    def forward(self, f, t):
        r = self.region(torch.cat([f, t], 1)) if self.region is not None else None
        p = r.softmax(1) if self.mode == 'cacf' else None  # 'cross_ds': region head trained by the aux loss only
        (a, attn_a), (b, attn_b) = self.f_from_t(f, t, p), self.t_from_f(t, f, p)
        return self.out(torch.cat([a, b], 1)), r, [x for x in (attn_a, attn_b) if x is not None]


class ConcatFusion(nn.Module):  # parameter-matched to CrossFusion, no attention: 1x1 conv + residual pointwise MLP
    def __init__(self, c):
        super().__init__()
        self.out = nn.Conv2d(2 * c, c, 1)
        self.mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))

    def forward(self, f, t):
        x = self.out(torch.cat([f, t], 1))
        return x + self.mlp(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), None, []


class DualNet(nn.Module):  # FLAIR / T1ce encoders (no weight sharing), a fusion block at every encoder stage, U-Net decoder
    def __init__(self, enc_f, enc_t, fusion, C, heads, e0, dec_block):  # fusion: one mode, or one per stage; e0: optional
        super().__init__()                                                # factory for an extra full-res skip
        self.enc_f, self.enc_t, self.C, self.heads = enc_f, enc_t, C, heads
        modes = [fusion] * len(C) if isinstance(fusion, str) else fusion
        self.fuse = nn.ModuleList(ConcatFusion(c) if mode == 'concat' else CrossFusion(c, h, mode) for c, h, mode in zip(C, heads, modes))
        self.e0 = e0() if e0 else None  # built here so the seeded init order is enc_f, enc_t, fuse, e0, ups, decs, head
        D = ((32,) if e0 else ()) + C  # skip channels, shallow -> deep
        self.ups = nn.ModuleList(nn.ConvTranspose2d(D[i + 1], D[i], 2, 2) for i in reversed(range(len(D) - 1)))
        self.decs = nn.ModuleList(dec_block(2 * D[i], D[i]) for i in reversed(range(len(D) - 1)))
        self.head = nn.Conv2d(D[0], 3, 1)
        self.keep_attn, self.last_attn, self.last_p = False, [], []

    def forward(self, x):  # -> logits, or (logits, [region logits per stage]) in training mode for region-head models
        f, t, attn, regions = x[:, :1], x[:, 1:], [], []
        skips = [] if self.e0 is None else [self.e0(x)]
        for enc_f, enc_t, fuse in zip(self.enc_f, self.enc_t, self.fuse):
            f, t = enc_f(f), enc_t(t)
            ckpt = self.training and getattr(fuse, 'mode', None) == 'cacf'  # recompute cacf blocks in backward: memory only
            e, r, a = checkpoint(fuse, f, t, use_reentrant=False) if ckpt else fuse(f, t)
            skips.append(e)
            attn += a
            regions += [] if r is None else [r]
        if self.keep_attn:
            self.last_attn, self.last_p = [a.detach() for a in attn], [r.softmax(1).detach() for r in regions]
        d = skips.pop()  # deepest fused stage
        for up, dec in zip(self.ups, self.decs):
            d = dec(torch.cat([skips.pop(), up(d)], 1))
        return (self.head(d), regions) if regions and self.training else self.head(d)


class DualUXNet(DualNet):  # Tang et al. 2025 adapted to 2D; fusion: concat | cross | cross_ds | cacf
    def __init__(self, fusion='cross', C=(48, 96, 192, 384), heads=(1, 2, 4, 8)):
        super().__init__(ux_encoder(C), ux_encoder(C), fusion, C, heads, lambda: ResBlock(2, 32), ResBlock)  # e0: paper eq. 20


class DualUNet(DualNet):  # U-Net DoubleConv encoders, fused at all 5 levels (192 ... 12, level 5 = bottleneck)
    def __init__(self, fusion='cross', C=(32, 64, 128, 256, 512), heads=(None, 1, 2, 4, 8)):
        enc = lambda: nn.ModuleList(nn.Sequential(*([nn.MaxPool2d(2)] if i else []), double_conv(C[i - 1] if i else 1, C[i]))
                                    for i in range(len(C)))
        # level 1 fused by concatenation, as in Tang et al. eq. 20 (full-resolution input skip); cross-modal fusion at levels 2-5
        super().__init__(enc(), enc(), ['concat'] + [fusion] * (len(C) - 1), C, heads, None, double_conv)


MODELS = {'unet': lambda: UNet(), 'attn_unet': lambda: UNet(attention=True),
          'uxnet_concat': lambda: DualUXNet('concat'), 'uxnet_cross': lambda: DualUXNet('cross'),
          'uxnet_cross_ds': lambda: DualUXNet('cross_ds'), 'uxnet_cacf': lambda: DualUXNet('cacf'),
          'dual_unet_concat': lambda: DualUNet('concat'), 'dual_unet_cross': lambda: DualUNet('cross'),
          'dual_unet_cacf': lambda: DualUNet('cacf'), 'dual_unet_noattn': lambda: DualUNet('noattn'),
          'unet_wide': lambda: UNet(feats=(46, 92, 184, 368))}  # capacity control: base width 46 -> params ~ dual_unet_cacf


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
    x = torch.randn(2, 2, 192, 192, device='cuda')
    for fam, ref, s0 in (('uxnet', 'uxnet_cacf', 96), ('dual_unet', 'dual_unet_cacf', 192)):  # s0: first fused resolution
        names = [n for n in MODELS if n.startswith(fam) and not n.endswith('noattn')]  # noattn: no Q/K by design, not param-matched
        for n in names:
            print(f'param match: {n:17}{params[n]:.4f}M  vs {ref} {100 * (params[n] - params[ref]) / params[ref]:+.2f}%')
        spread = max(params[n] for n in names) / min(params[n] for n in names) - 1
        assert spread < 0.03, f'{fam} variants differ by {100 * spread:.2f}% params (>= 3%)'
        print(f'largest param gap between {fam} variants: {100 * spread:.2f}% (< 3%)')
        ms = {n: get_model(n).cuda() for n in names}
        same = lambda m: {k for k in m.state_dict() if not k.startswith('fuse.')}
        assert all(same(m) == same(ms[ref]) for m in ms.values()), f'{fam} variants differ outside the fusion blocks'
        print(f'{", ".join(names)}: identical parameters outside fuse.* -> differ only in the fusion block')
        for n, m in ms.items():
            xf = [isinstance(f, CrossFusion) for f in m.fuse]  # stages with cross / cross_ds / cacf fusion
            out, sizes = m.train()(x), [(2, 4, s0 >> i, s0 >> i) for i in range(len(m.C)) if xf[i]]
            assert isinstance(out, tuple) == n.endswith(('cross_ds', 'cacf')), f'{n}: wrong training output type'
            if isinstance(out, tuple):
                assert [tuple(r.shape) for r in out[1]] == sizes, f'{n}: region logit shapes'
                print(f'{n}: training output = (logits, {len(out[1])} region logits {[s[2] for s in sizes]})')
            if n.endswith(('concat', 'noattn')):
                continue
            m.eval()
            with torch.no_grad():
                m(x)
                assert m.last_attn == [], 'attention stored although keep_attn is False'
                m.keep_attn = True
                assert m(x).shape == (2, 3, 192, 192), 'eval mode must return logits only'
            cats, shapes = 4 if n.endswith('cacf') else 1, [tuple(a.shape) for a in m.last_attn]
            assert shapes == [(2, cats, h, c // h, c // h) for c, h, x_ in zip(m.C, m.heads, xf) if x_ for _ in range(2)], shapes
            assert all(torch.allclose(a.sum(-1), torch.ones(())) for a in m.last_attn), 'attention rows do not sum to 1'
            print(f'{n}: fusion per stage {["cross-type" if x_ else "concat" for x_ in xf]}; {len(shapes)} attention tensors '
                  f'(2 directions x {sum(xf)} stages), {cats} matrices each, rows sum to 1')
            if cats == 4:
                assert [tuple(p.shape) for p in m.last_p] == sizes and all(torch.allclose(p.sum(1), torch.ones(())) for p in m.last_p)
                print(f'{n}: P stored for {len(sizes)} stages {[s[2] for s in sizes]}, sums to 1 over the 4 categories')
        del ms
    na, xa = get_model('dual_unet_noattn').cuda(), get_model('dual_unet_cross').cuda()
    na.eval()(x)
    assert na.last_attn == [] and {k for k in na.state_dict() if not k.startswith('fuse.')} == {k for k in xa.state_dict() if not k.startswith('fuse.')}
    print(f"dual_unet_noattn {params['dual_unet_noattn']:.4f}M vs dual_unet_cross {params['dual_unet_cross']:.4f}M: "
          f"{100 * (params['dual_unet_noattn'] - params['dual_unet_cross']) / params['dual_unet_cross']:+.2f}% (no Q, K, temperature, LN on A); "
          f"identical parameters outside fuse.*, no attention maps")
    for n in [n for n in MODELS if n.startswith('dual_unet') and not n.endswith('noattn')]:
        rel = (params['unet_wide'] - params[n]) / params[n]
        assert abs(rel) < 0.05, f'unet_wide vs {n}: {100 * rel:+.2f}% (>= 5%)'
        print(f'capacity control: unet_wide {params["unet_wide"]:.4f}M vs {n} {params[n]:.4f}M: {100 * rel:+.2f}% (< 5%)')
