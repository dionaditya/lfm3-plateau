import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Config & Schedule
# ---------------------------------------------------------------------------

@dataclass
class PlateauLFM3Config:
    vocab_size: int = 32768
    dim: int = 512
    n_layers: int = 24
    num_heads: int = 8
    num_kv_heads: int = 4
    mlp_hidden: int = 1536
    conv_kernel: int = 7
    swa_window: int = 256
    rope_theta_swa: float = 10_000.0
    rope_theta_global: float = 1_000_000.0
    partial_rope_ratio: float = 0.5
    gate_tau: float = 1.0
    hold_target: float = 0.5
    hold_margin: float = 0.35
    hold_loss_weight: float = 0.05
    rms_eps: float = 1e-6

    def layer_types(self) -> list[str]:
        """24-layer LFM3-proportioned mix: 13 plateau-conv, 5 SWA, 6 global."""
        if self.n_layers == 24:
            # Deterministic interleaved schedule matching 13 / 5 / 6 counts.
            pattern = [
                "plateau_conv", "plateau_conv", "swa", "plateau_conv",
                "plateau_conv", "global", "plateau_conv", "plateau_conv",
                "swa", "plateau_conv", "global", "global",
                "plateau_conv", "swa", "plateau_conv", "global",
                "plateau_conv", "plateau_conv", "swa", "plateau_conv",
                "global", "plateau_conv", "swa", "global",
            ]
            counts = {k: pattern.count(k) for k in ("plateau_conv", "swa", "global")}
            assert counts == {"plateau_conv": 13, "swa": 5, "global": 6}, counts
            return pattern

        types: list[str] = []
        for i in range(self.n_layers):
            if i % 4 == 3:
                types.append("global")
            elif i % 4 == 2 and types.count("swa") < max(1, self.n_layers // 5):
                types.append("swa")
            else:
                types.append("plateau_conv")
        return types


# ---------------------------------------------------------------------------
# 2. Norms, RoPE, Fake Quantization (for quantization-gap ablations)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * inv_rms * self.weight


def fake_quant_int4_per_channel(x: torch.Tensor, enabled: bool = False) -> torch.Tensor:
    """Symmetric per-channel INT4 STE for testing quantization drift on states/weights."""
    if not enabled:
        return x
    max_val = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = max_val / 7.0
    q = (x / scale).round().clamp(-8.0, 7.0) * scale
    return x + (q - x).detach()


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    rotary_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim)
    )
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    return cos, sin


def apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x: [B, H, T, D]; applies RoPE to rotary_dim and leaves tail zero-rotated."""
    rot_dim = cos.shape[-1] * 2
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]

    if positions is None:
        c = cos.unsqueeze(0).unsqueeze(0)
        s = sin.unsqueeze(0).unsqueeze(0)
    else:
        c = cos[positions].unsqueeze(0).unsqueeze(0)
        s = sin[positions].unsqueeze(0).unsqueeze(0)

    x1 = x_rot[..., 0::2]
    x2 = x_rot[..., 1::2]
    r1 = x1 * c - x2 * s
    r2 = x1 * s + x2 * c
    x_rot_out = torch.stack([r1, r2], dim=-1).flatten(-2)
    if x_pass.numel() == 0:
        return x_rot_out
    return torch.cat([x_rot_out, x_pass], dim=-1)


# ---------------------------------------------------------------------------
# 3. Plateau RNN Mixer (k=7 Conv Front-End + Hold/Reset Recurrent State)
# ---------------------------------------------------------------------------

class PlateauRNNMixer(nn.Module):
    """
    Replaces LFM3 gated short-conv layers with a plateau-gated state mixer.
    Bridges the 7-to-256 token gap via piecewise-constant hold states + reset gate.
    """

    def __init__(self, cfg: PlateauLFM3Config, fake_quant_state: bool = False):
        super().__init__()
        self.dim = cfg.dim
        self.k = cfg.conv_kernel
        self.tau = cfg.gate_tau
        self.fake_quant_state = fake_quant_state

        self.in_gate = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.conv = nn.Conv1d(
            cfg.dim,
            cfg.dim,
            kernel_size=cfg.conv_kernel,
            padding=cfg.conv_kernel - 1,
            groups=cfg.dim,
            bias=True,
        )
        # Produces [cand_proj, hold_logit, reset_logit]
        self.state_proj = nn.Linear(cfg.dim, cfg.dim * 3, bias=False)
        self.out_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)

        # Slight negative bias on hold_logit encourages early updates before plateauing.
        nn.init.zeros_(self.state_proj.weight)
        nn.init.normal_(self.state_proj.weight, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[dict[str, torch.Tensor]] = None,
        collect_states: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """
        x: [B, T, D]
        state: {"conv_buf": [B, D, K-1], "h": [B, D]}
        """
        B, T, D = x.shape
        device, dtype = x.device, x.dtype

        if state is None:
            conv_buf = torch.zeros(B, D, max(self.k - 1, 0), device=device, dtype=dtype)
            h = torch.zeros(B, D, device=device, dtype=dtype)
        else:
            conv_buf = state["conv_buf"]
            h = state["h"]

        # Causal conv with carry-over buffer for exact streaming parity
        if self.k > 1:
            conv_in = torch.cat([conv_buf, x.transpose(1, 2)], dim=-1)
            next_conv_buf = conv_in[..., -(self.k - 1):].detach() if not self.training else conv_in[..., -(self.k - 1):]
        else:
            conv_in = x.transpose(1, 2)
            next_conv_buf = conv_buf

        conv_out = F.conv1d(conv_in, self.conv.weight, self.conv.bias, groups=D)[..., :T].transpose(1, 2)
        gated_in = F.silu(self.in_gate(x)) * conv_out

        cand_raw, hold_logit, reset_logit = self.state_proj(gated_in + x).chunk(3, dim=-1)

        # Chunked/recurrent plateau scan
        hold_probs = torch.sigmoid(hold_logit / self.tau)
        reset_probs = torch.sigmoid(reset_logit / self.tau)
        cand_tanh = torch.tanh(cand_raw)

        ys = []
        trace = [] if collect_states else None
        for t in range(T):
            h_prev = fake_quant_int4_per_channel(h, enabled=self.fake_quant_state)
            reset_t = reset_probs[:, t]
            hold_t = hold_probs[:, t]
            cand_t = torch.tanh(cand_tanh[:, t] + 0.25 * reset_t * h_prev)
            h = hold_t * h_prev + (1.0 - hold_t) * cand_t
            ys.append(h)
            if trace is not None:
                trace.append(h)

        y_seq = torch.stack(ys, dim=1)
        out = self.out_proj(y_seq)
        mean_hold = hold_probs.mean()
        next_state = {"conv_buf": next_conv_buf, "h": h}
        state_trace = torch.stack(trace, dim=1) if trace is not None else None
        return out, next_state, mean_hold, state_trace


# ---------------------------------------------------------------------------
# 4. Head-Gated GQA Attention (Sliding Window & Global w/ Partial RoPE)
# ---------------------------------------------------------------------------

class GatedGQAAttention(nn.Module):
    def __init__(self, cfg: PlateauLFM3Config, is_global: bool):
        super().__init__()
        self.is_global = is_global
        self.window = None if is_global else cfg.swa_window
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.dim // cfg.num_heads
        self.num_groups = cfg.num_heads // cfg.num_kv_heads

        self.q_proj = nn.Linear(cfg.dim, cfg.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.num_kv_heads * self.head_dim, bias=False)
        self.gate_proj = nn.Linear(cfg.dim, cfg.num_heads, bias=False)
        self.o_proj = nn.Linear(cfg.num_heads * self.head_dim, cfg.dim, bias=False)

        if is_global:
            rot_dim = int(self.head_dim * cfg.partial_rope_ratio)
            rot_dim = rot_dim - (rot_dim % 2)
            self.rot_dim = max(2, rot_dim)
            self.theta = cfg.rope_theta_global
        else:
            self.rot_dim = self.head_dim
            self.theta = cfg.rope_theta_swa

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor, int]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int]]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # kv_cache carries (k, v, total_tokens_seen) so RoPE positions stay absolute
        # even after the sliding-window cache is trimmed.
        if kv_cache is not None:
            k_past, v_past, past_len = kv_cache
        else:
            k_past = v_past = None
            past_len = 0
        total_seen = past_len + T

        cos, sin = build_rope_cache(total_seen, self.head_dim, self.theta, self.rot_dim, x.device, x.dtype)
        abs_pos = torch.arange(past_len, total_seen, device=x.device)
        q = apply_partial_rope(q, cos, sin, abs_pos)
        k_new = apply_partial_rope(k_new, cos, sin, abs_pos)

        if k_past is not None:
            k = torch.cat([k_past, k_new], dim=2)
            v = torch.cat([v_past, v_new], dim=2)
        else:
            k, v = k_new, v_new

        if self.window is not None and k.shape[2] > self.window:
            # Earliest key still needed by the first query in this chunk, clipped to
            # the absolute position range currently held in the cache.
            k_start = total_seen - k.shape[2]
            keep_from = max(k_start, past_len - self.window + 1, 0)
            k = k[:, :, keep_from - k_start :]
            v = v[:, :, keep_from - k_start :]

        if self.num_groups > 1:
            k_exp = k.repeat_interleave(self.num_groups, dim=1)
            v_exp = v.repeat_interleave(self.num_groups, dim=1)
        else:
            k_exp, v_exp = k, v

        if T > 1 and (k_past is not None or (self.window is not None and T > self.window)):
            # Chunked/trimmed or windowed prefill: explicit bottom-right causal mask
            # (plus sliding-window constraint when applicable).
            k_abs = torch.arange(total_seen - k.shape[2], total_seen, device=x.device)
            attn_mask = k_abs[None, :] <= abs_pos[:, None]
            if self.window is not None:
                attn_mask = attn_mask & (k_abs[None, :] > (abs_pos[:, None] - self.window))
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask)
        else:
            is_causal = k_past is None and T > 1
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=is_causal)

        # Head-wise output gate
        head_gate = torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)
        attn_out = (attn_out * head_gate).transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(attn_out), (k, v, total_seen)


# ---------------------------------------------------------------------------
# 5. SwiGLU MLP & Sandwich-Normed Block
# ---------------------------------------------------------------------------

class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class HybridPlateauBlock(nn.Module):
    def __init__(self, cfg: PlateauLFM3Config, layer_type: str, fake_quant_state: bool = False):
        super().__init__()
        self.layer_type = layer_type
        self.pre_mix_norm = RMSNorm(cfg.dim, cfg.rms_eps)
        self.post_mix_norm = RMSNorm(cfg.dim, cfg.rms_eps)

        if layer_type == "plateau_conv":
            self.mixer = PlateauRNNMixer(cfg, fake_quant_state=fake_quant_state)
            self.attn = None
        elif layer_type in ("swa", "global"):
            self.mixer = None
            self.attn = GatedGQAAttention(cfg, is_global=(layer_type == "global"))
        else:
            raise ValueError(f"Unknown layer_type: {layer_type}")

        self.pre_mlp_norm = RMSNorm(cfg.dim, cfg.rms_eps)
        self.mlp = SwiGLU(cfg.dim, cfg.mlp_hidden)
        self.post_mlp_norm = RMSNorm(cfg.dim, cfg.rms_eps)

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[dict] = None,
        collect_states: bool = False,
    ) -> tuple[torch.Tensor, dict, Optional[torch.Tensor], Optional[torch.Tensor]]:
        cache = {} if cache is None else cache
        hold_val = None
        state_trace = None

        if self.mixer is not None:
            mixed, rnn_state, hold_val, state_trace = self.mixer(
                self.pre_mix_norm(x),
                state=cache.get("rnn"),
                collect_states=collect_states,
            )
            cache["rnn"] = rnn_state
        else:
            mixed, kv = self.attn(self.pre_mix_norm(x), kv_cache=cache.get("kv"))
            cache["kv"] = kv

        x = x + self.post_mix_norm(mixed)
        mlp_out = self.mlp(self.pre_mlp_norm(x))
        x = x + self.post_mlp_norm(mlp_out)
        return x, cache, hold_val, state_trace


# ---------------------------------------------------------------------------
# 6. Full Model + Hold-Balance Loss + Effective State Rank Diagnostic
# ---------------------------------------------------------------------------

class PlateauLFM3Model(nn.Module):
    def __init__(self, cfg: PlateauLFM3Config, fake_quant_state: bool = False):
        super().__init__()
        self.cfg = cfg
        self.layer_types = cfg.layer_types()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(
            [
                HybridPlateauBlock(cfg, lt, fake_quant_state=fake_quant_state)
                for lt in self.layer_types
            ]
        )
        self.norm_f = RMSNorm(cfg.dim, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        caches: Optional[list[dict]] = None,
        collect_states: bool = False,
    ) -> dict:
        B, T = input_ids.shape
        x = self.embed(input_ids)
        caches = [{} for _ in range(len(self.layers))] if caches is None else caches

        holds = []
        traces = []
        for i, layer in enumerate(self.layers):
            x, caches[i], h_val, trace = layer(x, caches[i], collect_states=collect_states)
            if h_val is not None:
                holds.append(h_val)
            if trace is not None:
                traces.append(trace)

        logits = self.lm_head(self.norm_f(x))
        mean_hold = torch.stack(holds).mean() if holds else torch.tensor(0.0, device=x.device)
        hold_penalty = F.relu(
            (mean_hold - self.cfg.hold_target).abs() - self.cfg.hold_margin
        )
        return {
            "logits": logits,
            "caches": caches,
            "mean_hold": mean_hold,
            "hold_loss": self.cfg.hold_loss_weight * hold_penalty,
            "state_traces": traces,
        }


@torch.no_grad()
def effective_rank(states_bt_d: torch.Tensor) -> float:
    """Roy-Vetterli effective rank from singular value entropy of [T, D] state matrix."""
    s = torch.linalg.svdvals(states_bt_d.float())
    p = s / s.sum().clamp(min=1e-12)
    entropy = -(p * (p + 1e-12).log()).sum()
    return float(entropy.exp().item())


# ---------------------------------------------------------------------------
# 7. Smoke Test & Gap Ablation Runner
# ---------------------------------------------------------------------------

def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cfg = PlateauLFM3Config(
        vocab_size=4096,
        dim=256,
        n_layers=24,
        num_heads=8,
        num_kv_heads=4,
        mlp_hidden=768,
        conv_kernel=7,
        swa_window=256,
    )

    model = PlateauLFM3Model(cfg, fake_quant_state=False).to(device=device, dtype=dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    # 1. Training step with hold-rate regularization
    input_ids = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
    targets = torch.randint(0, cfg.vocab_size, (2, 128), device=device)

    model.train()
    out = model(input_ids, collect_states=True)
    ce_loss = F.cross_entropy(out["logits"].view(-1, cfg.vocab_size), targets.view(-1))
    total_loss = ce_loss + out["hold_loss"]
    total_loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    first_trace = out["state_traces"][0][0]  # [T, D]
    print(
        f"train ce={ce_loss.item():.4f} hold_loss={out['hold_loss'].item():.4f} "
        f"mean_hold={out['mean_hold'].item():.3f} eff_rank_layer0={effective_rank(first_trace):.2f}"
    )

    # 2. Streaming / incremental decode parity check on Plateau RNN layers
    model.eval()
    prefix = input_ids[:, :96]
    rest = input_ids[:, 96:]
    full_out = model(input_ids)["logits"]

    prefill_out = model(prefix)
    caches = prefill_out["caches"]
    step_logits = [prefill_out["logits"]]
    for t in range(rest.shape[1]):
        step_out = model(rest[:, t : t + 1], caches=caches)
        caches = step_out["caches"]
        step_logits.append(step_out["logits"])
    streamed_logits = torch.cat(step_logits, dim=1)
    max_diff = (full_out - streamed_logits).abs().max().item()
    print(f"streaming max |logits_full - logits_stream| = {max_diff:.6f}")

    # 3. INT4 state quantization gap check
    model_q = PlateauLFM3Model(cfg, fake_quant_state=True).to(device=device, dtype=dtype)
    model_q.load_state_dict(model.state_dict())
    model_q.eval()
    q_out = model_q(input_ids, collect_states=True)
    q_trace = q_out["state_traces"][0][0]
    kl = F.kl_div(
        F.log_softmax(q_out["logits"].float(), dim=-1),
        F.softmax(full_out.float(), dim=-1),
        reduction="batchmean",
    ).item()
    print(f"INT4-state KL={kl:.6f} eff_rank_q_layer0={effective_rank(q_trace):.2f}")


if __name__ == "__main__":
    main()
