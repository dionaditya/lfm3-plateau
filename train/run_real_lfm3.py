"""Run the real Diffusion-LFM3-1.7B checkpoint, then graft the plateau recurrent
mixer onto its 13 short-conv layers (keeping pretrained weights) and compare."""

import time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.lfm3.modeling_lfm3 import (
    Lfm3ShortConv,
    apply_mask_to_padding_states,
    causal_conv1d_forward,
)

P = "/Users/dion.aditya/.cache/huggingface/hub/models--summerAIO--Diffusion-LFM3-1.7B/snapshots/3210a07b5ff7db3580dc60e4c9c2f3535f22d087"


class PlateauShortConvReal(Lfm3ShortConv):
    """LFM3ShortConv math + plateau state h_t = hold*h_{t-1} + (1-hold)*tanh(cand + .25*reset*h)."""

    def __init__(self, config, layer_idx, hold_bias=4.0, reset_bias=-2.0, cand_std=2e-3):
        super().__init__(config, layer_idx)
        H = config.hidden_size
        self.plateau_proj = nn.Linear(H, 3 * H, bias=True)
        with torch.no_grad():
            self.plateau_proj.weight.normal_(0.0, cand_std)
            self.plateau_proj.bias.zero_()
            self.plateau_proj.bias[H : 2 * H].fill_(hold_bias)
            self.plateau_proj.bias[2 * H : 3 * H].fill_(reset_bias)
        self._h = None
        self.last_mean_hold = 0.0
        self.h_scale = 1.0

    def _plateau_step(self, x_in, fresh):
        B, T, H = x_in.shape
        if fresh or self._h is None or self._h.shape[0] != B or self._h.device != x_in.device or self._h.dtype != x_in.dtype:
            self._h = torch.zeros(B, H, device=x_in.device, dtype=x_in.dtype)
        cand_raw, hold_logit, reset_logit = self.plateau_proj(x_in).chunk(3, dim=-1)
        hold = torch.sigmoid(hold_logit)
        reset = torch.sigmoid(reset_logit)
        cand = torch.tanh(cand_raw)
        h = self._h
        hs = []
        for t in range(T):
            c = torch.tanh(cand[:, t] + 0.25 * reset[:, t] * h)
            h = hold[:, t] * h + (1.0 - hold[:, t]) * c
            hs.append(h)
        self._h = h
        self.last_mean_hold = float(hold.mean())
        self.last_trace = torch.stack(hs, dim=1).detach() if T > 1 else getattr(self, "last_trace", None)
        return torch.stack(hs, dim=1)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        x_in = hidden_states
        BCx = self.in_proj(hidden_states).transpose(-1, -2)
        B_, C_, x_ = BCx.chunk(3, dim=-2)
        u = B_ * x_
        fresh = cache is None or cache.get_conv_state(self.layer_idx) is None
        conv_out = causal_conv1d_forward(self.conv, u, cache, self.layer_idx)
        h_seq = self._plateau_step(x_in, fresh=fresh)
        y = C_ * (conv_out + self.h_scale * h_seq.transpose(1, 2))
        y = y.transpose(-1, -2).contiguous()
        return self.out_proj(y)


def graft_plateau(model, hold_bias=4.0, reset_bias=-2.0, cand_std=2e-3):
    idxs = []
    for idx, layer in enumerate(model.model.layers):
        if not layer.is_attention_layer:
            old = layer.conv
            new = PlateauShortConvReal(model.config, idx, hold_bias, reset_bias, cand_std)
            new = new.to(device=old.conv.weight.device, dtype=old.conv.weight.dtype)
            new.conv.load_state_dict(old.conv.state_dict())
            new.in_proj.load_state_dict(old.in_proj.state_dict())
            new.out_proj.load_state_dict(old.out_proj.state_dict())
            layer.conv = new
            idxs.append(idx)
    return idxs


@torch.no_grad()
def run_eval(m, tok, dev, prompt="The capital of France is", gen_tokens=32):
    ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
    t0 = time.time()
    out = m(ids)
    t_pre = time.time() - t0
    logits = out.logits.float()
    t0 = time.time()
    gen = m.generate(ids, max_new_tokens=gen_tokens, do_sample=False)
    t_gen = time.time() - t0
    txt = tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True)
    return {
        "logits": logits,
        "top5": [(tok.decode([i]), round(float(v), 2)) for v, i in zip(*logits[0, -1].topk(5))],
        "reply": txt,
        "gen_ids": gen[0, ids.shape[1] :].tolist(),
        "t_pre": t_pre,
        "t_gen": t_gen,
    }


def kl_last(cur_logits, ref_logits):
    """KL(ref || cur) in nats."""
    log_cur = torch.log_softmax(cur_logits, dim=-1)
    p_ref = torch.softmax(ref_logits, dim=-1)
    return float((p_ref * (torch.log(p_ref.clamp_min(1e-30)) - log_cur)).sum(-1).mean())


def eff_rank(trace_th):
    s = torch.linalg.svdvals(trace_th.float())
    p = s / s.sum().clamp(min=1e-12)
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()))


def report(name, ref, cur, model, tok):
    d = (cur["logits"] - ref["logits"]).abs()
    same = sum(x == y for x, y in zip(ref["gen_ids"], cur["gen_ids"]))
    holds = [l.conv.last_mean_hold for l in model.model.layers if not l.is_attention_layer]
    print(f"\n=== {name} ===", flush=True)
    print(f"logit max|diff| over prompt: {d.max().item():.4f}  mean|diff|: {d.mean().item():.6f}", flush=True)
    print(f"next-token KL vs ref: {kl_last(cur['logits'][0,-1], ref['logits'][0,-1]):.6f}", flush=True)
    print(f"top5: {cur['top5']}", flush=True)
    print(f"prefill {cur['t_pre']:.2f}s  gen32 {cur['t_gen']:.2f}s  reply: {cur['reply']!r}", flush=True)
    print(f"greedy token match vs ref: {same}/{len(ref['gen_ids'])}", flush=True)
    print(f"mean_hold (13 plateau layers): min={min(holds):.3f} max={max(holds):.3f} avg={sum(holds)/len(holds):.3f}", flush=True)
    first = next(l for l in model.model.layers if not l.is_attention_layer).conv
    tr = getattr(first, "last_trace", None)
    if tr is not None and tr.shape[1] > 1:
        print(f"layer0 state trace: shape={tuple(tr.shape)} eff_rank={eff_rank(tr[0]):.2f}", flush=True)


def main():
    tok = AutoTokenizer.from_pretrained(P)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16).to(dev).eval()
    print(f"loaded ref in {time.time()-t0:.1f}s on {dev} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

    ref = run_eval(model, tok, dev)
    print(f"REF top5: {ref['top5']}", flush=True)
    print(f"REF prefill {ref['t_pre']:.2f}s gen32 {ref['t_gen']:.2f}s reply: {ref['reply']!r}", flush=True)

    idxs = graft_plateau(model, hold_bias=4.0, reset_bias=-2.0, cand_std=2e-3)
    print(f"grafted plateau on {len(idxs)} conv layers: {idxs}", flush=True)

    for s in (0.0, 0.02, 0.1, 0.5, 1.0):
        for layer in model.model.layers:
            if not layer.is_attention_layer:
                layer.conv.h_scale = s
        cur = run_eval(model, tok, dev)
        report(f"plateau graft scale={s} (hold_bias=4, std=2e-3)", ref, cur, model, tok)

    # amplify the plateau branch to see its real effect on pretrained LFM3
    for layer in model.model.layers:
        if not layer.is_attention_layer:
            layer.conv.h_scale = 1.0
            p = layer.conv.plateau_proj
            with torch.no_grad():
                p.weight.mul_(10.0)
                p.bias[layer.conv.config.hidden_size : 2 * layer.conv.config.hidden_size].fill_(0.0)
                p.bias[2 * layer.conv.config.hidden_size :].fill_(-2.0)
    cur2 = run_eval(model, tok, dev)
    report("plateau amplified (hold_bias=0, std=2e-2)", ref, cur2, model, tok)


if __name__ == "__main__":
    main()
