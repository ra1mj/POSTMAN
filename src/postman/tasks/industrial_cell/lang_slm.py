"""LunaLangSLM: Offline Small Language-to-Motion Transformer for Gento Luna V3 680.

A self-contained, zero-external-LLM PyTorch Encoder-Decoder Transformer (~8M params)
inspired by LangWBC (RSS 2025) and Text-to-Motion keyframe planners. It maps arbitrary
Chinese and English natural-language instructions directly to variable-length smooth
Tri-Anchor motion keyframe trajectories ``(cmd[14], duration_s, blend_ratio)`` in <6 ms,
which are then interpolated via C2 quintic Minimum-Jerk and executed by the CAPS-smooth
FlashSAC WBC + CBF-QP / Hard Self-Collision Shield.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_SLM_CHECKPOINT = Path("outputs/luna_industrial_cell/luna_lang_slm.pt")

SKILL_TAGS: tuple[str, ...] = (
    "locomotion_fwd",
    "locomotion_back",
    "locomotion_strafe",
    "locomotion_turn",
    "crouch",
    "stand_tall",
    "bow_lean",
    "twist_look",
    "arm_raise",
    "arm_reach",
    "arm_spread",
    "arm_inward_cross",
    "wave",
    "circle",
    "wipe_clean",
    "conduct",
    "clap",
    "carry_push",
    "pick_place",
    "pickup_floor",
    "stretch",
    "guard",
    "salute",
    "beckon",
    "handshake",
    "cheer",
    "duck_transit",
    "home_stop",
)
SKILL_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(SKILL_TAGS)}

_TOKEN_SPLIT_RE = re.compile(
    r"[a-zA-Z]+|[0-9]|[\u4e00-\u9fff]|[^\s]",
    flags=re.UNICODE,
)


class BilingualMotionTokenizer:
    """Zero-OOV bilingual tokenizer (Chinese chars + English words + digits + UTF-8 bytes)."""

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3
    BYTE_OFFSET = 4  # 4..259 reserved for raw UTF-8 byte fallback
    VOCAB_OFFSET = 260

    def __init__(self, token_to_id: dict[str, int] | None = None, *, max_len: int = 128):
        self.max_len = int(max_len)
        self.token_to_id: dict[str, int] = dict(token_to_id or {})
        self.id_to_token: dict[int, str] = {v: k for k, v in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        if not self.token_to_id:
            return self.VOCAB_OFFSET
        return max(self.token_to_id.values()) + 1

    @classmethod
    def build_from_texts(
        cls,
        texts: list[str],
        *,
        min_freq: int = 2,
        max_vocab: int = 3200,
        max_len: int = 128,
    ) -> BilingualMotionTokenizer:
        counts: Counter[str] = Counter()
        for txt in texts:
            for piece in _TOKEN_SPLIT_RE.findall(txt.lower()):
                counts[piece] += 1
                # Also count individual ASCII chars so English typos / novel words decompose cleanly
                if piece.isascii() and len(piece) > 1:
                    for ch in piece:
                        counts[ch] += 1
        token_to_id: dict[str, int] = {}
        next_id = cls.VOCAB_OFFSET
        # Always include digits, decimal, and ASCII letters
        for ch in "0123456789.abcdefghijklmnopqrstuvwxyz,.;:!?-+/%()":
            if ch not in token_to_id:
                token_to_id[ch] = next_id
                next_id += 1
        for tok, freq in counts.most_common():
            if next_id >= max_vocab:
                break
            if freq < min_freq and len(tok) > 1:
                continue
            if tok not in token_to_id:
                token_to_id[tok] = next_id
                next_id += 1
        return cls(token_to_id=token_to_id, max_len=max_len)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = [self.BOS_ID]
        for piece in _TOKEN_SPLIT_RE.findall(text.lower()):
            tid = self.token_to_id.get(piece)
            if tid is not None:
                ids.append(tid)
            elif piece.isascii() and len(piece) > 1:
                for ch in piece:
                    ids.append(self.token_to_id.get(ch, self.BYTE_OFFSET + (ord(ch) & 0xFF)))
            else:
                for b in piece.encode("utf-8"):
                    ids.append(self.BYTE_OFFSET + int(b))
            if len(ids) >= self.max_len - 1:
                break
        ids.append(self.EOS_ID)
        return ids[: self.max_len]

    def encode_batch(
        self, texts: list[str], *, device: str | torch.device = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.encode(t) for t in texts]
        max_t = max(len(x) for x in encoded)
        tokens = torch.full((len(encoded), max_t), self.PAD_ID, dtype=torch.long, device=device)
        pad_mask = torch.ones((len(encoded), max_t), dtype=torch.bool, device=device)
        for i, seq in enumerate(encoded):
            tokens[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            pad_mask[i, : len(seq)] = False
        return tokens, pad_mask

    def state_dict(self) -> dict[str, Any]:
        return {"max_len": self.max_len, "token_to_id": self.token_to_id}

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> BilingualMotionTokenizer:
        return cls(token_to_id=dict(data["token_to_id"]), max_len=int(data.get("max_len", 128)))


@dataclass
class LunaLangSLMConfig:
    vocab_size: int = 3200
    max_text_len: int = 128
    max_keyframes: int = 14
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.10
    num_skill_tags: int = len(SKILL_TAGS)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "max_text_len": self.max_text_len,
            "max_keyframes": self.max_keyframes,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_encoder_layers": self.num_encoder_layers,
            "num_decoder_layers": self.num_decoder_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout,
            "num_skill_tags": self.num_skill_tags,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LunaLangSLMConfig:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class LunaLangMotionTransformer(nn.Module):
    """Autoregressive Encoder-Decoder Small Language Model for Continuous Tri-Anchor Motion.

    Input: bilingual token sequence ``[B, L]``
    Output per keyframe step ``k = 0..K-1``:
      - ``cmd`` ``[B, K, 14]`` in ``[-1, 1]`` (Base vel 3 + Thorax 3 + Left EE 4 + Right EE 4)
      - ``dur`` ``[B, K]`` duration in seconds (``[0.35, 5.5]``)
      - ``blend`` ``[B, K]`` C2 Minimum-Jerk blend ratio (``[0.20, 0.95]``)
      - ``stop_logit`` ``[B, K]`` probability that keyframe ``k`` ends the motion program
    Auxiliary output:
      - ``skill_logits`` ``[B, num_skill_tags]`` predicted semantic tags for interpretability
    """

    def __init__(self, cfg: LunaLangSLMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Text encoder
        self.tok_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=BilingualMotionTokenizer.PAD_ID)
        self.text_pos_emb = nn.Embedding(cfg.max_text_len, d)
        self.enc_drop = nn.Dropout(cfg.dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_encoder_layers)
        self.enc_norm = nn.LayerNorm(d)

        # Pooled sentence summary -> auxiliary skill classifier & BOS conditioning
        self.skill_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, cfg.num_skill_tags),
        )
        self.bos_proj = nn.Linear(d, d)

        # Autoregressive continuous keyframe decoder (16-dim prev frame: cmd[14] + log_dur + blend)
        self.kf_in_proj = nn.Sequential(
            nn.Linear(16, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.kf_pos_emb = nn.Embedding(cfg.max_keyframes, d)
        self.dec_drop = nn.Dropout(cfg.dropout)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.num_decoder_layers)
        self.dec_norm = nn.LayerNorm(d)

        # Multi-head continuous trajectory outputs
        self.cmd_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 14))
        self.dur_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.blend_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.stop_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_text(
        self, tokens: torch.Tensor, pad_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = tokens.shape
        pos = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.enc_drop(self.tok_emb(tokens) + self.text_pos_emb(pos))
        mem = self.enc_norm(self.encoder(x, src_key_padding_mask=pad_mask))
        valid = (~pad_mask).to(dtype=mem.dtype).unsqueeze(-1)
        pooled = (mem * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        skill_logits = self.skill_head(pooled)
        return mem, pooled, skill_logits

    def _decode_from_inputs(
        self,
        dec_in: torch.Tensor,
        mem: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_steps, _ = dec_in.shape
        pos = torch.arange(n_steps, device=dec_in.device).unsqueeze(0).expand(bsz, n_steps)
        tgt = self.dec_drop(dec_in + self.kf_pos_emb(pos))
        causal = torch.triu(
            torch.full((n_steps, n_steps), float("-inf"), device=dec_in.device), diagonal=1
        )
        h = self.dec_norm(
            self.decoder(
                tgt,
                mem,
                tgt_mask=causal,
                memory_key_padding_mask=pad_mask,
            )
        )
        cmd = torch.tanh(self.cmd_head(h))
        dur = (F.softplus(self.dur_head(h).squeeze(-1)) + 0.30).clamp(0.30, 5.50)
        blend = 0.20 + 0.75 * torch.sigmoid(self.blend_head(h).squeeze(-1))
        stop_logit = self.stop_head(h).squeeze(-1)
        return cmd, dur, blend, stop_logit

    def forward(
        self,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor,
        target_cmd: torch.Tensor,
        target_dur: torch.Tensor,
        target_blend: torch.Tensor,
        *,
        input_noise_std: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Teacher-forced forward pass with optional input noise to eliminate exposure bias."""
        mem, pooled, skill_logits = self.encode_text(tokens, pad_mask)
        bsz, k_len, _ = target_cmd.shape

        bos = self.bos_proj(pooled).unsqueeze(1)  # [B, 1, D]
        if k_len > 1:
            prev_cmd = target_cmd[:, :-1, :]
            prev_log_dur = torch.log(target_dur[:, :-1].clamp(min=0.25)).unsqueeze(-1)
            prev_blend = target_blend[:, :-1].unsqueeze(-1)
            prev_feat = torch.cat((prev_cmd, prev_log_dur, prev_blend), dim=-1)
            if input_noise_std > 0.0 and self.training:
                prev_feat = prev_feat + input_noise_std * torch.randn_like(prev_feat)
            prev_emb = self.kf_in_proj(prev_feat)
            dec_in = torch.cat((bos, prev_emb), dim=1)
        else:
            dec_in = bos

        cmd, dur, blend, stop_logit = self._decode_from_inputs(dec_in, mem, pad_mask)
        return {
            "cmd": cmd,
            "dur": dur,
            "blend": blend,
            "stop_logit": stop_logit,
            "skill_logits": skill_logits,
        }

    @torch.no_grad()
    def _generate_static_graph_body(
        self, tokens: torch.Tensor, pad_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static-shape, zero-sync, KV-cached full decode body suitable for CUDA Graph capture."""
        bsz = int(tokens.shape[0])
        mem, pooled, skill_logits = self.encode_text(tokens, pad_mask)
        limit = self.cfg.max_keyframes
        d = self.cfg.d_model
        nhead = self.cfg.nhead
        d_h = d // nhead
        n_layers = len(self.decoder.layers)
        dtype = mem.dtype
        device = mem.device

        # Pre-project Cross-Attention K & V once per layer
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.decoder.layers:
            mha = layer.multihead_attn
            w_k, w_v = mha.in_proj_weight[d : 2 * d], mha.in_proj_weight[2 * d :]
            b_k = mha.in_proj_bias[d : 2 * d] if mha.in_proj_bias is not None else None
            b_v = mha.in_proj_bias[2 * d :] if mha.in_proj_bias is not None else None
            k_m = F.linear(mem, w_k, b_k).view(bsz, -1, nhead, d_h).transpose(1, 2).contiguous()
            v_m = F.linear(mem, w_v, b_v).view(bsz, -1, nhead, d_h).transpose(1, 2).contiguous()
            cross_kv.append((k_m, v_m))

        cross_mask = (~pad_mask).unsqueeze(1).unsqueeze(2)
        k_caches = [
            torch.empty((bsz, nhead, limit, d_h), device=device, dtype=dtype)
            for _ in range(n_layers)
        ]
        v_caches = [
            torch.empty((bsz, nhead, limit, d_h), device=device, dtype=dtype)
            for _ in range(n_layers)
        ]

        step_in = self.bos_proj(pooled).unsqueeze(1)
        all_cmds = torch.empty((bsz, limit, 14), device=device, dtype=torch.float32)
        all_durs = torch.empty((bsz, limit), device=device, dtype=torch.float32)
        all_blends = torch.empty((bsz, limit), device=device, dtype=torch.float32)
        all_stops = torch.empty((bsz, limit), device=device, dtype=torch.float32)

        for step in range(limit):
            x = step_in + self.kf_pos_emb.weight[step : step + 1].unsqueeze(0)
            for li, layer in enumerate(self.decoder.layers):
                xn = layer.norm1(x)
                sa = layer.self_attn
                q_s, k_s, v_s = F.linear(xn, sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
                q_s = q_s.view(bsz, 1, nhead, d_h).transpose(1, 2)
                k_caches[li][:, :, step : step + 1, :] = k_s.view(
                    bsz, 1, nhead, d_h
                ).transpose(1, 2)
                v_caches[li][:, :, step : step + 1, :] = v_s.view(
                    bsz, 1, nhead, d_h
                ).transpose(1, 2)
                s_out = F.scaled_dot_product_attention(
                    q_s,
                    k_caches[li][:, :, : step + 1, :],
                    v_caches[li][:, :, : step + 1, :],
                )
                s_out = s_out.transpose(1, 2).reshape(bsz, 1, d)
                x = x + F.linear(s_out, sa.out_proj.weight, sa.out_proj.bias)

                xn2 = layer.norm2(x)
                ca = layer.multihead_attn
                w_q = ca.in_proj_weight[:d]
                b_q = ca.in_proj_bias[:d] if ca.in_proj_bias is not None else None
                q_c = F.linear(xn2, w_q, b_q).view(bsz, 1, nhead, d_h).transpose(1, 2)
                k_m, v_m = cross_kv[li]
                c_out = F.scaled_dot_product_attention(q_c, k_m, v_m, attn_mask=cross_mask)
                c_out = c_out.transpose(1, 2).reshape(bsz, 1, d)
                x = x + F.linear(c_out, ca.out_proj.weight, ca.out_proj.bias)

                xn3 = layer.norm3(x)
                x = x + layer.linear2(F.gelu(layer.linear1(xn3)))

            h = self.dec_norm(x).squeeze(1)
            cmd_k = torch.tanh(self.cmd_head(h))
            dur_k = (F.softplus(self.dur_head(h).squeeze(-1)) + 0.30).clamp(0.30, 5.50)
            blend_k = 0.20 + 0.75 * torch.sigmoid(self.blend_head(h).squeeze(-1))
            p_stop = torch.sigmoid(self.stop_head(h).squeeze(-1))

            all_cmds[:, step, :] = cmd_k.float()
            all_durs[:, step] = dur_k.float()
            all_blends[:, step] = blend_k.float()
            all_stops[:, step] = p_stop.float()

            if step + 1 < limit:
                feat_k = torch.cat(
                    (
                        cmd_k,
                        torch.log(dur_k.clamp(min=0.25)).unsqueeze(-1),
                        blend_k.unsqueeze(-1),
                    ),
                    dim=-1,
                ).to(dtype)
                step_in = self.kf_in_proj(feat_k).unsqueeze(1)

        return all_cmds, all_durs, all_blends, all_stops, torch.sigmoid(skill_logits.float())

    @torch.no_grad()
    def generate(
        self,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor,
        *,
        stop_threshold: float = 0.50,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Fast autoregressive generation with incremental self-KV & pre-projected cross-KV."""
        return self.generate_batch(
            tokens, pad_mask, stop_threshold=stop_threshold, max_steps=max_steps
        )[0]

    @torch.no_grad()
    def generate_batch(
        self,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor,
        *,
        stop_threshold: float = 0.50,
        max_steps: int | None = None,
    ) -> list[dict[str, Any]]:
        """Batched incremental KV-cache autoregressive generation (O(K) instead of O(K^2))."""
        self.eval()
        bsz = int(tokens.shape[0])
        mem, pooled, skill_logits = self.encode_text(tokens, pad_mask)
        limit = min(self.cfg.max_keyframes, int(max_steps or self.cfg.max_keyframes))
        d = self.cfg.d_model
        nhead = self.cfg.nhead
        d_h = d // nhead
        n_layers = len(self.decoder.layers)
        dtype = mem.dtype
        device = mem.device

        # Pre-project Cross-Attention K & V once per layer (saves K x L redundant matmuls)
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.decoder.layers:
            mha = layer.multihead_attn
            w_k, w_v = mha.in_proj_weight[d : 2 * d], mha.in_proj_weight[2 * d :]
            b_k = mha.in_proj_bias[d : 2 * d] if mha.in_proj_bias is not None else None
            b_v = mha.in_proj_bias[2 * d :] if mha.in_proj_bias is not None else None
            k_m = F.linear(mem, w_k, b_k).view(bsz, -1, nhead, d_h).transpose(1, 2).contiguous()
            v_m = F.linear(mem, w_v, b_v).view(bsz, -1, nhead, d_h).transpose(1, 2).contiguous()
            cross_kv.append((k_m, v_m))

        # Additive attention mask for padded encoder keys: [B, 1, 1, L]
        cross_mask: torch.Tensor | None = None
        if bool(pad_mask.any()):
            cross_mask = (~pad_mask).unsqueeze(1).unsqueeze(2)  # bool mask: True = attend

        # Pre-allocate static incremental Self-Attention KV-cache [n_layers, B, H, limit, d_h]
        k_caches = [
            torch.empty((bsz, nhead, limit, d_h), device=device, dtype=dtype)
            for _ in range(n_layers)
        ]
        v_caches = [
            torch.empty((bsz, nhead, limit, d_h), device=device, dtype=dtype)
            for _ in range(n_layers)
        ]

        step_in = self.bos_proj(pooled).unsqueeze(1)  # [B, 1, D]
        all_cmds = torch.empty((bsz, limit, 14), device=device, dtype=torch.float32)
        all_durs = torch.empty((bsz, limit), device=device, dtype=torch.float32)
        all_blends = torch.empty((bsz, limit), device=device, dtype=torch.float32)
        all_stops = torch.empty((bsz, limit), device=device, dtype=torch.float32)
        finished = torch.zeros((bsz,), device=device, dtype=torch.bool)
        lengths = torch.full((bsz,), limit, device=device, dtype=torch.long)

        for step in range(limit):
            x = step_in + self.kf_pos_emb.weight[step : step + 1].unsqueeze(0)
            for li, layer in enumerate(self.decoder.layers):
                # 1) Pre-Norm Self-Attention with incremental KV-cache
                xn = layer.norm1(x)
                sa = layer.self_attn
                qkv = F.linear(xn, sa.in_proj_weight, sa.in_proj_bias)
                q_s, k_s, v_s = qkv.chunk(3, dim=-1)
                q_s = q_s.view(bsz, 1, nhead, d_h).transpose(1, 2)
                k_caches[li][:, :, step : step + 1, :] = k_s.view(
                    bsz, 1, nhead, d_h
                ).transpose(1, 2)
                v_caches[li][:, :, step : step + 1, :] = v_s.view(
                    bsz, 1, nhead, d_h
                ).transpose(1, 2)
                s_out = F.scaled_dot_product_attention(
                    q_s,
                    k_caches[li][:, :, : step + 1, :],
                    v_caches[li][:, :, : step + 1, :],
                )
                s_out = s_out.transpose(1, 2).reshape(bsz, 1, d)
                x = x + F.linear(s_out, sa.out_proj.weight, sa.out_proj.bias)

                # 2) Pre-Norm Cross-Attention reusing pre-projected K & V
                xn2 = layer.norm2(x)
                ca = layer.multihead_attn
                w_q = ca.in_proj_weight[:d]
                b_q = ca.in_proj_bias[:d] if ca.in_proj_bias is not None else None
                q_c = F.linear(xn2, w_q, b_q).view(bsz, 1, nhead, d_h).transpose(1, 2)
                k_m, v_m = cross_kv[li]
                c_out = F.scaled_dot_product_attention(q_c, k_m, v_m, attn_mask=cross_mask)
                c_out = c_out.transpose(1, 2).reshape(bsz, 1, d)
                x = x + F.linear(c_out, ca.out_proj.weight, ca.out_proj.bias)

                # 3) Pre-Norm FFN
                xn3 = layer.norm3(x)
                x = x + layer.linear2(F.gelu(layer.linear1(xn3)))

            h = self.dec_norm(x).squeeze(1)  # [B, D]
            cmd_k = torch.tanh(self.cmd_head(h))
            dur_k = (F.softplus(self.dur_head(h).squeeze(-1)) + 0.30).clamp(0.30, 5.50)
            blend_k = 0.20 + 0.75 * torch.sigmoid(self.blend_head(h).squeeze(-1))
            p_stop = torch.sigmoid(self.stop_head(h).squeeze(-1))

            all_cmds[:, step, :] = cmd_k.float()
            all_durs[:, step] = dur_k.float()
            all_blends[:, step] = blend_k.float()
            all_stops[:, step] = p_stop.float()

            newly_done = (~finished) & (p_stop >= stop_threshold)
            lengths = torch.where(newly_done, torch.full_like(lengths, step + 1), lengths)
            finished = finished | newly_done
            if bool(finished.all()):
                break

            feat_k = torch.cat(
                (
                    cmd_k,
                    torch.log(dur_k.clamp(min=0.25)).unsqueeze(-1),
                    blend_k.unsqueeze(-1),
                ),
                dim=-1,
            ).to(dtype)
            step_in = self.kf_in_proj(feat_k).unsqueeze(1)

        # Single bulk GPU->CPU transfer for the entire batch
        cmds_cpu = all_cmds.cpu()
        durs_cpu = all_durs.cpu().tolist()
        blends_cpu = all_blends.cpu().tolist()
        stops_cpu = all_stops.cpu().tolist()
        lens_cpu = lengths.cpu().tolist()
        probs_cpu = torch.sigmoid(skill_logits.float()).cpu()

        results: list[dict[str, Any]] = []
        for i in range(bsz):
            k_len = int(lens_cpu[i])
            probs = probs_cpu[i]
            active_tags = [
                SKILL_TAGS[j]
                for j in torch.argsort(probs, descending=True).tolist()
                if float(probs[j].item()) >= 0.35
            ][:4]
            if not active_tags:
                active_tags = [SKILL_TAGS[int(torch.argmax(probs).item())]]
            results.append(
                {
                    "cmds": cmds_cpu[i, :k_len],
                    "durs": durs_cpu[i][:k_len],
                    "blends": blends_cpu[i][:k_len],
                    "stop_probs": stops_cpu[i][:k_len],
                    "predicted_tags": active_tags,
                }
            )
        return results


class LunaSLMRuntime:
    """Loaded inference runtime for LunaLangSLM (BF16 + KV-cache + CUDA Graph, zero LLM)."""

    STATIC_GRAPH_LEN = 64

    def __init__(
        self,
        model: LunaLangMotionTransformer,
        tokenizer: BilingualMotionTokenizer,
        *,
        device: str | torch.device = "cpu",
        metadata: dict[str, Any] | None = None,
        use_bf16: bool = True,
        use_cuda_graph: bool = True,
    ):
        self.device = torch.device(device)
        self.use_bf16 = bool(
            use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.model = model.to(self.device).eval()
        if self.use_bf16:
            self.model = self.model.to(dtype=torch.bfloat16)
        self.tokenizer = tokenizer
        self.metadata = dict(metadata or {})
        self._graph: Any = None
        self._g_tokens: torch.Tensor | None = None
        self._g_pad: torch.Tensor | None = None
        self._g_outs: tuple[torch.Tensor, ...] | None = None
        if use_cuda_graph and self.device.type == "cuda" and torch.cuda.is_available():
            self._capture_single_prompt_graph()

    def _capture_single_prompt_graph(self) -> None:
        """Capture full Encoder + 14-step KV-cached Decoder into ONE single CUDA Graph."""
        try:
            max_t = min(self.STATIC_GRAPH_LEN, self.model.cfg.max_text_len)
            g_tok = torch.full(
                (1, max_t), BilingualMotionTokenizer.PAD_ID, dtype=torch.long, device=self.device
            )
            g_pad = torch.ones((1, max_t), dtype=torch.bool, device=self.device)
            g_tok[0, 0] = BilingualMotionTokenizer.BOS_ID
            g_tok[0, 1] = BilingualMotionTokenizer.EOS_ID
            g_pad[0, :2] = False

            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _ = self.model._generate_static_graph_body(g_tok, g_pad)
            torch.cuda.current_stream(self.device).wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outs = self.model._generate_static_graph_body(g_tok, g_pad)
            self._graph = graph
            self._g_tokens = g_tok
            self._g_pad = g_pad
            self._g_outs = outs
        except Exception:
            self._graph = None

    @classmethod
    def load(
        cls,
        checkpoint: Path | str = DEFAULT_SLM_CHECKPOINT,
        *,
        device: str | torch.device = "cpu",
        use_bf16: bool = True,
        use_cuda_graph: bool = True,
    ) -> LunaSLMRuntime:
        ckpt = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
        cfg = LunaLangSLMConfig.from_dict(ckpt["config"])
        tok = BilingualMotionTokenizer.from_state_dict(ckpt["tokenizer"])
        model = LunaLangMotionTransformer(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(
            model,
            tok,
            device=device,
            metadata=ckpt.get("metadata", {}),
            use_bf16=use_bf16,
            use_cuda_graph=use_cuda_graph,
        )

    def save(self, path: Path | str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Always persist FP32 state dict for maximum portability across CPU/GPU
        sd_fp32 = {k: v.detach().float().cpu() for k, v in self.model.state_dict().items()}
        torch.save(
            {
                "config": self.model.cfg.to_dict(),
                "tokenizer": self.tokenizer.state_dict(),
                "model_state_dict": sd_fp32,
                "metadata": self.metadata,
            },
            out,
        )

    @staticmethod
    def _postprocess(out: dict[str, Any]) -> dict[str, Any]:
        cmds = out["cmds"].clone()
        small_base = cmds[:, :3].abs() < 0.045
        cmds[:, :3] = torch.where(small_base, torch.zeros_like(cmds[:, :3]), cmds[:, :3])
        # Clamp to smooth envelope (CBF + hard shield still enforces 0 self-collision)
        cmds[:, 0:3] = cmds[:, 0:3].clamp(-0.85, 0.85)
        cmds[:, 3:6] = cmds[:, 3:6].clamp(-0.92, 0.92)
        cmds[:, 6:14] = cmds[:, 6:14].clamp(-0.95, 0.95)
        out["cmds"] = cmds
        return out

    def predict_keyframes(self, text: str) -> dict[str, Any]:
        """Run single-prompt GPU CUDA-Graph inference (zero Python dispatch overhead)."""
        if self._graph is not None and self._g_tokens is not None and self._g_pad is not None:
            seq = self.tokenizer.encode(text)
            max_t = int(self._g_tokens.shape[1])
            if len(seq) <= max_t:
                tok_cpu = torch.full((1, max_t), BilingualMotionTokenizer.PAD_ID, dtype=torch.long)
                pad_cpu = torch.ones((1, max_t), dtype=torch.bool)
                tok_cpu[0, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                pad_cpu[0, : len(seq)] = False
                self._g_tokens.copy_(tok_cpu, non_blocking=True)
                self._g_pad.copy_(pad_cpu, non_blocking=True)
                self._graph.replay()
                assert self._g_outs is not None
                all_cmds, all_durs, all_blends, all_stops, probs_t = self._g_outs
                stops = all_stops[0].cpu().tolist()
                k_len = len(stops)
                for idx, p in enumerate(stops):
                    if p >= 0.50:
                        k_len = idx + 1
                        break
                probs = probs_t[0].cpu()
                active_tags = [
                    SKILL_TAGS[j]
                    for j in torch.argsort(probs, descending=True).tolist()
                    if float(probs[j].item()) >= 0.35
                ][:4]
                if not active_tags:
                    active_tags = [SKILL_TAGS[int(torch.argmax(probs).item())]]
                return self._postprocess(
                    {
                        "cmds": all_cmds[0, :k_len].cpu(),
                        "durs": all_durs[0, :k_len].cpu().tolist(),
                        "blends": all_blends[0, :k_len].cpu().tolist(),
                        "stop_probs": stops[:k_len],
                        "predicted_tags": active_tags,
                    }
                )
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Run batched KV-cached BF16 GPU inference across multiple prompts simultaneously."""
        tokens, pad_mask = self.tokenizer.encode_batch(texts, device=self.device)
        outs = self.model.generate_batch(tokens, pad_mask)
        return [self._postprocess(o) for o in outs]


def compute_slm_loss(
    pred: dict[str, torch.Tensor],
    target_cmd: torch.Tensor,
    target_dur: torch.Tensor,
    target_blend: torch.Tensor,
    target_len: torch.Tensor,
    target_tags: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked multi-task loss for continuous keyframe regression + EOS + semantic tags."""
    bsz, k_max, _ = target_cmd.shape
    step_idx = torch.arange(k_max, device=target_cmd.device).unsqueeze(0).expand(bsz, k_max)
    valid_mask = step_idx < target_len.unsqueeze(1)  # [B, K]
    valid_f = valid_mask.float()
    denom = valid_f.sum().clamp(min=1.0)

    # Extra weight on active non-zero targets so the model stays sharp and expressive
    active_w = 1.0 + 0.65 * (target_cmd.abs() > 0.03).float()
    cmd_err = F.smooth_l1_loss(pred["cmd"], target_cmd, beta=0.06, reduction="none") * active_w
    cmd_loss = (cmd_err.mean(dim=-1) * valid_f).sum() / denom

    dur_err = F.smooth_l1_loss(
        torch.log(pred["dur"].clamp(min=0.25)),
        torch.log(target_dur.clamp(min=0.25)),
        beta=0.10,
        reduction="none",
    )
    dur_loss = (dur_err * valid_f).sum() / denom

    blend_err = F.smooth_l1_loss(pred["blend"], target_blend, beta=0.08, reduction="none")
    blend_loss = (blend_err * valid_f).sum() / denom

    stop_target = (step_idx == (target_len.unsqueeze(1) - 1)).float()
    stop_bce = F.binary_cross_entropy_with_logits(pred["stop_logit"], stop_target, reduction="none")
    stop_loss = (stop_bce * valid_f).sum() / denom

    tag_loss = F.binary_cross_entropy_with_logits(pred["skill_logits"], target_tags)

    total = (
        5.0 * cmd_loss + 0.60 * dur_loss + 0.40 * blend_loss + 0.85 * stop_loss + 0.25 * tag_loss
    )

    with torch.no_grad():
        cmd_mae = ((pred["cmd"] - target_cmd).abs().mean(dim=-1) * valid_f).sum() / denom
        stop_pred_ok = (
            ((torch.sigmoid(pred["stop_logit"]) >= 0.5) == (stop_target > 0.5)) & valid_mask
        ).float().sum() / denom
        if not math.isfinite(float(total.item())):
            raise FloatingPointError("Non-finite SLM loss encountered.")

    metrics = {
        "loss": float(total.item()),
        "cmd_mae": float(cmd_mae.item()),
        "dur_loss": float(dur_loss.item()),
        "stop_acc": float(stop_pred_ok.item()),
        "tag_loss": float(tag_loss.item()),
    }
    return total, metrics
