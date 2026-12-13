#!/usr/bin/env python3
"""Convert ByteDance Protenix `protenix_base_constraint_v0.5.0.pt` -> colabfold-cuda haiku blob (.bin.zst).

Standalone CPU-only script (requires only `torch` and `numpy`, plus `zstandard` or the `zstd` CLI).
Follows `sokrypton/colabfold-jax` (`converters/protenix2.py`, `converters/quantise.py`) conventions
byte-for-byte, plus exports the four Protenix constraint-embedder weights into `diffuser/evoformer`:
  - `diffuser/evoformer/protenix_pocket/weights`       (1, c_z)   float32
  - `diffuser/evoformer/protenix_contact/weights`      (2, c_z)   float32
  - `diffuser/evoformer/protenix_contact_atom/weights` (2, c_z)   float32
  - `diffuser/evoformer/protenix_substructure_zero`    (c_z,)     float32
    The exact constant vector output by `SubstructureEmbedder(zeros)` for every token pair (i, j),
    independent of N, verified across N = 3, 6, 12 at conversion time.

Usage:
  python tools/convert_protenix_constraint.py \
    --checkpoint ~/checkpoint/protenix_base_constraint_v0.5.0.pt \
    --out-dir ~/.cache/localfold/af3am-protenix05_constraint \
    --scheme int8
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Constants matching sokrypton/colabfold-jax (converters/common.py, openfold3.py, quantise.py)
# ---------------------------------------------------------------------------

BLOB_CONVENTION = 4
SCALE_SUFFIX = '__q_scale'
MIN_ELEMENTS = 2 ** 16
BLOCK_ROWS = 128
TARGET_RMS = 1e-2
FINEST_ROWS = 16
_FP16_MAX = float(np.finfo(np.float16).max)

# OF3/Protenix 32-class restype -> AF3 31-class restype:
#   AF3: 0-20=protein+UNK, 21=GAP, 22-25=A/G/C/U, 26-29=DA/DG/DC/DT, 30=N
#   OF3: 0-20=protein+UNK, 21-25=A/G/C/U/N, 26-30=DA/DG/DC/DT/DN, 31=GAP
_AF3_TO_OF3_AATYPE = np.array(
    list(range(21)) + [31] + [21, 22, 23, 24] + [26, 27, 28, 29] + [25],
    dtype=np.int32,
)
_AF3_TO_OF3_MSA = np.concatenate([_AF3_TO_OF3_AATYPE, [30]]).astype(np.int32)
_OF3_UNK_DNA_AATYPE = 30

# Tensors kept exact float32 even under int8 scheme (tiny constraint vectors, <3 KB total).
_KEEP_FP32_SCOPES = {
    ('diffuser/evoformer/protenix_pocket', 'weights'),
    ('diffuser/evoformer/protenix_contact', 'weights'),
    ('diffuser/evoformer/protenix_contact_atom', 'weights'),
    ('diffuser/evoformer', 'protenix_substructure_zero'),
}


# ---------------------------------------------------------------------------
# Tracked state dict (so every single checkpoint tensor is audited)
# ---------------------------------------------------------------------------

class TrackedSD:
    def __init__(self, raw: dict):
        self._d = raw
        self.used: set[str] = set()

    def __contains__(self, key: str) -> bool:
        return key in self._d

    def keys(self):
        return self._d.keys()

    def get(self, key: str) -> np.ndarray:
        if key not in self._d:
            raise KeyError(f'missing checkpoint key {key!r}')
        self.used.add(key)
        w = self._d[key]
        if hasattr(w, 'detach'):
            return w.detach().float().cpu().numpy()
        return np.asarray(w, dtype=np.float32)

    def raw_tensor(self, key: str) -> torch.Tensor:
        if key not in self._d:
            raise KeyError(f'missing checkpoint key {key!r}')
        self.used.add(key)
        return self._d[key].detach().float().cpu()


# ---------------------------------------------------------------------------
# Tensor helpers (identical to colabfold-jax converters/common.py & openfold3.py)
# ---------------------------------------------------------------------------

def _t(w: np.ndarray) -> np.ndarray:
    return np.asarray(w, dtype=np.float32).T


def _qk_grid(w: np.ndarray, H: int, D: int) -> np.ndarray:
    return np.asarray(w, dtype=np.float32).reshape(H, D, -1)


def _v_std(w: np.ndarray, H: int, D: int) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(w, dtype=np.float32).T).reshape(-1, H, D)


def _interleave(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return np.stack([a.T, b.T], axis=-1).reshape(a.shape[1], -1)


def _block_concat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(a, dtype=np.float32).T, np.asarray(b, dtype=np.float32).T], axis=-1)


def _fold_element_index_shift(w: np.ndarray) -> np.ndarray:
    rows = np.maximum(0, np.arange(w.shape[0]) - 1)
    return w[rows]


def _reorder_msa_weights(w: np.ndarray) -> np.ndarray:
    return np.concatenate([w[_AF3_TO_OF3_MSA], w[32:]], axis=0)


def _reorder_target_feat_weights(w: np.ndarray) -> np.ndarray:
    remap = _AF3_TO_OF3_AATYPE
    return np.concatenate([
        w[384 + remap],   # aatype  (31)
        w[416 + remap],   # profile (31)
        w[448:449],       # del_mean (1)
        w[0:384],         # atom_cross_att (384)
    ], axis=0)


def _reorder_features_1d(arr: np.ndarray, c_single: int = 384, pad_unk_dna: bool = True) -> np.ndarray:
    remap = _AF3_TO_OF3_AATYPE
    unk = _OF3_UNK_DNA_AATYPE
    aatype = [arr[c_single + 384 + remap]]
    profile = [arr[c_single + 416 + remap]]
    if pad_unk_dna:
        aatype.append(arr[c_single + 384 + unk: c_single + 385 + unk])
        profile.append(arr[c_single + 416 + unk: c_single + 417 + unk])
    return np.concatenate([
        arr[0:c_single],
        *aatype,
        *profile,
        arr[c_single + 448: c_single + 449],
        arr[c_single: c_single + 384],
    ], axis=0)


def _set(params: dict, scope: str, name: str, arr: np.ndarray) -> None:
    params.setdefault(scope, {})[name] = np.asarray(arr, dtype=np.float32)


def _populate_scope(params: dict, scope: str, local_dict: dict) -> None:
    for k, v in local_dict.items():
        if k.startswith('::'):
            _set(params, scope, k[2:], v)
        elif '/' in k:
            sub, name = k.rsplit('/', 1)
            _set(params, f'{scope}/{sub}', name, v)
        else:
            _set(params, scope, k, v)


def _stack_blocks(per_block_fn, n_blocks: int) -> dict:
    all_dicts = [per_block_fn(i) for i in range(n_blocks)]
    ref = {}
    for d in all_dicts:
        for k, v in d.items():
            ref.setdefault(k, v)
    return {
        key: np.stack([d[key] if key in d else np.zeros_like(refv) for d in all_dicts], axis=0)
        for key, refv in ref.items()
    }


# ---------------------------------------------------------------------------
# Module primitives (Protenix dialect)
# ---------------------------------------------------------------------------

def _transition(sd: TrackedSD, prefix: str) -> dict:
    return {
        'input_layer_norm/scale': sd.get(f'{prefix}.layernorm1.weight'),
        'input_layer_norm/offset': sd.get(f'{prefix}.layernorm1.bias'),
        'transition1/weights': _block_concat(
            sd.get(f'{prefix}.linear_no_bias_a.weight'),
            sd.get(f'{prefix}.linear_no_bias_b.weight'),
        ),
        'transition2/weights': _t(sd.get(f'{prefix}.linear_no_bias.weight')),
    }


def _triangle_mul(sd: TrackedSD, prefix: str, outgoing: bool) -> dict:
    ap, bp = f'{prefix}.linear_a_p.weight', f'{prefix}.linear_b_p.weight'
    ag, bg = f'{prefix}.linear_a_g.weight', f'{prefix}.linear_b_g.weight'
    if not outgoing:
        ap, bp = bp, ap
        ag, bg = bg, ag
    return {
        'left_norm_input/scale': sd.get(f'{prefix}.layer_norm_in.weight'),
        'left_norm_input/offset': sd.get(f'{prefix}.layer_norm_in.bias'),
        'center_norm/scale': sd.get(f'{prefix}.layer_norm_out.weight'),
        'center_norm/offset': sd.get(f'{prefix}.layer_norm_out.bias'),
        'gating_linear/weights': _t(sd.get(f'{prefix}.linear_g.weight')),
        'output_projection/weights': _t(sd.get(f'{prefix}.linear_z.weight')),
        'projection/weights': _interleave(sd.get(ap), sd.get(bp)),
        'gate/weights': _interleave(sd.get(ag), sd.get(bg)),
    }


def _grid_attention(sd: TrackedSD, prefix: str, H: int, D: int) -> dict:
    return {
        'act_norm/scale': sd.get(f'{prefix}.layer_norm.weight'),
        'act_norm/offset': sd.get(f'{prefix}.layer_norm.bias'),
        'pair_bias_projection/weights': _t(sd.get(f'{prefix}.linear.weight')),
        'q_projection/weights': _qk_grid(sd.get(f'{prefix}.mha.linear_q.weight'), H, D),
        'k_projection/weights': _qk_grid(sd.get(f'{prefix}.mha.linear_k.weight'), H, D),
        'v_projection/weights': _v_std(sd.get(f'{prefix}.mha.linear_v.weight'), H, D),
        'gating_query/weights': sd.get(f'{prefix}.mha.linear_g.weight'),
        'output_projection/weights': _t(sd.get(f'{prefix}.mha.linear_o.weight')),
    }


def _single_attention(sd: TrackedSD, prefix: str, H: int, D: int) -> dict:
    return {
        'single_pair_logits_norm/scale': sd.get(f'{prefix}.layernorm_z.weight'),
        'single_pair_logits_norm/offset': sd.get(f'{prefix}.layernorm_z.bias'),
        'single_pair_logits_projection/weights': _t(sd.get(f'{prefix}.linear_nobias_z.weight')),
        'single_attention_layer_norm/scale': sd.get(f'{prefix}.layernorm_a.weight'),
        'single_attention_layer_norm/offset': sd.get(f'{prefix}.layernorm_a.bias'),
        'single_attention_q_projection/weights': _v_std(sd.get(f'{prefix}.attention.linear_q.weight'), H, D),
        'single_attention_q_projection/bias': sd.get(f'{prefix}.attention.linear_q.bias').reshape(H, D),
        'single_attention_k_projection/weights': _v_std(sd.get(f'{prefix}.attention.linear_k.weight'), H, D),
        'single_attention_v_projection/weights': _v_std(sd.get(f'{prefix}.attention.linear_v.weight'), H, D),
        'single_attention_gating_query/weights': _t(sd.get(f'{prefix}.attention.linear_g.weight')),
        'single_attention_transition2/weights': _t(sd.get(f'{prefix}.attention.linear_o.weight')),
    }


def _msa_attention(sd: TrackedSD, prefix: str, H: int, D: int) -> dict:
    return {
        'act_norm/scale': sd.get(f'{prefix}.layernorm_m.weight'),
        'act_norm/offset': sd.get(f'{prefix}.layernorm_m.bias'),
        'pair_norm/scale': sd.get(f'{prefix}.layernorm_z.weight'),
        'pair_norm/offset': sd.get(f'{prefix}.layernorm_z.bias'),
        'pair_logits/weights': _t(sd.get(f'{prefix}.linear_no_bias_z.weight')),
        'v_projection/weights': _v_std(sd.get(f'{prefix}.linear_no_bias_mv.weight'), H, D),
        'gating_query/weights': _t(sd.get(f'{prefix}.linear_no_bias_mg.weight')),
        'output_projection/weights': _t(sd.get(f'{prefix}.linear_no_bias_out.weight')),
    }


def _outer_product_mean(sd: TrackedSD, prefix: str, c_hidden: int) -> dict:
    w = sd.get(f'{prefix}.linear_out.weight')
    cz = w.shape[0]
    return {
        'layer_norm_input/scale': sd.get(f'{prefix}.layer_norm.weight'),
        'layer_norm_input/offset': sd.get(f'{prefix}.layer_norm.bias'),
        'left_projection/weights': _t(sd.get(f'{prefix}.linear_1.weight')),
        'right_projection/weights': _t(sd.get(f'{prefix}.linear_2.weight')),
        '::output_w': w.T.reshape(c_hidden, c_hidden, cz),
        '::output_b': sd.get(f'{prefix}.linear_out.bias'),
    }


def _pair_block(sd: TrackedSD, prefix: str, pair_H: int, pair_D: int) -> dict:
    out = {}
    for tag, name, outgoing in [
        ('triangle_multiplication_outgoing', 'tri_mul_out', True),
        ('triangle_multiplication_incoming', 'tri_mul_in', False),
    ]:
        for k, v in _triangle_mul(sd, f'{prefix}.{name}', outgoing).items():
            out[f'{tag}/{k}'] = v
    for tag, name in [('pair_attention1', 'tri_att_start'), ('pair_attention2', 'tri_att_end')]:
        for k, v in _grid_attention(sd, f'{prefix}.{name}', pair_H, pair_D).items():
            out[f'{tag}/{k}'] = v
    for k, v in _transition(sd, f'{prefix}.pair_transition').items():
        out[f'pair_transition/{k}'] = v
    return out


# ---------------------------------------------------------------------------
# Trunk, heads, diffusion mappers (matching colabfold-jax converters/protenix2.py)
# ---------------------------------------------------------------------------

def map_input_embeddings(sd: TrackedSD, params: dict) -> None:
    scope = 'diffuser/evoformer'
    _set(params, f'{scope}/prev_embedding_layer_norm', 'scale', sd.get('layernorm_z_cycle.weight'))
    _set(params, f'{scope}/prev_embedding_layer_norm', 'offset', sd.get('layernorm_z_cycle.bias'))
    _set(params, f'{scope}/prev_embedding', 'weights', _t(sd.get('linear_no_bias_z_cycle.weight')))
    _set(params, f'{scope}/prev_single_embedding_layer_norm', 'scale', sd.get('layernorm_s.weight'))
    _set(params, f'{scope}/prev_single_embedding_layer_norm', 'offset', sd.get('layernorm_s.bias'))
    _set(params, f'{scope}/prev_single_embedding', 'weights', _t(sd.get('linear_no_bias_s.weight')))

    sinit = sd.get('linear_no_bias_sinit.weight')
    _set(params, f'{scope}/single_activations', 'weights', _reorder_target_feat_weights(_t(sinit)))
    z1 = sd.get('linear_no_bias_zinit1.weight')
    z2 = sd.get('linear_no_bias_zinit2.weight')
    _set(params, f'{scope}/left_single', 'weights', _reorder_target_feat_weights((z1 @ sinit).T))
    _set(params, f'{scope}/right_single', 'weights', _reorder_target_feat_weights((z2 @ sinit).T))

    _set(params, f'{scope}/~_relative_encoding/position_activations', 'weights',
         _t(sd.get('relative_position_encoding.linear_no_bias.weight')))
    _set(params, f'{scope}/bond_embedding', 'weights', _t(sd.get('linear_no_bias_token_bond.weight')))
    _set(params, f'{scope}/msa_activations', 'weights',
         _reorder_msa_weights(_t(sd.get('msa_module.linear_no_bias_m.weight'))))
    _set(params, f'{scope}/extra_msa_target_feat', 'weights',
         _reorder_target_feat_weights(_t(sd.get('msa_module.linear_no_bias_s.weight'))))


def map_msa_stack(sd: TrackedSD, params: dict, n_blocks: int, msa_H: int, msa_D: int,
                  pair_H: int, pair_D: int, opm_hidden: int) -> None:
    def block(i: int) -> dict:
        prefix = f'msa_module.blocks.{i}'
        out = {}
        if f'{prefix}.msa_stack.msa_pair_weighted_averaging.layernorm_m.weight' in sd:
            for k, v in _msa_attention(sd, f'{prefix}.msa_stack.msa_pair_weighted_averaging', msa_H, msa_D).items():
                out[f'msa_attention1/{k}'] = v
            for k, v in _transition(sd, f'{prefix}.msa_stack.transition_m').items():
                out[f'msa_transition/{k}'] = v
        for k, v in _outer_product_mean(sd, f'{prefix}.outer_product_mean_msa', opm_hidden).items():
            if k.startswith('::'):
                out[f'outer_product_mean:{k[2:]}'] = v
            else:
                out[f'outer_product_mean/{k}'] = v
        out.update(_pair_block(sd, f'{prefix}.pair_stack', pair_H, pair_D))
        return out

    stacked = _stack_blocks(block, n_blocks)
    regrouped = {}
    for k, v in stacked.items():
        if ':' in k and '/' not in k:
            sub, name = k.split(':', 1)
            regrouped[f'{sub}/{name}'] = v
        else:
            regrouped[k] = v
    _populate_scope(params, 'diffuser/evoformer/__layer_stack_no_per_layer/msa_stack', regrouped)


def map_pairformer_stack(sd: TrackedSD, params: dict, n_blocks: int,
                         pair_H: int, pair_D: int, single_H: int, single_D: int) -> None:
    def block(i: int) -> dict:
        prefix = f'pairformer_stack.blocks.{i}'
        out = _pair_block(sd, prefix, pair_H, pair_D)
        out.update(_single_attention(sd, f'{prefix}.attention_pair_bias', single_H, single_D))
        for k, v in _transition(sd, f'{prefix}.single_transition').items():
            out[f'single_transition/{k}'] = v
        return out

    _populate_scope(params, 'diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer',
                    _stack_blocks(block, n_blocks))


def map_distogram_head(sd: TrackedSD, params: dict) -> None:
    _set(params, 'diffuser/distogram_head/half_logits', 'weights', _t(sd.get('distogram_head.linear.weight')))
    _set(params, 'diffuser/distogram_head/half_logits', 'bias', sd.get('distogram_head.linear.bias'))


def _plddt_logits(w: np.ndarray, c_s: int, bins: int, max_atoms: int) -> np.ndarray:
    atoms = w.shape[0]
    logits = np.transpose(w, (1, 0, 2))
    if atoms < max_atoms:
        pad = np.zeros((c_s, max_atoms - atoms, bins), dtype=logits.dtype)
        logits = np.concatenate([logits, pad], axis=1)
    return logits


def map_confidence_head(sd: TrackedSD, params: dict, n_layers: int,
                        pair_H: int, pair_D: int, single_H: int, single_D: int,
                        c_s: int = 384, max_atoms_per_token: int = 24) -> None:
    scope_base = 'diffuser/confidence_head'

    def block(i: int) -> dict:
        prefix = f'confidence_head.pairformer_stack.blocks.{i}'
        out = _pair_block(sd, prefix, pair_H, pair_D)
        out.update(_single_attention(sd, f'{prefix}.attention_pair_bias', single_H, single_D))
        for k, v in _transition(sd, f'{prefix}.single_transition').items():
            out[f'single_transition/{k}'] = v
        return out

    _populate_scope(params, f'{scope_base}/__layer_stack_no_per_layer/confidence_pairformer',
                    _stack_blocks(block, n_layers))

    embed_scope = f'{scope_base}/~_embed_features'
    _set(params, f'{embed_scope}/left_target_feat_project', 'weights',
         _reorder_target_feat_weights(_t(sd.get('confidence_head.linear_no_bias_s1.weight'))))
    _set(params, f'{embed_scope}/right_target_feat_project', 'weights',
         _reorder_target_feat_weights(_t(sd.get('confidence_head.linear_no_bias_s2.weight'))))
    _set(params, f'{embed_scope}/distogram_feat_project', 'weights',
         _t(sd.get('confidence_head.linear_no_bias_d.weight')))
    _set(params, f'{embed_scope}/distance_feat_project', 'weights',
         _t(sd.get('confidence_head.linear_no_bias_d_wo_onehot.weight')))

    _set(params, f'{scope_base}/input_single_norm', 'scale', sd.get('confidence_head.input_strunk_ln.weight'))
    _set(params, f'{scope_base}/input_single_norm', 'offset', sd.get('confidence_head.input_strunk_ln.bias'))
    _set(params, f'{scope_base}/logits_ln', 'scale', sd.get('confidence_head.pde_ln.weight'))
    _set(params, f'{scope_base}/logits_ln', 'offset', sd.get('confidence_head.pde_ln.bias'))
    _set(params, f'{scope_base}/left_half_distance_logits', 'weights',
         _t(sd.get('confidence_head.linear_no_bias_pde.weight')))
    _set(params, f'{scope_base}/pae_logits_ln', 'scale', sd.get('confidence_head.pae_ln.weight'))
    _set(params, f'{scope_base}/pae_logits_ln', 'offset', sd.get('confidence_head.pae_ln.bias'))
    _set(params, f'{scope_base}/pae_logits', 'weights', _t(sd.get('confidence_head.linear_no_bias_pae.weight')))
    _set(params, f'{scope_base}/plddt_logits_ln', 'scale', sd.get('confidence_head.plddt_ln.weight'))
    _set(params, f'{scope_base}/plddt_logits_ln', 'offset', sd.get('confidence_head.plddt_ln.bias'))
    _set(params, f'{scope_base}/plddt_logits', 'weights',
         _plddt_logits(sd.get('confidence_head.plddt_weight'), c_s, 50, max_atoms_per_token))
    _set(params, f'{scope_base}/experimentally_resolved_ln', 'scale', sd.get('confidence_head.resolved_ln.weight'))
    _set(params, f'{scope_base}/experimentally_resolved_ln', 'offset', sd.get('confidence_head.resolved_ln.bias'))
    _set(params, f'{scope_base}/experimentally_resolved_logits', 'weights',
         _plddt_logits(sd.get('confidence_head.resolved_weight'), c_s, 2, max_atoms_per_token))


def _p_adaln(sd: TrackedSD, prefix: str, name: str) -> dict:
    return {
        f'{name}single_cond_layer_norm/scale': sd.get(f'{prefix}.layernorm_s.weight'),
        f'{name}single_cond_scale/weights': _t(sd.get(f'{prefix}.linear_s.weight')),
        f'{name}single_cond_scale/bias': sd.get(f'{prefix}.linear_s.bias'),
        f'{name}single_cond_bias/weights': _t(sd.get(f'{prefix}.linear_nobias_s.weight')),
    }


def _p_cond_transition(sd: TrackedSD, prefix: str, name: str) -> dict:
    d = _p_adaln(sd, f'{prefix}.adaln', f'{name}ffw_')
    d[f'{name}ffw_transition1/weights'] = _block_concat(
        sd.get(f'{prefix}.linear_nobias_a1.weight'),
        sd.get(f'{prefix}.linear_nobias_a2.weight'),
    )
    d[f'{name}ffw_transition2/weights'] = _t(sd.get(f'{prefix}.linear_nobias_b.weight'))
    d[f'{name}ffw_adaptive_zero_cond/weights'] = _t(sd.get(f'{prefix}.linear_s.weight'))
    d[f'{name}ffw_adaptive_zero_cond/bias'] = sd.get(f'{prefix}.linear_s.bias')
    return d


def _p_atom_transformer(sd: TrackedSD, params: dict, scope: str, base: str,
                        name: str, n_blocks: int, H: int, D: int) -> None:
    def block(i: int) -> dict:
        pa = f'{base}.blocks.{i}.attention_pair_bias'
        ct = f'{base}.blocks.{i}.conditioned_transition_block'
        out = {
            'pair_input_layer_norm/scale': sd.get(f'{pa}.layernorm_z.weight'),
            'pair_logits_projection/weights': _t(sd.get(f'{pa}.linear_nobias_z.weight')),
            f'{name}q_projection/weights': _v_std(sd.get(f'{pa}.attention.linear_q.weight'), H, D),
            f'{name}q_projection/bias': sd.get(f'{pa}.attention.linear_q.bias').reshape(H, D),
            f'{name}k_projection/weights': _v_std(sd.get(f'{pa}.attention.linear_k.weight'), H, D),
            f'{name}v_projection/weights': _v_std(sd.get(f'{pa}.attention.linear_v.weight'), H, D),
            f'{name}gating_query/weights': _t(sd.get(f'{pa}.attention.linear_g.weight')),
            f'{name}transition2/weights': _t(sd.get(f'{pa}.attention.linear_o.weight')),
            f'{name}adaptive_zero_cond/weights': _t(sd.get(f'{pa}.linear_a_last.weight')),
            f'{name}adaptive_zero_cond/bias': sd.get(f'{pa}.linear_a_last.bias'),
        }
        out.update(_p_adaln(sd, f'{pa}.layernorm_a', f'{name}q'))
        out.update(_p_adaln(sd, f'{pa}.layernorm_kv', f'{name}k'))
        out.update(_p_cond_transition(sd, ct, name))
        return out

    _populate_scope(params, f'{scope}/__layer_stack_no_per_layer', _stack_blocks(block, n_blocks))


def _p_ref_embedders(sd: TrackedSD, params: dict, scope: str, enc: str, pfx: str) -> None:
    f = sd.get(f'{enc}.linear_no_bias_f.weight')  # (128, 385) = [mask(1), elem(128), name(256)]
    _set(params, f'{scope}/{pfx}embed_ref_mask', 'weights', f[:, 0:1].T)
    _set(params, f'{scope}/{pfx}embed_ref_element', 'weights', _fold_element_index_shift(f[:, 1:129].T))
    _set(params, f'{scope}/{pfx}embed_ref_atom_name', 'weights', f[:, 129:385].T)
    _set(params, f'{scope}/{pfx}embed_ref_pos', 'weights', _t(sd.get(f'{enc}.linear_no_bias_ref_pos.weight')))
    _set(params, f'{scope}/{pfx}embed_ref_charge', 'weights', _t(sd.get(f'{enc}.linear_no_bias_ref_charge.weight')))

    for suf, leaf, dup in [
        ('embed_pair_offsets', 'linear_no_bias_d', True),
        ('embed_pair_distances', 'linear_no_bias_invd', True),
        ('embed_pair_offsets_valid', 'linear_no_bias_v', False),
    ]:
        w = _t(sd.get(f'{enc}.{leaf}.weight'))
        _set(params, f'{scope}/{pfx}{suf}', 'weights', w)
        if dup:
            _set(params, f'{scope}/{pfx}{suf}_1', 'weights', w)

    for suf, leaf in [
        ('single_to_pair_cond_row', 'linear_no_bias_cl'),
        ('single_to_pair_cond_col', 'linear_no_bias_cm'),
    ]:
        w = _t(sd.get(f'{enc}.{leaf}.weight'))
        _set(params, f'{scope}/{pfx}{suf}', 'weights', w)
        _set(params, f'{scope}/{pfx}{suf}_1', 'weights', w)

    _set(params, f'{scope}/{pfx}pair_mlp_1', 'weights', _t(sd.get(f'{enc}.small_mlp.1.weight')))
    _set(params, f'{scope}/{pfx}pair_mlp_2', 'weights', _t(sd.get(f'{enc}.small_mlp.3.weight')))
    _set(params, f'{scope}/{pfx}pair_mlp_3', 'weights', _t(sd.get(f'{enc}.small_mlp.5.weight')))
    _set(params, f'{scope}/{pfx}project_atom_features_for_aggr', 'weights', _t(sd.get(f'{enc}.linear_no_bias_q.weight')))


def _p_flat_swiglu(sd: TrackedSD, params: dict, scope: str, prefix: str, name: str) -> None:
    _set(params, f'{scope}/{name}ffw_layer_norm', 'scale', sd.get(f'{prefix}.layernorm1.weight'))
    _set(params, f'{scope}/{name}ffw_layer_norm', 'offset', sd.get(f'{prefix}.layernorm1.bias'))
    _set(params, f'{scope}/{name}ffw_transition1', 'weights', _block_concat(
        sd.get(f'{prefix}.linear_no_bias_a.weight'),
        sd.get(f'{prefix}.linear_no_bias_b.weight'),
    ))
    _set(params, f'{scope}/{name}ffw_transition2', 'weights', _t(sd.get(f'{prefix}.linear_no_bias.weight')))


def map_evoformer_conditioning(sd: TrackedSD, params: dict, n_atom: int, atom_H: int = 4, atom_D: int = 32) -> None:
    scope = 'diffuser'
    enc = 'input_embedder.atom_attention_encoder'
    _p_ref_embedders(sd, params, scope, enc, 'evoformer_conditioning_')
    _p_atom_transformer(sd, params, f'{scope}/evoformer_conditioning_atom_transformer_encoder',
                        f'{enc}.atom_transformer.diffusion_transformer',
                        'evoformer_conditioning_atom_transformer_encoder', n_atom, atom_H, atom_D)


def map_diffusion(sd: TrackedSD, params: dict, n_token: int, n_super: int,
                  n_atom_enc: int, n_atom_dec: int,
                  diff_H: int = 16, diff_D: int = 48, atom_H: int = 4, atom_D: int = 32) -> None:
    dm = 'diffusion_module'
    dc = f'{dm}.diffusion_conditioning'
    scope = 'diffuser/~/diffusion_head'

    _set(params, f'{scope}/relpe_projection', 'weights', _t(sd.get(f'{dc}.relpe.linear_no_bias.weight')))
    _set(params, f'{scope}/pair_cond_initial_norm', 'scale', sd.get(f'{dc}.layernorm_z.weight'))
    _set(params, f'{scope}/pair_cond_initial_projection', 'weights', _t(sd.get(f'{dc}.linear_no_bias_z.weight')))
    _p_flat_swiglu(sd, params, scope, f'{dc}.transition_z1', 'pair_transition_0')
    _p_flat_swiglu(sd, params, scope, f'{dc}.transition_z2', 'pair_transition_1')

    _set(params, f'{scope}/single_cond_initial_norm', 'scale',
         _reorder_features_1d(sd.get(f'{dc}.layernorm_s.weight'), pad_unk_dna=True))
    _set(params, f'{scope}/single_cond_initial_projection', 'weights',
         _reorder_features_1d(_t(sd.get(f'{dc}.linear_no_bias_s.weight')), pad_unk_dna=True))
    _set(params, f'{scope}/noise_embedding_initial_norm', 'scale', sd.get(f'{dc}.layernorm_n.weight'))
    _set(params, f'{scope}/noise_embedding_initial_projection', 'weights', _t(sd.get(f'{dc}.linear_no_bias_n.weight')))
    _set(params, scope, 'fourier_embedding_weight', sd.get(f'{dc}.fourier_embedding.w'))
    _set(params, scope, 'fourier_embedding_bias', sd.get(f'{dc}.fourier_embedding.b'))
    _p_flat_swiglu(sd, params, scope, f'{dc}.transition_s1', 'single_transition_0')
    _p_flat_swiglu(sd, params, scope, f'{dc}.transition_s2', 'single_transition_1')

    ae = f'{dm}.atom_attention_encoder'
    _p_ref_embedders(sd, params, scope, ae, 'diffusion_')
    _set(params, f'{scope}/diffusion_embed_trunk_single_cond', 'weights', _t(sd.get(f'{ae}.linear_no_bias_s.weight')))
    _set(params, f'{scope}/diffusion_lnorm_trunk_single_cond', 'scale', sd.get(f'{ae}.layernorm_s.weight'))
    _set(params, f'{scope}/diffusion_embed_trunk_pair_cond', 'weights', _t(sd.get(f'{ae}.linear_no_bias_z.weight')))
    _set(params, f'{scope}/diffusion_lnorm_trunk_pair_cond', 'scale', sd.get(f'{ae}.layernorm_z.weight'))
    _set(params, f'{scope}/diffusion_atom_positions_to_features', 'weights', _t(sd.get(f'{ae}.linear_no_bias_r.weight')))
    _p_atom_transformer(sd, params, f'{scope}/diffusion_atom_transformer_encoder',
                        f'{ae}.atom_transformer.diffusion_transformer',
                        'diffusion_atom_transformer_encoder', n_atom_enc, atom_H, atom_D)

    ad = f'{dm}.atom_attention_decoder'
    _set(params, f'{scope}/diffusion_project_token_features_for_broadcast', 'weights',
         _t(sd.get(f'{ad}.linear_no_bias_a.weight')))
    _set(params, f'{scope}/diffusion_atom_features_layer_norm', 'scale', sd.get(f'{ad}.layernorm_q.weight'))
    _set(params, f'{scope}/diffusion_atom_features_to_position_update', 'weights',
         _t(sd.get(f'{ad}.linear_no_bias_out.weight')))
    _p_atom_transformer(sd, params, f'{scope}/diffusion_atom_transformer_decoder',
                        f'{ad}.atom_transformer.diffusion_transformer',
                        'diffusion_atom_transformer_decoder', n_atom_dec, atom_H, atom_D)

    tr_base = f'{dm}.diffusion_transformer'

    def diff_block(i: int) -> dict:
        pa = f'{tr_base}.blocks.{i}.attention_pair_bias'
        ct = f'{tr_base}.blocks.{i}.conditioned_transition_block'
        d = _p_adaln(sd, f'{pa}.layernorm_a', 'transformer')
        d['pair_input_layer_norm/scale'] = sd.get(f'{pa}.layernorm_z.weight')
        d['pair_logits_projection/weights'] = _t(sd.get(f'{pa}.linear_nobias_z.weight'))
        d['transformerq_projection/weights'] = _v_std(sd.get(f'{pa}.attention.linear_q.weight'), diff_H, diff_D)
        d['transformerq_projection/bias'] = sd.get(f'{pa}.attention.linear_q.bias').reshape(diff_H, diff_D)
        d['transformerk_projection/weights'] = _v_std(sd.get(f'{pa}.attention.linear_k.weight'), diff_H, diff_D)
        d['transformerv_projection/weights'] = _v_std(sd.get(f'{pa}.attention.linear_v.weight'), diff_H, diff_D)
        d['transformergating_query/weights'] = _t(sd.get(f'{pa}.attention.linear_g.weight'))
        d['transformertransition2/weights'] = _t(sd.get(f'{pa}.attention.linear_o.weight'))
        d['transformeradaptive_zero_cond/weights'] = _t(sd.get(f'{pa}.linear_a_last.weight'))
        d['transformeradaptive_zero_cond/bias'] = sd.get(f'{pa}.linear_a_last.bias')
        d.update(_p_cond_transition(sd, ct, 'transformer'))
        return d

    blocks = [diff_block(i) for i in range(n_token)]
    ss = n_token // n_super
    stacked = {}
    for k in blocks[0]:
        flat = np.stack([b[k] for b in blocks], axis=0)
        stacked[k] = flat.reshape((n_super, ss) + flat.shape[1:])
    _populate_scope(params, f'{scope}/transformer/__layer_stack_no_per_layer/__layer_stack_no_per_layer', stacked)
    _set(params, f'{scope}/single_cond_embedding_norm', 'scale', sd.get(f'{dm}.layernorm_s.weight'))
    _set(params, f'{scope}/single_cond_embedding_projection', 'weights', _t(sd.get(f'{dm}.linear_no_bias_s.weight')))
    _set(params, f'{scope}/output_norm', 'scale', sd.get(f'{dm}.layernorm_a.weight'))


# ---------------------------------------------------------------------------
# Protenix ConstraintEmbedder (pocket, contact, contact_atom, substructure zero bias)
# ---------------------------------------------------------------------------

class _SubstructureTransformer(nn.Module):
    """Exact mirror of protenix.model.modules.embedders.SubstructureEmbedder (transformer mode)."""

    def __init__(self, n_classes: int, hidden_dim: int, c_pair_dim: int, n_layers: int):
        super().__init__()
        self.input_proj = nn.Linear(n_classes, hidden_dim, bias=False)
        enc = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.output_proj = nn.Linear(hidden_dim, c_pair_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _, _ = x.shape
        h = self.input_proj(x).reshape(b, n * n, -1)
        h = self.transformer(h)
        return self.output_proj(h).reshape(b, n, n, -1)


def map_constraint_embedder(sd: TrackedSD, params: dict, c_z: int) -> None:
    scope = 'diffuser/evoformer'
    _set(params, f'{scope}/protenix_pocket', 'weights', _t(sd.get('constraint_embedder.pocket_z_embedder.weight')))
    _set(params, f'{scope}/protenix_contact', 'weights', _t(sd.get('constraint_embedder.contact_z_embedder.weight')))
    _set(params, f'{scope}/protenix_contact_atom', 'weights',
         _t(sd.get('constraint_embedder.contact_atom_z_embedder.weight')))

    # Precompute the constant vector added by substructure_z_embedder on an all-zero (N, N, 4) input.
    pre = 'constraint_embedder.substructure_z_embedder.'
    sub_keys = sorted(k for k in sd.keys() if k.startswith(pre))
    if not sub_keys:
        raise ValueError('checkpoint has no constraint_embedder.substructure_z_embedder.* keys')
    sub_sd = {k[len(pre):]: sd.raw_tensor(k) for k in sub_keys}
    in_w = sub_sd['input_proj.weight']
    out_w = sub_sd['output_proj.weight']
    hidden_dim, n_classes = int(in_w.shape[0]), int(in_w.shape[1])
    c_pair_dim = int(out_w.shape[0])
    assert c_pair_dim == c_z, f'substructure output dim {c_pair_dim} != c_z {c_z}'
    layer_idx = {int(m.group(1)) for k in sub_sd if (m := re.match(r'transformer\.layers\.(\d+)\.', k))}
    n_layers = max(layer_idx) + 1

    mod = _SubstructureTransformer(n_classes, hidden_dim, c_pair_dim, n_layers)
    mod.load_state_dict(sub_sd, strict=True)
    mod.eval()
    vecs = {}
    with torch.no_grad():
        for n in (3, 6, 12):
            y = mod(torch.zeros(1, n, n, n_classes))[0].reshape(n * n, c_pair_dim)
            spread = float((y - y[0]).abs().max())
            if spread > 1e-5:
                raise RuntimeError(f'substructure_z_embedder(0) not spatially constant at N={n}: max diff {spread}')
            vecs[n] = y[0].numpy().astype(np.float32)
    ref = vecs[12]
    max_n_diff = max(float(np.abs(v - ref).max()) for v in vecs.values())
    if max_n_diff > 1e-5:
        raise RuntimeError(f'substructure_z_embedder(0) varies with N: max diff {max_n_diff}')
    print(f'  substructure_z_embedder(0): dim={c_z}, ||v||={np.linalg.norm(ref):.4f}, '
          f'max_N_diff={max_n_diff:.2e} (exact constant across N=3,6,12)')
    _set(params, scope, 'protenix_substructure_zero', ref)


# ---------------------------------------------------------------------------
# Dim derivation & checkpoint audit
# ---------------------------------------------------------------------------

def derive_dims(sd: TrackedSD) -> dict:
    def count(prefix: str) -> int:
        idx = {int(m.group(1)) for k in sd.keys() if (m := re.match(rf'{re.escape(prefix)}\.(\d+)\.', k))}
        return (max(idx) + 1) if idx else 0

    msa_z = sd.raw_tensor('msa_module.blocks.0.msa_stack.msa_pair_weighted_averaging.linear_no_bias_z.weight')
    msa_v = sd.raw_tensor('msa_module.blocks.0.msa_stack.msa_pair_weighted_averaging.linear_no_bias_mv.weight')
    opm_l = sd.raw_tensor('msa_module.blocks.0.outer_product_mean_msa.linear_1.weight')
    tri_p = sd.raw_tensor('pairformer_stack.blocks.0.tri_mul_out.linear_a_p.weight')
    tri_a = sd.raw_tensor('pairformer_stack.blocks.0.tri_att_start.linear.weight')
    tri_q = sd.raw_tensor('pairformer_stack.blocks.0.tri_att_start.mha.linear_q.weight')
    single_z = sd.raw_tensor('pairformer_stack.blocks.0.attention_pair_bias.linear_nobias_z.weight')
    single_q = sd.raw_tensor('pairformer_stack.blocks.0.attention_pair_bias.attention.linear_q.weight')
    diff_z = sd.raw_tensor('diffusion_module.diffusion_transformer.blocks.0.attention_pair_bias.linear_nobias_z.weight')
    diff_q = sd.raw_tensor('diffusion_module.diffusion_transformer.blocks.0.attention_pair_bias.attention.linear_q.weight')
    atom_z = sd.raw_tensor(
        'input_embedder.atom_attention_encoder.atom_transformer.diffusion_transformer.blocks.0.'
        'attention_pair_bias.linear_nobias_z.weight'
    )
    atom_q = sd.raw_tensor(
        'input_embedder.atom_attention_encoder.atom_transformer.diffusion_transformer.blocks.0.'
        'attention_pair_bias.attention.linear_q.weight'
    )
    sinit = sd.raw_tensor('linear_no_bias_sinit.weight')
    dgram = sd.raw_tensor('distogram_head.linear.weight')
    # Do not mark these probe reads as "used" yet; the mappers will read them.
    sd.used.clear()

    msa_H = int(msa_z.shape[0])
    msa_D = int(msa_v.shape[0]) // msa_H
    pair_H = int(tri_a.shape[0])
    pair_D = int(tri_q.shape[0]) // pair_H
    single_H = int(single_z.shape[0])
    single_D = int(single_q.shape[0]) // single_H
    diff_H = int(diff_z.shape[0])
    diff_D = int(diff_q.shape[0]) // diff_H
    atom_H = int(atom_z.shape[0])
    atom_D = int(atom_q.shape[0]) // atom_H
    return dict(
        n_msa=count('msa_module.blocks'),
        n_pairformer=count('pairformer_stack.blocks'),
        n_template=count('template_embedder.pairformer_stack.blocks'),
        n_confidence=count('confidence_head.pairformer_stack.blocks'),
        n_diff_token=count('diffusion_module.diffusion_transformer.blocks'),
        n_diff_atom_enc=count('diffusion_module.atom_attention_encoder.atom_transformer.diffusion_transformer.blocks'),
        n_diff_atom_dec=count('diffusion_module.atom_attention_decoder.atom_transformer.diffusion_transformer.blocks'),
        n_input_atom_enc=count('input_embedder.atom_attention_encoder.atom_transformer.diffusion_transformer.blocks'),
        c_z=int(tri_p.shape[0]),
        c_s=int(sinit.shape[0]),
        num_bins=int(dgram.shape[0]),
        pair_H=pair_H,
        pair_D=pair_D,
        single_H=single_H,
        single_D=single_D,
        diff_H=diff_H,
        diff_D=diff_D,
        atom_H=atom_H,
        atom_D=atom_D,
        msa_H=msa_H,
        msa_D=msa_D,
        opm_hidden=int(opm_l.shape[0]),
    )


DEAD_KEY_PATTERNS = (
    re.compile(r'^confidence_head\.(lower|upper)_bins$'),
    # Protenix v0.5.0 carries the 7 outer template_embedder tensors while TemplateEmbedder.forward
    # returns 0 outright when n_blocks == 0 ("Compatible with the Protenix 0.5.0 model series").
    re.compile(r'^template_embedder\.(layernorm_z|layernorm_v|linear_no_bias_z|linear_no_bias_a|linear_no_bias_u)\.(weight|bias)$'),
)


# ---------------------------------------------------------------------------
# Quantisation & haiku blob writer (identical to colabfold-jax quantise.py & params.py)
# ---------------------------------------------------------------------------

def dequantise_int8(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    shape = q.shape
    flat = np.asarray(q).reshape(-1, shape[-1]).astype(np.float32)
    scale = np.asarray(scale, np.float32)
    if scale.ndim == 1:
        return (flat * scale).reshape(shape)
    rows, channels = flat.shape
    blocks = scale.shape[0]
    g = -(-rows // blocks)
    pad = blocks * g - rows
    if pad:
        flat = np.concatenate([flat, np.zeros((pad, channels), np.float32)])
    out = flat.reshape(blocks, g, channels) * scale[:, None, :]
    return out.reshape(-1, channels)[:rows].reshape(shape)


def _quantise_blocked(a: np.ndarray, block_rows: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=np.float32)
    flat = a.reshape(-1, a.shape[-1])
    rows, channels = flat.shape
    blocks = 1 if not block_rows else -(-rows // min(block_rows, rows))
    g = -(-rows // blocks)
    pad = blocks * g - rows
    if pad:
        flat = np.concatenate([flat, np.zeros((pad, channels), np.float32)])
    v = flat.reshape(blocks, g, channels)
    scale = np.abs(v).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.rint(v / scale[:, None, :]).clip(-127, 127).astype(np.int8)
    return q.reshape(-1, channels)[:rows].reshape(a.shape), scale.astype(np.float32)


def quantise_int8(a: np.ndarray, block_rows: int = BLOCK_ROWS, target_rms: float = TARGET_RMS):
    a = np.asarray(a, dtype=np.float32)
    norm = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
    block = block_rows
    while True:
        q, scale = _quantise_blocked(a, block)
        if not block or target_rms is None or norm < 1e-20 or block <= FINEST_ROWS:
            return q, scale
        err = float(np.sqrt(np.mean((a - dequantise_int8(q, scale)).astype(np.float64) ** 2)))
        if err / norm <= target_rms:
            return q, scale
        block //= 2


def quantise_records(records: list[tuple[str, str, np.ndarray]], scheme: str):
    if scheme == 'fp32':
        return list(records)
    use_int8 = (scheme == 'int8')
    out = []
    for scope, name, arr in records:
        arr = np.asarray(arr)
        if not np.issubdtype(arr.dtype, np.floating) or (scope, name) in _KEEP_FP32_SCOPES:
            out.append((scope, name, arr))
            continue
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        if use_int8 and arr.ndim >= 2 and arr.size >= MIN_ELEMENTS:
            q, scale = quantise_int8(arr)
            out.append((scope, name, q))
            out.append((scope, name + SCALE_SUFFIX, scale))
        elif arr.size and np.abs(arr[np.isfinite(arr)]).max(initial=0) > _FP16_MAX:
            out.append((scope, name, arr))
        else:
            out.append((scope, name, np.asarray(arr, dtype=np.float16)))
    return out


def encode_record(scope: str, name: str, arr: np.ndarray) -> bytes:
    sb = scope.encode('utf-8')
    nb = name.encode('utf-8')
    shape = arr.shape
    db = str(arr.dtype).encode('utf-8')
    arr = np.ascontiguousarray(arr)
    if sys.byteorder == 'big':
        arr = arr.byteswap()
    buf = arr.tobytes('C')
    hdr = struct.pack('<5i', len(sb), len(nb), len(db), len(shape), len(buf))
    return hdr + sb + nb + db + struct.pack(f'<{len(shape)}i', *shape) + buf


def _invalidate_raw_cache(blob_path: Path, publish_from: Path | None = None) -> None:
    """Atomically publish `publish_from` -> `blob_path` (if given) and remove stale `<blob>.raw/` under lock."""
    raw_dir = Path(f'{blob_path}.raw')
    lock_path = Path(f'{blob_path}.raw.lock')
    if publish_from is None and not raw_dir.exists():
        return
    try:
        import fcntl
    except ImportError:
        fcntl = None
    if fcntl is not None and (raw_dir.exists() or lock_path.exists()):
        with open(lock_path, 'a+b') as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                if publish_from is not None:
                    os.replace(publish_from, blob_path)
                if raw_dir.exists():
                    shutil.rmtree(raw_dir)
                    print(f'  invalidated stale decompressed cache {raw_dir}')
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    else:
        if publish_from is not None:
            os.replace(publish_from, blob_path)
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
            print(f'  invalidated stale decompressed cache {raw_dir}')


def write_zst_records(out_path: Path, records: list[tuple[str, str, np.ndarray]], level: int = 10) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + '.part')
    try:
        try:
            import zstandard
            with open(tmp, 'wb') as fh:
                with zstandard.ZstdCompressor(level=level).stream_writer(fh) as comp:
                    for scope, name, arr in records:
                        comp.write(encode_record(scope, name, arr))
        except ImportError:
            zstd_bin = shutil.which('zstd')
            if not zstd_bin:
                raise RuntimeError('Neither python `zstandard` nor `zstd` CLI is installed')
            with open(tmp, 'wb') as fh:
                proc = subprocess.Popen([zstd_bin, f'-{level}', '-q', '-c'], stdin=subprocess.PIPE, stdout=fh)
                assert proc.stdin is not None
                try:
                    for scope, name, arr in records:
                        proc.stdin.write(encode_record(scope, name, arr))
                finally:
                    proc.stdin.close()
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f'zstd failed with exit code {rc}')
        _invalidate_raw_cache(out_path, publish_from=tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def convert(checkpoint: Path, out_dir: Path, scheme: str = 'int8', level: int = 10,
            replace: bool = False) -> Path:
    fname = 'protenix05_constraint.bin.zst' if scheme == 'fp32' else f'protenix05_constraint.{scheme}.bin.zst'
    out_path = out_dir / fname
    siblings = sorted(p for p in out_dir.glob('*.bin.zst') if p != out_path) if out_dir.exists() else []
    if siblings and not replace:
        names = ', '.join(p.name for p in siblings)
        raise RuntimeError(
            f'{out_dir} already holds another blob ({names}); cf-af3 requires exactly one *.bin.zst per '
            f'directory. Pass --replace to remove old blob(s) and their .raw caches, or use a separate --out-dir.'
        )

    print(f'Loading {checkpoint} (CPU)...')
    ck = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
    raw = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    raw = {(k[len('module.'):] if k.startswith('module.') else k): v for k, v in raw.items()}
    sd = TrackedSD(raw)

    d = derive_dims(sd)
    print(f'Derived dims: {d}')
    if d['n_template'] != 0:
        raise ValueError(f'Expected templateless v0.5.0 constraint checkpoint (n_template=0), got {d["n_template"]}')
    if 'constraint_embedder.pocket_z_embedder.weight' not in sd:
        raise ValueError('Checkpoint is missing constraint_embedder.pocket_z_embedder.weight')

    params: dict[str, dict[str, np.ndarray]] = {}
    map_input_embeddings(sd, params)
    map_msa_stack(sd, params, n_blocks=d['n_msa'], msa_H=d['msa_H'], msa_D=d['msa_D'],
                  pair_H=d['pair_H'], pair_D=d['pair_D'], opm_hidden=d['opm_hidden'])
    map_pairformer_stack(sd, params, n_blocks=d['n_pairformer'],
                         pair_H=d['pair_H'], pair_D=d['pair_D'], single_H=d['single_H'], single_D=d['single_D'])
    map_confidence_head(sd, params, n_layers=d['n_confidence'],
                        pair_H=d['pair_H'], pair_D=d['pair_D'], single_H=d['single_H'], single_D=d['single_D'], c_s=d['c_s'])
    map_distogram_head(sd, params)
    map_evoformer_conditioning(sd, params, n_atom=d['n_input_atom_enc'], atom_H=d['atom_H'], atom_D=d['atom_D'])
    assert d['n_diff_token'] > 0 and d['n_diff_token'] % 4 == 0, (
        f'n_diff_token ({d["n_diff_token"]}) must be a positive multiple of 4'
    )
    map_diffusion(sd, params, n_token=d['n_diff_token'], n_super=d['n_diff_token'] // 4,
                  n_atom_enc=d['n_diff_atom_enc'], n_atom_dec=d['n_diff_atom_dec'],
                  diff_H=d['diff_H'], diff_D=d['diff_D'], atom_H=d['atom_H'], atom_D=d['atom_D'])
    map_constraint_embedder(sd, params, c_z=d['c_z'])

    # Audit: every checkpoint key must either be consumed or explicitly listed in DEAD_KEY_PATTERNS.
    unmapped = []
    dead = []
    for k in sorted(sd.keys()):
        if k in sd.used:
            continue
        if any(pat.match(k) for pat in DEAD_KEY_PATTERNS):
            dead.append(k)
        else:
            unmapped.append(k)
    if unmapped:
        raise RuntimeError(f'{len(unmapped)} unexpected unmapped checkpoint tensors: {unmapped[:10]}')
    print(f'Audit OK: {len(sd.used)} tensors mapped, {len(dead)} known-dead tensors skipped, 0 unmapped.')

    # Build sorted records with __meta__ header.
    ident = np.zeros(64, dtype=np.uint8)
    tag = b'protenix05_constraint'
    ident[:len(tag)] = np.frombuffer(tag, dtype=np.uint8)
    records: list[tuple[str, str, np.ndarray]] = [
        ('__meta__', '__identifier__', ident),
        ('__meta__', '__convention__', np.asarray([BLOB_CONVENTION], dtype=np.int32)),
    ]
    for scope in sorted(params):
        for name in sorted(params[scope]):
            records.append((scope, name, params[scope][name]))

    print(f'Quantising {len(records)} records with scheme={scheme!r}...')
    qrecords = quantise_records(records, scheme)
    n_int8 = sum(1 for _, _, a in qrecords if a.dtype == np.int8)
    n_fp16 = sum(1 for _, _, a in qrecords if a.dtype == np.float16)
    n_fp32 = sum(1 for _, _, a in qrecords if a.dtype == np.float32)
    print(f'  written records: {len(qrecords)} (int8={n_int8}, fp16={n_fp16}, fp32={n_fp32})')

    write_zst_records(out_path, qrecords, level=level)
    if siblings and replace:
        for old in siblings:
            _invalidate_raw_cache(old)
            old.unlink(missing_ok=True)
            print(f'  removed previous blob {old}')
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f'Wrote {out_path} ({size_mb:.1f} MB)')
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', default='~/checkpoint/protenix_base_constraint_v0.5.0.pt',
                    help='Path to protenix_base_constraint_v0.5.0.pt')
    ap.add_argument('--out-dir', default='~/.cache/localfold/af3am-protenix05_constraint',
                    help='Output directory for the converted .bin.zst blob')
    ap.add_argument('--scheme', choices=('int8', 'fp16', 'fp32'), default='int8',
                    help='Weight storage scheme (default: int8)')
    ap.add_argument('--zstd-level', type=int, default=10, help='zstd compression level (default: 10)')
    ap.add_argument('--replace', action='store_true',
                    help='Remove any existing sibling *.bin.zst (and its .raw cache) in --out-dir')
    args = ap.parse_args()
    convert(Path(args.checkpoint).expanduser(), Path(args.out_dir).expanduser(),
            args.scheme, args.zstd_level, replace=args.replace)


if __name__ == '__main__':
    main()
