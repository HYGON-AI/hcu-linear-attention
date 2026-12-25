# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fixed raw C32 full-six-gradient reference work; never physical MMAC counts.

The real-valued reference graph is specified in BWD design section 2. This
module counts it, independently of execution strategy, and does not run devices
or admit a peak, finite-precision transformation, or performance result.
"""
from collections import Counter
try:
    from .fwd_useful_ledger import CONTRACT_SHA256 as FWD_CONTRACT_SHA256, _digest, _positive_int
except ImportError:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'fwd'))
    from fwd_useful_ledger import CONTRACT_SHA256 as FWD_CONTRACT_SHA256, _digest, _positive_int

CONTRACT_ID = 'raw-c32-bwd6-gqa-cse-fma2-v1'
_SHARED_RULES = {
    'primal_Gram_strict_lower': '2*K*p',
    'primal_QK_causal': '2*K*t',
    'vjp_QK_dQ_seeded': '2*K*t',
    'vjp_QK_dK_seeded': '2*K*t',
    'vjp_Gram_symmetric_dK_seeded': '4*K*p',
}
_VALUE_RULES = {
    'primal_B_beta_row': 'p', 'primal_A_inverse': '2*c',
    'primal_gate_prefix': 'L-1', 'primal_Gamma_difference': 'p',
    'primal_F_coefficients': '2*p', 'primal_Z_coefficients': '2*p+L',
    'primal_U_KH': '2*L*K*V', 'primal_W_residual': '2*L*V',
    'primal_Y_FW': '2*t*V',
    'vjp_X_KD': '2*L*K*V', 'vjp_dQ_direct': '2*L*K*V',
    'vjp_dH_direct_seeded': '2*L*K*V', 'vjp_dK_state': '2*L*K*V',
    'vjp_dK_residual_seeded': '2*L*K*V', 'vjp_dH_residual_seeded': '2*L*K*V',
    'vjp_dY_seeded_ZtG': '2*t*V', 'vjp_P_GYt': '2*t*V',
    'vjp_dF_dYWt': '2*t*V', 'vjp_dV_FtdY': '2*t*V',
    'vjp_deltaX_seed': '(L-1)*V', 'vjp_deltaY_shared_source': '(L-1)*V',
    'vjp_e_scale': 'L', 'vjp_dQ_direct_scale': 'L*K',
    'vjp_Q_scale': 'L*K', 'vjp_R_decay': 'L*V', 'vjp_D_seed_decay': 'K*V',
    'vjp_dScore_coefficients': '2*p+L', 'vjp_dBtri': 'p',
    'vjp_dA_strict': 'p', 'vjp_dbeta_F_seeded': '2*p',
    'vjp_inverse_T': '2*c', 'vjp_inverse_N': '2*c',
    'vjp_dbeta_inverse_seeded': '2*p', 'vjp_dGram': 'p',
    'vjp_gate_direct': '2*L*K', 'vjp_gate_residual_seeded': '2*L*V',
    'vjp_gate_state_base': '2*K*V+2',
    'vjp_gate_delta': '2*(L-1)*V+3*(L-1)',
    'vjp_gate_F': '3*p', 'vjp_gate_Z': '3*p', 'vjp_gate_reverse_prefix': 'L-1',
}
_GROUP_RULES = {
    'gqa_dScore_sum': 't*(Hv-Hq)', 'gqa_dGram_sum': 'p*(Hv-Hq)',
    'gqa_direct_QK_sum': '2*L*K*(Hv-Hq)',
}
_BOUNDARY_RULES = {
    'primal_H_decay': 'K*V per nonfinal chunk',
    'primal_H_seeded_update': '2*L*K*V per nonfinal chunk',
}
_CONVENTION = {
    'id': CONTRACT_ID, 'paired_fwd_contract_sha256': FWD_CONTRACT_SHA256,
    'domain': 'raw C32 K=V128/general nonzero h0+dht/noCP/no norm/all six gradients',
    'outputs': ['dq', 'dk', 'dv', 'dbeta', 'dg_raw', 'dh0'],
    'types': 'q/k/v/dO BF16; beta/raw_g/h0/dht FP32; dbeta/dg/dh0 FP32',
    'rules': 'valid L only; p=L*(L-1)/2; t=L*(L+1)/2; c=choose(L,3); FMA2/ordinary1',
    'shared_per_query_head': _SHARED_RULES, 'per_value_head': _VALUE_RULES,
    'group_sum_once': _GROUP_RULES, 'nonterminal_primal_state': _BOUNDARY_RULES,
    'excluded': 'primal O/QH/dead last ht, structure/identity/copy/sign/cast/RNE/address/transfer/padding/replay/duplicate execution',
    'cse': 'delta=Gamma[last]; primal KH and VJP KD each once; deltaY shared with primal state; Gram/QK shared Hq, shared VJP after GQA sum',
    'sfu': 'L+p exp evaluations per chunk/value head; no equivalent FLOP weight',
    'scope': 'Declared real reference algorithm, not official or minimal arithmetic. Production numerical tree unchanged.',
}
CONTRACT_SHA256 = _digest(_CONVENTION)


def _chunk_counts(length, key_dim=128, value_dim=128):
    """Private small-dimension form, checked against actual reference operations."""
    for v, n in [(length, 'length'), (key_dim, 'key_dim'), (value_dim, 'value_dim')]:
        _positive_int(v, n)
    if length > 32:
        raise ValueError('valid chunk length exceeds fixed C32')
    L, K, V = length, key_dim, value_dim
    p, t, c = L*(L-1)//2, L*(L+1)//2, L*(L-1)*(L-2)//6
    shared = {name: (2*K*p if name == 'primal_Gram_strict_lower' else
                    4*K*p if name == 'vjp_Gram_symmetric_dK_seeded' else 2*K*t)
              for name in _SHARED_RULES}
    value = {
        'primal_B_beta_row': p, 'primal_A_inverse': 2*c,
        'primal_gate_prefix': L-1, 'primal_Gamma_difference': p,
        'primal_F_coefficients': 2*p, 'primal_Z_coefficients': 2*p+L,
        'primal_U_KH': 2*L*K*V, 'primal_W_residual': 2*L*V, 'primal_Y_FW': 2*t*V,
        **{name: 2*L*K*V for name in ['vjp_X_KD', 'vjp_dQ_direct',
           'vjp_dH_direct_seeded', 'vjp_dK_state', 'vjp_dK_residual_seeded', 'vjp_dH_residual_seeded']},
        **{name: 2*t*V for name in ['vjp_dY_seeded_ZtG', 'vjp_P_GYt', 'vjp_dF_dYWt', 'vjp_dV_FtdY']},
        'vjp_deltaX_seed': (L-1)*V, 'vjp_deltaY_shared_source': (L-1)*V,
        'vjp_e_scale': L, 'vjp_dQ_direct_scale': L*K, 'vjp_Q_scale': L*K,
        'vjp_R_decay': L*V, 'vjp_D_seed_decay': K*V,
        'vjp_dScore_coefficients': 2*p+L, 'vjp_dBtri': p, 'vjp_dA_strict': p,
        'vjp_dbeta_F_seeded': 2*p, 'vjp_inverse_T': 2*c, 'vjp_inverse_N': 2*c,
        'vjp_dbeta_inverse_seeded': 2*p, 'vjp_dGram': p,
        'vjp_gate_direct': 2*L*K, 'vjp_gate_residual_seeded': 2*L*V,
        'vjp_gate_state_base': 2*K*V+2,
        'vjp_gate_delta': 2*(L-1)*V+3*(L-1),
        'vjp_gate_F': 3*p, 'vjp_gate_Z': 3*p, 'vjp_gate_reverse_prefix': L-1,
    }
    group = {'gqa_dScore_sum': t, 'gqa_dGram_sum': p, 'gqa_direct_QK_sum': 2*L*K}
    return shared, value, group, L+p


def raw_full6_ledger(sequence_lengths, query_heads, value_heads):
    """Shape-only declared work; no execution policy may inflate its numerator."""
    if not isinstance(sequence_lengths, (list, tuple)) or not sequence_lengths:
        raise ValueError('a nonempty list/tuple of logical sequence lengths is required')
    _positive_int(query_heads, 'query_heads')
    _positive_int(value_heads, 'value_heads')
    if value_heads % query_heads:
        raise ValueError('value_heads must be an integer multiple of query_heads')
    nodes = Counter({n: 0 for n in [*_SHARED_RULES, *_VALUE_RULES, *_GROUP_RULES, *_BOUNDARY_RULES]})
    chunks = exp = 0
    for length in sequence_lengths:
        _positive_int(length, 'sequence length')
        full, tail = divmod(length, 32)
        for valid, copies in [(32, full), (tail, int(tail != 0))]:
            if not copies:
                continue
            shared, value, group, sfu = _chunk_counts(valid)
            for name, count in shared.items():
                nodes[name] += copies*query_heads*count
            for name, count in value.items():
                nodes[name] += copies*value_heads*count
            for name, count in group.items():
                nodes[name] += copies*(value_heads-query_heads)*count
            chunks += copies
            exp += copies*value_heads*sfu
        transitions = full if tail else full-1
        nodes['primal_H_decay'] += transitions*value_heads*128*128
        nodes['primal_H_seeded_update'] += transitions*value_heads*2*32*128*128
    logical = {'sequence_lengths': list(sequence_lengths), 'query_heads': query_heads, 'value_heads': value_heads}
    return {
        'schema': 'flashqla-raw-full6-useful-ledger/v1', 'contract_id': CONTRACT_ID,
        'contract_sha256': CONTRACT_SHA256,
        'useful_ledger_id': CONTRACT_ID+':'+_digest({'contract_sha256': CONTRACT_SHA256, 'logical_input': logical}),
        'logical_input': logical, 'scope': _CONVENTION['domain'], 'public_outputs': _CONVENTION['outputs'],
        'chunk_size': 32, 'K': 128, 'V': 128, 'logical_chunks': chunks,
        'node_useful_flops': dict(nodes), 'canonical_useful_flops': sum(nodes.values()),
        'raw_primal_reconstruction_flops': sum(v for n, v in nodes.items() if n.startswith('primal_')),
        'vjp_and_group_reduction_flops': sum(v for n, v in nodes.items() if not n.startswith('primal_')),
        'sfu_exp_evaluations': exp, 'sfu_equivalent_flop_weight': None,
        'actual_end_to_end_mfu': None, 'actual_single_cu_utilization': None, 'goal_dual20_met': False,
        'limits': _CONVENTION['scope']+' No saved-input/CP/norm/absent-state binding, calibrated peak or CU-owner evidence.',
    }
