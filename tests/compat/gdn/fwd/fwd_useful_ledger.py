# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fixed raw C32 full-five-output reference work, without device execution.

This is the project's declared FLOP convention, not an official benchmark or
minimum-arithmetic theorem. SFU evaluations have their own unit; no arbitrary
FLOP weight is assigned. See FWD design section 1 for the immutable task scope.
"""
from collections import Counter
import hashlib
import json


CONTRACT_ID = 'raw-c32-full5-gqa-cse-fma2-v1'
_SHARED_RULES = {
    'Gram_strict_lower': '2*K*p',
    'QK_causal': '2*K*t',
}
_VALUE_RULES = {
    'B_beta_row': 'p',
    'A_triangular_inverse': '2*choose(L,3)',
    'gate_prefix': 'L-1',
    'Gamma_difference': 'p',
    'delta_difference': '0; delta aliases Gamma[last,:]',
    'F_coefficients': '2*p',
    'Z_coefficients': '2*p+L',
    'U_KH': '2*L*K*V',
    'W_residual': '2*L*V',
    'Y_FW': '2*t*V',
    'QH': '2*L*K*V',
    'O_scale_e': 'L',
    'O_seed_scale': 'L*V',
    'O_seeded_ZY': '2*t*V',
    'Vn_delta_Y32': '(L-1)*V',
    'state_decay': 'K*V',
    'state_seeded_KTVn': '2*L*K*V',
}
_CONTRACTIONS = frozenset(_SHARED_RULES) | {
    'U_KH', 'Y_FW', 'QH', 'O_seeded_ZY', 'state_seeded_KTVn',
}
_CONVENTION = {
    'id': CONTRACT_ID,
    'task': 'raw C32 K=V128, general nonzero h0, noCP, no q/k normalization',
    'input_types': 'q/k/v BF16; activated beta/raw log gate/h0 FP32; scale given',
    'outputs': ['A', 'g_prefix', 'O', 'H_before', 'ht'],
    'rules': 'p=L*(L-1)/2; t=L*(L+1)/2; valid L only; FMA2/add-sub-mul1',
    'excluded': 'Structural zeros/identity multiplications/copy/sign/cast/RNE/address/transfer/replay/padding; complete time still charged',
    'shared_nodes_per_query_head': _SHARED_RULES,
    'nodes_per_value_head': _VALUE_RULES,
    'SFU_exp_evaluations_per_value_head': 'L+p; delta aliases Gamma[last,:]; no equivalent FLOP weight',
    'GQA': 'contiguous head map; repeated Gram/QK credit once to fixed representative hv=qh*(Hv/Hq), or actual unique shared producer',
    'observability': 'Full5: no first zero-state or final dead-state pruning; incidental fixture zeros do not change work',
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


CONTRACT_SHA256 = _digest(_CONVENTION)


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(name + ' must be a positive integer')


def _chunk_counts(length, key_dim=128, value_dim=128):
    """Closed form; small dimensions are private host verification inputs."""
    for value, name in [(length, 'length'), (key_dim, 'key_dim'), (value_dim, 'value_dim')]:
        _positive_int(value, name)
    if length > 32:
        raise ValueError('valid chunk length exceeds fixed C32')
    L, K, V = length, key_dim, value_dim
    p, t = L*(L-1)//2, L*(L+1)//2
    shared = {'Gram_strict_lower': 2*K*p, 'QK_causal': 2*K*t}
    value = {
        'B_beta_row': p,
        'A_triangular_inverse': L*(L-1)*(L-2)//3,
        'gate_prefix': L-1,
        'Gamma_difference': p,
        'delta_difference': 0,
        'F_coefficients': 2*p,
        'Z_coefficients': 2*p+L,
        'U_KH': 2*L*K*V,
        'W_residual': 2*L*V,
        'Y_FW': 2*t*V,
        'QH': 2*L*K*V,
        'O_scale_e': L,
        'O_seed_scale': L*V,
        'O_seeded_ZY': 2*t*V,
        'Vn_delta_Y32': (L-1)*V,
        'state_decay': K*V,
        'state_seeded_KTVn': 2*L*K*V,
    }
    return shared, value, L+p


def raw_full5_ledger(sequence_lengths, query_heads, value_heads):
    """Count the fixed declared task, independently of its execution policy.

    ``sequence_lengths`` describes logical sequences for either dense or packed
    storage. The caller must separately bind actual inputs/full5/general h0 to
    this contract. This function cannot attest to a measured run or its owner.
    No alternative C/dtype/output/initial-state policy is silently inferred.
    """
    if not isinstance(sequence_lengths, (list, tuple)) or not sequence_lengths:
        raise ValueError('a nonempty list/tuple of logical sequence lengths is required')
    _positive_int(query_heads, 'query_heads')
    _positive_int(value_heads, 'value_heads')
    if value_heads % query_heads:
        raise ValueError('value_heads must be an integer multiple of query_heads')
    for length in sequence_lengths:
        _positive_int(length, 'sequence length')
    nodes = Counter({name: 0 for name in (*_SHARED_RULES, *_VALUE_RULES)})
    exp = chunks = 0
    for length in sequence_lengths:
        full, tail = divmod(length, 32)
        for valid, copies in [(32, full), (tail, int(tail != 0))]:
            if not copies:
                continue
            shared, value, sfu = _chunk_counts(valid)
            for name, count in shared.items():
                nodes[name] += copies*query_heads*count
            for name, count in value.items():
                nodes[name] += copies*value_heads*count
            exp += copies*value_heads*sfu
            chunks += copies
    spec = {'sequence_lengths': list(sequence_lengths),
            'query_heads': query_heads, 'value_heads': value_heads}
    useful = sum(nodes.values())
    contraction = sum(nodes[name] for name in _CONTRACTIONS)
    return {
        'schema': 'flashqla-raw-full5-useful-ledger/v1',
        'contract_id': CONTRACT_ID, 'contract_sha256': CONTRACT_SHA256,
        'useful_ledger_id': CONTRACT_ID + ':' + _digest({
            'contract_sha256': CONTRACT_SHA256, 'logical_input': spec}),
        'logical_input': spec,
        'scope': _CONVENTION['task'], 'public_outputs': list(_CONVENTION['outputs']),
        'chunk_size': 32, 'K': 128, 'V': 128, 'logical_chunks': chunks,
        'node_useful_flops': dict(nodes),
        'contraction_useful_flops': contraction,
        'ordinary_scalar_useful_flops': useful-contraction,
        'canonical_useful_flops': useful,
        'sfu_exp_evaluations': exp,
        'sfu_equivalent_flop_weight': None,
        'actual_end_to_end_mfu': None,
        'actual_single_cu_utilization': None,
        'goal_dual20_met': False,
        'limits': 'Fixed project reference work, not an official/minimum-arithmetic claim. Actual task binding, verified native peak and complete all-CU owner/window evidence are external obligations. No device execution or performance admission.',
    }
