# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Explicit fixture-size admission; does not change an oracle or launch a GPU."""
from pathlib import Path
import re


def cases():
    rows = []
    for line in Path(__file__).with_suffix('.def').read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('//'):
            continue
        match = re.fullmatch(r'SOL16_CASE\((\d+), (\d+)\)', line)
        if match is None:
            raise ValueError('Malformed SOL16 domain')
        rows.append(tuple(map(int, match.groups())))
    if len(rows) != 16 or len(set(rows)) != 16:
        raise ValueError('SOL16 requires16 unique sizes')
    return tuple(rows)


def validate_fixture_domain(lengths, hq, hv, suite='small'):
    if not lengths or any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError('Nonempty positive sequence lengths required')
    if type(hq) is not int or type(hv) is not int or hq <= 0 or hv <= 0 or hv % hq:
        raise ValueError('Invalid head grouping')
    if suite == 'small':
        if sum(lengths) > 1024:
            raise ValueError('Default small fixture domain is limited to1024 tokens')
    elif suite == 'sol16':
        if (hq, hv) != (4, 16) or len(set(lengths)) != 1 or (len(lengths), lengths[0]) not in cases():
            raise ValueError('Outside explicit SOL16 shape/head domain')
    else:
        raise ValueError('Unknown fixture suite')
