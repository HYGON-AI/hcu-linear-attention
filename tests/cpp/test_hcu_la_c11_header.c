// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "hcu_la_c_api.h"

_Static_assert(sizeof(HcuLaTopology) == 112, "HcuLaTopology C11 ABI size must remain 112 bytes");
_Static_assert(sizeof(HcuLaGateFusion) == 80, "HcuLaGateFusion C11 ABI size must remain 80 bytes");
_Static_assert(sizeof(HcuLaFwdParams) == 344, "HcuLaFwdParams C11 ABI size must remain 344 bytes");
_Static_assert(sizeof(HcuLaBwdParams) == 424, "HcuLaBwdParams C11 ABI size must remain 424 bytes");
_Static_assert(sizeof(HcuLaRecurrentParams) == 288, "HcuLaRecurrentParams C11 ABI size must remain 288 bytes");
_Static_assert(sizeof(HcuLaSuperDecodeParams) == 280, "HcuLaSuperDecodeParams C11 ABI size must remain 280 bytes");

int main(void) {
    HcuLaFwdParams fwd;
    HcuLaBwdParams bwd;
    HcuLaRecurrentParams rec;
    HcuLaSuperDecodeParams sup;
    (void)fwd;
    (void)bwd;
    (void)rec;
    (void)sup;
    return HCU_LA_STATUS_SUCCESS;
}
