// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "hcu_la_c_api.h"
#include "compat/flash_qla_c_api.h"

int main(void) {
    HcuLaFwdParams fwd;
    HcuLaBwdParams bwd;
    HcuLaRecurrentParams rec;
    FlashQlaFwdPagedParams fq_fwd;
    FlashQlaBwdExParams fq_bwd;
    FlashQlaDecodePagedParams fq_dec;
    FlashQlaSuperDecodeParams fq_sup;
    (void)fwd;
    (void)bwd;
    (void)rec;
    (void)fq_fwd;
    (void)fq_bwd;
    (void)fq_dec;
    (void)fq_sup;
    return HCU_LA_STATUS_SUCCESS;
}
