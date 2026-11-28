/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> */
/* x86-64 guest: the string instructions libc's memory helpers use (rep
 * movs/stos, byte scans) plus qsort calls through the function ABI. The
 * explicit REP block at the end covers every operand size, both direction
 * flags, overlap, page edges and a 32-bit address size against an
 * element-at-a-time reference. */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %d\n", __LINE__); fails++; } } while (0)

static int cmp(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

/* ---- explicit REP forms -------------------------------------------------- */

#define REP_MOVS(name, insn, sz)                                              \
    static void name(void *d, const void *s, size_t bytes) {                  \
        size_t c = bytes / (sz);                                             \
        __asm__ volatile(insn : "+D"(d), "+S"(s), "+c"(c) :: "memory");       \
    }

#define REP_STOS(name, insn, sz)                                              \
    static void name(void *d, size_t bytes, uint64_t v) {                     \
        size_t c = bytes / (sz);                                             \
        __asm__ volatile(insn : "+D"(d), "+c"(c) : "a"(v) : "memory");        \
    }

REP_MOVS(rf_movsb, "rep movsb", 1)
REP_MOVS(rf_movsw, "rep movsw", 2)
REP_MOVS(rf_movsl, "rep movsl", 4)
REP_MOVS(rf_movsq, "rep movsq", 8)
REP_MOVS(rb_movsb, "std\n\trep movsb\n\tcld", 1)
REP_MOVS(rb_movsw, "std\n\trep movsw\n\tcld", 2)
REP_MOVS(rb_movsl, "std\n\trep movsl\n\tcld", 4)
REP_MOVS(rb_movsq, "std\n\trep movsq\n\tcld", 8)
REP_STOS(fs_stosb, "rep stosb", 1)
REP_STOS(fs_stosw, "rep stosw", 2)
REP_STOS(fs_stosl, "rep stosl", 4)
REP_STOS(fs_stosq, "rep stosq", 8)
REP_STOS(bs_stosb, "std\n\trep stosb\n\tcld", 1)
REP_STOS(bs_stosw, "std\n\trep stosw\n\tcld", 2)
REP_STOS(bs_stosl, "std\n\trep stosl\n\tcld", 4)
REP_STOS(bs_stosq, "std\n\trep stosq\n\tcld", 8)

/* The same with a 32-bit address size (0x67): esi/edi/ecx. Only valid for
 * buffers below 4 GiB, which this static guest's BSS is. */
REP_MOVS(rf32_movsb, ".byte 0x67\n\trep movsb", 1)
REP_MOVS(rf32_movsq, ".byte 0x67\n\trep movsq", 8)
REP_MOVS(rb32_movsb, "std\n\t.byte 0x67\n\trep movsb\n\tcld", 1)
REP_MOVS(rb32_movsq, "std\n\t.byte 0x67\n\trep movsq\n\tcld", 8)
REP_STOS(fs32_stosb, ".byte 0x67\n\trep stosb", 1)
REP_STOS(fs32_stosq, ".byte 0x67\n\trep stosq", 8)

static void (*const movs_tab[2][4])(void *, const void *, size_t) = {
    { rf_movsb, rf_movsw, rf_movsl, rf_movsq },
    { rb_movsb, rb_movsw, rb_movsl, rb_movsq },
};
static void (*const stos_tab[2][4])(void *, size_t, uint64_t) = {
    { fs_stosb, fs_stosw, fs_stosl, fs_stosq },
    { bs_stosb, bs_stosw, bs_stosl, bs_stosq },
};

static const unsigned sizes[4] = { 1, 2, 4, 8 };
enum { BUFLEN = 32768 };

static uint8_t a[BUFLEN] __attribute__((aligned(4096)));
static uint8_t b[BUFLEN] __attribute__((aligned(4096)));

static void seed(size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; i++) a[i] = b[i] = (uint8_t)(i * 13 + i / 251 + 7);
}

/* Bytes touched by one REP step: the element at `off` is the lowest one
 * when DF=0 and the highest one when DF=1. */
static void span(size_t off, size_t count, unsigned sz, int df, size_t *lo, size_t *hi) {
    if (count == 0) {
        *lo = *hi = off;
    } else if (df) {
        *lo = off - (count - 1) * sz;
        *hi = off + sz;
    } else {
        *lo = off;
        *hi = off + count * sz;
    }
}

/* Element-at-a-time reference: read one element, write it, step both index
 * registers. A faulting REP leaves this progress; a bulk copy must match it
 * byte for byte, including the smear of an overlapping forward copy. */
static void ref_movs(uint8_t *buf, size_t so, size_t doff, size_t count, unsigned sz, int df) {
    for (size_t i = 0; i < count; i++) {
        size_t s = df ? so - i * sz : so + i * sz;
        size_t d = df ? doff - i * sz : doff + i * sz;
        uint8_t tmp[8];
        for (unsigned k = 0; k < sz; k++) tmp[k] = buf[s + k];
        for (unsigned k = 0; k < sz; k++) buf[d + k] = tmp[k];
    }
}

static void ref_stos(uint8_t *buf, size_t doff, size_t count, unsigned sz, int df, uint64_t v) {
    uint8_t val[8];
    for (unsigned k = 0; k < 8; k++) val[k] = (uint8_t)(v >> (8 * k));
    for (size_t i = 0; i < count; i++) {
        size_t d = df ? doff - i * sz : doff + i * sz;
        for (unsigned k = 0; k < sz; k++) buf[d + k] = val[k];
    }
}

/* One REP MOVS over `a`, the reference over `b`, then the whole buffers
 * compared. `so`/`doff` are the first element's data offsets (the highest
 * one for DF=1). */
static void check_rep(void (*run)(void *, const void *, size_t), size_t so, size_t doff,
                      size_t count, unsigned sz, int df) {
    size_t slo, shi, dlo, dhi;
    span(so, count, sz, df, &slo, &shi);
    span(doff, count, sz, df, &dlo, &dhi);
    size_t lo = slo < dlo ? slo : dlo;
    size_t hi = shi > dhi ? shi : dhi;
    seed(lo, hi);
    run(a + doff, a + so, count * sz);
    ref_movs(b, so, doff, count, sz, df);
    if (memcmp(a + lo, b + lo, hi - lo) != 0)
        printf("movs mismatch so=%zu doff=%zu count=%zu sz=%u df=%d\n", so, doff, count, sz, df);
    CHECK(memcmp(a + lo, b + lo, hi - lo) == 0);
}

static void check_stos(void (*run)(void *, size_t, uint64_t), size_t doff, size_t count,
                       unsigned sz, int df, uint64_t v) {
    size_t lo, hi;
    span(doff, count, sz, df, &lo, &hi);
    seed(lo, hi);
    run(a + doff, count * sz, v);
    ref_stos(b, doff, count, sz, df, v);
    if (memcmp(a + lo, b + lo, hi - lo) != 0)
        printf("stos mismatch doff=%zu count=%zu sz=%u df=%d\n", doff, count, sz, df);
    CHECK(memcmp(a + lo, b + lo, hi - lo) == 0);
}

int main(void) {
    char big[4096], copy[4096];
    for (int i = 0; i < 4096; i++) big[i] = (char)(i * 7);
    memcpy(copy, big, 4096);
    CHECK(memcmp(copy, big, 4096) == 0);
    memmove(copy + 1, copy, 4000);
    CHECK(copy[1] == big[0] && copy[4000] == big[3999]);
    memset(big, 0x5a, 4096);
    CHECK(big[0] == 0x5a && big[4095] == 0x5a);

    const char *hay = "the quick brown fox jumps over the lazy dog";
    CHECK(strchr(hay, 'q') == hay + 4);
    CHECK(strstr(hay, "brown") == hay + 10);
    CHECK(strlen(hay) == 43);
    CHECK(memchr(hay, 'd', 43) == hay + 40);

    int v[9] = { 5, 3, 8, 1, 9, 2, 7, 4, 6 };
    qsort(v, 9, sizeof v[0], cmp);
    CHECK(v[0] == 1 && v[4] == 5 && v[8] == 9);

    /* REP MOVS/STOS batching: counts 0..40, every size and direction,
     * disjoint, overlapping and page-crossing ranges. */
    const uint64_t val = 0x5a5a5a5a5a5a5a5aULL;
    for (int szi = 0; szi < 4; szi++) {
        unsigned sz = sizes[szi];
        for (int df = 0; df < 2; df++) {
            for (size_t count = 0; count <= 40; count++) {
                size_t last = count ? (count - 1) * sz : 0;
                size_t hi = df ? last : 0; /* offset of the first element */
                /* disjoint, page-aligned (for DF=1 the first element is
                 * the highest one of a span that starts at 0 or 8192) */
                check_rep(movs_tab[df][szi], hi, 8192 + hi, count, sz, df);
                /* both spans cross a page boundary */
                check_rep(movs_tab[df][szi], 4088 + hi, 12280 + hi, count, sz, df);
                /* overlapping with the destination ahead (smears forward)
                 * and behind the source */
                check_rep(movs_tab[df][szi], 1024, 1024 + 3 * sz, count, sz, df);
                check_rep(movs_tab[df][szi], 2048, 2048 - 3 * sz, count, sz, df);
                check_stos(stos_tab[df][szi], 1024, count, sz, df, val);
                check_stos(stos_tab[df][szi], 8184 + hi, count, sz, df, val);
            }
        }
    }
    /* Whole pages, and the 32-bit address size. */
    check_rep(rf_movsq, 0, 16384, 1500, 8, 0);
    check_rep(rb_movsq, 12287, 24575, 1500, 8, 1);
    check_rep(rb32_movsq, 12287, 24575, 1500, 8, 1);
    check_rep(rf_movsb, 3, 16387, 12000, 1, 0);
    check_rep(rf32_movsb, 3, 16387, 12000, 1, 0);
    check_rep(rb32_movsb, 12287, 12287, 8000, 1, 1);
    check_stos(fs32_stosq, 16384, 1500, 8, 0, val);
    check_stos(fs32_stosb, 16384, 12000, 1, 0, val);

    if (fails) { printf("str failures=%d\n", fails); return 1; }
    printf("str ok\n");
    return 0;
}
