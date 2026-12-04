/* Step 2: the cache. A tree of ordered hands, minimised into a DAG.
 *
 * Hands are walked sorted by descending index: at each level the next card is
 * strictly smaller, so an "already seen card" column is structurally
 * unreachable, which is what lets nodes be merged without worrying about the
 * cards already consumed. The merge is a bottom-up hash-consing: two nodes
 * are identified as soon as their whole future is identical. The classic
 * equivalences (a flush that has become impossible, dead kickers) fall out on
 * their own, with no hand-written rule.
 *
 * The value stored at the leaves is the equivalence class 1..7462
 * (1 = royal flush), obtained by binary search over the sorted distinct
 * scores; a nod to Cactus Kev's table of 4,888 products.
 */

#define _POSIX_C_SOURCE 199309L
#include "poker.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_HANDS   2598960u
#define N_CLASSES 7462u

/* ---------- combinadic index (naive cache) ---------- */

static uint32_t binom[53][6];

static void binom_init(void)
{
    for (int n = 0; n < 53; n++) {
        binom[n][0] = 1;
        for (int k = 1; k < 6; k++)
            binom[n][k] = (n == 0) ? 0 : binom[n - 1][k - 1] + binom[n - 1][k];
    }
}

static uint32_t hand_index(const uint8_t h[5])
{
    return binom[h[0]][5] + binom[h[1]][4] + binom[h[2]][3] +
           binom[h[3]][2] + binom[h[4]][1];
}

/* ---------- equivalence classes ---------- */

static uint32_t uniq[N_CLASSES]; /* distinct scores, sorted ascending */

static uint16_t class_of(uint32_t score)
{
    uint32_t lo = 0, hi = N_CLASSES - 1;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (uniq[mid] < score) lo = mid + 1; else hi = mid;
    }
    return (uint16_t)(N_CLASSES - lo); /* 1 = the strongest */
}

static uint32_t eval5_b(const uint8_t h[5])
{
    int c[5] = { h[0], h[1], h[2], h[3], h[4] };
    return eval5(c);
}

/* ---------- hash-consing of rows ---------- */

struct hashcons {
    size_t    row_bytes;
    uint8_t  *rows;   /* arena: n contiguous rows          */
    uint32_t  n;
    uint32_t *slots;  /* open addressing, id+1, 0 = empty  */
    size_t    mask;
};

static uint64_t fnv1a(const void *p, size_t len)
{
    const uint8_t *b = p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static int hashcons_init(struct hashcons *cs, size_t row_bytes,
                       uint32_t max_rows, size_t nslots)
{
    cs->row_bytes = row_bytes;
    cs->rows  = malloc((size_t)max_rows * row_bytes);
    cs->slots = calloc(nslots, sizeof *cs->slots);
    cs->n = 0;
    cs->mask = nslots - 1;
    return cs->rows && cs->slots ? 0 : -1;
}

static uint32_t hashcons_intern(struct hashcons *cs, const void *row)
{
    size_t i = fnv1a(row, cs->row_bytes) & cs->mask;
    for (;;) {
        uint32_t v = cs->slots[i];
        if (v == 0) {
            memcpy(cs->rows + (size_t)cs->n * cs->row_bytes, row, cs->row_bytes);
            cs->slots[i] = ++cs->n;
            return cs->n - 1;
        }
        if (memcmp(cs->rows + (size_t)(v - 1) * cs->row_bytes, row,
                   cs->row_bytes) == 0)
            return v - 1;
        i = (i + 1) & cs->mask;
    }
}

/* ---------- building the DAG ---------- */

static struct hashcons lvl[5]; /* lvl[1..4]: nodes after k cards placed */
static int bcards[5];

/* Builds the node reached after bcards[0..k-1] and returns its id.
 * Position k still needs 4-k cards below it: the columns under that bound,
 * like those above the last card, stay at 0 and are never dereferenced for a
 * valid hand. */
static uint32_t build_from(int k)
{
    const int last = bcards[k - 1], lo = 4 - k;
    if (k == 4) {
        uint16_t row[52] = {0};
        for (int c = lo; c < last; c++) {
            bcards[4] = c;
            row[c] = class_of(eval5(bcards));
        }
        return hashcons_intern(&lvl[4], row);
    }
    uint32_t row[52] = {0};
    for (int c = lo; c < last; c++) {
        bcards[k] = c;
        row[c] = build_from(k + 1);
    }
    return hashcons_intern(&lvl[k], row);
}

static inline uint16_t dag_lookup(const uint32_t *root, const uint32_t *t1,
                                  const uint32_t *t2, const uint32_t *t3,
                                  const uint16_t *t4, const uint8_t h[5])
{
    uint32_t i = root[h[0]];
    i = t1[i * 52 + h[1]];
    i = t2[i * 52 + h[2]];
    i = t3[i * 52 + h[3]];
    return t4[i * 52 + h[4]];
}

/* ---------- bench tooling ---------- */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t xs_state = 0x9E3779B97F4A7C15ULL; /* fixed seed: replayable */

static uint64_t xorshift64(void)
{
    uint64_t x = xs_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return xs_state = x;
}

static double rate_mhands(double dt) { return (double)N_HANDS / dt / 1e6; }

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

/* ---------- public DAG API, reused by eval7.c ----------
 * `dag_build()` is idempotent: a single process (hence a single caller,
 * `cache_run()` or the 7-card stage) pays for it once. `uniq[]` (the 7,462
 * distinct scores, needed by `class_of` to label the leaves) is shared the
 * same way via `ensure_classes()`, rather than recomputed by every caller. */

static int g_classes_ready = 0;
static int g_dag_ready = 0;
static uint32_t g_root[52];
static const uint32_t *g_t1, *g_t2, *g_t3;
static const uint16_t *g_t4;

static int ensure_classes(void)
{
    if (g_classes_ready) return 0;
    binom_init(); /* used by cache_run; no effect here, negligible cost */

    uint32_t *scores = malloc((size_t)N_HANDS * sizeof *scores);
    if (!scores) { fprintf(stderr, "cache: malloc\n"); return -1; }

    size_t n = 0;
    int c[5];
    for (c[0] = 51; c[0] >= 4; c[0]--)
        for (c[1] = c[0] - 1; c[1] >= 3; c[1]--)
            for (c[2] = c[1] - 1; c[2] >= 2; c[2]--)
                for (c[3] = c[2] - 1; c[3] >= 1; c[3]--)
                    for (c[4] = c[3] - 1; c[4] >= 0; c[4]--)
                        scores[n++] = eval5(c);

    qsort(scores, n, sizeof *scores, cmp_u32);
    size_t nu = 0;
    for (size_t i = 0; i < n; i++)
        if (i == 0 || scores[i] != scores[i - 1]) {
            if (nu == N_CLASSES) { nu++; break; }
            uniq[nu++] = scores[i];
        }
    free(scores);
    if (nu != N_CLASSES) {
        fprintf(stderr, "cache: %zu distinct classes, expected %u\n", nu, N_CLASSES);
        return -1;
    }
    g_classes_ready = 1;
    return 0;
}

int dag_build(void)
{
    if (g_dag_ready) return 0;
    if (ensure_classes()) return -1;
    if (hashcons_init(&lvl[1], 52 * 4, 64,     1u << 8)  ||
        hashcons_init(&lvl[2], 52 * 4, 1300,   1u << 12) ||
        hashcons_init(&lvl[3], 52 * 4, 22200,  1u << 16) ||
        hashcons_init(&lvl[4], 52 * 2, 271000, 1u << 20)) {
        fprintf(stderr, "cache: malloc\n");
        return -1;
    }
    memset(g_root, 0, sizeof g_root);
    for (int c0 = 4; c0 < 52; c0++) {
        bcards[0] = c0;
        g_root[c0] = build_from(1);
    }
    g_t1 = (const uint32_t *)lvl[1].rows;
    g_t2 = (const uint32_t *)lvl[2].rows;
    g_t3 = (const uint32_t *)lvl[3].rows;
    g_t4 = (const uint16_t *)lvl[4].rows;
    g_dag_ready = 1;
    return 0;
}

uint16_t dag_eval5(const uint8_t h[5])
{
    return dag_lookup(g_root, g_t1, g_t2, g_t3, g_t4, h);
}

uint16_t score_to_class(uint32_t score)
{
    return class_of(score);
}

/* ---------- the full report ---------- */

int cache_run(void)
{
    binom_init();

    uint8_t  *hands  = malloc((size_t)N_HANDS * 5);
    uint32_t *scores = malloc((size_t)N_HANDS * sizeof *scores);
    if (!hands || !scores) { fprintf(stderr, "cache: malloc\n"); return 1; }

    /* 1. Enumeration: hands in descending order + direct scores. */
    size_t n = 0;
    int c[5];
    for (c[0] = 51; c[0] >= 4; c[0]--)
        for (c[1] = c[0] - 1; c[1] >= 3; c[1]--)
            for (c[2] = c[1] - 1; c[2] >= 2; c[2]--)
                for (c[3] = c[2] - 1; c[3] >= 1; c[3]--)
                    for (c[4] = c[3] - 1; c[4] >= 0; c[4]--) {
                        uint8_t *h = hands + n * 5;
                        for (int i = 0; i < 5; i++) h[i] = (uint8_t)c[i];
                        scores[n++] = eval5(c);
                    }

    /* 2. The 7,462 classes: shared with the public DAG API (used as is by
     * the 7-card stage). */
    if (ensure_classes()) {
        printf("cache: FAIL: equivalence classes\n");
        return 1;
    }

    /* 3. Naive cache: class by combinadic index. */
    uint16_t *naive = malloc((size_t)N_HANDS * sizeof *naive);
    if (!naive) { fprintf(stderr, "cache: malloc\n"); return 1; }
    for (size_t i = 0; i < N_HANDS; i++)
        naive[hand_index(hands + i * 5)] = class_of(scores[i]);

    /* 4. The DAG (public API: `dag_build()`, reused by the 7-card stage). */
    double t0 = now_s();
    if (dag_build()) {
        fprintf(stderr, "cache: malloc\n");
        return 1;
    }
    double t_build = now_s() - t0;

    const uint32_t *root = g_root;
    const uint32_t *t1 = g_t1;
    const uint32_t *t2 = g_t2;
    const uint32_t *t3 = g_t3;
    const uint16_t *t4 = g_t4;

    /* 5. Cross-check over the exhaustive set. */
    size_t bad = 0;
    for (size_t i = 0; i < N_HANDS; i++) {
        const uint8_t *h = hands + i * 5;
        uint16_t v_direct = class_of(scores[i]);
        uint16_t v_naive  = naive[hand_index(h)];
        uint16_t v_dag    = dag_lookup(root, t1, t2, t3, t4, h);
        if (v_direct != v_naive || v_direct != v_dag) {
            if (bad == 0)
                printf("FAIL hand #%zu: direct=%u naive=%u dag=%u\n",
                       i, v_direct, v_naive, v_dag);
            bad++;
        }
    }

    /* 6. Sizes. */
    const size_t sz_naive = (size_t)N_HANDS * 2;
    const size_t sz_trie  = (1 + 52 + 1326 + 22100) * (52 * 4)
                          + (size_t)270725 * (52 * 2);
    const size_t sz_dag   = 52 * 4
                          + (size_t)lvl[1].n * 52 * 4
                          + (size_t)lvl[2].n * 52 * 4
                          + (size_t)lvl[3].n * 52 * 4
                          + (size_t)lvl[4].n * 52 * 2;

    /* 7. Throughput, in sequential then random order (fixed seed). */
    uint32_t *perm = malloc((size_t)N_HANDS * sizeof *perm);
    if (!perm) { fprintf(stderr, "cache: malloc\n"); return 1; }
    for (uint32_t i = 0; i < N_HANDS; i++) perm[i] = i;
    for (uint32_t i = N_HANDS - 1; i > 0; i--) {
        uint32_t j = (uint32_t)(xorshift64() % (i + 1));
        uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    double th[3][2];
    uint64_t sum_naive_seq = 0, sum_dag_seq = 0;
    for (int order = 0; order < 2; order++) {
        uint64_t sums[3] = {0, 0, 0};
        for (int m = 0; m < 3; m++) {
            double t = now_s();
            for (size_t i = 0; i < N_HANDS; i++) {
                const uint8_t *h =
                    hands + (size_t)(order ? perm[i] : (uint32_t)i) * 5;
                if (m == 0)      sums[0] += eval5_b(h);
                else if (m == 1) sums[1] += naive[hand_index(h)];
                else             sums[2] += dag_lookup(root, t1, t2, t3, t4, h);
            }
            th[m][order] = now_s() - t;
        }
        if (order == 0) { sum_naive_seq = sums[1]; sum_dag_seq = sums[2]; }
        if (sums[1] != sums[2]) bad++; /* both caches must sum to the same value */
    }

    /* 8. Report. */
    printf("— build —\n");
    printf("equivalence classes     : %u (1 = royal flush)\n", N_CLASSES);
    printf("root                    : 48 useful columns out of 52 "
           "(an ordered hand never starts with a 2)\n");
    printf("nodes per level         : %u / %u / %u / %u"
           "   (raw tree: 52 / 1326 / 22100 / 270725)\n",
           lvl[1].n, lvl[2].n, lvl[3].n, lvl[4].n);
    printf("build time              : %.2f s\n", t_build);
    printf("— sizes —\n");
    printf("naive cache (combinadic): %9zu bytes\n", sz_naive);
    printf("raw tree (no merging)   : %9zu bytes\n", sz_trie);
    printf("minimised DAG           : %9zu bytes  (%.1f%% of naive, "
           "%.1f%% of raw tree)\n", sz_dag,
           100.0 * (double)sz_dag / (double)sz_naive,
           100.0 * (double)sz_dag / (double)sz_trie);
    printf("— verification —\n");
    printf("%u hands: direct == naive == DAG %s (checksum %llu)\n",
           N_HANDS, bad ? "FAIL" : "ok",
           (unsigned long long)(sum_naive_seq == sum_dag_seq ? sum_dag_seq : 0));
    printf("— throughput (M hands/s) —\n");
    printf("%-24s %10s %10s\n", "", "sequential", "random");
    printf("%-24s %10.1f %10.1f\n", "direct evaluation",
           rate_mhands(th[0][0]), rate_mhands(th[0][1]));
    printf("%-24s %10.1f %10.1f\n", "naive cache",
           rate_mhands(th[1][0]), rate_mhands(th[1][1]));
    printf("%-24s %10.1f %10.1f\n", "DAG cache",
           rate_mhands(th[2][0]), rate_mhands(th[2][1]));
    if (bad) printf("cache: FAIL (%zu divergences)\n", bad);
    else     printf("cache: verified on all %u hands, 0 divergences\n", N_HANDS);

    free(perm); free(naive); free(scores); free(hands);
    for (int i = 1; i <= 4; i++) { free(lvl[i].rows); free(lvl[i].slots); }
    return bad ? 1 : 0;
}
