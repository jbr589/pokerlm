/* Step 3: the 7-card stage (hold'em). The best hand among the C(7,5) = 21
 * subsets of 5 cards, each evaluated by the step 2 DAG (`dag_build()` /
 * `dag_eval5()`, exported by cache.c).
 *
 * No new data structure: the 7-card stage is only an enumeration on top of an
 * instrument that is already proven (the DAG is verified by `pokereval cache`
 * against the direct evaluator and the naive cache, over all 2,598,960
 * 5-card hands). `eval7_selfcheck_run()` closes the loop on the 7-card side:
 * DAG against direct evaluation (`eval5`), independently of any external
 * evaluator.
 *
 * The Python-to-C boundary (see `pokerlm.eval7_c`) is **batched**:
 * `eval7_batch()` takes N hands and returns N classes in a single call,
 * whether through `libpokereval.so` + ctypes (a direct function call on a
 * contiguous buffer, with no subprocess) or through `eval7-batch` on
 * stdin/stdout (a single process crossing for the whole batch). A round trip
 * per hand would cancel the measured gain (5-9x, see the README): that is
 * exactly what this batching avoids.
 */

#define _POSIX_C_SOURCE 199309L
#include "poker.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* ---------- C(7,5) = 21 enumeration and evaluation ---------- */

/* Sorts the 7 cards in descending order **once**: any subsequence with
 * increasing indices of a descending array stays descending, so the 21
 * sub-hands do not need to be re-sorted individually. Sorting each sub-hand
 * separately (a sort of 5, 21 times) caps throughput at about 2.3 M hands/s;
 * this single sort delivers most of the gain towards the range reported in
 * the README. */
static void sort7_desc(uint8_t h[7])
{
    for (int i = 1; i < 7; i++) {
        uint8_t v = h[i];
        int j = i - 1;
        while (j >= 0 && h[j] < v) { h[j + 1] = h[j]; j--; }
        h[j + 1] = v;
    }
}

uint16_t eval7(const int cards[7])
{
    dag_build(); /* idempotent: free after the first call */
    uint8_t sorted[7];
    for (int i = 0; i < 7; i++) sorted[i] = (uint8_t)cards[i];
    sort7_desc(sorted);

    uint16_t best = 0xFFFFu;
    int idx[5];
    for (idx[0] = 0; idx[0] < 3; idx[0]++)
    for (idx[1] = idx[0] + 1; idx[1] < 4; idx[1]++)
    for (idx[2] = idx[1] + 1; idx[2] < 5; idx[2]++)
    for (idx[3] = idx[2] + 1; idx[3] < 6; idx[3]++)
    for (idx[4] = idx[3] + 1; idx[4] < 7; idx[4]++) {
        uint8_t sub[5] = {
            sorted[idx[0]], sorted[idx[1]], sorted[idx[2]], sorted[idx[3]], sorted[idx[4]],
        };
        uint16_t cl = dag_eval5(sub);
        if (cl < best) best = cl; /* 1 = best class */
    }
    return best;
}

void eval7_batch(const uint8_t *hands7, size_t n, uint16_t *out)
{
    dag_build();
    for (size_t i = 0; i < n; i++) {
        int c[7];
        for (int k = 0; k < 7; k++) c[k] = hands7[i * 7 + k];
        out[i] = eval7(c);
    }
}

/* ---------- CLI: a single hand ---------- */

int eval7_single_run(int argc, char **argv)
{
    int cards[7];
    if (card_list_parse(argc, argv, 7, cards) < 0) return 2;
    uint16_t cl = eval7(cards);
    printf("class %u / 7,462  (1 = royal flush; best of the C(7,5)=21 sub-hands)\n",
           cl);
    return 0;
}

/* ---------- CLI: binary batch on stdin/stdout ----------
 * Protocol, native endianness (single-machine tool, WSL2/Linux x86-64):
 *   in:  uint32 n, then n*7 bytes (card indices 0..51)
 *   out: n*2 bytes (uint16, classes 1..7462)
 * This is the second of the two boundaries measured against ctypes (see
 * `pokerlm.eval7_c` and the README): a single process crossing for the whole
 * batch, not a round trip per hand. */
int eval7_batch_run(void)
{
    uint32_t n;
    if (fread(&n, sizeof n, 1, stdin) != 1) {
        fprintf(stderr, "eval7-batch: missing header (uint32 n expected)\n");
        return 2;
    }
    uint8_t *hands = malloc((size_t)n * 7);
    uint16_t *out = malloc((size_t)n * sizeof *out);
    if ((n && !hands) || (n && !out)) {
        fprintf(stderr, "eval7-batch: malloc\n");
        free(hands); free(out);
        return 1;
    }
    if (n && fread(hands, 7, n, stdin) != n) {
        fprintf(stderr, "eval7-batch: truncated data (%u hands expected)\n", n);
        free(hands); free(out);
        return 2;
    }
    eval7_batch(hands, n, out);
    if (n && fwrite(out, sizeof *out, n, stdout) != n) {
        fprintf(stderr, "eval7-batch: write failed\n");
        free(hands); free(out);
        return 1;
    }
    fflush(stdout);
    free(hands);
    free(out);
    return 0;
}

/* ---------- self-check: DAG against direct evaluation ----------
 * Borrows nothing from outside the repository (no dependency): the
 * ordering gate over 1,000,000+ pairs against `pokerlm.equity.eval7` is done
 * on the Python side (`pokerlm.eval7_c`, `tests/test_eval7_c.py`); this one
 * checks the 7-card stage against the direct 5-card evaluator already proven
 * by `pokereval census`, independently of Python. */

static uint64_t xs7_state = 0xC0FFEE1234567890ULL; /* fixed seed: replayable */

static uint64_t xs7_next(void)
{
    uint64_t x = xs7_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return xs7_state = x;
}

static void random_7cards(int out[7])
{
    int pool[52];
    for (int i = 0; i < 52; i++) pool[i] = i;
    int m = 52;
    for (int i = 0; i < 7; i++) {
        int j = (int)(xs7_next() % (uint64_t)m);
        out[i] = pool[j];
        pool[j] = pool[--m];
    }
}

int eval7_selfcheck_run(long n)
{
    if (n <= 0) n = 500000;
    dag_build();
    long bad = 0;
    for (long i = 0; i < n; i++) {
        int c[7];
        random_7cards(c);

        uint16_t via_dag = eval7(c);

        /* Independent reference: the maximum direct score over the 21 sub-hands,
         * converted into the same classes 1..7462 via `score_to_class`. */
        uint32_t best_score = 0;
        int idx[5];
        for (idx[0] = 0; idx[0] < 3; idx[0]++)
        for (idx[1] = idx[0] + 1; idx[1] < 4; idx[1]++)
        for (idx[2] = idx[1] + 1; idx[2] < 5; idx[2]++)
        for (idx[3] = idx[2] + 1; idx[3] < 6; idx[3]++)
        for (idx[4] = idx[3] + 1; idx[4] < 7; idx[4]++) {
            int sub[5];
            for (int k = 0; k < 5; k++) sub[k] = c[idx[k]];
            uint32_t s = eval5(sub);
            if (s > best_score) best_score = s;
        }
        uint16_t via_direct = score_to_class(best_score);

        if (via_dag != via_direct) {
            if (bad == 0)
                printf("FAIL self-check #%ld: dag=%u direct=%u\n", i, via_dag, via_direct);
            bad++;
        }
    }
    if (bad)
        printf("eval7 self-check: FAIL (%ld/%ld divergences DAG vs direct)\n", bad, n);
    else
        printf("eval7 self-check: %ld 7-card hands, 0 divergences (DAG vs direct)\n", n);
    return bad ? 1 : 0;
}

/* ---------- bench: pure C throughput, several runs ---------- */

static double now7_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int eval7_bench_run(long n, int runs)
{
    if (n <= 0) n = 200000;
    if (runs <= 0) runs = 5;
    dag_build();

    uint8_t *hands = malloc((size_t)n * 7);
    uint16_t *out = malloc((size_t)n * sizeof *out);
    if (!hands || !out) {
        fprintf(stderr, "eval7-bench: malloc\n");
        free(hands); free(out);
        return 1;
    }
    for (long i = 0; i < n; i++) {
        int c[7];
        random_7cards(c);
        for (int k = 0; k < 7; k++) hands[i * 7 + k] = (uint8_t)c[k];
    }

    printf("eval7-bench: %ld random hands, %d runs\n", n, runs);
    double best = 0.0, worst = 1e18, sum = 0.0;
    for (int r = 0; r < runs; r++) {
        double t0 = now7_s();
        eval7_batch(hands, (size_t)n, out);
        double dt = now7_s() - t0;
        double mh = (double)n / dt / 1e6;
        printf("  run %d: %6.2f M hands/s  (%.3f s)\n", r + 1, mh, dt);
        if (mh > best) best = mh;
        if (mh < worst) worst = mh;
        sum += mh;
    }
    printf("range: %.2f - %.2f M hands/s (mean %.2f, %d runs)\n",
           worst, best, sum / runs, runs);

    free(hands);
    free(out);
    return 0;
}
