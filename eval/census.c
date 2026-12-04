/* Exhaustive gate for step 1: enumerates all C(52,5) = 2,598,960 hands and
 * checks the known census by category and the 7,462 equivalence classes
 * (Cactus Kev). If a single figure deviates, the evaluator is lying. */

#include "poker.h"
#include <stdio.h>
#include <stdlib.h>

#define N_HANDS 2598960u

static const long EXPECTED_COUNT[CAT_COUNT] = {
    1302540, /* high card       */
    1098240, /* pair            */
    123552,  /* two pair        */
    54912,   /* three of a kind */
    10200,   /* straight        */
    5108,    /* flush           */
    3744,    /* full house      */
    624,     /* four of a kind  */
    40,      /* straight flush  */
};

static const long EXPECTED_DISTINCT[CAT_COUNT] = {
    1277, 2860, 858, 858, 10, 1277, 156, 156, 10, /* total: 7462 */
};

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

int census_run(void)
{
    uint32_t *scores = malloc(N_HANDS * sizeof *scores);
    if (!scores) { fprintf(stderr, "census: malloc\n"); return 1; }

    size_t n = 0;
    long count[CAT_COUNT] = {0};
    int c[5];
    for (c[0] = 51; c[0] >= 4; c[0]--)
        for (c[1] = c[0] - 1; c[1] >= 3; c[1]--)
            for (c[2] = c[1] - 1; c[2] >= 2; c[2]--)
                for (c[3] = c[2] - 1; c[3] >= 1; c[3]--)
                    for (c[4] = c[3] - 1; c[4] >= 0; c[4]--) {
                        uint32_t s = eval5(c);
                        count[SCORE_CAT(s)]++;
                        scores[n++] = s;
                    }

    int fail = 0;
    if (n != N_HANDS) {
        printf("FAIL: %zu hands enumerated, expected %u\n", n, N_HANDS);
        fail = 1;
    }

    qsort(scores, n, sizeof *scores, cmp_u32);
    long distinct[CAT_COUNT] = {0};
    long total_distinct = 0;
    for (size_t i = 0; i < n; i++)
        if (i == 0 || scores[i] != scores[i - 1]) {
            distinct[SCORE_CAT(scores[i])]++;
            total_distinct++;
        }

    printf("%-14s %12s %10s %10s %10s\n",
           "category", "hands", "expected", "classes", "expected");
    for (int k = CAT_COUNT - 1; k >= 0; k--) {
        int ok = count[k] == EXPECTED_COUNT[k] && distinct[k] == EXPECTED_DISTINCT[k];
        printf("%-14s %12ld %10ld %10ld %10ld %s\n", cat_name(k),
               count[k], EXPECTED_COUNT[k], distinct[k], EXPECTED_DISTINCT[k],
               ok ? "ok" : "FAIL");
        if (!ok) fail = 1;
    }
    printf("%-14s %12zu %10u %10ld %10d %s\n", "total", n, N_HANDS,
           total_distinct, 7462, (total_distinct == 7462 && !fail) ? "ok" : "FAIL");
    if (total_distinct != 7462) fail = 1;

    free(scores);
    printf(fail ? "census: FAIL\n" : "census: 2,598,960 hands, 7,462 classes: all consistent\n");
    return fail;
}
