/* The pokerlm evaluator: a 5-card poker hand evaluator.
 *
 * Written in C in the Cactus Kev tradition: a 13 rank × 4 suit bit matrix,
 * ordered mask-based checks, and an integer score split into fields (category
 * in the high bits, kickers below).
 */
#ifndef POKER_H
#define POKER_H

#include <stdint.h>
#include <stddef.h>

/* Card: index 0..51 = rank*4 + suit.
 * Ranks 0..12 = 2 3 4 5 6 7 8 9 T J Q K A; suits 0..3 = c d h s. */
#define CARD_RANK(c) ((c) >> 2)
#define CARD_SUIT(c) ((c) & 3)

enum {
    CAT_HIGH = 0,       /* high card        */
    CAT_PAIR,           /* pair             */
    CAT_TWO_PAIR,       /* two pair         */
    CAT_TRIPS,          /* three of a kind  */
    CAT_STRAIGHT,       /* straight         */
    CAT_FLUSH,          /* flush            */
    CAT_FULL,           /* full house       */
    CAT_QUADS,          /* four of a kind   */
    CAT_STRAIGHT_FLUSH, /* straight flush   */
    CAT_COUNT
};

/* Score packed into 30 bits: category << 26 | high field << 13 | low field.
 * The two 13-bit fields are rank masks; within a category, comparing the
 * scores as integers orders the hands correctly. */
#define SCORE_CAT(s) ((int)((s) >> 26))

int         card_parse(const char *s);   /* "Ah" -> 0..51, -1 if invalid  */
void        card_name(int card, char out[3]);
const char *cat_name(int cat);           /* name of the category          */

/* Parses `argc` arguments (each a run of 2-character cards, joined or
 * separated, e.g. "AhKh" or "Ah" "Kh") into exactly `want` distinct cards
 * in `out`. Prints an error message on stderr and returns -1 if they do not
 * match. */
int card_list_parse(int argc, char **argv, int want, int out[]);

uint32_t eval5(const int cards[5]);      /* direct evaluation             */

int census_run(void);                    /* exhaustive gate for step 1    */
int cache_run(void);                     /* step 2: tree/DAG + measures   */

/* ---------- 7-card stage (step 3) ----------
 * The step 2 DAG, reused as a library: `dag_build()` builds it once per
 * process (idempotent), `dag_eval5()` evaluates a 5-card hand already sorted
 * in descending order, `score_to_class()` converts a raw `eval5()` score
 * into the same class 1..7462 (for the self-check that is independent of
 * `eval7`). */
int      dag_build(void);
uint16_t dag_eval5(const uint8_t h[5]);
uint16_t score_to_class(uint32_t score);

uint16_t eval7(const int cards[7]);      /* best hand among C(7,5)=21     */
void     eval7_batch(const uint8_t *hands7, size_t n, uint16_t *out);

/* CLI subcommands of the 7-card stage (dispatched from main.c). */
int eval7_single_run(int argc, char **argv);   /* eval7 <7 cards>           */
int eval7_batch_run(void);                     /* eval7-batch (stdin/stdout)*/
int eval7_selfcheck_run(long n);               /* eval7-check [n]           */
int eval7_bench_run(long n, int runs);         /* eval7-bench [n] [runs]    */

#endif
