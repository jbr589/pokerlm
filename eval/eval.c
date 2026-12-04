/* Step 1: the efficient evaluator, using bit masks and a packed score. */

#include "poker.h"
#include <stdio.h>

static const char RANK_CHARS[13] = {'2','3','4','5','6','7','8','9','T','J','Q','K','A'};
static const char SUIT_CHARS[4]  = {'c','d','h','s'};

int card_parse(const char *s)
{
    if (!s || !s[0] || !s[1]) return -1;
    char r = s[0], c = s[1];
    if (r >= 'a' && r <= 'z') r = (char)(r - 'a' + 'A');
    if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    int rank = -1, suit = -1;
    for (int i = 0; i < 13; i++) if (RANK_CHARS[i] == r) rank = i;
    for (int i = 0; i <  4; i++) if (SUIT_CHARS[i] == c) suit = i;
    if (rank < 0 || suit < 0) return -1;
    return rank * 4 + suit;
}

void card_name(int card, char out[3])
{
    out[0] = RANK_CHARS[CARD_RANK(card)];
    out[1] = SUIT_CHARS[CARD_SUIT(card)];
    out[2] = '\0';
}

const char *cat_name(int cat)
{
    static const char *NAMES[CAT_COUNT] = {
        "high card", "pair", "two pair", "three of a kind", "straight",
        "flush", "full house", "four of a kind", "straight flush",
    };
    return (cat >= 0 && cat < CAT_COUNT) ? NAMES[cat] : "?";
}

/* Shared by `pokereval <5 cards>` and `pokereval eval7 <7 cards>`: same
 * argument grammar (cards joined or separated), same refusal of a
 * duplicate; only `want` differs. */
int card_list_parse(int argc, char **argv, int want, int out[])
{
    char buf[3];
    int n = 0;
    for (int i = 0; i < argc; i++) {
        const char *p = argv[i];
        while (p[0] && p[1]) {
            if (n == want) {
                fprintf(stderr, "too many cards (expected %d)\n", want);
                return -1;
            }
            buf[0] = p[0]; buf[1] = p[1]; buf[2] = '\0';
            out[n] = card_parse(buf);
            if (out[n] < 0) { fprintf(stderr, "invalid card: %s\n", buf); return -1; }
            n++;
            p += 2;
        }
        if (p[0]) { fprintf(stderr, "malformed argument: %s\n", argv[i]); return -1; }
    }
    if (n != want) { fprintf(stderr, "need %d cards, got %d\n", want, n); return -1; }
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (out[i] == out[j]) {
                card_name(out[i], buf);
                fprintf(stderr, "duplicate card: %s\n", buf);
                return -1;
            }
    return 0;
}

#define PACK(cat, hi, lo) \
    (((uint32_t)(cat) << 26) | ((uint32_t)(hi) << 13) | (uint32_t)(lo))

/* Highest straight contained in a rank mask, -1 otherwise.
 * m & m>>1 & ... & m>>4 sets bit i iff ranks i..i+4 are present;
 * the wheel A-2-3-4-5 (bits 12,0,1,2,3) is the only special case. */
static int straight_top(uint16_t m)
{
    uint16_t s = (uint16_t)(m & (m >> 1) & (m >> 2) & (m >> 3) & (m >> 4));
    if (s) return 31 - __builtin_clz(s) + 4;
    if ((m & 0x100Fu) == 0x100Fu) return 3; /* wheel: the straight is five-high */
    return -1;
}

uint32_t eval5(const int c[5])
{
    /* The 13×4 matrix: one rank mask per suit. */
    uint16_t suit[4] = {0, 0, 0, 0};
    for (int i = 0; i < 5; i++)
        suit[CARD_SUIT(c[i])] |= (uint16_t)(1u << CARD_RANK(c[i]));

    const uint16_t ranks = (uint16_t)(suit[0] | suit[1] | suit[2] | suit[3]);

    /* Multiplicity per rank, with no counter: algebra over the 4 columns. */
    const uint16_t ge2 = (uint16_t)((suit[0] & suit[1]) | (suit[2] & suit[3]) |
                                    ((suit[0] | suit[1]) & (suit[2] | suit[3])));
    const uint16_t ge3 = (uint16_t)((suit[0] & suit[1] & (suit[2] | suit[3])) |
                                    (suit[2] & suit[3] & (suit[0] | suit[1])));
    const uint16_t ge4 = (uint16_t)(suit[0] & suit[1] & suit[2] & suit[3]);

    const uint16_t quad_x = ge4;
    const uint16_t trip_x = (uint16_t)(ge3 & ~ge4);
    const uint16_t pair_x = (uint16_t)(ge2 & ~ge3);
    const uint16_t single = (uint16_t)(ranks & ~ge2);

    int flush = 0;
    for (int i = 0; i < 4; i++)
        if (__builtin_popcount(suit[i]) == 5) flush = 1;

    const int st = straight_top(ranks);

    /* The ordered checks, from strongest to weakest. */
    if (quad_x)
        return PACK(CAT_QUADS, quad_x, single);
    if (trip_x && pair_x)
        return PACK(CAT_FULL, trip_x, pair_x);
    if (flush)
        return (st >= 0) ? PACK(CAT_STRAIGHT_FLUSH, 1u << st, 0)
                         : PACK(CAT_FLUSH, ranks, 0);
    if (st >= 0)
        return PACK(CAT_STRAIGHT, 1u << st, 0);
    if (trip_x)
        return PACK(CAT_TRIPS, trip_x, single);
    if (__builtin_popcount(pair_x) == 2)
        return PACK(CAT_TWO_PAIR, pair_x, single);
    if (pair_x)
        return PACK(CAT_PAIR, pair_x, single);
    return PACK(CAT_HIGH, 0, ranks);
}
