#include "poker.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(void)
{
    fprintf(stderr,
        "usage: pokereval <5 cards>        evaluate a hand (e.g. pokereval Ah Kh Qh Jh Th\n"
        "                                   or pokereval AhKhQhJhTh)\n"
        "       pokereval census            exhaustive gate: 2,598,960 hands, 7,462 classes\n"
        "       pokereval cache             step 2: build the tree/DAG, verify, measure\n"
        "       pokereval eval7 <7 cards>   step 3: best hand among C(7,5)=21\n"
        "       pokereval eval7-batch       step 3: binary batch on stdin/stdout\n"
        "       pokereval eval7-check [n]   step 3: DAG vs direct self-check (default 500000)\n"
        "       pokereval eval7-bench [n] [runs]\n"
        "                                   step 3: throughput, default 200000 hands x 5 runs\n");
}

static int eval_cmd(int argc, char **argv)
{
    int cards[5];
    if (card_list_parse(argc, argv, 5, cards) < 0) return 2;
    uint32_t s = eval5(cards);
    printf("%s (score 0x%08x)\n", cat_name(SCORE_CAT(s)), s);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { usage(); return 2; }
    if (strcmp(argv[1], "census") == 0) return census_run();
    if (strcmp(argv[1], "cache") == 0) return cache_run();
    if (strcmp(argv[1], "eval7") == 0) return eval7_single_run(argc - 2, argv + 2);
    if (strcmp(argv[1], "eval7-batch") == 0) return eval7_batch_run();
    if (strcmp(argv[1], "eval7-check") == 0)
        return eval7_selfcheck_run(argc > 2 ? atol(argv[2]) : 0);
    if (strcmp(argv[1], "eval7-bench") == 0)
        return eval7_bench_run(argc > 2 ? atol(argv[2]) : 0, argc > 3 ? atoi(argv[3]) : 0);
    return eval_cmd(argc - 1, argv + 1);
}
