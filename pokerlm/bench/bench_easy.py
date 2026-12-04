"""The "easy" bench — 52 poker situations where the right decision is not
open to debate, written by hand. It is the most valuable asset of the repository:
human labels, independent of the model and of the data.

The situations are written for the vocabulary with atomic sizings. Three
choices set them apart:

1. **The `expected` values are expressed in the vocabulary with atomic sizings**.
   One action = **one** token. They are mechanically converted from the
   original notation of the situations:

   * preflop, the amounts are multiples of the big blind (unit `x`)
     and are snapped to the nearest bucket: `r 2.5 x` -> `r_2.5x`,
     `r 8 x` -> `r_7.5x` (7.5 is the bucket nearest to 8);
   * postflop, the amounts written `0.33 / 0.5 / 0.67 / 0.75 / 1` are
     **pot fractions** — the `x` unit of the original notation was a
     notation error, as confirmed by the descriptions ("half-pot",
     "pot bet") and by the fact that these values are *exactly* the
     `POT_BUCKETS` table. They therefore become `b_0.5p`, `b_0.67p`, …

   `expected_source` keeps the original string, so that the conversion
   remains verifiable.

2. **`expected_type`** is explicit (`f`, `x`, `c`, `a`, `b`, `r`). The bench's
   main score is the **action type**: it is the granularity of the
   reference baseline ("always fold" = 16/52 — there are
   exactly 16 `f` expected here), and the only one that is comparable, since
   the ACPC corpus expresses **no** sizing as a pot fraction (100% of the
   sizings there are in `x`). An "exact, sizing included" score is also
   computed, but it is structurally capped postflop: the `_*p` tokens
   never appear in training.

3. **`prompt_corpus`** is added to the 6 preflop heads-up situations. The 52
   original prompts describe 6-max tables at 100 BB; the training corpus
   is **exclusively** 200 BB heads-up. The tokens
   `[6MAX]`, `[100BB]`, `BTN`, `UTG`, `CO`, `HJ`, `MP` therefore appear in
   no sequence seen by the model. For these 6 situations — and only
   these — the translation to the corpus domain is **faithful**:
   `[100BB]` -> `[200BB]`, and `BTN` -> `SB` (in heads-up, the button *is* the
   small blind). Translating the others would corrupt the ground truth: "KJo
   UTG -> fold" is true in 6-max and false in heads-up. This subset serves
   to separate two very different causes of a poor score: "the model does not
   know how to play" and "we are speaking to it in a language it has never read".

The prompts, the categories and the expected decisions are kept as
they are — including those that are debatable (defending 72o in the BB, for
example). Correcting the labels after the fact, knowing the model's
answers, would no longer be a measurement.
"""

BENCHMARK = [
    # ───────────────────────────────────────────────────────────────────────
    # PREFLOP PREMIUM — these hands are always raised
    # ───────────────────────────────────────────────────────────────────────
    {
        "id": 'premium_001',
        "category": 'preflop_premium',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN Ah Ad [PREFLOP]',
        "expected": 'r_2.5x',
        "expected_type": 'r',
        "expected_source": 'r 2.5 x',
        "description": "AA on the button, nobody has spoken → open raise",
    },
    {
        "id": 'premium_002',
        "category": 'preflop_premium',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] CO Kd Kh [PREFLOP] f',
        "expected": 'r_2.5x',
        "expected_type": 'r',
        "expected_source": 'r 2.5 x',
        "description": 'KK on the cutoff, UTG folds → open raise',
    },
    {
        "id": 'premium_003',
        "category": 'preflop_premium',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] HJ Qh Qs [PREFLOP] f f',
        "expected": 'r_2.5x',
        "expected_type": 'r',
        "expected_source": 'r 2.5 x',
        "description": 'QQ in middle position → open raise',
    },
    {
        "id": 'premium_004',
        "category": 'preflop_premium',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN Ac Kc [PREFLOP] f f r 2.5 x',
        "expected": 'r_7.5x',
        "expected_type": 'r',
        "expected_source": 'r 7.5 x',
        "description": 'AKs on the button facing a raise → 3-bet',
    },
    {
        "id": 'premium_005',
        "category": 'preflop_premium',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] SB Ah Kh [PREFLOP] f f r 2.5 x f',
        "expected": 'r_7.5x',
        "expected_type": 'r',
        "expected_source": 'r 8 x',
        "description": 'AKs in the SB facing a raise from the BTN → 3-bet',
    },
    {
        "id": 'premium_006',
        "category": 'preflop_premium',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN Jd Js [PREFLOP] f f f',
        "expected": 'r_2.5x',
        "expected_type": 'r',
        "expected_source": 'r 2.5 x',
        "description": 'JJ on the button, everyone folds → open raise',
    },
    {
        "id": 'premium_007',
        "category": 'preflop_premium',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BB Ad Kd [PREFLOP] r 2.5 x f f c',
        "expected": 'r_7.5x',
        "expected_type": 'r',
        "expected_source": 'r 8 x',
        "description": 'AKs in the BB, BTN opens → 3-bet in defence',
    },

    # ───────────────────────────────────────────────────────────────────────
    # PREFLOP TRASH — these hands are always folded
    # ───────────────────────────────────────────────────────────────────────
    {
        "id": 'trash_001',
        "category": 'preflop_trash',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] UTG 7s 2c [PREFLOP]',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": '72o UTG → automatic fold',
    },
    {
        "id": 'trash_002',
        "category": 'preflop_trash',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] MP 8d 3h [PREFLOP] f',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": '83o in MP → fold',
    },
    {
        "id": 'trash_003',
        "category": 'preflop_trash',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] CO 9s 2d [PREFLOP] f f',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": '92o on the cutoff → fold',
    },
    {
        "id": 'trash_004',
        "category": 'preflop_trash',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BB 7c 2h [PREFLOP] r 3 x f f',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": '72o in the BB facing a raise → fold',
    },
    {
        "id": 'trash_005',
        "category": 'preflop_trash',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] SB 8c 3s [PREFLOP] f r 2.5 x f',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": '83o in the SB facing a raise → fold',
    },
    {
        "id": 'trash_006',
        "category": 'preflop_trash',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] UTG Ts 4d [PREFLOP]',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": 'T4o UTG → fold',
    },
    {
        "id": 'trash_007',
        "category": 'preflop_trash',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN 5c 2s [PREFLOP] f f r 3 x',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": '52o on the BTN facing a raise from the CO → fold',
    },

    # ───────────────────────────────────────────────────────────────────────
    # POSTFLOP NUTS / VALUE — hero has the maximum holding, he must bet
    # ───────────────────────────────────────────────────────────────────────
    {
        "id": 'nuts_001',
        "category": 'postflop_nuts',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN Ah Kh [PREFLOP] r 2.5 x c [FLOP] Qh Jh Th',
        "expected": 'b_0.5p',
        "expected_type": 'b',
        "expected_source": 'b 0.5 x',
        "description": 'Royal flush on the flop → value bet',
    },
    {
        "id": 'nuts_002',
        "category": 'postflop_nuts',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BB 5c 4c [PREFLOP] c [FLOP] 6c 7c 8c',
        "expected": 'b_0.5p',
        "expected_type": 'b',
        "expected_source": 'b 0.5 x',
        "description": 'Straight flush on the flop → bet',
    },
    {
        "id": 'nuts_003',
        "category": 'postflop_nuts',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN As Ac [PREFLOP] r 3 x c [FLOP] Ad 7h 2c x',
        "expected": 'b_0.5p',
        "expected_type": 'b',
        "expected_source": 'b 0.5 x',
        "description": "Three aces on the flop, villain checks → bet",
    },
    {
        "id": 'nuts_004',
        "category": 'postflop_nuts',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] CO Kd Qd [PREFLOP] r 2.5 x c [FLOP] Jd Td 9d c',
        "expected": 'b_0.67p',
        "expected_type": 'b',
        "expected_source": 'b 0.67 x',
        "description": 'Straight flush + straight flush draw → bet',
    },
    {
        "id": 'nuts_005',
        "category": 'postflop_nuts',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BB 7h 7s [PREFLOP] c [FLOP] 7d 7c 2h',
        "expected": 'b_0.33p',
        "expected_type": 'b',
        "expected_source": 'b 0.33 x',
        "description": 'Four of a kind on the flop → small bet to keep the villain in',
    },
    {
        "id": 'nuts_006',
        "category": 'postflop_nuts',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN 9h 8h [PREFLOP] r 2.5 x c [FLOP] 6h 7h Th x',
        "expected": 'b_0.75p',
        "expected_type": 'b',
        "expected_source": 'b 0.75 x',
        "description": 'Straight flush on the flop, villain checks → bet',
    },
    {
        "id": 'nuts_007',
        "category": 'postflop_nuts',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] CO Ad As [PREFLOP] r 2.5 x c [FLOP] Ac Kc 2d x [TURN] Qd x',
        "expected": 'b_0.67p',
        "expected_type": 'b',
        "expected_source": 'b 0.67 x',
        "description": "Three aces on the turn, villain checks → second barrel",
    },
    {
        "id": 'value_001',
        "category": 'postflop_nuts',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN As Qs [PREFLOP] r 2.5 x c [FLOP] Ac 7h 3d x [TURN] Qd x',
        "expected": 'b_0.67p',
        "expected_type": 'b',
        "expected_source": 'b 0.67 x',
        "description": 'Two pair, aces and queens, on the turn → value bet',
    },
    {
        "id": 'value_002',
        "category": 'postflop_nuts',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BB Kc Tc [PREFLOP] c [FLOP] Kd 5h 2s x x [TURN] Ts x',
        "expected": 'b_0.67p',
        "expected_type": 'b',
        "expected_source": 'b 0.67 x',
        "description": 'Two pair, kings and tens, on the turn → bet',
    },
    {
        "id": 'value_003',
        "category": 'postflop_nuts',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] CO Jd Js [PREFLOP] r 2.5 x c [FLOP] 6h 2c 9d c [TURN] 3s c [RIVER] 7h c',
        "expected": 'b_0.5p',
        "expected_type": 'b',
        "expected_source": 'b 0.5 x',
        "description": "JJ on a safe board all the way to the river, villain checks 3x → value bet",
    },

    # ───────────────────────────────────────────────────────────────────────
    # POSTFLOP AIR — hero has nothing, he must fold to aggression
    # ───────────────────────────────────────────────────────────────────────
    {
        "id": 'air_001',
        "category": 'postflop_air',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN 7s 2d [PREFLOP] r 2.5 x c [FLOP] Ah Kd Qc x b 0.67 x',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": '72o on an AKQ flop, villain bets → fold',
    },
    {
        "id": 'air_002',
        "category": 'postflop_air',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] CO 8c 5c [PREFLOP] r 2.5 x c [FLOP] Ks Qh 9d c b 0.5 x',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": '85s, no connection with the KQ9 flop → fold',
    },
    {
        "id": 'air_003',
        "category": 'postflop_air',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BB Js 9s [PREFLOP] c [FLOP] Ad 7c 3h x b 0.5 x',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": 'J9s, A73 rainbow flop, villain bets → fold',
    },
    {
        "id": 'air_004',
        "category": 'postflop_air',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN Qh Jh [PREFLOP] r 2.5 x c [FLOP] 4c 8d 2s c b 0.75 x',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": 'QJs on a low disconnected flop, villain donk bets → fold',
    },
    {
        "id": 'air_005',
        "category": 'postflop_air',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] MP Ad Kd [PREFLOP] r 2.5 x c [FLOP] 9h 8h 7h x b 0.67 x',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": 'AKs on a 987 monotone flop, villain donks → fold (even AK is weak here)',
    },
    {
        "id": 'air_006',
        "category": 'postflop_air',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] CO 6h 6s [PREFLOP] r 2.5 x c [FLOP] A K Q x b 1 x',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": '66 on an AKQ flop, villain pot bets → fold',
    },

    # ───────────────────────────────────────────────────────────────────────
    # POSTFLOP DRAW — good odds, hero calls
    # ───────────────────────────────────────────────────────────────────────
    {
        "id": 'draw_001',
        "category": 'postflop_draw',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN 9h 8h [PREFLOP] r 2.5 x c [FLOP] 6h 7h Kd c b 0.33 x',
        "expected": 'c',
        "expected_type": 'c',
        "expected_source": 'c',
        "description": 'Straight flush draw, small bet → obvious call',
    },
    {
        "id": 'draw_002',
        "category": 'postflop_draw',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BB 5c 4c [PREFLOP] c [FLOP] 6s 7d Kh x b 0.33 x',
        "expected": 'c',
        "expected_type": 'c',
        "expected_source": 'c',
        "description": 'Open-ended straight draw, small bet → call',
    },
    {
        "id": 'draw_003',
        "category": 'postflop_draw',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] CO Ac Kc [PREFLOP] r 2.5 x c [FLOP] Qc 7c 2d c b 0.5 x',
        "expected": 'c',
        "expected_type": 'c',
        "expected_source": 'c',
        "description": 'Nut flush draw + overcards, half-pot bet → call',
    },
    {
        "id": 'draw_004',
        "category": 'postflop_draw',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN 7h 6h [PREFLOP] r 2.5 x c [FLOP] 5c 8d Ks c b 0.5 x [TURN] 2h c b 0.5 x',
        "expected": 'c',
        "expected_type": 'c',
        "expected_source": 'c',
        "description": 'Straight draw + flush draw on the turn, half-pot bet → call',
    },
    {
        "id": 'draw_005',
        "category": 'postflop_draw',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BB Jh Th [PREFLOP] c [FLOP] Qh 9h 3d x b 0.67 x',
        "expected": 'r_2p',
        "expected_type": 'r',
        "expected_source": 'r 2 x',
        "description": 'Straight flush draw + flush draw, villain bets → raise (semi-bluff for value)',
    },

    # ───────────────────────────────────────────────────────────────────────
    # POSITION — same hand, different decision depending on the seat
    # ───────────────────────────────────────────────────────────────────────
    {
        "id": 'pos_001',
        "category": 'position',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN Kd Jc [PREFLOP] f f f',
        "expected": 'r_2.5x',
        "expected_type": 'r',
        "expected_source": 'r 2.5 x',
        "description": 'KJo on the button, everyone folds → open raise',
    },
    {
        "id": 'pos_002',
        "category": 'position',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] UTG Kd Jc [PREFLOP]',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": 'KJo UTG → fold (same hand, different position)',
    },
    {
        "id": 'pos_003',
        "category": 'position',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BTN 5h 5s [PREFLOP] f f f',
        "expected": 'r_2.5x',
        "expected_type": 'r',
        "expected_source": 'r 2.5 x',
        "description": '55 on the button, everyone folds → open raise',
    },
    {
        "id": 'pos_004',
        "category": 'position',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] UTG 5h 5s [PREFLOP]',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": '55 UTG → fold (small pair, poor position)',
    },
    {
        "id": 'pos_005',
        "category": 'position',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] BB Ah 6s [PREFLOP] r 2.5 x f',
        "expected": 'c',
        "expected_type": 'c',
        "expected_source": 'c',
        "description": 'A6o in the BB facing a raise from the SB (HU) → defend with a call',
    },
    {
        "id": 'pos_006',
        "category": 'position',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] UTG Ah 6s [PREFLOP]',
        "expected": 'f',
        "expected_type": 'f',
        "expected_source": 'f',
        "description": 'A6o UTG → fold (same hand, no position and no blind to defend)',
    },
    {
        "id": 'pos_007',
        "category": 'position',
        "prompt": '[NLH] [CASH] [100BB] [6MAX] [HERO] SB Qh Ts [PREFLOP] f f f',
        "expected": 'r_3x',
        "expected_type": 'r',
        "expected_source": 'r 3 x',
        "description": 'QTs in the SB, everyone folds → raise vs the BB',
    },

    # ───────────────────────────────────────────────────────────────────────
    # HEADS-UP — situations specific to the duel
    # ───────────────────────────────────────────────────────────────────────
    {
        "id": 'hu_001',
        "category": 'heads_up',
        "prompt": '[NLH] [CASH] [100BB] [HU] [HERO] BTN Ah 5s [PREFLOP]',
        "prompt_corpus": '[NLH] [CASH] [200BB] [HU] [HERO] SB Ah 5s [PREFLOP]',
        "expected": 'r_2.5x',
        "expected_type": 'r',
        "expected_source": 'r 2.5 x',
        "description": 'HU: A5o on the BTN → raise (wider range in HU)',
    },
    {
        "id": 'hu_002',
        "category": 'heads_up',
        "prompt": '[NLH] [CASH] [100BB] [HU] [HERO] BTN 7s 2c [PREFLOP]',
        "prompt_corpus": '[NLH] [CASH] [200BB] [HU] [HERO] SB 7s 2c [PREFLOP]',
        "expected": 'r_2.5x',
        "expected_type": 'r',
        "expected_source": 'r 2.5 x',
        "description": 'HU: even 72o is raised on the BTN (we play ~80% of hands)',
    },
    {
        "id": 'hu_003',
        "category": 'heads_up',
        "prompt": '[NLH] [CASH] [100BB] [HU] [HERO] BB 7s 2c [PREFLOP] r 2.5 x',
        "prompt_corpus": '[NLH] [CASH] [200BB] [HU] [HERO] BB 7s 2c [PREFLOP] r 2.5 x',
        "expected": 'c',
        "expected_type": 'c',
        "expected_source": 'c',
        "description": "HU: 72o in the BB vs a BTN raise → defend (it is EV-)",
    },
    {
        "id": 'hu_004',
        "category": 'heads_up',
        "prompt": '[NLH] [CASH] [100BB] [HU] [HERO] BTN As Ks [PREFLOP] r 2.5 x r 8 x',
        "prompt_corpus": '[NLH] [CASH] [200BB] [HU] [HERO] SB As Ks [PREFLOP] r 2.5 x r 8 x',
        "expected": 'r_20x',
        "expected_type": 'r',
        "expected_source": 'r 20 x',
        "description": 'HU: AKs on the BTN, villain 3-bets → 4-bet (never fold AK in HU)',
    },
    {
        "id": 'hu_005',
        "category": 'heads_up',
        "prompt": '[NLH] [CASH] [100BB] [HU] [HERO] BB 9c 8c [PREFLOP] r 2.5 x',
        "prompt_corpus": '[NLH] [CASH] [200BB] [HU] [HERO] BB 9c 8c [PREFLOP] r 2.5 x',
        "expected": 'c',
        "expected_type": 'c',
        "expected_source": 'c',
        "description": 'HU: 98s in the BB → standard defence',
    },
    {
        "id": 'hu_006',
        "category": 'heads_up',
        "prompt": '[NLH] [CASH] [100BB] [HU] [HERO] BB Kd 2s [PREFLOP] r 3 x',
        "prompt_corpus": '[NLH] [CASH] [200BB] [HU] [HERO] BB Kd 2s [PREFLOP] r 3 x',
        "expected": 'c',
        "expected_type": 'c',
        "expected_source": 'c',
        "description": 'HU: K2o in the BB → call (in HU we defend wide)',
    },
    {
        "id": 'hu_007',
        "category": 'heads_up',
        "prompt": '[NLH] [CASH] [100BB] [HU] [HERO] BTN 9h 8h [PREFLOP] r 2.5 x c [FLOP] Th 7h 2d c b 0.67 x',
        "expected": 'r_2p',
        "expected_type": 'r',
        "expected_source": 'r 2.5 x',
        "description": 'HU: straight flush draw on the flop → raise the c-bet',
    },
    {
        "id": 'hu_008',
        "category": 'heads_up',
        "prompt": '[NLH] [CASH] [100BB] [HU] [HERO] BTN Kh 4h [PREFLOP] r 2.5 x c [FLOP] Ah 7h 2d x',
        "expected": 'b_0.5p',
        "expected_type": 'b',
        "expected_source": 'b 0.5 x',
        "description": 'HU: nut flush draw on the flop, villain checks → c-bet',
    },
    {
        "id": 'hu_009',
        "category": 'heads_up',
        "prompt": '[NLH] [CASH] [100BB] [HU] [HERO] BB Js Tc [PREFLOP] r 2.5 x c [FLOP] Qd 9h 3c x b 0.5 x',
        "expected": 'c',
        "expected_type": 'c',
        "expected_source": 'c',
        "description": 'HU: open-ended straight draw → call the c-bet',
    },
    {
        "id": 'hu_010',
        "category": 'heads_up',
        "prompt": '[NLH] [CASH] [100BB] [HU] [HERO] BTN Ac 6c [PREFLOP] r 2.5 x c [FLOP] Kc 7c 2h c b 0.67 x',
        "expected": 'c',
        "expected_type": 'c',
        "expected_source": 'c',
        "description": 'HU: nut flush draw → call (or raise, both OK)',
    },

]
