"""The league's prompt template — **a single one**, **byte-for-byte identical
for the 8 models** (this is the league's fairness condition, see
`agents.py`). Two pieces (the text sent to the models stays in French, verbatim):

- `SYSTEM_PROMPT`: the fixed rules (heads-up NLHE 200 BB, card notation,
  expected answer format) — a constant string, never generated.
- `render_user_prompt(engine, seat)`: the table state for `seat`, at that
  precise moment.

# Structural anonymity — where each piece of the state comes from

`render_user_prompt` reads **only** three public surfaces of `Engine`,
all already indexed by seat in the engine itself:
`engine.cpn_view(seat)`, `engine.snapshot(seat)`, `engine.legal_actions(seat)`.
No access to `engine._hand` (the internal state, which carries BOTH hands):
the opponent's cards therefore structurally cannot enter
the prompt — not because care is taken to omit them, but because the
function simply has no access to the channel that carries them. This is the same
principle that `Engine.cpn_view()` documents (each view is already scoped per
seat) and that `pokerlm.ui.server` applies to the human page.

# Why this module never pads the prompt

Inflating the prefix to 4,096 tokens would enable the prompt cache of
`claude-haiku-4-5`, but would multiply the input by **~3.5** for the 7
other models (see the price table in `pokerlm/llm/pricing.py`) — and two
different prompt regimes would break the league's fairness, which requires an
**identical** prompt for all. The decision to enable the Anthropic cache is
made on a real measurement from `AnthropicClient.count_tokens`,
never here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from pokerlm.table.sizing import ALLIN_TOKEN, token_to_amount_bb

if TYPE_CHECKING:
    from pokerlm.table.engine import Engine, PublicSnapshot
# Frozen text, kept verbatim in French: it is the prompt actually sent to the 8 models.
SYSTEM_PROMPT = """Tu joues au poker Texas Hold'em No-Limit, format heads-up (2 joueurs), cash game.
Tapis de départ : 200 grosses blindes (BB) à chaque main. Petite blinde : 0.5 BB. Grosse blinde : 1 BB.

Notation des cartes : deux caractères, une hauteur puis une couleur.
Hauteurs, dans l'ordre croissant : 2 3 4 5 6 7 8 9 T(dix) J(valet) Q(dame) K(roi) A(as).
Couleurs : c = trèfle, d = carreau, h = cœur, s = pique.
Exemples : Ah = as de cœur, Td = dix de carreau, 2s = deux de pique.

Un token de sizing "b_<N>x" ou "r_<N>x" veut dire miser/relancer jusqu'à un total de N grosses
blindes engagées sur ce tour d'enchères (jamais un montant ajouté à ce qui est déjà misé). Le
token "a" veut dire tapis (all-in).

Tu reçois : la séquence de la main jusqu'ici (tes deux cartes, jamais celles de l'adversaire),
le pot, les tapis restants, le montant à suivre, et la liste EXACTE des actions légales à cet
instant. Réponds par EXACTEMENT un token pris dans cette liste, rien d'autre : pas de
ponctuation, pas d'explication, pas de retour à la ligne, pas de guillemets."""


def _describe_legal_token(token: str, snapshot: "PublicSnapshot") -> str:
    """One readable line for `token` — never an invented value: the amounts
    are those that `apply_action()` would really compute (same
    `bb_stack` as `Engine.snapshot()`, see its docstring: "street_cap_bb
    is exactly the bb_stack that apply_action() passes to
    sizing.token_to_amount_bb() internally"). The French labels stay verbatim."""
    if token == "f":
        return "f  (se coucher)"
    if token == "x":
        return "x  (checker, ne rien ajouter)"
    if token == "c":
        return f"c  (suivre, total {snapshot.call_target_bb:g} BB engagées)"
    if token == ALLIN_TOKEN:
        return f"a  (tapis, total {snapshot.street_cap_bb:g} BB engagées)"

    verb = "miser" if token.startswith("b_") else "relancer"
    amount = token_to_amount_bb(
        token,
        pot_bb=snapshot.pot_bb,
        to_call_bb=snapshot.to_call_bb,
        bb_stack=snapshot.street_cap_bb,
    )
    return f"{token}  ({verb}, total {amount:g} BB engagées)"


def render_user_prompt(engine: "Engine", seat: int) -> str:
    """The table state for `seat`, built **exclusively** from
    `engine.cpn_view(seat)` / `engine.snapshot(seat)` / `engine.legal_actions(seat)`
    (see § structural anonymity, module docstring). Its French wording stays verbatim."""
    cpn_line = " ".join(engine.cpn_view(seat))
    snapshot = engine.snapshot(seat)
    legal_tokens = engine.legal_actions(seat)

    lines: List[str] = []
    lines.append(f"Séquence de la main (notation CPN, tes cartes uniquement) : {cpn_line}")
    lines.append(
        f"Pot : {snapshot.pot_bb:g} BB. Ton tapis restant : {snapshot.stacks_bb[seat]:g} BB. "
        f"Tapis adverse restant : {snapshot.stacks_bb[1 - seat]:g} BB."
    )
    if snapshot.to_call_bb > 0.0:
        lines.append(f"Montant à suivre pour égaliser : {snapshot.to_call_bb:g} BB.")
    else:
        lines.append("Aucune mise à suivre — tu peux checker.")
    lines.append("Actions légales (une par ligne) :")
    for token in legal_tokens:
        lines.append(f"  {_describe_legal_token(token, snapshot)}")
    lines.append("Réponds par exactement un des tokens ci-dessus, rien d'autre.")
    return "\n".join(lines)


__all__ = ["SYSTEM_PROMPT", "render_user_prompt"]
