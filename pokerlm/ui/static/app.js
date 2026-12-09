/*
 * Rendering of the PokerLM page. Inlined as is by `page.py::render_page()` —
 * CLASSIC script (not `type="module"`, stack decision: zero dependencies):
 * an ES module is blocked by browsers over `file://`, which is exactly the
 * context in which this page's headless rendering proof must work
 * without a server.
 *
 * Two stages:
 *   1. rendering from `window.__BOOTSTRAP__` at load time — the page is
 *      complete and readable without ever touching the network;
 *   2. if `EventSource` exists and `/events` answers, the events
 *      pushed by the server update the page. With no server at all (opened
 *      over `file://`), the connection fails silently and the page stays on
 *      its bootstrap state.
 *
 * Events carry a discriminating `event` field
 * (`table_state` / `brain_snapshot` / `hand_result` / `sealed_hand_result`,
 * see `pokerlm/table/protocol.py`): we route on it, we never sniff the
 * keys.
 *
 * Pacing — the event queue. The server answers in bursts: the model decides
 * in a few milliseconds, so a human action comes back as "brain, state,
 * result" all at once. Drawn as they arrive, those events would be one
 * flash. They go through a queue instead, played one at a time with a short
 * hold after each: the model's "thinking" beat (its distribution appears on
 * the brain panel, its plate shows the indicator), then its action (chips
 * slide, cards turn). The queue never invents an event and never reorders
 * one: it only spaces them out. When it falls behind (spectator mode at
 * "Instant", a slow tab), it drains without animation until it has caught
 * up — the table always ends on the last state the server sent.
 *
 * Under `prefers-reduced-motion`, no element flies and holds are cut short;
 * the CSS reduces every animation to an instant.
 *
 * What the browser knows of the cards — and never more:
 *   - its own seat's cards (`hero_cards`);
 *   - face-down backs for the other seat, with no code at all;
 *   - the other seat's cards only on a `hand_result`, which carries them
 *     (`hole_cards`): this is the only moment they are turned over;
 *   - in a duel, never: the end of a hand is a `sealed_hand_result`, which
 *     does not carry them — the backs stay down, marked sealed, until the
 *     end-of-game replay.
 *   - spectator mode: both seats are the model and the state is sent from
 *     the point of view of the seat to act, so each seat's cards turn face
 *     up the first time that seat is to act — a hole-card camera on the same
 *     policy played twice.
 *
 * Spectator mode: `#actions` is never rendered by `page.py` in this mode
 * (no human seat) — `#spectator-play` / `#spectator-pause` /
 * `#spectator-step` / `#spectator-speed` post to `/spectator`;
 * `state.spectator_playing`/`state.spectator_speed` then reflect the REAL
 * state of the server, never a state duplicated on the page side (see
 * `pokerlm.table.protocol.TableState`).
 *
 * Duel mode: `state.duel` is an additive key of the payload, set by
 * `pokerlm.ui.server.DuelGame` — it is not a field of `TableState`, see the
 * docstring of `pokerlm.ui.page._render_body`. As long as it is absent,
 * `renderState` behaves exactly as in the standard modes. The opposing seat
 * there is a remote driver: its cards are **never** known to the browser —
 * the end of a duel hand arrives as `sealed_hand_result`
 * (`pokerlm.table.protocol.SealedHandResult`), a form distinct from
 * `hand_result` that only carries the CPN line and the hero's cards.
 *
 * The seat and the token: the page served by
 * `GET /?seat=<n>&token=…` (`pokerlm.ui.server._handle_index`) carries these
 * two values in ITS OWN URL — never entered by this script, never
 * guessed. `seatQuery()` re-reads them from `window.location.search` and
 * `actionPath()` carries them over to the seat routes
 * (`/seat/<n>`, `/seat/<n>/new-hand`): outside a duel (no `seat`/`token` in
 * the page URL), the three standard calls — `/action`, `/new-hand`, bare
 * `/events` — stay BYTE-IDENTICAL, unchanged by duel mode. This is what makes
 * the page playable in a duel without changing anything for the three other
 * modes.
 *
 * The end-of-game replay: `state.duel_finished` (same additive key as
 * `duel`) makes `#replay-button` appear
 * (`pokerlm.ui.page._render_duel_replay_section`); a click fetches
 * `GET /replay` (with the same seat/token) and renders, hand by hand, BOTH
 * CPN views and the net results — the only place in duel mode where the
 * cards of both seats appear together.
 */

(function () {
  "use strict";

  var REDUCED_MOTION = false;
  try {
    REDUCED_MOTION = Boolean(
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  } catch (err) {
    REDUCED_MOTION = false;
  }

  // Holds of the queue, in ms (see the top of the file).
  var HOLD = REDUCED_MOTION
    ? { think: 200, state: 150, result: 600, sealed: 400 }
    : { think: 650, state: 560, result: 2000, sealed: 1200 };
  var FLIGHT_MS = 480;
  // Beyond this many waiting events, the queue drains without animation.
  var CATCH_UP_AT = 4;

  function fmtBB(value) {
    if (value === null || value === undefined) {
      return "—";
    }
    return String(Math.round(value * 100) / 100);
  }

  function byId(id) {
    return document.getElementById(id);
  }

  function setText(id, value) {
    var el = byId(id);
    if (el) {
      el.textContent = value;
    }
  }

  function clear(el) {
    if (!el) {
      // Some containers only exist in a given mode (e.g. #actions is never
      // rendered in spectator mode, see pokerlm/ui/page.py) — silent rather
      // than an exception that would break the whole rendering.
      return;
    }
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined) {
      node.textContent = text;
    }
    return node;
  }

  // ── Delayed writes ─────────────────────────────────────────────────────

  // Every DOM write that waits for an animation (chips landing, cards
  // turning over, the result plaque) goes through `later()`. Before the
  // queue plays the next event, `flushLater()` runs whatever is still
  // pending, right away and in order: a write scheduled for an older event
  // can never land on top of a newer one — the table always ends on the
  // last state the server sent. `cancelLater(handle)` drops one write that
  // turned out to be wrong (a refused action).
  var pendingWrites = [];

  function later(fn, ms) {
    var entry = { fn: fn, timer: null };
    entry.timer = window.setTimeout(function () {
      var i = pendingWrites.indexOf(entry);
      if (i >= 0) {
        pendingWrites.splice(i, 1);
        fn();
      }
    }, ms);
    pendingWrites.push(entry);
    return entry;
  }

  function flushLater() {
    var due = pendingWrites;
    pendingWrites = [];
    due.forEach(function (entry) {
      window.clearTimeout(entry.timer);
    });
    due.forEach(function (entry) {
      entry.fn();
    });
  }

  function cancelLater(entry) {
    var i = pendingWrites.indexOf(entry);
    if (i >= 0) {
      pendingWrites.splice(i, 1);
      window.clearTimeout(entry.timer);
    }
  }

  // ── Cards ──────────────────────────────────────────────────────────────

  var SUIT_GLYPHS = { s: "♠", h: "♥", d: "♦", c: "♣" };

  // Mirror of `page.py::_render_card`: the raw CPN code (for instance
  // `6d`) stays in a hidden span (screen readers, copy-paste), the visible
  // face is two corner indices and a central pip, with a back for the
  // flip animations.
  function renderCard(code) {
    var suit = code.slice(-1).toLowerCase();
    var rank = code.slice(0, -1);
    var card = el("span", "card suit-" + suit);
    card.appendChild(el("span", "card-code", code));

    var face = el("span", "card-face");
    face.setAttribute("aria-hidden", "true");
    function corner(where) {
      var c = el("span", "corner " + where);
      c.appendChild(el("span", "rank", rank === "T" ? "10" : rank));
      c.appendChild(el("span", "suit", SUIT_GLYPHS[suit] || suit));
      return c;
    }
    face.appendChild(corner("corner-tl"));
    face.appendChild(el("span", "pip", SUIT_GLYPHS[suit] || suit));
    face.appendChild(corner("corner-br"));
    card.appendChild(face);

    var back = el("span", "card-back");
    back.setAttribute("aria-hidden", "true");
    card.appendChild(back);
    return card;
  }

  // Mirror of `page.py::_render_card_backs`: a back and nothing else.
  function renderCardBack() {
    var card = el("span", "card down");
    card.setAttribute("aria-label", "face-down card");
    var back = el("span", "card-back");
    back.setAttribute("aria-hidden", "true");
    card.appendChild(back);
    return card;
  }

  function renderCards(container, codes) {
    clear(container);
    (codes || []).forEach(function (code) {
      container.appendChild(renderCard(code));
    });
  }

  function restartAnimation(node, className, delayMs) {
    node.classList.remove(className);
    // Reading a layout property commits the removal before re-adding.
    void node.offsetWidth;
    node.style.animationDelay = (delayMs || 0) + "ms";
    node.classList.add(className);
  }

  // Cards dealt from the deck: each card starts at the deck's position
  // (`--dx`/`--dy`) and lands in its place, backs up, face cards turning
  // over as they land.
  function dealFromDeck(cards, firstDelay, stepMs) {
    var deck = byId("deck");
    var deckRect = deck && deck.offsetParent !== null ? deck.getBoundingClientRect() : null;
    cards.forEach(function (card, i) {
      var rect = card.getBoundingClientRect();
      var dx = deckRect ? deckRect.left + deckRect.width / 2 - (rect.left + rect.width / 2) : 0;
      var dy = deckRect ? deckRect.top + deckRect.height / 2 - (rect.top + rect.height / 2) : -120;
      card.style.setProperty("--dx", Math.round(dx) + "px");
      card.style.setProperty("--dy", Math.round(dy) + "px");
      restartAnimation(card, "dealing", firstDelay + i * stepMs);
    });
  }

  // ── Chips ──────────────────────────────────────────────────────────────

  // Mirror of `page.py::_CHIP_DENOMS` / `_chip_breakdown`.
  var CHIP_DENOMS = [[100, "c100"], [25, "c25"], [5, "c5"], [1, "c1"], [0.5, "c05"]];
  var MAX_CHIPS_PER_PILE = 8;

  function chipBreakdown(amount) {
    if (amount === null || amount === undefined || !(amount > 0)) {
      return [];
    }
    var remaining = Math.round(amount * 2) / 2;
    var piles = [];
    CHIP_DENOMS.forEach(function (denom) {
      var count = Math.floor(remaining / denom[0] + 1e-9);
      if (count > 0) {
        piles.push([denom[1], count]);
        remaining = Math.round((remaining - count * denom[0]) * 10000) / 10000;
      }
    });
    return piles;
  }

  function renderChips(container, amount) {
    if (!container) {
      return;
    }
    var key = String(amount);
    if (container.dataset.amount === key) {
      return;
    }
    container.dataset.amount = key;
    clear(container);
    chipBreakdown(amount).forEach(function (pile) {
      var pileEl = el("span", "pile");
      for (var i = 0; i < Math.min(pile[1], MAX_CHIPS_PER_PILE); i += 1) {
        pileEl.appendChild(el("i", "chip " + pile[0]));
      }
      container.appendChild(pileEl);
    });
  }

  function visibleRect(node) {
    if (!node || node.offsetParent === null) {
      return null;
    }
    var rect = node.getBoundingClientRect();
    return rect.width || rect.height ? rect : null;
  }

  // Where chips leave from / land on for a seat: its drawn stack, or its
  // plate when the stack is not drawn (narrow screens).
  function seatAnchor(seat) {
    return visibleRect(byId("stack-chips-" + seat)) ? byId("stack-chips-" + seat) : byId("seat-" + seat);
  }

  // A few chips slide from one element to another — a picture of the
  // amount, which the numbers on the table state exactly.
  function flyChips(fromEl, toEl, amount, delayMs) {
    if (REDUCED_MOTION || !document.body.animate) {
      return;
    }
    var from = visibleRect(fromEl);
    var to = visibleRect(toEl);
    if (!from || !to) {
      return;
    }
    var classes = [];
    chipBreakdown(amount).forEach(function (pile) {
      for (var i = 0; i < pile[1] && classes.length < 6; i += 1) {
        classes.push(pile[0]);
      }
    });
    classes.forEach(function (cls, i) {
      var chip = el("i", "chip flying " + cls);
      document.body.appendChild(chip);
      var x0 = from.left + from.width / 2 - 14 + (i % 3) * 4 - 4;
      var y0 = from.top + from.height / 2 - 9 - i * 2;
      var x1 = to.left + to.width / 2 - 14 + (i % 3) * 5 - 5;
      var y1 = to.top + to.height / 2 - 9 - i * 3;
      var anim = chip.animate(
        [
          { transform: "translate(" + x0 + "px," + y0 + "px)", opacity: 0 },
          { opacity: 1, offset: 0.15 },
          { transform: "translate(" + x1 + "px," + y1 + "px)", opacity: 1 },
        ],
        {
          duration: FLIGHT_MS,
          delay: (delayMs || 0) + i * 45,
          easing: "cubic-bezier(0.3, 0.7, 0.2, 1)",
          fill: "backwards",
        }
      );
      anim.onfinish = function () {
        chip.remove();
      };
      anim.oncancel = anim.onfinish;
    });
  }

  function floatGain(seat, amount) {
    if (REDUCED_MOTION) {
      return;
    }
    var rect = visibleRect(byId("seat-" + seat));
    if (!rect) {
      return;
    }
    var tag = el("span", "float-gain", "+" + fmtBB(amount) + " BB");
    tag.style.left = rect.left + rect.width / 2 + "px";
    tag.style.top = rect.top - 8 + "px";
    document.body.appendChild(tag);
    window.setTimeout(function () {
      tag.remove();
    }, 1900);
  }

  // ── Seat and token (duel mode) ──────────────────────────────────────────

  // `seat`/`token` come from THE PAGE's own URL (set by `_handle_index`,
  // see `pokerlm.ui.server.seat_url`) — read once, at load time: a later
  // `EventSource`/click cannot make them change under our feet during a
  // game.
  var DUEL_SEAT = null;
  var DUEL_TOKEN = null;
  if (typeof URLSearchParams !== "undefined") {
    try {
      var pageParams = new URLSearchParams(window.location.search);
      var paramSeat = pageParams.get("seat");
      var paramToken = pageParams.get("token");
      if (paramSeat !== null && paramToken !== null) {
        DUEL_SEAT = paramSeat;
        DUEL_TOKEN = paramToken;
      }
    } catch (err) {
      // Non-standard URL (e.g. `file://`): stays outside a duel, as if no
      // seat had been provided.
    }
  }

  // The query string to append to any seat route — `""` outside a duel
  // (no `seat`/`token` in the page URL), never built from a value entered
  // by this script.
  function seatQuery() {
    if (DUEL_SEAT === null) {
      return "";
    }
    return (
      "?seat=" + encodeURIComponent(DUEL_SEAT) +
      "&token=" + encodeURIComponent(DUEL_TOKEN)
    );
  }

  // Carries a standard path (`/action`, `/new-hand`) over to its seat route
  // in a duel; outside a duel, returns the path as is — BYTE-IDENTICAL to
  // the standard behaviour (see the comment at the top of the file).
  function actionPath(basePath) {
    if (DUEL_SEAT === null) {
      return basePath;
    }
    if (basePath === "/action") {
      return "/seat/" + DUEL_SEAT + seatQuery();
    }
    if (basePath === "/new-hand") {
      return "/seat/" + DUEL_SEAT + "/new-hand" + seatQuery();
    }
    return basePath; // defence in depth, never reached
  }

  // ── Actions ────────────────────────────────────────────────────────────

  function setBusy(busy) {
    var actions = byId("actions");
    if (actions) {
      actions.classList.toggle("busy", busy);
    }
  }

  // Your chips leave your stack the moment you click — the server answers
  // with the model's reply already folded in, and would otherwise never
  // show your bet on its own (a fold in reply settles the hand at once).
  // Drawn from the button's own amount (a street total, see
  // `pokerlm/table/sizing.py`); the next state from the server redraws the
  // truth over it.
  function showOwnBet(token) {
    if (!lastState || lastState.spectator || lastState.hero_seat === null ||
        lastState.hero_seat === undefined) {
      return null;
    }
    var seat = lastState.hero_seat;
    var action = (lastState.legal_actions || []).filter(function (a) {
      return a.token === token;
    })[0];
    if (!action || action.amount_bb === null || action.amount_bb === undefined) {
      return null;
    }
    var before = view.bets[seat] || 0;
    var added = action.amount_bb - before;
    if (!(added > 0)) {
      return null;
    }
    flyChips(seatAnchor(seat), byId("bet-chips-" + seat), added, 0);
    view.bets[seat] = action.amount_bb;
    var stack = ((lastState.stacks_bb || [])[seat] || 0) - added;
    var pot = (lastState.pot_bb || 0) + added; // from the state seen at the click
    var apply = function () {
      setText("stack-" + seat, fmtBB(stack));
      renderChips(byId("stack-chips-" + seat), stack);
      renderChips(byId("bet-chips-" + seat), action.amount_bb);
      setText("bet-amount-" + seat, fmtBB(action.amount_bb) + " BB");
      setText("pot", fmtBB(pot));
    };
    if (REDUCED_MOTION) {
      apply();
      return null;
    }
    return later(apply, FLIGHT_MS - 80);
  }

  function postAction(token) {
    if (!window.fetch) {
      return;
    }
    setBusy(true);
    var ownBet = showOwnBet(token);
    // Immediate feedback: if the model holds the other seat, it is now the
    // one thinking — until the events of its decision are played.
    if (lastState && !lastState.duel && !lastState.spectator && lastState.hero_seat !== null &&
        lastState.hero_seat !== undefined) {
      setThinking(1 - lastState.hero_seat);
    }
    fetch(actionPath("/action"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: token }),
    }).then(function (resp) {
      if (!resp.ok) {
        // Refused (not our turn, stale button): give the controls back and
        // redraw the last state the server sent.
        setBusy(false);
        setThinking(null);
        if (ownBet) {
          cancelLater(ownBet);
        }
        if (lastState) {
          view.bets = streetBets(lastState);
          renderState(lastState, false);
        }
      }
    }).catch(function () {
      // No server (opened over file://): this is expected as long as no
      // server is attached. The page stays interactive, the action simply
      // falls into the void.
      setBusy(false);
      setThinking(null);
    });
  }

  function postNewHand() {
    if (!window.fetch) {
      return;
    }
    setBusy(true);
    hideTableMessage();
    fetch(actionPath("/new-hand"), { method: "POST" }).then(function (resp) {
      if (!resp.ok) {
        setBusy(false);
      }
    }).catch(function () {
      // Same tolerance as postAction: without a server, the click falls flat.
      setBusy(false);
    });
  }

  // ── Spectator mode: play / pause / step / speed ────────────────────────

  function postSpectator(body) {
    if (!window.fetch) {
      return;
    }
    fetch("/spectator", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).catch(function () {
      // Same tolerance as elsewhere: without a server (or outside spectator
      // mode), the click simply falls into the void.
    });
  }

  function wireSpectatorControls() {
    var playBtn = byId("spectator-play");
    var pauseBtn = byId("spectator-pause");
    var stepBtn = byId("spectator-step");
    var speedSel = byId("spectator-speed");

    if (playBtn) {
      playBtn.addEventListener("click", function () {
        postSpectator({ command: "play" });
      });
    }
    if (pauseBtn) {
      pauseBtn.addEventListener("click", function () {
        postSpectator({ command: "pause" });
      });
    }
    if (stepBtn) {
      stepBtn.addEventListener("click", function () {
        postSpectator({ command: "step" });
      });
    }
    if (speedSel) {
      speedSel.addEventListener("change", function () {
        postSpectator({ speed: speedSel.value });
      });
    }
  }

  // Reflects the REAL state of the server (play/pause, speed) rather than
  // holding a duplicated state on the page side — see the docstring of
  // `pokerlm.table.protocol.TableState.spectator_playing`/`spectator_speed`.
  function renderSpectatorControls(state) {
    var statusEl = byId("spectator-status");
    if (statusEl && typeof state.spectator_playing === "boolean") {
      statusEl.textContent = state.spectator_playing ? "Playing" : "Paused";
    }
    var speedEl = byId("spectator-speed");
    if (speedEl && state.spectator_speed && speedEl.value !== state.spectator_speed) {
      speedEl.value = state.spectator_speed;
    }
  }

  // Mirror of `page.py::_GROUPED_KINDS`: sizings are grouped under ONE
  // heading (compact chips) — the full label stays in the DOM as
  // `.sr-only`.
  var GROUPED_KINDS = { bet: "Bet", raise: "Raise to" };

  function makeActionButton(action, inGroup) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "action-button kind-" + action.kind;
    button.dataset.token = action.token;

    var labelSpan = el("span", inGroup ? "sr-only" : "action-label", action.label);
    button.appendChild(labelSpan);

    if (action.amount_bb !== null && action.amount_bb !== undefined) {
      // The label already says the amount: the chip is for the eye only.
      var amountEl = el("span", "action-amount", fmtBB(action.amount_bb) + " BB");
      amountEl.setAttribute("aria-hidden", "true");
      button.appendChild(amountEl);
    }

    button.addEventListener("click", function () {
      postAction(action.token);
    });
    return button;
  }

  function renderActions(container, legalActions) {
    if (!container) {
      // Spectator mode: #actions is never rendered (no human seat to
      // drive, see pokerlm/ui/page.py::_render_spectator_controls).
      return;
    }
    clear(container);
    var actions = legalActions || [];
    var grouped = actions.filter(function (action) {
      return Boolean(GROUPED_KINDS[action.kind]);
    });

    actions.forEach(function (action) {
      if (!GROUPED_KINDS[action.kind] && action.kind !== "allin") {
        container.appendChild(makeActionButton(action, false));
      }
    });

    if (grouped.length) {
      var group = el("div", "raise-group");
      var groupLabel = el("span", "raise-label", GROUPED_KINDS[grouped[0].kind]);
      groupLabel.setAttribute("aria-hidden", "true");
      group.appendChild(groupLabel);
      grouped.forEach(function (action) {
        group.appendChild(makeActionButton(action, true));
      });
      container.appendChild(group);
    }

    actions.forEach(function (action) {
      if (action.kind === "allin") {
        container.appendChild(makeActionButton(action, false));
      }
    });
  }

  function renderNewHand(container, state) {
    if (!container) {
      return;
    }
    if (state.to_act === null || state.to_act === undefined) {
      var button = el("button", "new-hand-button", "Deal the next hand");
      button.type = "button";
      button.id = "new-hand";
      button.addEventListener("click", function () {
        postNewHand();
      });
      container.appendChild(button);
    }
  }

  // ── What the table shows, hand by hand ─────────────────────────────────

  // Last table state received — renderHandResult uses it to speak from the
  // player's point of view ("You win…") and to reveal the opposing seat.
  var lastState = null;

  var view = {
    hand: null,        // hand number currently on the felt
    street: null,
    known: {},         // seat -> its cards, as sent to this page this hand
    revealed: null,    // [cards seat 0, cards seat 1] from a hand_result
    sealed: false,     // duel: the end of the hand came sealed
    result: null,      // { net: [..], start: n } once the hand is settled
    holeSig: {},       // seat -> what is drawn ("" / "B" / "F:codes")
    board: null,       // codes drawn on the board
    bets: [0, 0],
    middle: 0,
  };

  function startingStack(state) {
    var stacks = state.stacks_bb || [];
    if (typeof stacks[0] !== "number" || typeof stacks[1] !== "number") {
      return null;
    }
    return (stacks[0] + stacks[1] + (state.pot_bb || 0)) / 2;
  }

  function streetBets(state) {
    var bets = state.street_bets_bb;
    if (!bets || bets.length !== 2) {
      return [0, 0];
    }
    return [bets[0] || 0, bets[1] || 0];
  }

  function setThinking(seat) {
    [0, 1].forEach(function (s) {
      var node = byId("thinking-" + s);
      if (node) {
        node.hidden = seat !== s;
      }
    });
  }

  function showTableMessage(main, sub) {
    var msg = byId("table-msg");
    if (!msg) {
      return;
    }
    clear(msg);
    msg.appendChild(document.createTextNode(main));
    if (sub) {
      msg.appendChild(el("small", "", sub));
    }
    msg.hidden = false;
    restartAnimation(msg, "show", 0);
  }

  function hideTableMessage() {
    var msg = byId("table-msg");
    if (msg) {
      msg.hidden = true;
    }
  }

  function seatCards(seat, state) {
    if (view.revealed && view.revealed[seat] && view.revealed[seat].length === 2) {
      return view.revealed[seat];
    }
    return view.known[seat] || null;
  }

  // Draws a seat's two hole cards. `animate` decides how a change shows:
  // empty -> cards = dealt from the deck; backs -> faces = turned over.
  function renderHole(seat, state, animate) {
    var container = byId("hole-" + seat);
    if (!container) {
      return [];
    }
    var cards = seatCards(seat, state);
    var dealt = (state.hero_cards || []).length > 0 || Boolean(cards);
    var sig = cards ? "F:" + cards.join(",") : dealt ? "B" : "";
    var before = view.holeSig[seat];
    view.holeSig[seat] = sig;
    if (before === sig && container.childNodes.length) {
      return [];
    }
    if (before === sig && sig === "") {
      return [];
    }
    clear(container);
    var nodes = [];
    if (cards) {
      cards.forEach(function (code) {
        nodes.push(container.appendChild(renderCard(code)));
      });
    } else if (dealt) {
      nodes.push(container.appendChild(renderCardBack()));
      nodes.push(container.appendChild(renderCardBack()));
    }
    if (!animate || before === undefined) {
      return [];
    }
    if (before === "B" && cards) {
      nodes.forEach(function (node, i) {
        restartAnimation(node, "flipping", i * 140);
      });
      return [];
    }
    if (before === "" || before === undefined || before.indexOf("F:") === 0) {
      return nodes; // freshly dealt: the caller deals them from the deck
    }
    return [];
  }

  function renderBoard(codes, animate) {
    var container = byId("board");
    if (!container) {
      return 0;
    }
    codes = codes || [];
    var drawn = view.board || [];
    var extends_ = drawn.length <= codes.length && drawn.every(function (c, i) {
      return codes[i] === c;
    });
    if (view.board !== null && extends_ && drawn.length === codes.length) {
      return 0;
    }
    view.board = codes.slice();
    clear(container);
    var fresh = 0;
    codes.forEach(function (code, i) {
      var card = container.appendChild(renderCard(code));
      if (animate && extends_ && i >= drawn.length) {
        restartAnimation(card, "flipping", fresh * 130);
        fresh += 1;
      }
    });
    for (var i = codes.length; i < 5; i += 1) {
      var slot = el("span", "card-slot");
      slot.setAttribute("aria-hidden", "true");
      container.appendChild(slot);
    }
    return fresh;
  }

  function renderSeatNumbers(state, stacks, bets) {
    [0, 1].forEach(function (seat) {
      setText("stack-" + seat, fmtBB(stacks[seat]));
      renderChips(byId("stack-chips-" + seat), stacks[seat]);
      renderChips(byId("bet-chips-" + seat), bets[seat]);
      setText("bet-amount-" + seat, bets[seat] > 0 ? fmtBB(bets[seat]) + " BB" : "");
      var markerEl = byId("button-marker-" + seat);
      if (markerEl) {
        markerEl.hidden = state.button_seat !== seat;
      }
      var seatEl = byId("seat-" + seat);
      if (seatEl) {
        seatEl.classList.toggle("to-act", state.to_act === seat);
      }
      // `#seat-status-{n}` only exists when rendered by `page.py` in duel
      // mode: absent elsewhere, `statusEl` stays `null` and this block does
      // nothing, exactly like the other conditional containers of this
      // function.
      var statusEl = byId("seat-status-" + seat);
      if (statusEl) {
        statusEl.textContent = state.to_act === seat ? "To act" : "Waiting";
      }
    });
  }

  function renderPot(potTotal, middle) {
    setText("pot", fmtBB(potTotal));
    renderChips(byId("pot-chips"), middle);
  }

  function resetForNewHand(state) {
    view.hand = state.hand_number;
    view.street = null;
    view.known = {};
    view.revealed = null;
    view.sealed = false;
    view.result = null;
    view.bets = [0, 0];
    view.middle = 0;
    hideTableMessage();
    // Whatever was drawn belongs to the previous hand: the next cards are
    // dealt, not turned over.
    view.holeSig = { 0: "", 1: "" };
    [0, 1].forEach(function (seat) {
      var seatEl = byId("seat-" + seat);
      if (seatEl) {
        seatEl.classList.remove("winner");
      }
      var hole = byId("hole-" + seat);
      if (hole) {
        hole.classList.remove("sealed");
      }
    });
  }

  function renderState(state, animate) {
    var isNewHand = view.hand !== state.hand_number;
    var sameHand = !isNewHand && view.hand !== null;
    if (isNewHand) {
      resetForNewHand(state);
    }
    lastState = state;

    setText("hand-number", state.hand_number);
    setText("street", state.street);
    var scoreEl = byId("session-score");
    if (scoreEl) {
      scoreEl.textContent = fmtBB(state.session_score_bb);
      var score = state.session_score_bb || 0;
      scoreEl.classList.toggle("pos", score > 0);
      scoreEl.classList.toggle("neg", score < 0);
    }
    setText("checkpoint", state.checkpoint);

    if ((state.hero_cards || []).length && state.hero_seat !== null && state.hero_seat !== undefined) {
      view.known[state.hero_seat] = state.hero_cards.slice();
    }

    // Holes: the cards of a new hand are dealt from the deck, alternately.
    var dealtTop = [];
    var dealtBottom = [];
    [0, 1].forEach(function (seat) {
      var nodes = renderHole(seat, state, animate);
      var zone = byId("zone-" + seat);
      if (zone && zone.classList.contains("seat-top")) {
        dealtTop = nodes;
      } else {
        dealtBottom = nodes;
      }
    });
    var dealOrder = [];
    for (var i = 0; i < 2; i += 1) {
      if (dealtTop[i]) { dealOrder.push(dealtTop[i]); }
      if (dealtBottom[i]) { dealOrder.push(dealtBottom[i]); }
    }
    if (dealOrder.length) {
      dealFromDeck(dealOrder, 0, 110);
    }

    var flipped = renderBoard(state.board, animate && sameHand);

    // Chips: the bets of the street, the pot in the middle, the stacks —
    // or, once the hand is settled, the stacks after the payout.
    var bets = streetBets(state);
    var potTotal = state.pot_bb;
    var middle = Math.max(0, (state.pot_bb || 0) - bets[0] - bets[1]);
    var stacks = (state.stacks_bb || []).slice();
    if (view.result) {
      bets = [0, 0];
      middle = 0;
      potTotal = 0;
      if (view.result.start !== null) {
        stacks = [view.result.start + view.result.net[0], view.result.start + view.result.net[1]];
      }
    }

    var chipsDelay = 0;
    if (animate && sameHand && !view.result) {
      var streetChanged = view.street !== null && view.street !== state.street;
      if (streetChanged) {
        // The street is over: what was bet slides into the pot.
        [0, 1].forEach(function (seat) {
          if (view.bets[seat] > 0) {
            flyChips(byId("bet-chips-" + seat), byId("pot-chips"), view.bets[seat], 0);
          }
        });
      }
      [0, 1].forEach(function (seat) {
        var before = streetChanged ? 0 : view.bets[seat];
        if (bets[seat] > before) {
          // New chips in front of a seat: they come from its stack.
          flyChips(seatAnchor(seat), byId("bet-chips-" + seat), bets[seat] - before, streetChanged ? 120 : 0);
        }
      });
      chipsDelay = FLIGHT_MS - 80;
    }

    var applyChips = function () {
      renderSeatNumbers(state, stacks, bets);
      renderPot(potTotal, middle);
    };
    if (chipsDelay > 0 && !REDUCED_MOTION) {
      // Seat plates update now (who is to act); chip piles when the
      // flying chips land.
      [0, 1].forEach(function (seat) {
        var seatEl = byId("seat-" + seat);
        if (seatEl) {
          seatEl.classList.toggle("to-act", state.to_act === seat);
        }
      });
      later(applyChips, chipsDelay);
    } else {
      applyChips();
    }
    view.bets = bets;
    view.middle = middle;
    view.street = state.street;

    setText("hero-position", state.hero_position);
    setText("to-call", fmtBB(state.to_call_bb));

    var historyEl = byId("action-history");
    if (historyEl) {
      clear(historyEl);
      (state.action_history || []).forEach(function (line) {
        var li = el("li", line.charAt(0) === "[" ? "street-line" : "", line);
        historyEl.appendChild(li);
      });
      historyEl.scrollTop = historyEl.scrollHeight;
    }

    setText("cpn-view", (state.cpn_view || []).join(" "));

    renderActions(byId("actions"), state.legal_actions);
    renderNewHand(byId("actions"), state);
    setBusy(false);
    renderSpectatorControls(state);
    setThinking(null);

    // `#replay-button` only exists when rendered by `page.py` in duel mode
    // (see the end-of-game replay): absent elsewhere, `replayBtn` stays
    // `null` and this line does nothing, exactly like the other conditional
    // containers of this function. `duel_finished` is an additive key of
    // `state` (never a field of `TableState`), set by
    // `pokerlm.ui.server.DuelGame` as soon as the number of hands of the
    // game is reached.
    var replayBtn = byId("replay-button");
    if (replayBtn) {
      replayBtn.hidden = !state.duel_finished;
    }

    if (state.brain) {
      renderBrain(state.brain, false);
    } else if (isNewHand) {
      clear(byId("brain-entries"));
      setText("brain-seat", "");
    }

    if (!animate) {
      return 0;
    }
    return Math.max(HOLD.state, dealOrder.length ? 700 : 0, flipped ? 600 + flipped * 130 : 0);
  }

  // ── "Brain" panel ──────────────────────────────────────────────────────

  // Mirror of `page.py::_token_meaning`: a plain-English reading of a CPN
  // action token. Amounts are street totals; `_*p` buckets are pot
  // fractions. An unknown token is shown as is, never guessed.
  function tokenMeaning(token) {
    var simple = { f: "fold", x: "check", c: "call", a: "all-in" };
    if (simple[token]) {
      return simple[token];
    }
    var verb = { b: "bet", r: "raise to" }[token.charAt(0)];
    if (verb && token.charAt(1) === "_" && token.length > 3) {
      var size = token.slice(2, -1);
      var unit = token.slice(-1);
      if (unit === "x") {
        return verb + " " + size + " BB";
      }
      if (unit === "p") {
        return verb + " " + size + " × pot";
      }
    }
    return token;
  }

  var lastBrainKey = null;

  function renderBrain(brain, fresh) {
    var seatEl = byId("brain-seat");
    if (seatEl) {
      seatEl.textContent = " — seat " + brain.seat;
    }

    var container = byId("brain-entries");
    if (!container) {
      return;
    }
    var key = JSON.stringify(brain);
    if (key === lastBrainKey && container.childNodes.length) {
      return;
    }
    lastBrainKey = key;
    clear(container);

    var entries = (brain.entries || []).slice().sort(function (a, b) {
      return b.prob - a.prob;
    });

    entries.forEach(function (entry) {
      var row = el("div", "brain-entry" + (entry.legal ? "" : " illegal") +
        (entry.out_of_domain ? " out-of-domain" : ""));

      row.appendChild(el("span", "token", entry.token));
      var meaningEl = el("span", "meaning", tokenMeaning(entry.token));
      if (entry.out_of_domain) {
        meaningEl.appendChild(el("span", "out-of-domain-tag", "never seen in training"));
      }
      if (!entry.legal) {
        meaningEl.appendChild(el("span", "illegal-tag", "illegal here"));
      }
      row.appendChild(meaningEl);
      row.appendChild(el("span", "prob", (Math.round(entry.prob * 1000) / 10) + "%"));

      var trackEl = el("span", "bar-track");
      var fillEl = el("span", "bar-fill");
      fillEl.style.width = Math.max(0, Math.min(100, entry.prob * 100)) + "%";
      trackEl.appendChild(fillEl);
      row.appendChild(trackEl);

      container.appendChild(row);
    });
    if (fresh) {
      restartAnimation(container, "fresh", 0);
    }
  }

  // ── Hand result ────────────────────────────────────────────────────────

  // The two cards of a seat, read from ITS CPN line (fixed grammar:
  // `… [HERO] <SB|BB> <c1> <c2> [PREFLOP] …`).
  function cardsFromCpnLine(line) {
    var tokens = (line || "").split(" ");
    var idx = tokens.indexOf("[HERO]");
    return idx >= 0 ? tokens.slice(idx + 2, idx + 4) : [];
  }

  function winnerOf(result) {
    var nets = result.net_bb || [];
    return nets[0] > 0 ? 0 : nets[1] > 0 ? 1 : -1;
  }

  function seatLabel(seat) {
    if (lastState && lastState.spectator) {
      return "Seat " + seat;
    }
    var heroSeat = lastState ? lastState.hero_seat : null;
    if (seat === heroSeat) {
      return "You";
    }
    return lastState && lastState.duel ? "The remote driver" : opponentName();
  }

  // The opposing seat's name outside a duel: "PokerLM", or the rule bot's
  // profile when `state.checkpoint` says the opponent is one (the string the
  // server builds as "rule bot: <profile>", read back by the page renderer).
  function opponentName() {
    var ckpt = lastState && lastState.checkpoint;
    if (typeof ckpt === "string" && ckpt.indexOf("rule bot: ") === 0) {
      return "Rule bot — " + ckpt.slice("rule bot: ".length);
    }
    return "PokerLM";
  }

  function describeResult(result) {
    var winner = winnerOf(result);
    if (winner === -1) {
      return "Split — the pot is shared.";
    }
    var gain = fmtBB(result.net_bb[winner]) + " BB";
    var who = seatLabel(winner);
    return who + (who === "You" ? " win " : " wins ") + gain + ".";
  }

  // The pot leaves the middle for the winner (both seats on a split), the
  // winner's plate lights up, and the stacks show the payout.
  function settleChips(result, animate, delayMs) {
    var winner = winnerOf(result);
    var start = lastState ? startingStack(lastState) : null;
    view.result = { net: (result.net_bb || [0, 0]).slice(), start: start };

    var potEl = byId("pot-chips");
    if (animate) {
      [0, 1].forEach(function (seat) {
        if (view.bets[seat] > 0) {
          flyChips(byId("bet-chips-" + seat), potEl, view.bets[seat], delayMs);
        }
      });
      var potAmount = (lastState && lastState.pot_bb) || view.middle;
      if (winner === -1) {
        flyChips(potEl, seatAnchor(0), potAmount / 2, delayMs + 380);
        flyChips(potEl, seatAnchor(1), potAmount / 2, delayMs + 380);
      } else {
        flyChips(potEl, seatAnchor(winner), potAmount, delayMs + 380);
      }
    }

    var apply = function () {
      var stacks = lastState ? (lastState.stacks_bb || []).slice() : [];
      if (start !== null) {
        stacks = [start + view.result.net[0], start + view.result.net[1]];
      }
      [0, 1].forEach(function (seat) {
        setText("stack-" + seat, fmtBB(stacks[seat]));
        renderChips(byId("stack-chips-" + seat), stacks[seat]);
        renderChips(byId("bet-chips-" + seat), 0);
        setText("bet-amount-" + seat, "");
        var seatEl = byId("seat-" + seat);
        if (seatEl) {
          seatEl.classList.remove("to-act");
          seatEl.classList.toggle("winner", winner === seat || winner === -1);
        }
      });
      renderPot(0, 0);
      view.bets = [0, 0];
      view.middle = 0;
      if (winner !== -1 && animate) {
        floatGain(winner, result.net_bb[winner]);
      }
    };
    if (animate && !REDUCED_MOTION) {
      later(apply, delayMs + 380 + FLIGHT_MS);
    } else {
      apply();
    }
  }

  function tableMessageFor(result) {
    var winner = winnerOf(result);
    var how = "at showdown";
    if (!result.went_to_showdown && winner !== -1) {
      how = seatLabel(1 - winner) + " folded";
    }
    if (winner === -1) {
      showTableMessage("Split pot", result.went_to_showdown ? "at showdown" : "");
      return;
    }
    var who = seatLabel(winner);
    showTableMessage(
      who + (who === "You" ? " win " : " wins ") + fmtBB(result.net_bb[winner]) + " BB",
      how
    );
  }

  // The hand is over: the betting buttons of the last state are stale —
  // only the next deal is offered.
  function offerNextHand() {
    var actions = byId("actions");
    if (actions) {
      renderActions(actions, []);
      renderNewHand(actions, { to_act: null });
    }
    setBusy(false);
  }

  function renderHandResult(result, animate) {
    setThinking(null);
    offerNextHand();
    var rowEl = byId("hand-result");
    var textEl = byId("hand-result-text");
    if (!rowEl || !textEl) {
      return 0;
    }
    textEl.textContent =
      describeResult(result) +
      " Session score: " + fmtBB(result.session_score_bb) + " BB.";

    // On the felt: the board runs out if the hand was all-in, then the
    // cards still face down turn over — the only moment they do. This is a
    // lab instrument, not a casino: they are revealed even after a fold
    // (they are in the CPN lines below anyway), but the folded hand is
    // shown mucked.
    var flipped = renderBoard(result.board, animate);
    var revealDelay = flipped ? 600 + flipped * 130 : 0;
    if (result.hole_cards && result.hole_cards.length === 2) {
      view.revealed = result.hole_cards;
    }
    var winner = winnerOf(result);
    var doReveal = function () {
      if (!lastState) {
        return;
      }
      [0, 1].forEach(function (seat) {
        renderHole(seat, lastState, animate);
        var hole = byId("hole-" + seat);
        if (hole && !result.went_to_showdown && winner !== -1 && seat !== winner) {
          Array.prototype.forEach.call(hole.querySelectorAll(".card"), function (card) {
            card.classList.add("mucked");
          });
        }
      });
    };
    if (animate && revealDelay && !REDUCED_MOTION) {
      later(doReveal, revealDelay);
    } else {
      doReveal();
    }

    settleChips(result, animate, revealDelay + 300);
    if (animate) {
      later(function () {
        tableMessageFor(result);
      }, REDUCED_MOTION ? 0 : revealDelay + 900);
    } else {
      tableMessageFor(result);
    }

    // Below the table: the opposing seat's cards, then the full CPN
    // sequence of both seats — the pedagogical heart of this end of hand:
    // the game state was, all the way through, a sentence.
    var revealEl = byId("hand-result-reveal");
    if (revealEl) {
      clear(revealEl);
      if (lastState && !lastState.spectator && lastState.hero_seat !== null
          && lastState.hero_seat !== undefined && result.cpn_lines) {
        var oppCards = cardsFromCpnLine(result.cpn_lines[1 - lastState.hero_seat]);
        if (oppCards.length === 2) {
          revealEl.appendChild(el("span", "reveal-label", opponentName() + " had"));
          oppCards.forEach(function (code) {
            revealEl.appendChild(renderCard(code));
          });
        }
      }
    }

    var cpnEl = byId("hand-result-cpn");
    if (cpnEl) {
      clear(cpnEl);
      (result.cpn_lines || []).forEach(function (line) {
        cpnEl.appendChild(el("code", "hand-result-cpn-line", line));
      });
    }

    rowEl.hidden = false;
    return animate ? HOLD.result + revealDelay : 0;
  }

  // End of a duel hand (`pokerlm.table.protocol.SealedHandResult`):
  // only the CPN line and the HERO's cards travel this far — the
  // opponent's cards and line exist nowhere in `result`, even on a real
  // showdown. The backs stay down, marked sealed, and the reveal block
  // says explicitly that these cards are sealed until the end-of-game
  // replay — never an empty placeholder.
  function renderSealedHandResult(result, animate) {
    offerNextHand();
    var rowEl = byId("hand-result");
    var textEl = byId("hand-result-text");
    if (!rowEl || !textEl) {
      return 0;
    }
    textEl.textContent =
      describeResult(result) +
      " Session score: " + fmtBB(result.session_score_bb) + " BB.";

    renderBoard(result.board, animate);
    view.sealed = true;
    if (lastState && lastState.hero_seat !== null && lastState.hero_seat !== undefined) {
      var oppHole = byId("hole-" + (1 - lastState.hero_seat));
      if (oppHole && oppHole.childNodes.length) {
        oppHole.classList.add("sealed");
      }
    }
    settleChips(result, animate, 200);
    tableMessageFor(result);

    var revealEl = byId("hand-result-reveal");
    if (revealEl) {
      clear(revealEl);
      revealEl.appendChild(el("span", "reveal-label", result.went_to_showdown
        ? "Showdown — the remote driver's cards are sealed until the end-of-game replay."
        : "The remote driver's cards are sealed until the end-of-game replay."));
    }

    // Only the hero's CPN line is known here — never the opponent's
    // (see `SealedHandResult.hero_cpn_line`, singular).
    var cpnEl = byId("hand-result-cpn");
    if (cpnEl) {
      clear(cpnEl);
      if (result.hero_cpn_line) {
        cpnEl.appendChild(el("code", "hand-result-cpn-line", result.hero_cpn_line));
      }
    }

    rowEl.hidden = false;
    return animate ? HOLD.sealed : 0;
  }

  // ── The end-of-game replay ─────────────────────────────────────────────

  // `GET /replay`: available only once the game is over
  // (`pokerlm.ui.server.DuelGame.replay`), with the same seat/token as the
  // seat routes — `seatQuery()` carries them over here too.
  function fetchReplay() {
    if (!window.fetch) {
      return;
    }
    fetch("/replay" + seatQuery())
      .then(function (resp) {
        return resp.json().then(function (data) {
          return { ok: resp.ok, data: data };
        });
      })
      .then(function (result) {
        if (result.ok) {
          renderReplay(result.data);
        }
        // Refused (game not over yet, or outside a duel): ignored here — the
        // button is only displayed once `state.duel_finished` is set anyway,
        // see `renderState`.
      })
      .catch(function () {
        // No server: the click simply falls into the void, same tolerance
        // as `postAction`/`postNewHand`.
      });
  }

  // Renders the full replay: hand by hand, BOTH CPN views (cards + full
  // line), the net results, and the final score — the only place in duel
  // mode where the cards of both seats appear together. Reuses
  // `renderCard`/`renderCards`, the JS mirror of `page.py::_render_card`
  // (same conventions as the rest of the page, see the top of the file).
  function renderReplay(replay) {
    var panel = byId("replay-panel");
    var handsEl = byId("replay-hands");
    var scoreEl = byId("replay-final-score");
    if (!panel || !handsEl) {
      return;
    }
    clear(handsEl);
    (replay.hands || []).forEach(function (hand) {
      var row = el("div", "replay-hand");
      row.appendChild(el("h3", "", "Hand " + hand.hand_number));

      var boardEl = el("div", "cards replay-board");
      renderCards(boardEl, hand.board);
      row.appendChild(boardEl);

      (hand.cpn_lines || []).forEach(function (line, seat) {
        var seatRow = el("div", "replay-seat-line");
        seatRow.appendChild(el("span", "replay-seat-label", "Seat " + seat + " "));
        var cardsEl = el("span", "cards");
        renderCards(cardsEl, cardsFromCpnLine(line));
        seatRow.appendChild(cardsEl);
        seatRow.appendChild(el("code", "replay-cpn-line", line));
        row.appendChild(seatRow);
      });

      var nets = hand.net_bb || [];
      row.appendChild(el("p", "replay-net",
        "Net — seat 0: " + fmtBB(nets[0]) + " BB · seat 1: " + fmtBB(nets[1]) + " BB" +
        (hand.went_to_showdown ? " (showdown)" : " (no showdown)")));

      handsEl.appendChild(row);
    });
    if (scoreEl) {
      var final = replay.final_score_bb || [];
      scoreEl.textContent =
        "seat 0: " + fmtBB(final[0]) + " BB · seat 1: " + fmtBB(final[1]) + " BB";
    }
    panel.hidden = false;
  }

  function wireReplayButton() {
    var btn = byId("replay-button");
    if (btn) {
      btn.addEventListener("click", function () {
        fetchReplay();
      });
    }
  }

  // ── The event queue (see the top of the file) ──────────────────────────

  var queue = [];
  var pumping = false;

  // Plays one event; returns how long to hold before the next one.
  function playEvent(data, animate) {
    flushLater();
    if (data.event === "table_state") {
      return renderState(data, animate);
    }
    if (data.event === "brain_snapshot") {
      renderBrain(data, animate);
      var modelSeat = lastState && !lastState.duel;
      if (modelSeat && animate) {
        setThinking(data.seat);
        var seatEl = byId("seat-" + data.seat);
        [0, 1].forEach(function (seat) {
          var s = byId("seat-" + seat);
          if (s) {
            s.classList.toggle("to-act", seat === data.seat);
          }
        });
        return seatEl ? HOLD.think : 0;
      }
      return 0;
    }
    if (data.event === "hand_result") {
      return renderHandResult(data, animate);
    }
    if (data.event === "sealed_hand_result") {
      return renderSealedHandResult(data, animate);
    }
    return 0;
  }

  function pump() {
    if (pumping) {
      return;
    }
    pumping = true;
    var next = function () {
      if (!queue.length) {
        pumping = false;
        return;
      }
      var data = queue.shift();
      var animate = queue.length < CATCH_UP_AT && !document.hidden;
      var hold = 0;
      try {
        hold = playEvent(data, animate) || 0;
        if (lastState && lastState.spectator) {
          // The server already paces spectator mode (its speed control):
          // shorter holds keep the page from falling behind it.
          hold = Math.round(hold * 0.55);
        }
      } catch (err) {
        hold = 0;
      }
      if (hold > 0 && queue.length < CATCH_UP_AT) {
        window.setTimeout(next, hold);
      } else {
        next();
      }
    };
    next();
  }

  // ── Event discriminant (never key sniffing) ────────────────────────────

  function routeEvent(data) {
    if (!data || typeof data.event !== "string") {
      return;
    }
    if (data.event === "table_state" || data.event === "brain_snapshot" ||
        data.event === "hand_result" || data.event === "sealed_hand_result") {
      queue.push(data);
      pump();
    }
  }

  function connectEvents() {
    if (!window.EventSource) {
      return;
    }
    try {
      var source = new EventSource("/events" + seatQuery());
      source.onmessage = function (evt) {
        var data;
        try {
          data = JSON.parse(evt.data);
        } catch (err) {
          return;
        }
        routeEvent(data);
      };
      source.onerror = function () {
        // No server or interrupted stream: the page stays on its last known
        // state, it never breaks.
      };
    } catch (err) {
      // EventSource exists but fails at construction (e.g. `file://`):
      // ignored, the page stays usable on its bootstrap alone.
    }
  }

  function main() {
    wireSpectatorControls();
    wireReplayButton();
    if (window.__BOOTSTRAP__ && window.__BOOTSTRAP__.hand_number !== undefined) {
      renderState(window.__BOOTSTRAP__, false);
    }
    connectEvents();
  }

  main();
})();
