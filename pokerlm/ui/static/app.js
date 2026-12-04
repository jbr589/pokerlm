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

  function fmtBB(value) {
    if (value === null || value === undefined) {
      return "—";
    }
    return String(Math.round(value * 100) / 100);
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

  var SUIT_GLYPHS = { s: "♠", h: "♥", d: "♦", c: "♣" };

  // Mirror of `page.py::_render_cards`: the raw CPN code (`6d`) stays in a
  // hidden span (screen readers, copy-paste), the visible rendering is
  // rank + suit glyph.
  function renderCard(code) {
    var span = document.createElement("span");
    var suit = code.slice(-1).toLowerCase();
    var rank = code.slice(0, -1);
    span.className = "card suit-" + suit;

    var codeEl = document.createElement("span");
    codeEl.className = "card-code";
    codeEl.textContent = code;
    span.appendChild(codeEl);

    var rankEl = document.createElement("span");
    rankEl.className = "rank";
    rankEl.setAttribute("aria-hidden", "true");
    rankEl.textContent = rank === "T" ? "10" : rank;
    span.appendChild(rankEl);

    var suitEl = document.createElement("span");
    suitEl.className = "suit";
    suitEl.setAttribute("aria-hidden", "true");
    suitEl.textContent = SUIT_GLYPHS[suit] || suit;
    span.appendChild(suitEl);

    return span;
  }

  function renderCards(container, codes) {
    clear(container);
    (codes || []).forEach(function (code) {
      container.appendChild(renderCard(code));
    });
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

  function postAction(token) {
    if (!window.fetch) {
      return;
    }
    fetch(actionPath("/action"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: token }),
    }).catch(function () {
      // No server (opened over file://): this is expected as long as no
      // server is attached. The page stays interactive, the action simply
      // falls into the void.
    });
  }

  // ── Spectator mode: play / pause / step / speed ────────────────────────

  function postNewHand() {
    if (!window.fetch) {
      return;
    }
    fetch(actionPath("/new-hand"), { method: "POST" }).catch(function () {
      // Same tolerance as postAction: without a server, the click falls flat.
    });
  }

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
    var playBtn = document.getElementById("spectator-play");
    var pauseBtn = document.getElementById("spectator-pause");
    var stepBtn = document.getElementById("spectator-step");
    var speedSel = document.getElementById("spectator-speed");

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
    var statusEl = document.getElementById("spectator-status");
    if (statusEl && typeof state.spectator_playing === "boolean") {
      statusEl.textContent = state.spectator_playing ? "Playing" : "Paused";
    }
    var speedEl = document.getElementById("spectator-speed");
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

    var labelSpan = document.createElement("span");
    if (inGroup) {
      labelSpan.className = "sr-only";
    }
    labelSpan.textContent = action.label;
    button.appendChild(labelSpan);

    if (action.amount_bb !== null && action.amount_bb !== undefined) {
      var amountSpan = document.createElement("span");
      amountSpan.className = "action-amount";
      amountSpan.textContent = fmtBB(action.amount_bb) + " BB";
      button.appendChild(amountSpan);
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
      var group = document.createElement("div");
      group.className = "raise-group";
      var groupLabel = document.createElement("span");
      groupLabel.className = "raise-label";
      groupLabel.setAttribute("aria-hidden", "true");
      groupLabel.textContent = GROUPED_KINDS[grouped[0].kind];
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

  // ── Table state ────────────────────────────────────────────────────────

  // Last table state received — renderHandResult uses it to speak from the
  // player's point of view ("You win…") and to reveal the opposing seat.
  var lastState = null;

  function renderNewHand(container, state) {
    if (!container) {
      return;
    }
    if (state.to_act === null || state.to_act === undefined) {
      var button = document.createElement("button");
      button.type = "button";
      button.id = "new-hand";
      button.className = "new-hand-button";
      button.textContent = "Deal the next hand";
      button.addEventListener("click", function () {
        postNewHand();
      });
      container.appendChild(button);
    }
  }

  function renderState(state) {
    lastState = state;
    document.getElementById("hand-number").textContent = state.hand_number;
    document.getElementById("street").textContent = state.street;
    var scoreEl = document.getElementById("session-score");
    scoreEl.textContent = fmtBB(state.session_score_bb);
    var score = state.session_score_bb || 0;
    scoreEl.classList.toggle("pos", score > 0);
    scoreEl.classList.toggle("neg", score < 0);
    document.getElementById("checkpoint").textContent = state.checkpoint;

    renderCards(document.getElementById("board"), state.board);
    document.getElementById("pot").textContent = fmtBB(state.pot_bb);

    [0, 1].forEach(function (seat) {
      var stackEl = document.getElementById("stack-" + seat);
      var markerEl = document.getElementById("button-marker-" + seat);
      var seatEl = document.getElementById("seat-" + seat);
      var statusEl = document.getElementById("seat-status-" + seat);
      if (stackEl) {
        stackEl.textContent = fmtBB((state.stacks_bb || [])[seat]);
      }
      if (markerEl) {
        markerEl.hidden = state.button_seat !== seat;
      }
      if (seatEl) {
        seatEl.classList.toggle("to-act", state.to_act === seat);
      }
      // `#seat-status-{n}` only exists when rendered by `page.py` in duel
      // mode: absent elsewhere, `statusEl` stays `null` and this block does
      // nothing, exactly like the other conditional containers of this
      // function.
      if (statusEl) {
        statusEl.textContent = state.to_act === seat ? "To act" : "Waiting";
      }
    });

    document.getElementById("hero-position").textContent = state.hero_position;
    renderCards(document.getElementById("hero-cards"), state.hero_cards);
    document.getElementById("to-call").textContent = fmtBB(state.to_call_bb);

    var historyEl = document.getElementById("action-history");
    clear(historyEl);
    (state.action_history || []).forEach(function (line) {
      var li = document.createElement("li");
      li.textContent = line;
      historyEl.appendChild(li);
    });

    document.getElementById("cpn-view").textContent = (state.cpn_view || []).join(" ");

    renderActions(document.getElementById("actions"), state.legal_actions);
    renderNewHand(document.getElementById("actions"), state);
    renderSpectatorControls(state);

    // `#replay-button` only exists when rendered by `page.py` in duel mode
    // (see the end-of-game replay): absent elsewhere, `replayBtn` stays
    // `null` and this line does nothing, exactly like the other conditional
    // containers of this function. `duel_finished` is an additive key of
    // `state` (never a field of `TableState`), set by
    // `pokerlm.ui.server.DuelGame` as soon as the number of hands of the
    // game is reached.
    var replayBtn = document.getElementById("replay-button");
    if (replayBtn) {
      replayBtn.hidden = !state.duel_finished;
    }

    if (state.brain) {
      renderBrain(state.brain);
    }
  }

  // ── "Brain" panel ──────────────────────────────────────────────────────

  function renderBrain(brain) {
    var seatEl = document.getElementById("brain-seat");
    if (seatEl) {
      seatEl.textContent = " — seat " + brain.seat;
    }

    var container = document.getElementById("brain-entries");
    clear(container);

    var entries = (brain.entries || []).slice().sort(function (a, b) {
      return b.prob - a.prob;
    });

    entries.forEach(function (entry) {
      var row = document.createElement("div");
      row.className = "brain-entry" + (entry.legal ? "" : " illegal") +
        (entry.out_of_domain ? " out-of-domain" : "");

      var tokenEl = document.createElement("span");
      tokenEl.className = "token";
      tokenEl.textContent = entry.token;
      row.appendChild(tokenEl);

      var trackEl = document.createElement("span");
      trackEl.className = "bar-track";
      var fillEl = document.createElement("span");
      fillEl.className = "bar-fill";
      fillEl.style.width = Math.max(0, Math.min(100, entry.prob * 100)) + "%";
      trackEl.appendChild(fillEl);
      row.appendChild(trackEl);

      var probEl = document.createElement("span");
      probEl.className = "prob";
      probEl.textContent = (Math.round(entry.prob * 1000) / 10) + "%";
      row.appendChild(probEl);

      if (entry.out_of_domain) {
        var tagEl = document.createElement("span");
        tagEl.className = "out-of-domain-tag";
        tagEl.textContent = "never seen in training";
        row.appendChild(tagEl);
      }

      container.appendChild(row);
    });
  }

  // ── Hand result ────────────────────────────────────────────────────────

  // The two cards of a seat, read from ITS CPN line (fixed grammar:
  // `… [HERO] <SB|BB> <c1> <c2> [PREFLOP] …`).
  function cardsFromCpnLine(line) {
    var tokens = (line || "").split(" ");
    var idx = tokens.indexOf("[HERO]");
    return idx >= 0 ? tokens.slice(idx + 2, idx + 4) : [];
  }

  function describeResult(result) {
    var nets = result.net_bb || [];
    var winner = nets[0] > 0 ? 0 : nets[1] > 0 ? 1 : -1;
    if (winner === -1) {
      return "Split — the pot is shared.";
    }
    var gain = fmtBB(nets[winner]) + " BB";
    if (lastState && lastState.spectator) {
      return "Seat " + winner + " wins " + gain + ".";
    }
    var heroSeat = lastState ? lastState.hero_seat : null;
    var opponentName = lastState && lastState.duel ? "The remote driver" : "PokerLM";
    return winner === heroSeat
      ? "You win " + gain + "."
      : opponentName + " wins " + gain + ".";
  }

  function renderHandResult(result) {
    var rowEl = document.getElementById("hand-result");
    var textEl = document.getElementById("hand-result-text");
    if (!rowEl || !textEl) {
      return;
    }
    textEl.textContent =
      describeResult(result) +
      " Session score: " + fmtBB(result.session_score_bb) + " BB.";

    // At the end of a played hand, we reveal the opposing seat — its cards
    // are in its CPN line below anyway: this is a lab instrument, not a
    // casino.
    var revealEl = document.getElementById("hand-result-reveal");
    if (revealEl) {
      clear(revealEl);
      if (lastState && !lastState.spectator && lastState.hero_seat !== null
          && lastState.hero_seat !== undefined && result.cpn_lines) {
        var oppLine = result.cpn_lines[1 - lastState.hero_seat];
        var oppCards = cardsFromCpnLine(oppLine);
        if (oppCards.length === 2) {
          var label = document.createElement("span");
          label.className = "reveal-label";
          label.textContent = "PokerLM had";
          revealEl.appendChild(label);
          oppCards.forEach(function (code) {
            revealEl.appendChild(renderCard(code));
          });
        }
      }
    }

    // The full CPN sequence of both seats — the pedagogical heart of this
    // end of hand: the game state was, all the way through, a sentence.
    var cpnEl = document.getElementById("hand-result-cpn");
    if (cpnEl) {
      clear(cpnEl);
      (result.cpn_lines || []).forEach(function (line) {
        var code = document.createElement("code");
        code.className = "hand-result-cpn-line";
        code.textContent = line;
        cpnEl.appendChild(code);
      });
    }

    rowEl.hidden = false;
  }

  // End of a duel hand (`pokerlm.table.protocol.SealedHandResult`):
  // only the CPN line and the HERO's cards travel this far — the
  // opponent's cards and line exist nowhere in `result`, even on a real
  // showdown. The reveal block must therefore NEVER stay an empty
  // placeholder: it says explicitly that these cards are sealed until the
  // end-of-game replay.
  function renderSealedHandResult(result) {
    var rowEl = document.getElementById("hand-result");
    var textEl = document.getElementById("hand-result-text");
    if (!rowEl || !textEl) {
      return;
    }
    textEl.textContent =
      describeResult(result) +
      " Session score: " + fmtBB(result.session_score_bb) + " BB.";

    var revealEl = document.getElementById("hand-result-reveal");
    if (revealEl) {
      clear(revealEl);
      var label = document.createElement("span");
      label.className = "reveal-label";
      label.textContent = result.went_to_showdown
        ? "Showdown — the remote driver's cards are sealed until the end-of-game replay."
        : "The remote driver's cards are sealed until the end-of-game replay.";
      revealEl.appendChild(label);
    }

    // Only the hero's CPN line is known here — never the opponent's
    // (see `SealedHandResult.hero_cpn_line`, singular).
    var cpnEl = document.getElementById("hand-result-cpn");
    if (cpnEl) {
      clear(cpnEl);
      if (result.hero_cpn_line) {
        var code = document.createElement("code");
        code.className = "hand-result-cpn-line";
        code.textContent = result.hero_cpn_line;
        cpnEl.appendChild(code);
      }
    }

    rowEl.hidden = false;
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
  // `renderCard`/`renderCards`, the JS mirror of `page.py::_render_cards`
  // (same conventions as the rest of the page, see the top of the file).
  function renderReplay(replay) {
    var panel = document.getElementById("replay-panel");
    var handsEl = document.getElementById("replay-hands");
    var scoreEl = document.getElementById("replay-final-score");
    if (!panel || !handsEl) {
      return;
    }
    clear(handsEl);
    (replay.hands || []).forEach(function (hand) {
      var row = document.createElement("div");
      row.className = "replay-hand";

      var title = document.createElement("h3");
      title.textContent = "Hand " + hand.hand_number;
      row.appendChild(title);

      var boardEl = document.createElement("div");
      boardEl.className = "cards replay-board";
      renderCards(boardEl, hand.board);
      row.appendChild(boardEl);

      (hand.cpn_lines || []).forEach(function (line, seat) {
        var seatRow = document.createElement("div");
        seatRow.className = "replay-seat-line";

        var label = document.createElement("span");
        label.className = "replay-seat-label";
        label.textContent = "Seat " + seat + " ";
        seatRow.appendChild(label);

        var cardsEl = document.createElement("span");
        cardsEl.className = "cards";
        renderCards(cardsEl, cardsFromCpnLine(line));
        seatRow.appendChild(cardsEl);

        var code = document.createElement("code");
        code.className = "replay-cpn-line";
        code.textContent = line;
        seatRow.appendChild(code);

        row.appendChild(seatRow);
      });

      var netEl = document.createElement("p");
      netEl.className = "replay-net";
      var nets = hand.net_bb || [];
      netEl.textContent =
        "Net — seat 0: " + fmtBB(nets[0]) + " BB · seat 1: " + fmtBB(nets[1]) + " BB" +
        (hand.went_to_showdown ? " (showdown)" : " (no showdown)");
      row.appendChild(netEl);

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
    var btn = document.getElementById("replay-button");
    if (btn) {
      btn.addEventListener("click", function () {
        fetchReplay();
      });
    }
  }

  // ── Event discriminant (never key sniffing) ────────────────────────────

  function routeEvent(data) {
    if (!data || typeof data.event !== "string") {
      return;
    }
    if (data.event === "table_state") {
      renderState(data);
    } else if (data.event === "brain_snapshot") {
      renderBrain(data);
    } else if (data.event === "hand_result") {
      renderHandResult(data);
    } else if (data.event === "sealed_hand_result") {
      renderSealedHandResult(data);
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
    if (window.__BOOTSTRAP__) {
      renderState(window.__BOOTSTRAP__);
    }
    connectEvents();
  }

  main();
})();
