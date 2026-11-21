"""Creole behind Brill's Seat Robot API (https://brill.aalborgdata.dk/seat-api.html), BEN-compatible.

    GET /apis/brill/        what this server plays: systems, defaults, endpoints
    GET /apis/brill/bid     ?seat=S&dealer=N&vul=None&hand=AKQ2.J54.T98.762&ctx=1S--&ourSystem=2/1&theirSystem=SAYC
    GET /apis/brill/lead    the same, for the opening lead
    GET /apis/brill/play    the same plus played=SAH2... and dummy=...

Stateless: each request carries the whole position and is answered from it alone.

Card play needs all 52 owners for the play engine's bookkeeping, but a seat only knows its own hand,
dummy and the cards played. Who played each card comes from the trick rules; the unseen cards are
dealt at random (seeded by the request, respecting suits a seat showed out of). The belief net and
PIMC read only what the seat can see, so the filler never changes the card.
"""
from __future__ import annotations

import hashlib
import os
import threading

import numpy as np
import torch
from flask import Flask, jsonify, request

from creole import __version__ as VERSION, model, pimc
from creole.bridge.auction import AuctionState
from creole.bridge.calls import DOUBLE, PASS, REDOUBLE, STRAIN_PERM
from creole.bridge.play import PlayBatch
from creole.contracts import N_CALLS, Contracts
from creole.deck import RANKS, SUITS, card_name, trick_best

SEATS = "NESW"
STRAINS = "CDHSN"                # bid index = (level - 1) * 5 + strain (cards are S H D C)
BID_FILE, BELIEF_FILE = "creole_bid_rl2_s4500.pt", "creole_belief_m2_s61962.pt"
CHECKPOINTS = {"bid": BID_FILE.removesuffix(".pt"), "belief": BELIEF_FILE.removesuffix(".pt")}

# Seat API names (seat-api.html §3) on top of the registry names, any case.
ALIASES = {"21GF-GIB": "2/1", "21GF": "2/1", "WBRIDGE5:OWN": "wb5", "PIDGIN:VIENNA": "VieNNa", "PIDGIN:OWN": "VieNNa"}
SYSTEMS = {**{n.upper(): i for n, i in model.ID.items()}, **{k: model.ID[v] for k, v in ALIASES.items()}}
CARDINGS = [*SYSTEMS, "UDCA", "STANDARD"]
DEFAULTS = {"ourSystem": "2/1", "theirSystem": "2/1"}


class ApiError(ValueError):
    """A malformed request: HTTP 400 with {"error": ...}, never a guessed call."""


# ------------------------------------------------------------------ the bot

class Creole:
    """Both nets, loaded once."""

    def __init__(self, weights_dir: str):
        self.bid = model.CreoleBidBot(os.path.join(weights_dir, BID_FILE))
        self.play = model.CreolePlayBot(os.path.join(weights_dir, BELIEF_FILE), self.bid)

    def call(self, hand: list[int], calls: list[int], dealer: int, vul: tuple[bool, bool],
             systems: tuple[int, int]) -> tuple[int, list[tuple[int, float]]]:
        st = check_auction(calls, dealer)
        if st.ended:
            raise ApiError("the auction is already over")
        legal = st.legal_mask()[:N_CALLS].tolist()
        bits = torch.zeros(1, 52)
        bits[0, hand] = 1.0
        with pimc.systems(systems):
            d = self.bid.decide(bits, list(calls), dealer, vul, legal)
        p = d["policy"]
        order = sorted((c for c in range(N_CALLS) if legal[c]), key=lambda c: -p[c])
        return d["pick"], [(c, float(p[c])) for c in order[:4]]

    def card(self, *, seat: int, hand: list[int], dummy: list[int] | None, played: list[int],
             calls: list[int], dealer: int, vul: tuple[bool, bool], systems: tuple[int, int]):
        """(card, [(card, mean DD tricks), ...]) for the card this seat owes (dummy's when declarer asks)."""
        check_auction(calls, dealer)
        contract = contract_from_calls(calls, dealer)
        if contract is None:
            raise ApiError("the auction was passed out: there is no play")
        declarer = contract["declarer"]
        dummy_seat = (declarer + 2) % 4
        if len(set(played)) != len(played):
            raise ApiError("'played' repeats a card")
        if len(played) >= 52:
            raise ApiError("all 52 cards are already played")
        seats, turn = trick_seats(played, (declarer + 1) % 4, contract["trump"])
        if turn != seat and not (seat == declarer and turn == dummy_seat):
            raise ApiError(f"it is {SEATS[turn]}'s card, not {SEATS[seat]}'s "
                           f"(declarer {SEATS[declarer]}, {len(played)} cards played)")
        if seat == dummy_seat:
            raise ApiError("dummy is never asked: declarer plays dummy's cards")
        if played and dummy is None:
            raise ApiError("'dummy' is required once the opening lead is made")

        known = {c: seat for c in hand}
        if dummy is not None and played:
            for c in dummy:
                if c in known:
                    raise ApiError("'hand' and 'dummy' share a card")
                known[c] = dummy_seat
        voids: dict[int, set] = {}
        for i, (card, who) in enumerate(zip(played, seats)):
            if card in known and known[card] != who:
                raise ApiError(f"{card_name(card)} was played by {SEATS[who]} but belongs to {SEATS[known[card]]}")
            known[card] = who
            start = i - i % 4
            if i % 4 and card // 13 != played[start] // 13:
                voids.setdefault(who, set()).add(played[start] // 13)
        count = {s: sum(1 for w in known.values() if w == s) for s in range(4)}
        if any(k > 13 for k in count.values()):
            raise ApiError("a seat holds more than 13 cards")
        need = {s: 13 - count[s] for s in range(4) if count[s] < 13}
        # The seed is the position as this seat sees it, seats counted from this seat: the same
        # position gets the same card, and so does the whole deal turned round the table.
        view = (sorted(hand), sorted(dummy) if dummy is not None and played else [], played, calls,
                (dealer - seat) % 4, (vul[seat % 2], vul[1 - seat % 2]))
        seed = int(hashlib.sha256(repr(view).encode()).hexdigest()[:8], 16)
        owners = fill_owners(known, need, voids, seed)

        c = contracts_of(owners, calls, dealer, contract, vul)
        batch = PlayBatch(c.owner.clone(), c.trump, c.declarer)
        for card in played:
            batch.play(torch.tensor([card]))
        if int(batch.to_play()[0]) != turn:
            raise ApiError("internal: play engine disagrees about whose turn it is")
        with pimc.systems(systems):
            return self.play.choose_card(c, batch, None, seed)


# ------------------------------------------------------------------ positions

def check_auction(calls: list[int], dealer: int = 0) -> AuctionState:
    for i, c in enumerate(calls):
        st = AuctionState.from_calls(calls[:i], dealer=dealer)
        if st.ended or not st.legal_mask()[c]:
            raise ApiError(f"call {i + 1} ({bid_token(c)}) is not legal in this auction")
    return AuctionState.from_calls(calls, dealer=dealer)


def contract_from_calls(calls: list[int], dealer: int) -> dict | None:
    """trump (card order S H D C, 4 = NT), declarer, level, doubled; None if passed out."""
    bids = [(i, c) for i, c in enumerate(calls) if 0 <= c < PASS]
    if not bids:
        return None
    last_i, last = bids[-1]
    strain = last % 5
    side = (dealer + last_i) % 4 % 2
    first = next(i for i, c in bids if c % 5 == strain and (dealer + i) % 4 % 2 == side)
    tail = calls[last_i + 1:]
    return {"trump": STRAIN_PERM[strain], "declarer": (dealer + first) % 4, "level": last // 5 + 1,
            "doubled": 2 if REDOUBLE in tail else (1 if DOUBLE in tail else 0)}


def contracts_of(owners: np.ndarray, calls: list[int], dealer: int, contract: dict,
                 vul: tuple[bool, bool]) -> Contracts:
    seqs = np.full((1, len(calls)), N_CALLS, dtype=np.int64)
    seqs[0] = calls
    bag = np.zeros((1, 4, N_CALLS), dtype=np.float32)
    for i, c in enumerate(calls):
        bag[0, (dealer + i) % 4, c] = 1.0
    t = lambda v: torch.tensor([v])
    return Contracts(owner=torch.from_numpy(owners)[None], trump=t(contract["trump"]),
                     declarer=t(contract["declarer"]), level=t(contract["level"]), doubled=t(contract["doubled"]),
                     vul_ns=t(vul[0]), vul_ew=t(vul[1]), call_bag=torch.from_numpy(bag),
                     calls=torch.from_numpy(seqs), n_calls=t(len(calls)), dealer=t(dealer), dd_tricks=t(-1))


def trick_seats(played: list[int], leader: int, trump: int) -> tuple[list[int], int]:
    """Seat that played each card (from the trick rules), and the seat on turn now."""
    seats, turn = [], leader
    for i, card in enumerate(played):
        seats.append(turn)
        turn = (turn + 1 + trick_best(played[i - 3:i + 1], trump)) % 4 if i % 4 == 3 else (turn + 1) % 4
    return seats, turn


def fill_owners(known: dict[int, int], need: dict[int, int], voids: dict[int, set], seed: int) -> np.ndarray:
    """52 owners: `known` card->seat, the rest dealt to the hidden seats (`need` counts), avoiding
    suits a seat showed out of. Only the play engine's bookkeeping reads these."""
    free = [c for c in range(52) if c not in known]
    rng = np.random.default_rng(seed)
    for attempt in range(200):
        owners = np.full(52, -1, dtype=np.int64)
        for c, s in known.items():
            owners[c] = s
        left = dict(need)
        ok = True
        for card in sorted(rng.permutation(free).tolist(), key=lambda c: -sum(c // 13 in voids.get(s, ()) for s in left)):
            options = [s for s, k in left.items() if k and (attempt >= 100 or card // 13 not in voids.get(s, ()))]
            if not options:
                ok = False
                break
            s = options[int(rng.integers(len(options)))]
            owners[card] = s
            left[s] -= 1
        if ok:
            return owners
    raise ApiError("could not place the unseen cards consistently with the play so far")


# ------------------------------------------------------------------ parsing

def parse_hand(text: str, name: str = "hand") -> list[int]:
    """``AKQ2.J54.T98.762`` (S.H.D.C; ``_`` accepted for ``.``) -> 13 card indices."""
    parts = (text or "").replace("_", ".").upper().split(".")
    if len(parts) != 4:
        raise ApiError(f"'{name}' must be four suits S.H.D.C separated by '.', got {text!r}")
    cards = []
    for s, run in enumerate(parts):
        for ch in run.replace("10", "T"):
            if ch not in RANKS:
                raise ApiError(f"'{name}' has an unknown rank {ch!r}")
            cards.append(s * 13 + RANKS.index(ch))
    if len(cards) != 13 or len(set(cards)) != 13:
        raise ApiError(f"'{name}' must hold 13 different cards, got {len(set(cards))}")
    return cards


def parse_card(token: str) -> int:
    t = token.upper()
    if len(t) != 2 or t[0] not in SUITS or t[1] not in RANKS:
        raise ApiError(f"bad card {token!r}: want suit S/H/D/C then rank AKQJT98765432")
    return SUITS.index(t[0]) * 13 + RANKS.index(t[1])


def parse_call(token: str) -> int:
    t = token.strip().upper()
    if t in ("--", "P", "PASS"):
        return PASS
    if t in ("DB", "X", "D", "DBL", "DOUBLE"):
        return DOUBLE
    if t in ("RD", "XX", "R", "RDBL", "REDOUBLE"):
        return REDOUBLE
    if t.endswith("NT"):
        t = t[:-1]
    if len(t) == 2 and t[0] in "1234567" and t[1] in STRAINS:
        return (int(t[0]) - 1) * 5 + STRAINS.index(t[1])
    raise ApiError(f"bad call {token!r}")


def parse_calls(ctx: str) -> list[int]:
    """Brill ``ctx``: two-character tokens with no separator (``1S--2H``), or dash-separated (``1S-P-2H``)."""
    ctx = (ctx or "").strip()
    if len(ctx) % 2 == 0:
        try:
            return [parse_call(ctx[i:i + 2]) for i in range(0, len(ctx), 2)]
        except ApiError:
            pass
    return [parse_call(t) for t in ctx.split("-") if t]


def parse_seat(text: str, name: str) -> int:
    t = (text or "").strip().upper()[:1]
    if not t or t not in SEATS:
        raise ApiError(f"'{name}' must be N, E, S or W")
    return SEATS.index(t)


def parse_vul(text: str) -> tuple[bool, bool]:
    table = {"": (False, False), "NONE": (False, False), "-": (False, False), "O": (False, False),
             "NS": (True, False), "N": (True, False), "EW": (False, True), "E": (False, True),
             "ALL": (True, True), "BOTH": (True, True), "B": (True, True)}
    t = (text or "").strip().upper()
    if t not in table:
        raise ApiError(f"bad vulnerability {text!r}: want None, NS, EW or All")
    return table[t]


def parse_systems(a) -> tuple[int, int]:
    """(our, their) system ids from ourSystem / theirSystem. An unknown name is an error, never a fallback."""
    for key, known in (("ourSystem", SYSTEMS), ("theirSystem", SYSTEMS),
                       ("ourCarding", CARDINGS), ("theirCarding", CARDINGS)):
        name = a.get(key)
        if name and name.upper() not in known:
            raise ApiError(f"unsupported {key} {name!r}; GET /apis/brill/ lists the systems")
    return (SYSTEMS[(a.get("ourSystem") or DEFAULTS["ourSystem"]).upper()],
            SYSTEMS[(a.get("theirSystem") or DEFAULTS["theirSystem"]).upper()])


def bid_token(call: int) -> str:
    return {PASS: "--", DOUBLE: "Db", REDOUBLE: "Rd"}.get(call) or f"{call // 5 + 1}{STRAINS[call % 5]}"


def parse_common(a):
    seat = parse_seat(a.get("seat", ""), "seat")
    dealer = parse_seat(a.get("dealer", ""), "dealer")
    for key in ("hand", "ctx"):
        if key not in a:
            raise ApiError(f"Missing '{key}' parameter")
    model_id = a.get("model") or a.get("model_id")
    if model_id and model_id.lower() != "creole":
        raise ApiError(f"unknown model {model_id!r}; this server plays Creole only")
    return seat, dealer, parse_hand(a["hand"]), parse_vul(a.get("vul", "")), parse_calls(a["ctx"]), parse_systems(a)


# ------------------------------------------------------------------ app

def create_app(weights_dir: str | None = None) -> Flask:
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
    app = Flask(__name__)
    wdir = weights_dir or os.environ.get("CREOLE_WEIGHTS", "weights")
    bot: dict[str, Creole] = {}
    lock = threading.Lock()

    def creole() -> Creole:
        with lock:
            if "c" not in bot:
                bot["c"] = Creole(wdir)
            return bot["c"]

    if os.environ.get("CREOLE_EAGER", "1") == "1":
        creole()

    def error(message: str):
        return jsonify(error=message), 400

    @app.after_request
    def cors(resp):
        if request.path.startswith("/apis/brill"):
            resp.headers["Access-Control-Allow-Origin"] = "*"
        return resp

    @app.get("/")
    @app.get("/apis/brill")
    @app.get("/apis/brill/")
    def root():
        return jsonify(ok=True, api="Brill Seat Robot API (BEN-compatible)", models=["Creole"],
                       default_model="Creole", version=VERSION, checkpoints=CHECKPOINTS,
                       pimc_budget_s=str(pimc.BUDGET_S), endpoints=["/apis/brill/bid", "/apis/brill/lead", "/apis/brill/play"],
                       systems=model.SYSTEM_IDS, aliases=ALIASES, families=model.catalog(),
                       cardings=["UDCA", "STANDARD"], defaults=DEFAULTS)

    @app.get("/health")
    def health():
        return jsonify(ok=True, version=VERSION, checkpoints=CHECKPOINTS)

    @app.get("/apis/brill/bid")
    def bid():
        try:
            seat, dealer, hand, vul, calls, systems = parse_common(request.args)
            if (dealer + len(calls)) % 4 != seat:
                raise ApiError(f"seat {SEATS[seat]} disagrees with dealer + ctx "
                               f"({SEATS[(dealer + len(calls)) % 4]} is to call)")
            call, top = creole().call(hand, calls, dealer, vul, systems)
        except ApiError as exc:
            return error(str(exc))
        return jsonify(bid=bid_token(call), alert=False, explanation="", model="Creole",
                       candidates=[{"bid": bid_token(c), "score": round(p, 4)} for c, p in top])

    def card(lead: bool):
        a = request.args
        try:
            seat, dealer, hand, vul, calls, systems = parse_common(a)
            text = "" if lead else a.get("played", "")
            if lead and a.get("played"):
                raise ApiError("/lead is for the opening lead; use /play once a card is down")
            if len(text) % 2:
                raise ApiError("'played' must be two-character cards (SA, H7, ...)")
            played = [parse_card(text[i:i + 2]) for i in range(0, len(text), 2)]
            if not lead and not played:
                raise ApiError("/play needs 'played'; the opening lead is /lead")
            dummy = parse_hand(a["dummy"], "dummy") if a.get("dummy") else None
            c, top = creole().card(seat=seat, hand=hand, dummy=dummy, played=played, calls=calls,
                                   dealer=dealer, vul=vul, systems=systems)
        except ApiError as exc:
            return error(str(exc))
        return jsonify(card=card_name(c), model="Creole",
                       candidates=[{"card": card_name(x), "score": round(v, 4)} for x, v in top])

    @app.get("/apis/brill/lead")
    def lead():
        return card(lead=True)

    @app.get("/apis/brill/play")
    def play():
        return card(lead=False)

    return app
