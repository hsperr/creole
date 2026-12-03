# Creole

Creole is a contract-bridge bot. One neural network bids 33 bidding systems: you tell it which
system each side plays. It plays the cards by sampling the hidden hands from a second network and
solving them double dummy. Creole is the big brother of [Pidgin](https://github.com/hsperr/pidgin),
which learned a single system of its own from self-play.

- Bidding: a causal transformer (29M parameters) over the board's events, told our side's and the
  opponents' system. Greedy: no search during the auction.
- Card play: a belief net gives every hidden card's owner; PIMC draws layouts from it and solves
  them with DDS; the bidding net's card head breaks ties between equally good cards.
- Served through [Brill's Seat Robot API](https://brill.aalborgdata.dk/seat-api.html)
  (BEN-compatible), CPU only.

How it was trained, what data it saw, and what did not work: [TRAINING.md](TRAINING.md).

## Run it

```bash
docker run --rm -p 8080:8080 ghcr.io/hsperr/creole
```

Or from source (Python 3.10+):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
scripts/get_weights.sh            # weights/ from huggingface.co/hsperr/creole (321 MB)
gunicorn --threads 4 -b 0.0.0.0:8080 'creole.server:create_app()'
```

It needs about 0.7 GB of memory. On one CPU thread a call takes about 15 ms. Card play solves all 64
sampled layouts double dummy with no time limit (up to ~2 s a card on the opening tricks), scoring each
layout by expected duplicate contract score with temperature-softened beliefs (`T = 1.3`), a joint-net
opening-lead prior, and masked-argmax tiebreak within 15 points (+0.420 ± 0.242 IMP/board vs Creole V1
on 1,000 paired `2/1` boards).
`GET /apis/brill/` reports the version and checkpoint names.

## API

```bash
curl 'localhost:8080/apis/brill/'                       # systems, aliases, defaults
curl 'localhost:8080/apis/brill/bid?seat=N&dealer=N&vul=None&hand=AKQ2.KJ4.T98.762&ctx=&ourSystem=2/1&theirSystem=SAYC'
curl 'localhost:8080/apis/brill/lead?seat=E&dealer=N&vul=None&hand=JT9.A32.KQJ2.AK5&ctx=1N------&ourSystem=2/1&theirSystem=2/1'
curl 'localhost:8080/apis/brill/play?seat=S&dealer=N&vul=None&hand=...&dummy=...&ctx=1N------&played=DKD2'
```

- `hand`, `dummy`: `S.H.D.C`. `ctx`: the auction as two-character calls (`1S--2HDb`), or dash-separated.
- `played`: every card so far, two characters each. Declarer is asked for dummy's cards too.
- `ourSystem`, `theirSystem`: a registry name below, any case, or a seat-API alias
  (`21GF`, `21GF-GIB` = `2/1`; `WBRIDGE5:OWN` = `wb5`; `PIDGIN:OWN` = `VieNNa`). Default `2/1` for both.
  An unknown name is a 400, never a silent fallback.
- Answers: `{"bid": "1C", "candidates": [...]}` (policy probabilities) or
  `{"card": "DJ", "candidates": [...]}` (mean double-dummy tricks over the sampled layouts).
- Stateless and deterministic: the same position as the seat sees it gets the same answer.

## Systems

| Family | Systems (registry name) |
|---|---|
| 2/1 GF | `gib_bbo` (GIB / BBO), `2/1` (BEN 2/1), `ep_21gf`, `ep_gib`, `ep_gib-21gf`, `ep_ben-21gf`, `ep_lia-21gf`, `ep_qplus-21gf`, `ep_wbridge5-21gf`, `ep_brill` |
| SAYC | `SAYC`, `ep_sayc`, `ep_ben`, `ep_wb5`, `ep_robo-sayc`, `ep_shark-sayc`, `ep_bluechip-sayc`, `ep_meadowlark` |
| VieNNa | `VieNNa` (Pidgin's own system) |
| Acol | `ep_acol` |
| Polish Club | `ep_wj` |
| Precision | `ep_prec` |
| UCBC | `ep_ben-ucbc` |
| WBridge5 | `wb5` |

`ep_*` systems are EPBot convention cards: Creole learned them from auctions EPBot bid with those
cards. Nine more rows (`brl_fsp`, `brl_sl`, `D75`, `e2b`, `E46`, `E49B`, `E28`, `hi3_lo`, `hi52k`) are
research bidders from Pidgin's history; they work but are not tuned for play.

## Strength

Duplicate IMPs per board against other bots, ±95% confidence interval. Creole bids the system
named; the opponent bids its own. The last column is Pidgin V4 (VieNNa bidding, the same kind of
card play) on the same boards.

| Opponent | Creole's system | Boards | Creole | Pidgin V4 |
|---|---|---|---|---|
| Lia | 2/1 | 200 | −0.01 ± 0.88 | +1.12 ± 0.89 |
| Lia | VieNNa | 194 | +0.85 ± 0.99 | |
| Brill | GIB / BBO | 100 | +0.78 ± 1.26 | +1.23 |
| BEN | GIB / BBO | 100 | +0.32 ± 1.07 | +1.24 |
| Pidgin V4 | VieNNa | 400 | +0.34 ± 0.59 | |

Every Creole interval includes zero: read these as "about even with the strong open bots", not as a
ranking. Head to head against these bots Pidgin V4 scored higher; Creole's gain is breadth, not
peak strength in one system. On declarer-play puzzles Creole is weaker than Lia, Brill and BEN.

## Licence

Apache-2.0, code and weights. The weights were trained on auctions produced by other bridge programs
(see TRAINING.md); none of their code or data is included here.
