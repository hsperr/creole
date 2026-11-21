# How Creole was trained

Creole grew out of [Pidgin](https://github.com/hsperr/pidgin). Pidgin learned one bidding system
(VieNNa) from self-play. Creole had to bid any system it is told, so it learned from other bots'
auctions first and from self-play second. This is a write-up, not a recipe: the trainers and the
generated data are not released (see [Reproducing it](#reproducing-it)).

## The pieces

| Piece | What | Size |
|---|---|---|
| Joint net | Causal transformer, 8 layers, width 512, 8 heads, over the board's events (calls, then cards). Our side's and the opponents' system are learned embeddings added to every step. A call head (38 calls) and a card head (a 2-layer attention encoder over the 52 cards). | 28.1M params, `creole_bid_rl2_s4500.pt` |
| Belief net | Gated MLP (8 SwiGLU blocks, width 1024). Input: the seat's view (hand, dummy, cards played, the auction as a grid), both systems, and a card-play-style token. Output: who holds each unseen card. | 52.4M params, `creole_belief_m2_s61962.pt` |
| Card play | PIMC: hidden hands drawn from the belief net, each layout solved double dummy (DDS), the card with the best mean tricks played. The joint net's card head picks among cards within 0.05 tricks of the best. | no weights |

Bidding is greedy: the call head's top call, no search.

## Deals

Every deal came from the public [Pgx double-dummy dataset](https://huggingface.co/datasets/sotetsuk/dds_dataset):
100M random deals with their double-dummy tables. No deal was hand-picked.

## Stage 1: one system, from self-play (Pidgin's lineage)

1. **Supervised start.** The joint net (then VieNNa-only) learned from 6.4M deals bid by Pidgin V3.1
   and played by Pidgin's card-play net: imitate both, 27k steps.
2. **Self-play RL.** Duplicate-IMP reward against copies of itself and a league of its past
   snapshots, a group baseline over the same deal, and a KL leash to a slowly moving anchor so the
   language could not drift into private codes. 82k steps. This net (call it s82000) beat its
   teachers by about +0.9 IMP/board and Brill by about +1.1.

## Stage 2: many systems, supervised (`bid1`)

The VieNNa net was widened to 33 systems plus "unknown" and trained for 37k steps (batch 256,
lr 1e-4) on a mix of full boards:

| Share | Data | Labels |
|---|---|---|
| 35% | Pidgin self-play in VieNNa, SAYC and 2/1 | VieNNa calls and all cards: distilled from s82000. SAYC and 2/1 calls: the BEN project's SAYC and 2/1 nets, run locally. |
| 20% | Data from BEN | the calls as bid |
| 25% | 18M auctions from 17 earlier bidders: EPBot with six convention cards, the BRL bidders, and Pidgin research nets | the calls as bid |
| 20% | 7.4M auctions EPBot bid with ten more convention cards (Robo, Shark, Q-Plus, Meadowlark, UCBC, Blue Chip, ...) | the calls as bid |

Cards on the bid-only data were played by Pidgin's card-play nets. EPBot is the rule-based engine
inside Bridge Bot Analyzer; it was run locally to bid the deals. After `bid1` the net matched about
94% of the labelled calls in SAYC and 2/1, and 84% in VieNNa (where its teacher is itself a policy,
not a rulebook).

## Stage 3: many systems, RL (`rl2`)

From `bid1`, self-play over all 33 systems (each side draws one: VieNNa 10%, SAYC and 2/1 5% each,
the other 30 shared evenly): 41% plain self-play, 59% against a league of its own snapshots weighted
toward the ones it beats least (PFSP). A KL leash to `bid1` kept each system's calls meaning what
they meant: tight (0.1) on the early, conventional calls, loose (0.01) deeper in the auction, where
good players add their own judgement anyway. Without the leash a system drifts toward whatever wins
in self-play, and the opponents it meets still bid the book.
It plateaued around step 3,000; the served net is step 4,500. The last snapshot (8,500) was no
better in 1,000-board matches against Pidgin V4.

An earlier RL run (`rl1`) with BEN's nets as opponents gained in SAYC and 2/1 but lost in VieNNa and was stopped.

## The belief net

1. Pidgin V4's belief net: trained on deals bid in VieNNa, SAYC and 2/1 and played by Pidgin, plus
   1.15M deals bid and played by WBridge5 (run locally).
2. Fine-tuned on the data from BEN above.
3. Widened to 33 systems (`m1`, 6 h on CPU), then retrained on one GPU (`m2`, 8 h, about 30M deals
   bid in all 33 systems and played with a mix of card-play styles). Validation loss was flat after
   about 60k steps; the served net is step 61,962.

## Card play at the table

For each card: the belief net gives owner probabilities for every unseen card from the seat's view.
Layouts are drawn card by card (respecting voids shown), importance-weighted toward the belief, with
256 draws at a time up to 4,096 until the effective sample size reaches 16, then resampled to 64.
The distinct layouts are solved double dummy, most frequent first; all of them in the evaluated runs.
Best mean tricks wins; ties within 0.05 tricks go to the joint net's card head.

Search in the card play is worth about +1 IMP/board over the raw policy, more than every card-play
training run combined.

## Results

See the [README](README.md#strength). In short: about even with Lia, Brill and BEN when both sides
play 2/1 or GIB/BBO (all intervals include zero), and slightly behind Pidgin V4, which bids its
one system. On Bridge-Master-style declarer puzzles Creole makes fewer contracts than Lia, Brill or
BEN; puzzle rankings and head-to-head rankings disagree, so we treat puzzles as diagnostics.

## What did not work

- **Search in the bidding.** Sampling the hidden hands and rolling out double dummy gains only with
  the true deal. Every information-safe sampler scored within noise of the plain policy: samples miss
  the range the auction implies.
- **Distilling PIMC into the net.** Students learned the search's cards on paper and lost IMPs
  (−0.65/board) or broke even. Distillation keeps about a sixth of the search's value and is worth
  nothing while the solver still runs at the table.
- **Double-dummy rewards for bidding.** A DD-scored bidding RL run gained +0.6 IMP in DD scoring and
  about nothing in real play.
- **Better belief loss ≠ more IMPs.** Three times a lower belief cross-entropy did not move match results.
- **Shaping rewards, dropout, PPO/GRPO, deeper nets, SWA.** All neutral or worse. Self-play has
  unlimited data, so the usual regularisers and sample reuse buy nothing.
- **αμ search** in card play: flat to slightly worse.
- **Imitating Lia's bids** directly: worse.

## How strength was measured

Paired duplicate IMPs per board on the same deals, with 95% confidence intervals, against frozen
opponents run locally through their seat APIs. Proxies (double-dummy par gaps, per-decision agreement,
belief loss, "best" checkpoints by validation loss) ranked models wrongly often enough that only
paired matches count.

## Reproducing it

What is public: the deals (Pgx), BEN's nets and data, EPBot, WBridge5, the BRL
bidders, Pidgin's code and nets, and this inference code with the weights.

What is not: the generated training sets (tens of millions of auctions produced by running the bots
above), the trainers (they live in a private research repo full of machine-specific paths), and the
league snapshots. Rebuilding Creole means regenerating the data by running those bots, then the
supervised and RL stages above; expect several GPU-days. The weights here are the reproducible
artefact: the server is deterministic for a given position.
