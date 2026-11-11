"""The contract a deal is played in, in the layout the play engine and the nets read."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from creole.bridge.calls import STRAIN_PERM, DOUBLE, PASS, REDOUBLE

BID_STRAIN_TO_TRUMP = STRAIN_PERM         # bids are C,D,H,S,NT; cards and DDS are S,H,D,C,NT
N_CALLS = 38


@dataclass
class Contracts:
    """One row per playable deal, in the file's order."""

    owner: torch.Tensor       # (n, 52) long, seat holding each card
    trump: torch.Tensor       # (n,) long, 0..3 suit or 4 notrump
    declarer: torch.Tensor    # (n,) long
    level: torch.Tensor       # (n,) long, 1..7
    doubled: torch.Tensor     # (n,) long, 0 none, 1 doubled, 2 redoubled
    vul_ns: torch.Tensor      # (n,) bool
    vul_ew: torch.Tensor      # (n,) bool
    call_bag: torch.Tensor    # (n, 4, 38) float, which calls each seat made
    calls: torch.Tensor       # (n, max) long, the auction in order, 38 = padding
    n_calls: torch.Tensor     # (n,) long, how many calls the auction really had
    dealer: torch.Tensor      # (n,) long, who called first
    dd_tricks: torch.Tensor   # (n,) long, double dummy tricks for this declarer and strain

    def __len__(self) -> int:
        return len(self.owner)

    def to(self, device) -> "Contracts":
        moved = {k: v.to(device) for k, v in self.__dict__.items()}
        return Contracts(**moved)

    def subset(self, index) -> "Contracts":
        return Contracts(**{k: v[index] for k, v in self.__dict__.items()})
