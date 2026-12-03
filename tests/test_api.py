"""Happy path through the Brill API with the real weights (scripts/get_weights.sh first)."""
import os

import pytest

from creole.server import create_app

WEIGHTS = os.path.join(os.path.dirname(__file__), "..", "weights")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(WEIGHTS, "creole_bid_rl2_s4500.pt")),
                                reason="weights not downloaded")


@pytest.fixture(scope="module")
def client():
    return create_app(WEIGHTS).test_client()


def test_bid_every_family(client):
    for system in ("2/1", "SAYC", "VieNNa", "ep_acol", "ep_prec", "ep_wj", "gib_bbo", "21GF-GIB"):
        r = client.get(f"/apis/brill/bid?seat=N&dealer=N&vul=None&hand=AKQ2.KJ4.T98.762&ctx=&ourSystem={system}")
        assert r.status_code == 200, r.json
        assert r.json["bid"] and len(r.json["candidates"]) == 4


def test_lead_then_play_is_deterministic(client):
    q = "seat=E&dealer=N&vul=None&hand=JT9.A32.KQJ2.AK5&ctx=1N------"
    lead = client.get(f"/apis/brill/lead?{q}").json
    assert lead == client.get(f"/apis/brill/lead?{q}").json
    r = client.get("/apis/brill/play?seat=N&dealer=N&vul=None&hand=AKQ2.KJ4.T98.762&dummy=8765.Q98.A76.QJ8"
                   f"&ctx=1N------&played={lead['card']}")
    assert r.status_code == 200 and r.json["card"], r.json


def test_root_and_health(client):
    r = client.get("/apis/brill/")
    assert r.status_code == 200 and r.json["ok"] and r.json["version"] == "2.0.0"
    h = client.get("/health")
    assert h.status_code == 200 and h.json["ok"] and h.json["version"] == "2.0.0"


def test_bad_requests_are_400(client):
    base = "/apis/brill/bid?seat=N&dealer=N&vul=None&hand=AKQ2.KJ4.T98.762&ctx="
    assert client.get(base + "&ourSystem=NOPE").status_code == 400
    assert client.get(base + "&model=PidginV4").status_code == 400
    assert client.get(base.replace("seat=N", "seat=E")).status_code == 400
