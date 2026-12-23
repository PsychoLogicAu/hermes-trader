"""Account-mode pins for the equity source of truth."""

from hermes_trader.client import hl_client


def _fake_http_post(path, payload, timeout=5, **kw):
    kind = payload.get("type")
    if kind == "clearinghouseState":
        return {
            "marginSummary": {
                "accountValue": "32.0",
                "totalNtlPos": "173.0",
                "totalMarginUsed": "34.0",
            },
            "withdrawable": "0.0",
            "assetPositions": [
                {"position": {"coin": "XRP", "szi": "-114", "unrealizedPnl": "-2.0"}}
            ],
        }
    if kind == "spotClearinghouseState":
        return {
            "balances": [{"coin": "USDC", "total": "800.0", "hold": "34.0"}],
            # This field is present in unified/portfolio-margin spot responses.
            "tokenToAvailableAfterMaintenance": [[0, "765.0"]],
        }
    return None


def test_unified_spot_balance_is_equity_not_spot_plus_perp_pnl(monkeypatch):
    monkeypatch.setattr(hl_client, "_http_post", _fake_http_post)

    state = hl_client.fetch_account_state("0xUSER")

    # The perp response would make the old formula 800 - 2 + 0 = 798 and the
    # spot-cash + perp-accountValue formula 800 - 34 + 32 = 798. Neither is
    # valid for a unified account: the spot total is already the account
    # balance across spot and perps.
    assert state["equity"] == 800.0
    assert state["main_equity"] == 800.0
    assert state["total_usdc"] == 800.0
    assert state["available"] == 766.0


def test_standard_mode_without_unified_marker_keeps_separate_balances(monkeypatch):
    def fake_http_post(path, payload, timeout=5, **kw):
        if payload.get("type") == "clearinghouseState":
            return {
                "marginSummary": {
                    "accountValue": "1000.0",
                    "totalNtlPos": "500.0",
                    "totalMarginUsed": "100.0",
                },
                "assetPositions": [
                    {"position": {"coin": "BTC", "szi": "0.1", "unrealizedPnl": "5.0"}}
                ],
            }
        if payload.get("type") == "spotClearinghouseState":
            return {"balances": [{"coin": "USDC", "total": "10.0", "hold": "0.0"}]}
        return None

    monkeypatch.setattr(hl_client, "_http_post", fake_http_post)
    state = hl_client.fetch_account_state("0xUSER")

    # No tokenToAvailableAfterMaintenance marker: retain the manual/standard
    # separate-balance formula rather than silently changing that mode.
    assert state["equity"] == 1010.0
    assert state["main_equity"] == 1010.0
    assert state["available"] == 910.0
