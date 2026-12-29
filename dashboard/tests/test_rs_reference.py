import json

import pytest

import rs_snapshot
from dashboard.services.rs_reference import build_reference


@pytest.fixture
def publication(monkeypatch):
    sha = "a" * 40
    manifest = dict(schema_version=1, market_session="2026-12-28", generated_at="2026-12-29T04:23:06Z",
                    stock_count=1, industry_count=1, extra="excluded")
    sources = {
        "rs_meta.json": json.dumps(manifest),
        "rs_stocks.csv": ('Ticker,Industry,Percentile,1M_RS_Percentile,3M_RS_Percentile,6M_RS_Percentile,Other\n'
                          'ABC,"Oil, Gas",91,84,,35,excluded\n'),
        "rs_industries.csv": 'Industry,Percentile,Tickers,Other\n"Oil, Gas",95,"ABC,DEF",excluded\n',
    }

    def read(ref, name):
        assert ref == sha
        return sources[name]

    monkeypatch.setattr(rs_snapshot, "resolve_rs_commit", lambda: sha)
    monkeypatch.setattr(rs_snapshot, "read_rs_file", read)
    return sources


def test_rs_public_projection_is_pinned_and_allowlisted(publication):
    reference = build_reference()
    assert "excluded" not in json.dumps(reference)
    assert reference["meta"]["market_session"] == "2026-12-28"
    assert reference["stocks"] == [["ABC", 91, 84, None, 35, "Oil, Gas"]]
    assert reference["industries"] == [["Oil, Gas", 95, ["ABC", "DEF"]]]


def test_industry_outage_does_not_discard_stock_ratings(publication):
    del publication["rs_industries.csv"]
    reference = build_reference()
    assert reference["stocks"][0][1] == 91
    assert reference["industries"] is None


@pytest.mark.parametrize("key,value", [("stock_count", 2), ("market_session", "2026-12-29"),
                                       ("generated_at", "bad"), ("schema_version", 2)])
def test_untrusted_manifest_never_published(publication, key, value):
    publication["rs_meta.json"] = json.dumps({**json.loads(publication["rs_meta.json"]), key: value})
    assert build_reference() == {"available": False}


def test_offline_build_does_not_emit_error_details(monkeypatch):
    def offline():
        raise OSError("upstream error")
    monkeypatch.setattr(rs_snapshot, "resolve_rs_commit", offline)
    assert build_reference() == {"available": False}
