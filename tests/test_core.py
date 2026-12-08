import numpy as np

from spc_agent import data, evaluate, prompts, rules


def test_generate_is_balanced_and_deterministic():
    a = data.generate(70, seed=1)
    b = data.generate(70, seed=1)
    assert [s.series for s in a] == [s.series for s in b]
    counts = {lab: sum(s.label == lab for s in a) for lab in data.LABELS}
    assert set(counts.values()) == {10}


def test_phase1_is_never_faulted():
    for s in data.generate(140, seed=2):
        assert s.onset is None or s.onset >= data.ONSET_MIN >= data.PHASE1


def test_rules_quiet_on_clean_data():
    rng = np.random.default_rng(0)
    clean = (50 + rng.standard_normal(data.LENGTH)).tolist()
    assert not [v for v in rules.nelson_rules(clean) if v["rule"] in (1, 2)]


def test_rules_catch_big_shift():
    x = np.r_[np.zeros(30), np.full(30, 4.0)] + 0.1 * np.random.default_rng(0).standard_normal(60)
    assert rules.rules_classify((100 + x).tolist()) != "normal"


def test_eval_perfect_and_missing():
    gold = data.generate(14, seed=3)
    perfect = {s.id: {"id": s.id, "pred": s.label, "onset": s.onset} for s in gold}
    r = evaluate.evaluate(gold, perfect)
    assert r["accuracy"] == 1.0 and r.get("onset_mae", 0) == 0
    del perfect[gold[0].id]
    r = evaluate.evaluate(gold, perfect)
    assert r["missing_or_invalid"] == 1 and r["accuracy"] < 1.0


def test_parse_answer():
    assert prompts.parse_answer('{"label": "trend", "onset": 31}') == {"pred": "trend", "onset": 31}
    assert prompts.parse_answer("I think it's a cycle")["pred"] == "cycle"
    assert prompts.parse_answer("no idea")["pred"] is None
