import json
import numpy as np
from cafemmf.synth import make_leaf, make_set
from cafemmf.pipeline import Pipeline
from cafemmf.severity import mask_descriptors
from cafemmf.scales import oirsa_level


def test_synthetic_ground_truth_is_consistent():
    rng = np.random.default_rng(3)
    for lvl in range(5):
        s = make_leaf(rng, lvl, "source")
        assert s.level == lvl == oirsa_level(s.pct)
        assert abs(mask_descriptors(s.labels)["pct"] - s.pct) < 1e-9


def test_rule_pipeline_on_source_domain():
    rng = np.random.default_rng(7)
    test = make_set(rng, 40, "source")
    p = Pipeline.build("HSV", "Regla")
    pred = [p.severity(s.image)[2] for s in test]
    acc = np.mean(np.array(pred) == np.array([s.level for s in test]))
    assert acc >= 0.8


def test_trainable_pipeline_and_record():
    rng = np.random.default_rng(11)
    train = make_set(rng, 40, "source") + make_set(rng, 20, "target")
    p = Pipeline.build("QDA", "LogReg").fit(train, rng)
    s = make_leaf(rng, 3, "target")
    out = p.diagnose(s.image, lat=-5.7, lon=-78.8, parcel_id="P-001")
    assert 0 <= out["level"] <= 4 and out["recommendation"]
    rec = json.loads(out["record"])
    assert rec["geometry"]["coordinates"] == [-78.8, -5.7]
    assert rec["properties"]["parcela"] == "P-001"


def test_domain_shift_degrades_fixed_thresholds():
    rng = np.random.default_rng(5)
    p = Pipeline.build("HSV", "Regla")
    err = {}
    for dom in ("source", "target"):
        data = make_set(rng, 30, dom)
        err[dom] = np.mean([abs(mask_descriptors(p.f1.predict(s.image))["pct"] - s.pct) for s in data])
    assert err["target"] > err["source"]
