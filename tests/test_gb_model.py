import gbcommon
from wsreg.models import D_IN, H1, H2
from wsreg.models import gb


def test_legacy_gb_module_reexports_model_package():
    assert gbcommon.GNet is gb.GNet
    assert gbcommon.features is gb.features


def test_gb_features_and_network_output_shapes():
    f1, f2, e1, e2 = gb.features("gray")

    assert f1.shape == (H1 * D_IN, 16)
    assert f2.shape == (H2 * H1, 11)
    assert e1.shape == (H1, 6)
    assert e2.shape == (H2, 5)
    assert gb.GNet(f1.shape[1], 4)(f1[:3]).shape == (3,)
