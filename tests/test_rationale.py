from visx.rationale import features


def test_reads_what_a_rationale_refers_to():
    f = features("Experiment 3 reached 70.24% versus 68.88%, and the curve is still rising. "
                 "Holding everything else fixed, I lower the weight decay to 0.01.")
    assert f["EXP_INDEX_REF"] and f["EXACT_NUM"] and f["DELTA_PAIR"] and f["CURVE_SHAPE"] and f["ONE_FACTOR"]
    assert not f["APPROX_NUM"]


def test_proposed_values_are_not_observations():
    f = features("Next I try a learning rate of 0.0005 with weight decay 0.05.")
    assert not f["EXACT_NUM"] and not f["APPROX_NUM"]


def test_hedged_numbers_are_approximate():
    assert features("Validation accuracy reached about 70.1%.")["APPROX_NUM"]
