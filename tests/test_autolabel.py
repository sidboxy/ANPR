from anpr.data.autolabel import Tier, TierConfig, decide_labels, select_plate_owner
from anpr.geometry import Detection, FusedDetection

PLATE = (40, 70, 60, 80)


def fused(box, score=0.9, labels=("car", "car"), sources=("a", "b")):
    members = [Detection(box, score, lab, src) for lab, src in zip(labels, sources)]
    return FusedDetection(box=box, score=score, label=labels[0], members=members)


def test_accept_when_models_agree_and_plate_inside():
    d = decide_labels([PLATE], [fused((0, 0, 100, 100))], n_models=2)
    assert d.tier is Tier.ACCEPT
    assert d.owner is not None and d.reasons == []


def test_reject_when_nothing_detected():
    d = decide_labels([PLATE], [], n_models=2)
    assert d.tier is Tier.REJECT
    assert d.reasons == ["no_vehicle_detected"]


def test_low_score_boxes_are_dropped():
    d = decide_labels([PLATE], [fused((0, 0, 100, 100), score=0.1)], n_models=2)
    assert d.tier is Tier.REJECT


def test_review_when_plate_outside_vehicle():
    d = decide_labels([PLATE], [fused((200, 200, 300, 300))], n_models=2)
    assert d.tier is Tier.REVIEW
    assert "plate_not_inside_vehicle" in d.reasons


def test_review_on_single_model_owner_and_class_disagreement():
    single = fused((0, 0, 100, 100), score=0.45, labels=("car",), sources=("a",))
    d = decide_labels([PLATE], [single], n_models=2)
    assert {"owner_single_model", "owner_low_score"} <= set(d.reasons)

    mixed = fused((0, 0, 100, 100), labels=("car", "truck"))
    assert "owner_class_disagreement" in decide_labels([PLATE], [mixed], 2).reasons


def test_review_on_unconfirmed_background_vehicle():
    owner = fused((0, 0, 100, 100))
    extra = fused((300, 0, 400, 100), score=0.4, labels=("car",), sources=("a",))
    d = decide_labels([PLATE], [owner, extra], n_models=2, config=TierConfig())
    assert d.tier is Tier.REVIEW
    assert d.reasons == ["unconfirmed_extra_vehicle"]
    assert len(d.vehicles) == 2


def test_owner_prefers_smallest_containing_vehicle():
    bus = fused((0, 0, 500, 500), labels=("bus", "bus"))
    car = fused((20, 50, 120, 120))
    assert select_plate_owner(PLATE, [bus, car]) is car


def test_owner_requires_min_containment():
    half = fused((50, 0, 200, 200))  # covers half of the plate
    assert select_plate_owner(PLATE, [half], min_containment=0.8) is None
    assert select_plate_owner(PLATE, [half], min_containment=0.4) is half
