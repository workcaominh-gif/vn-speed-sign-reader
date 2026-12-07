"""Speed-sign reading: label mapping and the temporal confirmation rule (pure logic, no model, no network)."""

from __future__ import annotations

from edge.alerts import SpeedSignEvent
from edge.signs.labels import CLASSES, END, LIMITS, OTHER, class_index, limit_of, vn_reader_class
from edge.signs.temporal import LimitConfig, LimitTracker

FPS = 5


def run(frames, speed=None, cfg=None):
    tr = LimitTracker(cfg)
    return [tr.update(i / FPS, reads, speed) for i, reads in enumerate(frames)]


def test_labels():
    assert CLASSES[OTHER] == "other" and CLASSES[END] == "end"
    assert len(CLASSES) == len(LIMITS) + 2
    assert limit_of("80") == 80 and limit_of("end") is None and limit_of("other") is None
    assert vn_reader_class(2) == "40" and vn_reader_class(78) == "end" and vn_reader_class(0) == "other"
    assert class_index("120") == CLASSES.index("120")


def test_single_read_is_not_announced():
    ds = run([[("60", 0.99)]] + [[]] * 20)
    assert all(d.announced is None for d in ds) and ds[-1].in_force is None


def test_three_consistent_reads_announce_once():
    ds = run([[("60", 0.9)]] * 6 + [[]] * 10)
    ann = [d for d in ds if d.announced]
    assert len(ann) == 1 and ann[0].announced == 60 and ann[0].t == 2 / FPS
    assert ds[-1].in_force == 60
    assert isinstance(ds[-1].event, SpeedSignEvent) and ds[-1].event.limit_kmh == 60


def test_disagreeing_reads_need_a_majority():
    # 60, 80, 60, 80, 60, 80: never two thirds for one value
    ds = run([[("60", 0.9)], [("80", 0.9)]] * 3)
    assert all(d.announced is None for d in ds)
    # one misread among many agrees: still confirmed
    ds = run([[("60", 0.9)], [("60", 0.9)], [("80", 0.9)], [("60", 0.9)], [("60", 0.9)]])
    assert [d.announced for d in ds if d.announced] == [60]


def test_low_confidence_and_other_are_ignored():
    assert all(d.announced is None for d in run([[("60", 0.4)]] * 10))
    assert all(d.in_force is None for d in run([[("other", 0.99)]] * 10))


def test_reads_outside_the_window_do_not_add_up():
    frames = []
    for _ in range(4):
        frames += [[("50", 0.9)]] + [[]] * 15  # one read every 3.2 s
    assert all(d.announced is None for d in run(frames))


def test_new_limit_replaces_and_end_clears():
    frames = [[("60", 0.9)]] * 4 + [[]] * 20 + [[("80", 0.9)]] * 4 + [[]] * 20 + [[("end", 0.9)]] * 4
    ds = run(frames)
    assert [d.announced for d in ds if d.announced] == [60, 80]
    assert any(d.ended for d in ds) and ds[-1].in_force is None and ds[-1].event is None


def test_same_limit_again_is_not_reannounced_and_hold_expires():
    frames = [[("60", 0.9)]] * 4 + [[]] * 30 + [[("60", 0.9)]] * 4
    ds = run(frames)
    assert [d.announced for d in ds if d.announced] == [60]
    ds = run([[("60", 0.9)]] * 4 + [[]] * 20, cfg=LimitConfig(hold_s=2.0))
    assert ds[-1].in_force is None


def test_prohibition_classes_are_separate_from_the_speed_reader():
    from edge.signs.labels import PREPARED_CLASSES, PROHIBITION_CLASSES

    assert len(CLASSES) == 14  # the speed reader is unchanged
    assert PROHIBITION_CLASSES == ("other", "no_stop_no_park", "no_park", "no_park_odd", "no_park_even")
    assert PREPARED_CLASSES[:14] == CLASSES and PREPARED_CLASSES[14:] == PROHIBITION_CLASSES[1:]
    assert [vn_reader_class(i) for i in (23, 24, 66, 67)] == list(PROHIBITION_CLASSES[1:])
