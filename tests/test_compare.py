import pytest

from whos_that_dot import compare


def score(right):
    return {("game", player): player < right for player in range(5)}


def test_clear_win():
    gap = compare.lead(score(4), [score(1), score(2)])
    assert gap.points == gap.low == gap.high == 0.5
    assert compare.beats(gap, 0.2)


def test_tie():
    gap = compare.lead(score(2), [score(2)])
    assert gap.points == 0
    assert not compare.beats(gap, 0)


def test_luck():
    noise = compare.luck(score(0), score(2))
    assert noise == 0.4
    for right in (1, 2):
        gap = compare.lead(score(right), [score(0)])
        assert gap.low > 0
        assert not compare.beats(gap, noise)


def test_touches_zero():
    new = {(1, "a"): True, (2, "a"): False}
    gap = compare.lead(new, [dict.fromkeys(new, False)])
    assert (gap.points, gap.low, gap.high) == (0.5, 0, 1)
    assert not compare.beats(gap, 0)


def test_shared_only():
    new = {("a", 1): True, ("a", 2): False, ("b", 1): False}
    first = {("a", 1): True, ("b", 1): True}
    second = {("a", 1): False, ("a", 2): True}
    gap = compare.lead(new, [first, second])
    assert (gap.player_games, gap.games, gap.points) == (1, 1, 0.5)
    with pytest.raises(ValueError):
        compare.lead(new, [{("b", 2): True}])


def test_whole_games():
    # Game A gains one and loses one. Game B gains one.
    # AA, AB, BB give 0/4, 1/3, 2/2.
    new = {("A", 1): True, ("A", 2): False, ("B", 1): True}
    old = {("A", 1): False, ("A", 2): True, ("B", 1): False}
    gap = compare.lead(new, [old])
    assert (gap.player_games, gap.games) == (3, 2)
    assert (gap.points, gap.low, gap.high) == (1 / 3, 0, 1)


def test_repeatable():
    new = {(game, 1): game < 3 for game in range(8)}
    old = dict.fromkeys(new, False)
    # Wins in eight draws have a binomial distribution with p = 3/8.
    # P(0) = (5/8)^8 < .025, P(6 or more) > .025, P(7 or more) < .025.
    for _ in range(3):
        gap = compare.lead(new, [old])
        assert (gap.points, gap.low, gap.high) == (3 / 8, 1 / 8, 6 / 8)


def test_order():
    results = {"base": score(0), "other": score(2), "a": score(3), "b": score(4)}
    bases = ["base", "other"]
    # Base average is 1/5. A's lead equals luck, B's exceeds it.
    order = ["missing", "a", "b"]
    assert compare.pick(results, order[:2], bases)[0] == "base"
    assert compare.pick(results, order, bases)[0] == "b"

    results["other"] = score(1)
    # Both beat the bases, but their difference equals luck.
    assert compare.pick(results, order, bases)[0] == "a"
    assert compare.pick(results, ["b", "a"], bases)[0] == "b"
    results["c"] = score(5)
    assert compare.pick(results, [*order, "c"], bases)[0] == "c"


def test_steps_name_the_pair_that_decided():
    results = {"base": score(0), "other": score(1), "a": score(3), "b": score(4)}
    best, steps = compare.pick(results, ["a", "b"], ["base", "other"])
    assert best == "a"
    assert [(s.name, s.against, s.beats) for s in steps] == [
        ("a", "base", True),
        ("b", "a", False),
    ]
    # B leads the base average by 7 of 10, but A by only 1 of 5.
    assert steps[1].gap.points == pytest.approx(0.2)
