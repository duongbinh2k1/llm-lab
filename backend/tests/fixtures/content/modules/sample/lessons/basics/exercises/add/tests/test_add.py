from add import add


def test_adds_small_numbers():
    assert add(2, 3) == 5, f"add(2, 3) should be 5, got {add(2, 3)}"


def test_adds_negative_numbers():
    assert add(-2, -3) == -5, f"add(-2, -3) should be -5, got {add(-2, -3)}"
