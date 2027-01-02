import pytest
from attention_probe import histories, page_order


@pytest.mark.parametrize("n", [1, 16, 257, 272, 2049, 3969, 4097, 8193, 32768])
def test_mapping_covers_each_physical_page_once(n):
    offsets = page_order(n)
    assert sorted(offsets) == list(range((n + 15) // 16))
    if n > 16:
        assert offsets != sorted(offsets)


def test_actual_decode_histories_and_chunks():
    assert histories(1) == list(range(2049, 2080)) + list(range(3969, 4000))
    assert histories(128) == list(range(128, 3969, 128))
