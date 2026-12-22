import base64

from callbacks import update_data_store


def transform(rows):
    payload = base64.b64encode(("a,b\n" + rows).encode()).decode()
    return update_data_store(
        [1, 1], [1, 1], ["a", "b"], ["Log10", "Log10"], ["a", "b"],
        "data:text/csv;base64," + payload, None,
    )


def test_log10_skips_invalid_rows_once():
    result = transform("0,0\n-1,10\n100,10\n1,-2\n")
    assert result[0]["data"] == [[2.0, 1.0]]
    assert "3 rows" in result[2]


def test_log10_clears_warning_on_valid_input():
    data, _, warning = transform("10,100\n")
    assert data["data"] == [[1.0, 2.0]]
    assert warning == ""
