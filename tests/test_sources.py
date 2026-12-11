from weldtwin import sources


def test_every_source_states_a_publisher_and_a_licence():
    assert sources.SOURCES
    for source in sources.SOURCES:
        assert source.publisher.strip()
        assert source.licence.strip()
        assert source.url.startswith("https://")


def test_splits_are_the_publishers_three():
    assert sources.SPLITS == ("train", "valid", "test")


def test_require_names_the_missing_file(tmp_path):
    missing = tmp_path / "nothing.csv"
    try:
        sources.require(missing)
    except FileNotFoundError as error:
        assert "nothing.csv" in str(error)
    else:
        raise AssertionError("require should refuse a missing path")
