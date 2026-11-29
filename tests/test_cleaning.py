import pandas as pd
from src.cleaning import drop_id, remove_duplicates, split_data

def make_small_df():
    """A tiny table with one duplicate row and an id column."""
    return pd.DataFrame({
        "alcohol": [9.5, 9.5, 12.0, 10.1],
        "quality": [5, 5, 7, 6],
        "id": [1, 2, 3, 4],
    })
def test_drop_id_removes_id_column():
    df = drop_id(make_small_df())
    assert "id" not in df.columns
def test_remove_duplicates_keeps_one_copy():
    df = remove_duplicates(drop_id(make_small_df()))
    assert len(df) == 3
def make_split_df():
    """20 fake wines: 10 of quality 5 and 10 of quality 6."""
    return pd.DataFrame({
        "alcohol": list(range(20)),
        "quality": [5] * 10 + [6] * 10,
    })
def test_split_keeps_all_rows():
    df = make_split_df()
    train, test = split_data(df)
    assert len(train) + len(test) == len(df)
def test_split_is_stratified():
    df = make_split_df()
    train, test = split_data(df)
    assert set(test["quality"]) == set(df["quality"])
def test_split_is_reproducible():
    df = make_split_df()
    train1, _ = split_data(df)
    train2, _ = split_data(df)
    assert train1.equals(train2)
    




