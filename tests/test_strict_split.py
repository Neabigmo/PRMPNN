from prmpnn_benchmark.strict_split import (
    UnionFind,
    chain_aware_rna_signature,
    is_low_complexity_rna,
    allocate_components,
)


def test_union_find_keeps_all_linked_complexes_in_one_component():
    uf = UnionFind(["A", "B", "C"])
    uf.union("A", "B")
    uf.union("B", "C")
    assert uf.components() == [{"A", "B", "C"}]


def test_rna_signature_preserves_chain_boundaries():
    assert chain_aware_rna_signature(["AAAA", "AAAA"]) != chain_aware_rna_signature(["AAAAAAAA"])
    assert chain_aware_rna_signature(["AAAA", "AAAA"]) == chain_aware_rna_signature(["AAAA", "AAAA"])


def test_low_complexity_rna_is_not_a_standalone_cross_system_link():
    assert is_low_complexity_rna("AAAAAAAA")
    assert is_low_complexity_rna("UUUUUU")
    assert not is_low_complexity_rna("GACACCUGAUUC")


def test_allocator_makes_train_harder_without_splitting_components():
    components = [
        {"hard1", "hard2"}, {"medium"}, {"easy1"}, {"easy2"}, {"easy3"},
    ]
    difficulty = {"hard1": 10.0, "hard2": 9.0, "medium": 5.0,
                  "easy1": 1.0, "easy2": 1.0, "easy3": 1.0}
    split = allocate_components(components, difficulty, target_counts={"train": 3, "val": 1, "test": 2}, seed=7)
    assert set(split) == {"train", "val", "test"}
    assert set(split["train"]) == {"hard1", "hard2", "medium"}
    assert {"hard1", "hard2"}.issubset(set(split["train"]))
    train_mean = sum(difficulty[x] for x in split["train"]) / len(split["train"])
    holdout = split["val"] + split["test"]
    holdout_mean = sum(difficulty[x] for x in holdout) / len(holdout)
    assert train_mean > holdout_mean


def test_allocator_is_deterministic():
    components = [{"a"}, {"b"}, {"c"}]
    difficulty = {"a": 3.0, "b": 2.0, "c": 1.0}
    first = allocate_components(components, difficulty, {"train": 1, "val": 1, "test": 1}, seed=11)
    second = allocate_components(components, difficulty, {"train": 1, "val": 1, "test": 1}, seed=11)
    assert first == second
