from training.selector import passes_validation, TASK_SIDES


def rows():
    """Synthetic validation rows covering exactly the twelve protocol conditions,
    derived from the task specifications rather than invented names."""
    from evaluation.evaluate_prmpnn import task_specs
    result = {}
    for scope, task_name, policy, _seed in task_specs():
        for side in TASK_SIDES[task_name]:
            result[f"{scope}|{task_name}|{policy}/{side}"] = {
                "delta_pp": 2.0, "ci95_pp": [0.1, 4.0], "repairs": 20, "regressions": 5,
            }
    assert len(result) == 12
    return result


def test_severe_validation_regression_stops_release():
    data = rows()
    assert passes_validation(data, {"delta_pp": 1.0, "ci95_pp": [0.1, 3.0]})
    # A wide interval reaching above zero must not rescue a negative point estimate:
    # the gate examines gains, not interval shapes.
    assert not passes_validation(data, {"delta_pp": -0.5, "ci95_pp": [-2.0, 0.8]})
    assert not passes_validation(data, {"delta_pp": -2.0, "ci95_pp": [-3.0, -0.5]})
    data["interface_region|joint|alternating/rna"].update(delta_pp=-4.0, ci95_pp=[-6.0, -2.0])
    assert not passes_validation(data, {"delta_pp": 1.0, "ci95_pp": [0.1, 3.0]})


def test_validation_gate_is_not_a_significance_test():
    # Documented contract: selection requires positive point estimates and the
    # absence of severe regressions; Holm-corrected significance belongs to the
    # post-hoc benchmark analysis and never enters this gate.
    data = rows()
    for r in data.values():
        r["ci95_pp"] = [-5.0, 9.0]  # every interval crosses zero
    assert passes_validation(data, {"delta_pp": 1.0, "ci95_pp": [-5.0, 9.0]})


def test_incomplete_protocol_never_passes():
    """The re-review drill: deleting global-scope conditions must not leave a
    passable gate. Completeness is enforced against the derived twelve-condition
    protocol, not the subsets the gate happens to examine."""
    import pytest
    data = rows()
    for victim in ("global|protein_only|protein_first/protein", "global|joint|joint_random/protein"):
        del data[victim]
    with pytest.raises(ValueError, match="incomplete validation protocol"):
        passes_validation(data, {"delta_pp": 1.0, "ci95_pp": [0.1, 3.0]})
    # dropping even one interface condition also fails
    data = rows()
    del data["interface_region|joint|rna_first/rna"]
    with pytest.raises(ValueError, match="incomplete validation protocol"):
        passes_validation(data, {"delta_pp": 1.0, "ci95_pp": [0.1, 3.0]})
