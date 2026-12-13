from training.selector import passes_validation


def rows():
    result = {}
    for side in ("protein", "rna"):
        for scope, policy in [
            ("global", "joint_random"), ("global", "only"),
            ("interface_region", "joint_random"), ("interface_region", "alternating"),
            ("interface_region", "rna_first"), ("interface_region", "only"),
        ]:
            result[f"{scope}|joint|{policy}/{side}"] = {
                "delta_pp": 2.0, "ci95_pp": [0.1, 4.0], "repairs": 20, "regressions": 5,
            }
    return result


def test_severe_validation_regression_stops_release():
    data = rows()
    assert passes_validation(data, {"ci95_pp": [0.1, 3.0]})
    assert not passes_validation(data, {"ci95_pp": [-3.0, -0.1]})
    data["interface_region|joint|alternating/rna"].update(delta_pp=-4.0, ci95_pp=[-6.0, -2.0])
    assert not passes_validation(data, {"ci95_pp": [0.1, 3.0]})
