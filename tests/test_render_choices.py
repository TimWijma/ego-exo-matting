"""Empty render flags inspect run metadata without opening images or encoding video."""

from ego_exo_matting.artifacts import sha256, write_json
from ego_exo_matting.commands import main


def saved_run(root, kind):
    write_json(root / "config.json", {"type": kind})
    write_json(root / "run.json", {"config_sha256": sha256(root / "config.json")})
    return ["render", str(root)]


def test_egoexo_choices_filter_each_other_and_quote_names(tmp_path, capsys):
    args = saved_run(tmp_path, "egoexo")
    write_json(
        tmp_path / "selection.json",
        {
            "takes": [
                {
                    "take_name": "kitchen",
                    "objects": [
                        {"object": "red mug", "cameras": ["aria01_214-1", "cam01"]},
                        {"object": "spoon", "cameras": ["aria01_214-1", "cam02"]},
                    ],
                }
            ]
        },
    )
    main([*args, "--camera", "cam01", "--object"])
    result = capsys.readouterr().out
    assert "'red mug'" in result and "spoon" not in result
    main([*args, "--object", "spoon", "--camera"])
    result = capsys.readouterr().out
    assert "aria01_214-1" in result and "cam02" in result and "cam01" not in result
    main([*args, "--sequence", "kitchen/cam01", "--object", "--camera", "--panels"])
    result = capsys.readouterr().out
    assert "'red mug'" in result and "cam01" in result and "cam02" not in result
    assert "overlay" in result and "gt_mask" not in result and "gt_overlay" not in result
    main([*args, "--object", "missing", "--camera"])
    assert "No matching values" in capsys.readouterr().out
    assert not (tmp_path / "visualizations").exists()


def test_mask_choices_filter_by_sequence_and_covered_references(tmp_path, capsys):
    args = saved_run(tmp_path, "propagation")
    root = tmp_path / "predictions"
    entries = []
    for name, number, shared in (("bear", 1, True), ("tree", 2, False)):
        directory = root / name
        directory.mkdir(parents=True)
        data = {"sequence": name, "object_id": number}
        entries.append({**data, "output_dir": str(directory), "status": "completed"})
        refs = [None, "left", "middle" if shared else None, "right", None]
        write_json(
            directory / "run.json",
            {
                "data": {**data, "anchors": [1, 3]},
                "frame_manifest": [{"annotation": label} for label in refs],
            },
        )
    write_json(
        root / "batch.json",
        {"status": "completed", "runs": entries, "data": {"output_dir": str(root)}},
    )
    main([*args, "--sequence", "bear", "--object", "--panels"])
    result = capsys.readouterr().out
    assert "  1\n" in result and "  2\n" not in result and "gt_overlay" in result
    main([*args, "--object", "2", "--panels"])
    result = capsys.readouterr().out
    assert "mask" in result and "gt_mask" not in result
    main([*args, "--camera"])
    assert "unavailable" in capsys.readouterr().out


def test_matting_panel_choices_require_no_dataset_or_model(tmp_path, capsys):
    args = saved_run(tmp_path, "matting")
    main([*args, "--panels"])
    result = capsys.readouterr().out
    assert all(
        f"  {panel}  " in result
        for panel in (
            "rgb",
            "gt_alpha",
            "dense_alpha",
            "alpha",
            "gt_cutout",
            "dense_cutout",
            "cutout",
        )
    )
    assert "overlay" not in result
