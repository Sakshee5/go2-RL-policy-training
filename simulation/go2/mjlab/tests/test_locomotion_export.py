"""Locomotion exports keep metadata beside the requested model."""
import importlib.util
import json

from go2_description import repository_root


def test_custom_export_writes_metadata_next_to_model_without_touching_selected_bundle(tmp_path, monkeypatch):
    import sys
    export_spec = importlib.util.spec_from_file_location('export_trot_torchscript',
        repository_root()/'training/recipes/go2/export_trot_torchscript.py')
    exporter = importlib.util.module_from_spec(export_spec)
    export_spec.loader.exec_module(exporter)
    selected = tmp_path/'selected'
    selected.mkdir()
    selected_meta = selected/'model_12596.ts.meta.json'
    selected_meta.write_text('{"selected": true}\n')
    monkeypatch.setattr(exporter, 'DEFAULT_POLICY_DIR', selected)
    output = tmp_path/'candidate'/'policy.ts'
    monkeypatch.setattr(sys, 'argv', ['export', '--checkpoint',
        str(repository_root()/'policies/go2/trot/model_12596.pt'), '--output', str(output)])
    assert exporter.main() == 0
    assert output.is_file()
    assert output.with_suffix('.ts.meta.json').is_file()
    assert json.loads(selected_meta.read_text()) == {'selected': True}

