#!/usr/bin/env python3
"""Check retained migration inputs against the recorded inventory, without old checkouts.

Run with Python 3.11+ from any directory. Git is needed to verify upstream pins.
This checks provenance and relocatability, not simulation or hardware behavior.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tomllib


ROOT = Path(__file__).resolve().parents[1]
TRAINING = "go2-marking-demo/worktrees/training"
DEPLOYMENT = "go2-marking-demo/worktrees/deployment"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/migration-check.json")
    args = parser.parse_args()
    inventory = json.loads((ROOT / "docs/source-inventory.json").read_text())
    projects = {p["path"]: p for p in inventory["projects"]}
    checks: list[dict] = []

    def record(kind, resource, ok, **detail):
        checks.append(dict(kind=kind, resource=resource, passed=bool(ok), **detail))

    def compare(project, source, destination, restore=None):
        entry = next(e for e in projects[project]["tracked_entries"] if e["path"] == source)
        path = ROOT / destination
        data = path.read_bytes() if path.is_file() else b""
        if restore and path.is_file():
            data = restore(data.decode()).encode()
        actual = hashlib.sha256(data).hexdigest()
        record("source_hash", destination, path.is_file() and actual == entry["sha256"],
               source_project=project, source_path=source, expected_sha256=entry["sha256"],
               actual_sha256=actual, comparison="reverse documented lookup edit" if restore else "exact bytes")

    # Both source copies must agree with the single packaged model.
    for project, prefix in (
        ("robot_animator", "assets/mujoco_xml/unitree_go2/xmls/"),
        (TRAINING, "src/go2_rl_skills_v1/assets/robots/unitree_go2/xmls/"),
    ):
        for entry in projects[project]["tracked_entries"]:
            if entry["path"].startswith(prefix):
                compare(project, entry["path"], "robots/go2/description/src/go2_description/assets/" + entry["path"][len(prefix):])

    for entry in projects[DEPLOYMENT]["tracked_entries"]:
        if entry["path"].startswith("checkpoints/"):
            compare(DEPLOYMENT, entry["path"], entry["path"].replace("checkpoints/", "policies/go2/", 1))
    for name in ("leg-lift-mark.json", "leg-lift-mark.npz"):
        compare(TRAINING, "data/marking/" + name, "data/motions/go2/marking/" + name)
    compare("robot_animator", "examples/territory_marking.json", "tools/robot_animator/examples/territory_marking.json")

    source_prefix = "src/go2_rl_skills_v1/"
    destination_prefix = "simulation/go2/mjlab/" + source_prefix
    for relative in (
        "task_families/locomotion/config/go2/env_cfgs.py",
        "task_families/locomotion/config/go2/rl_cfg.py",
        "task_families/locomotion/env_factory.py",
        "tasks/go2/stand_from_scratch.py",
        "tasks/go2/velocity_flat.py",
    ):
        compare(TRAINING, source_prefix + relative, destination_prefix + relative)

    def restore_asset_lookup(text):
        text = text.replace("from go2_description import GO2_XML", "from go2_rl_skills_v1.assets import ASSETS_ROOT")
        return text.replace("\n\nassert GO2_XML.exists()", '\nGO2_XML: Path = ASSETS_ROOT / "robots" / "unitree_go2" / "xmls" / "go2.xml"\nassert GO2_XML.exists()', 1)

    def restore_reference_lookup(text):
        return text.replace("from go2_description import marking_reference\n", "").replace(
            "_REFERENCE = marking_reference()", '_REFERENCE = Path(__file__).resolve().parents[4] / "data/marking/leg-lift-mark.npz"')

    for relative, restore in (("assets/robots/unitree_go2/go2_constants.py", restore_asset_lookup),
                              ("tasks/go2/marking.py", restore_reference_lookup)):
        compare(TRAINING, source_prefix + relative, destination_prefix + relative, restore)

    for name, project in (("mjlab", TRAINING), ("unitree_mujoco", DEPLOYMENT), ("unitree_sdk2_python", DEPLOYMENT)):
        expected = next(line.strip().split()[0] for line in projects[project]["upstream_pins"]
                        if line.strip().split()[1] == "3rdparty/" + name)
        location = "third_party/" + name
        result = subprocess.run(["git", "-C", str(ROOT / location), "rev-parse", "HEAD"], capture_output=True, text=True)
        actual = result.stdout.strip()
        record("upstream_pin", location, result.returncode == 0 and actual == expected,
               expected_commit=expected, actual_commit=actual)
        index = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--stage", "--", location], capture_output=True, text=True)
        fields = index.stdout.split()
        record("gitlink_pin", location, len(fields) >= 2 and fields[:2] == ["160000", expected], git_index=index.stdout.strip())

    # Inspect only owned package metadata; vendored metadata is upstream provenance.
    for path in sorted(ROOT.rglob("pyproject.toml")) + sorted(ROOT.rglob("uv.lock")):
        relative = path.relative_to(ROOT)
        if "third_party" in relative.parts or any(part.startswith(".venv") for part in relative.parts):
            continue
        data = tomllib.loads(path.read_text())
        problems = []

        def inspect(value, key=""):
            if isinstance(value, dict):
                for child_key, child in value.items():
                    inspect(child, child_key)
            elif isinstance(value, list):
                for child in value:
                    inspect(child, key)
            elif isinstance(value, str):
                if "/home/" in value or "/worktrees/" in value or value.startswith("file://"):
                    problems.append(value)
                if key in ("path", "editable", "directory"):
                    target = (path.parent / value).resolve()
                    if not target.is_relative_to(ROOT) or not target.exists():
                        problems.append(value)

        inspect(data)
        record("portable_metadata", str(relative), not problems, problems=problems)

    lock_comparisons = []
    for project, relative in ((TRAINING, "simulation/go2/mjlab/uv.lock"), (DEPLOYMENT, "robots/go2/runtime/uv.lock"), ("robot_animator", "tools/robot_animator/uv.lock")):
        packages = tomllib.loads((ROOT / relative).read_text())["package"]
        for name in sorted({entry["name"] for entry in projects[project]["selected_lock_entries"]}):
            old = sorted({entry["version"] for entry in projects[project]["selected_lock_entries"] if entry["name"] == name})
            new = sorted({entry["version"] for entry in packages if entry["name"] == name})
            lock_comparisons.append(dict(lock=relative, package=name, source_versions=old, migrated_versions=new, changed=old != new))

    report = dict(passed=all(check["passed"] for check in checks), checks=checks,
                  selected_dependency_comparisons=lock_comparisons,
                  limitations=["Checks recorded source hashes, not original checkouts or hardware behavior.",
                               "Source inventory does not record warp-lang; compare that original lock separately.",
                               "V6 removal, registration, compatibility facades, CLI paths, and new packaging are intentional edits outside exact hash checks."])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    failed = [check for check in checks if not check["passed"]]
    print(f"{len(checks) - len(failed)}/{len(checks)} migration checks passed; evidence: {args.output}")
    for check in failed:
        print(f"FAIL {check['kind']}: {check['resource']}")
    for item in lock_comparisons:
        if item["changed"]:
            print(f"VERSION CHANGE {item['lock']} {item['package']}: {item['source_versions']} -> {item['migrated_versions']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
