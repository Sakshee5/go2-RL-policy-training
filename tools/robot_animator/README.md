# Robot animator

Go2 pose authoring and kinematic trajectory generation, retaining the `robot_animator` Python package and `robot-animator` / `robot-animator-export` commands.

From the monorepo root:

```sh
./scripts/bootstrap.sh animate
./scripts/go2 animate robot-animator tools/robot_animator/examples/territory_marking.json
mkdir -p outputs
./scripts/go2 animate robot-animator-export tools/robot_animator/examples/territory_marking.json outputs/territory_marking.npz
```

The editor produces editable JSON and dense reference NPZ. It provides kinematic previews; the marking training/runtime stages add learned control and their own bundle requirements.

See the [user guide](docs/user/README.md), [formats](docs/user/formats.md), and [downstream handoff](docs/user/external-data-handoff.md). Commands in the inherited user guide that refer to its repository root mean this component directory, `tools/robot_animator`; the commands above use the monorepo root.

Shared IO lives in `robot_contracts`, with compatibility modules here. Shared Go2 XML and meshes live in `go2_description`. Run checks from the monorepo root with `./scripts/go2 animate python -m unittest discover -s tools/robot_animator/tests -t tools/robot_animator`.
