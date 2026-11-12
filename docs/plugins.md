# Plugins

InteractionBench loads entry points from installed Python distributions. The host resolves the experiment and provides typed state and target records. Plugins run as local code under the user's account. Install them from sources you trust.

## Controller

Register a factory under `interactionbench.controllers`. The factory takes a `ControllerContext` and settings dictionary. It validates the actor models and creates a controller for the assigned group.

A controller declares `period_ticks`, implements `reset(state)`, and implements `step(observation)`. Each step returns exactly one complete command per actuated joint for every actor it owns. Use an `Effort` command for a torque or an `Impedance` command for target position, target velocity, gains, and optional feedforward. The simulator validates the complete batch and applies its actuator limit once per physics step.

The observation contains the most recent scene snapshot and the reference sampled at that tick. A source-conditioned controller can load its input from `ControllerContext.source`. Policy-specific observation history, normalization, and checkpoint interpretation belong in the plugin.

## Retargeter

Register a callable under `interactionbench.retargeters`. It receives `(request, settings, root)` with a source path, actor models, and experiment directory. Return a validated `Reference` covering every target actor. The callable can solve actors together or independently. Document the input format, shared time origin, and interaction constraints your implementation handles. The [experiment guide](experiments.md) defines the reference format.

## Installed example

```sh
python -m pip install ./examples/plugins
python examples/configure_plugins.py runs/plugin-example
interactionbench run runs/plugin-example/retarget.json --run-id track
interactionbench run runs/plugin-example/center.json --run-id center
```

The example installs a retargeter that reads named angles and a controller that centers the joints. The two configs use the same source and retargeter.
