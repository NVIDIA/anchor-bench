# Contributing to Anchor Bench

Thank you for contributing to Anchor Bench. Run all commands from the
repository root.

## Development setup

Install the project and its development dependencies with
[uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
```

## Example guidelines

### Setup and assets

After the standard repository setup, provide a single `uv run` command to
launch each example through the existing CLI or its Python entry point. Keep
example implementations in Python and run examples and tests through `uv`.
Declare Python dependencies in `pyproject.toml` and lock them with `uv`;
downloaded assets are managed separately.

Fetch required example assets from Python at runtime, pin their revisions, and
cache them for subsequent runs. Prefer assets from
[newton-assets](https://github.com/newton-physics/newton-assets). Do not require
separate asset-repository clones, Bash setup scripts, manual downloads, or
asset-export steps. Document first-run network access and system prerequisites,
such as Git when the Python download helper invokes it, GPU drivers, or a
graphics display. Distinguish bundled example inputs from user-provided data.

### Scope and shared infrastructure

Keep examples focused on Anchor Bench tasks and the Newton behavior they
demonstrate. Reuse the existing task runner, CLI, and applicable viewer APIs.
Propose reusable capabilities in shared infrastructure rather than duplicating
them inside individual examples. Blender pipelines, custom video encoders, and
export tooling should be separate contributions.

### Asset provenance

Document asset sources, pinned revisions, licenses, and required attribution
alongside the example or in third-party notices. Confirm that preview images
and other included derivatives may also be redistributed; downloading the
underlying assets only at runtime does not establish permission to distribute
their rendered images.

### Performance

Follow the [Newton performance guide](https://newton-physics.github.io/newton/stable/guide/performance.html)
where applicable: reuse CUDA graphs, choose suitable simulation structures,
size buffers from measured usage with headroom, and avoid unnecessary
computation and host/device transfers.

For new or materially changed simulation examples, include a brief performance
measurement in the PR: hardware, dependency versions, workload, warm-up method,
timing/synchronization method, and whether rendering is included. Distinguish
presentation FPS from physics steps per second or real-time factor. Compare
equivalent workloads and validate accuracy before reducing solver work; there
is no universal FPS threshold.

### Correctness and documentation

Test the behavior the example demonstrates, not just whether it runs. Include
assertions that would catch a regression in that behavior, meaningful parameter
boundaries, finite simulation state, and relevant buffer-overflow checks. Cover
distinct supported execution paths on the appropriate hardware, including CUDA
graph replay when used. A skipped hardware-dependent test is not validation of
that path.

Explain which motions, contacts, and visual effects are simulated and which are
prescribed or decorative. Document physics timing separately from playback
timing, including finite-duration behavior and benchmark limitations. Extended
benchmarks must not count frames with no physics advancement as simulation
throughput.

## Validate changes

For Python, library, or dependency changes, run the static checks and the tests
that cover the affected behavior:

```bash
uv run ruff check
uv run ruff format --check
uv run pyright
uv run pytest <targeted-test-paths>
```

The default pytest configuration excludes integration tests. If a change
affects an integration workflow, run the relevant tests explicitly:

```bash
uv run pytest -m integration <targeted-test-paths>
```

## CI authorization

Quality checks run automatically on pull requests. Unit and integration tests
run on NVIDIA GPU runners after copy-pr-bot copies a vetted PR commit. When
manual authorization is needed, an eligible maintainer posts
`/ok to test <full-head-sha>` on the PR. Check that authorization and test results
refer to the current head: a successful run for an earlier commit does not
validate later changes. Review approval and test authorization are separate.

## Sign off commits

All commits must include a
[Developer Certificate of Origin](https://developercertificate.org/) sign-off.
The sign-off certifies that you have the right to submit the contribution under
the project's license. Add it with Git's `--signoff` (or `-s`) option:

```bash
git commit --signoff -m "Describe the change"
```

Git appends a trailer in this form:

```text
Signed-off-by: Your Name <your@email.com>
```
