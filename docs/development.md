# Development

## Setup

```bash
uv sync --all-extras
```

## Validation

Run all four before reporting a change complete:

```bash
uv run ruff format --check .
uv run ruff check .
uv run rumdl check .
uv run ty check
uv run pytest
```

Use `uv run rumdl fmt .` to format Markdown and wrap prose at 80 columns.

The examples are also part of the surface being maintained. Run them after
touching geometry or projection, and look at `examples/out/*.png` after
touching a solid, an outline, or the depth sort:

```bash
uv run python examples/slab_polarizer.py --projection all
uv run python examples/altermagnetic_dot.py --projection all
uv run python examples            # --docs also refreshes docs/gallery/
```

They are the realistic end-to-end check, and their correctness is visible:
mirrored or upside-down content, or a beam that misses the slab, is the usual
symptom of a projection bug.

## The name

The distribution and import name is **`vecview`**, published on
[PyPI](https://pypi.org/project/vecview/). In prose the project is VecView.

If it needs to change in the future, the rename is mechanical — the import name
appears only in this repository's own code, tests, examples, metadata, and docs:

```bash
git grep -l vecview | xargs sed -i 's/vecview/newname/g'
git mv src/vecview src/newname
```

Avoid `axo-` names unless the package is intentionally committed to parallel
projection forever: axonometric excludes perspective and names the isometric,
dimetric, and trimetric cases.

## Design constraints

- **Runtime dependencies stay `numpy`, `svg.py`, `shapely`, and `contourpy`.**
  Rasterizing, PDF, and TeX belong to a consumer, not here. A test enforces
  this. `shapely` clips polygons and `contourpy` traces depth contours; both
  load only when they are first needed.
- **Keep geometry, cameras and rendering separate.** `shapes` and its helpers
  build world-space geometry. `camera` and `projections` define the views.
  `Scene` records camera-independent operations. Static and animated SVG share
  the engine interface in [Render engines](scenes.md#render-engines).
- **The Python engine** lives in `vecview.rendering.python`. It replays a
    batch on a fresh parallel or perspective canvas. Its private modules own
    near-plane clipping, visibility, line art and SVG emission for projected
    geometry. Document framing, serialization and animation timing are shared by
    all engines.
- **Implementing an engine.** Each `DrawCall` carries a method name, positional
  arguments, keyword arguments and a tuple of CSS classes. Treat borrowed
  geometry and supplied SVG as read-only. Replay the operations in order,
  including `add_def` and `sort_by_depth`. Apply classes to each top-level
  element an operation emits. Placed parts arrive as individual operations with
  their layers and IDs adjusted. For a placed `prism_walls`, the `_frame`
  keyword carries the composed `(rotation, scale, offset)` for the whole prism.
  Apply it to each world point as `scale * (rotation @ point) + offset`.
  Preserve source IDs, styles, definitions and deterministic paint order in
  the returned drawing. The Python engine is the reference for output parity.
- **Layers first.** A layer is depth-sorted only when it asks to be; see
  [Scenes](scenes.md#sorting-by-depth). Back-face culling of convex solids lives
  on `Camera`, not `Scene`.
- **Highlights are fill styles.** A highlight gradient sits in a fixed place on
  screen; there is no light direction, material, or shading model.
- **Degrees at the API surface**, radians nowhere.
- **Deterministic output.** Same scene, same bytes: layer ties resolve by
  insertion order and coordinates are rounded on emission, so a figure stays
  diffable in version control.
- **Before 1.0, make API changes directly** — update consumers, tests, and docs
  in the same change. No compatibility aliases or deprecated wrappers.

## Animation

The `vecview.animation` package exposes `Animation`, `Track`, and the helpers
used to build and export animations. Scene recording also uses the shared
`_tracks.py` module to sample animated drawing calls.

| Module | Responsibility |
| --- | --- |
| `animation/__init__.py` | Animation options, frame callbacks, and export. |
| `animation/_transforms.py` | Rotating and scaling parts about a pivot. |
| `animation/_svg.py` | Sampling scenes, sharing elements across frames, and SVG timing. |
| `animation/_refs.py` | Finding and renaming SVG IDs and their references. |
| `_tracks.py` | Tracks, interpolation, and easing. |
| `_numeric.py` | Shared finite-number checks. |

Each sample uses the scene's render engine. Its projection supplies the same
paint-ordered drawing a still uses, inside the animation's fixed viewport.
Frames are compared by their
markup, since an element can hold content the dataclass comparison does not
see. Timing is checked in real browsers, not only in tests: a change to it
needs Chromium and Firefox to show the right frame at seeked times. Seek from
the `load` event: Firefox seeks an animated `href` wrongly past the first cycle
before the document has loaded, though it plays correctly.

## Testing

- Geometry is tested as numbers, not as rendered output: check that a face's
  winding matches its declared normal, that a wave is an exact sine, that a
  circle's points sit at the radius. Rendered-string assertions are for document
  structure only.
- Add a regression test for every projection or winding bug. A wrong normal is
  invisible until it culls the wrong wall.
- Test a projection through `foreshortening()`, not through its construction
  angles: the ratios are what the axonometric classification is defined by.
- Rendering under a camera must stay byte-identical to building the scene with
    that camera from the start; a parametrized test in `tests/test_scene.py`
    covers all five projections.
- `tests/test_document.py` pins the properties a consumer relies on: a parseable
  standalone document, a viewBox that agrees with `width`/`height`, geometry
  inside it, and byte-identical output across calls. It must not import any
  consumer — this package has no downstream dependencies, and adding one to a
  test would invert that.

## Documentation

Keep `docs/` in sync with user-visible changes in the same commit, and build
before reporting documentation work complete:

```bash
uv run zensical build
```

## Releases

`.github/workflows/publish.yml` publishes tags named `v<version>`. It checks
that the tag matches `pyproject.toml`, runs the CI matrix against that tag,
builds both distributions (the wheel from the sdist), and runs
`twine check --strict` before publishing the same artifacts. Every job, Python
3.12 to 3.15, must pass.

Publishing goes through a
[Trusted Publisher on PyPI](https://docs.pypi.org/trusted-publishers/),
configured with these exact values:

| Field | Value |
| --- | --- |
| Project name | `vecview` |
| GitHub owner | `maiani` |
| Repository | `vecview` |
| Workflow filename | `publish.yml` |
| Environment | `pypi` |

The GitHub repository has the matching `pypi` environment. Publishing
uses GitHub OIDC, with `id-token: write` granted only to the publish job;
no PyPI API token is needed. See
[PyPI's publishing guide](https://docs.pypi.org/trusted-publishers/using-a-publisher/).

For a release:

1. Update the version in `pyproject.toml` and `src/vecview/__init__.py`
    together.
2. Move the relevant `Unreleased` changelog entries into a dated release
    section. Update versioned README image and documentation URLs to the new
    tag.
3. Run validation and build the wheel and sdist. Commit the release changes.
4. Create and push the matching tag, such as `v0.2.0`. Its push triggers
    publishing.

The workflow can also be dispatched manually with an existing tag to retry
an upload. It always checks out `refs/tags/<tag>`, including for CI and builds.
Versions already uploaded to PyPI cannot be overwritten; fix release content
under a new version.
