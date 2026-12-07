# Embedding a scene

A scene is usually not the whole figure. VecView exposes one method for handing
its output to whatever assembles the final page:

```python
document = scene.to_svg_document()  # a complete, standalone SVG document string
```

It renders with the scene's active camera, `scene.camera`, and the scene's own
`pad` and `background`. That is the entire contract. Any tool that accepts an
object with a `to_svg_document()` method can place a scene without VecView
knowing anything about it, and without VecView gaining a dependency.

A static scene with a built-in camera and engine keeps the document that
`to_svg_document()` returns and `save()` writes on disk, so a later process
gets the same bytes without projecting again. The cache is on by default, in
the platform cache folder: `~/.cache/vecview` on Linux,
`~/Library/Caches/vecview` on macOS, and `%LOCALAPPDATA%\vecview` on Windows.
`SVG_CACHE_DIR` names another folder, whose `vecview/` subfolder then holds
the records, and `SVG_CACHE_DIR=off` turns the cache off. VecTeX reads the
same variable.

A record is reused only while the camera, the page settings, every recorded
drawing operation, VecView's own code, by a digest of its installed files, and
the versions of Python, NumPy, Shapely, GEOS, contourpy, and svg.py are
unchanged. An svg.py element given to `add`, `add_def`, or `slot`, such as a
prerendered label, counts by its markup. Animated scenes, custom cameras and
engines, and inputs of other types render afresh. `render()` always returns a
fresh, editable drawing. Beyond 256 MiB, the least recently used records are
removed.

`render_cache()` sets the cache for a block of code:

```python
from vecview import render_cache

with render_cache("refresh"):
    scene.save("device.svg")  # projected afresh, record replaced
with render_cache("off"):
    scene.save("draft.svg")  # neither read nor stored
```

With `SVG_CACHE_DIR=off`, a block caches only if it names its own `cache_dir`,
so the variable reliably turns caching off for tests and benchmarks. `"use"`,
the default mode, reuses records and stores misses. A block without `cache_dir`
keeps the enclosing directory, and leaving a block restores the enclosing
settings.

## What a consumer needs from the document

The document is standalone and self-describing:

- a root `<svg>` with `width`, `height`, and a `viewBox`
- `width`/`height` always agree with the `viewBox` extents, so scaling by either
  gives the same result
- every `<defs>` element the content references, inline
- a Dublin Core `<metadata>` block naming VecView and its version as the
  creator, as Matplotlib and Inkscape do; `Scene.render()` returns the drawing
  without it
- one tag per line, indented by depth, so a regenerated figure diffs line by
  line; a `<text>` or `<foreignObject>` element stays on one line, since
  whitespace inside it would render
- no external references or scripts

Text names its font rather than embedding it — `DejaVu Sans, Verdana,
sans-serif` unless a `font_family` is given — so whatever renders the page needs
that font installed.

## Honour the viewBox origin

A fitted viewBox generally does **not** start at `0, 0`. VecView fits the box to
the content, so `min_x` and `min_y` are usually negative:

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="-452.1 -206.7 904.3 464.4" width="904.3" height="464.4">
```

A consumer placing the scene must compensate, or the drawing lands outside the
target box by roughly half its size:

```python
min_x, min_y, width, height = (float(v) for v in root.get("viewBox").split())
scale = min(box_w / width, box_h / height)
transform = f"translate({dx:g} {dy:g}) scale({scale:g}) translate({-min_x:g} {-min_y:g})"
```

Scale **uniformly**. A per-axis scale skews the projection and breaks the
parallel-edge guarantee that made an orthographic camera worth having.

## Perspective planes

A parallel `Scene.plane` emits its existing affine group. Under perspective it
emits an empty group with the same ID and these attributes:

- `data-vecview-plane="projective-v1"` identifies this contract.
- `data-homography` is a JSON 3-by-3 row-major matrix `H`.
- `data-near` is the positive forward clipping distance.
- `data-tolerance` is the scene's curve tolerance, in SVG units.

For normalized source coordinates `(u, v)` in `[0, 1]²`, compute
`(X, Y, Z) = H @ (u, v, 1)`. Clip to the unit square and `Z >= data-near`
**before** dividing; the screen position is `(X/Z, Y/Z)`. The denominator is
forward distance in world units, not an arbitrarily rescaled homogeneous value.
Append projected geometry directly beneath the reserved group. It has no affine
plane transform. Ancestor transforms from later document placement still apply.

Ordinary SVG transforms cannot express this mapping. Consumers must convert
their supported fills, strokes, and glyph outlines into projected vector paths,
or report unsupported content. The group is retained even when the plane is
fully clipped, allowing the same fill-by-ID operation to produce no visible
content. VecView never parses foreign SVG, and the reserved group does not act
as an opaque visibility surface. Content ordering remains explicit through
layers.

## Orientation

Which world directions to use for the content's axes is a genuine choice, and
the failure mode is mirrored or upside-down text.

**Under a parallel camera, content stays upright and unmirrored exactly when
`a > 0` and `d > 0`** — its `+x` must project rightward and its `+y` downward:

```python
a, b, c, d, e, f = cam.plane_matrix(origin, u_edge, v_edge)
assert a > 0 and d > 0
```

A positive determinant is **not** sufficient. `ad − bc > 0` rules out mirroring,
but a 180° rotation has a positive determinant too, which is the easy way to get
a plot with every label upside down.

Note that world axes are not screen axes: at an azimuth of 35°, world `+x`
projects to screen-*left* (`cam.right = [-0.57, 0.82, 0]`), so using it for
content `+x` inverts the content. At that azimuth world `+y` projects rightward
and world `+x` downward, so those are the axes to use.

`ParallelCamera.screen_basis()` also satisfies the rule, but it is usually the
wrong tool here: its edges project to *pure* screen axes by construction, so the
content lands as an upright screen rectangle — in the plane geometrically, yet
visually pasted on, with no foreshortening cue. Use it to *place* things in a
plane, not to embed content in one.

## Filling a slot

[`Scene.slot`](scenes.md#anchoring-upright-content) reserves a group for upright
content pinned to a world point. A slot given `content` already holds it; one
left empty is for the consumer to fill. What a consumer finds:

- `<g id="..." transform="translate(x y)" data-align="west"/>` — the translation
  is the **anchor**, not a corner of the box.
- `data-align` names the point of the content's box to put on the anchor:
  `center`, or a compass point from `north` round to `northwest`.

Align against the anchor at the content's *final* size: offset the content by
`-fx * width, -fy * height`, where `(fx, fy)` is `(0, 0.5)` for `west`,
`(0.5, 0.5)` for `center`, `(1, 1)` for `southeast`, and so on.

The `w` by `h` box passed to `slot` only reserves room in the fitted viewBox, in
scene units. If the consumer scales the scene but keeps the content at its own
size — usually right for a label set in the document's font size — the reserved
room matches the content exactly only when the scene is placed at 1:1.

## Settings that matter when embedding

`to_svg_document()` takes no arguments, so a consumer cannot pass render
options. Configure them on the constructor rather than at a `render` call that
will never happen:

```python
scene = vecview.Scene(cam, pad=6, background=None)
```

- **`pad`** is in scene units and survives into the target box as margin. Since
  the scene gets scaled to fit, padding shrinks the drawing within its box. Keep
  it small, or zero, when the surrounding layout already provides spacing.
- **`background`** is best left `None` when the scene is one part of a larger
  page. An opaque rectangle covers whatever the scene overhangs, and defeats a
  figure meant to sit on a coloured ground.
- **`scale`** does not affect fit — a consumer normalizes it away. It does set
  stroke widths and font sizes *relative* to the geometry, so keep it consistent
  across scenes sharing a page, or one will come out visibly heavier.
- **The camera** is the active one. To hand over one scene seen two ways, pass
    `scene.with_camera("cabinet")` — a copy whose active camera is another, by
    name or directly — rather than switching `scene.camera` back and forth.

`pad` and `background` are plain attributes, so they can also be set after the
scene is built: `scene.pad = 0`.

## Ids survive

Ids assigned while building a scene are emitted verbatim, and rendering refuses
a document that uses one twice, so they stay reliable handles for selection or
restyling after placement:

```python
scene.polygon(20, marker, id="absorption-axis", fill="#d62828")
```

Give `<defs>` elements distinct ids across scenes that will share a page. A
consumer that hoists definitions into one shared `<defs>` may not namespace
them, and two scenes both defining `#glow` leave `url(#glow)` resolving to
whichever landed first — a silent wrong colour rather than an error.

The ids a scene generates derive from the ones you give, so they are as unique
as yours: `slab-pz` per face, `{id}-profile` for a Gaussian's gradient,
`{id}-shade` for a cylinder's, `{id}-visible` for the clip path of a
[depth-sorted layer](scenes.md#sorting-by-depth). Two are not:

- A sphere's highlight gradient is named after its colours,
  `ball-{fill}-{highlight}`. Every scene defines it identically, so a collision
  is harmless.
- An element with no id that a sorted layer clips gets `visible-{n}` for its
    clip path, numbered within its own scene, so two such scenes on one page can
    collide. Give the elements of a sorted layer ids when the scene will share a
    page.

## Export

VecView writes SVG only. Rasterizing and PDF are left to the consumer, which is
what keeps rasterizers out of the runtime dependencies. For a standalone
scene, run a converter over the file yourself:

```python
import cairosvg

path = scene.save("scene.svg")
cairosvg.svg2png(url=str(path), write_to="scene.png", scale=2.0)
```

`cairosvg` silently drops a gradient-filled `<mask>`; see
[Definitions](scenes.md#definitions) for what to use instead.
