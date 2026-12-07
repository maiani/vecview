# Changelog

All notable changes to this project are documented here, following
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

Planned version: 0.7.0 (beta).

### Added

- Static scenes keep the document `to_svg_document()` returns and `save()`
  writes in a disk cache, on by default in the platform cache folder
  (`~/.cache/vecview` on Linux), so a rebuild skips projection. The key
  covers the scene, its camera and page, a digest of VecView's own files, and
  the library versions. `SVG_CACHE_DIR` moves the cache or, set to `off`,
  turns it off; VecTeX reads the same variable. `render_cache("use" |
  "refresh" | "off", cache_dir=...)` sets it for a block of code.
- Select a render engine with `Scene(engine=...)` or switch an existing scene
  with `scene.engine`. The built-in `vecview.rendering.python.PythonEngine`
  and replacement engines share one interface for bounds, stills and animation.
- `PerspectiveCamera`, with target-plane scale, eye distance, near clipping,
  position-dependent culling, and reciprocal-depth visibility. Recorded scenes,
  parts, and animation frames share the static rendering path.
- Perspective native solids and bounded conic outlines, world-radius tube
  sweeps, and Gaussian opacity contours; `Scene(tolerance=0.1)` controls curve
  accuracy. Parallel renderers retain their existing output.
- Versioned projective metadata for reserved planes. Consumers project supported
  vector content themselves; the producer remains independent.
- `pivot="tip"` ends an arrow at its origin, on what it points at, for
  `arrow_shape`, `Scene.arrow`, and `Scene.arrow3d`.

### Changed

- Drawing signatures on scenes and parts accept animation tracks, including
  tracks for individual coordinates in a point or path.
- Depth sorting solves convex face planes on demand and batches depth
  comparisons across overlapping curved surfaces. Parallel cameras test face
  orientation in batches, and planar pairs with no possible occlusion skip
  polygon intersection.
- Animated SVG export reuses copies of shared numeric point lists, speeds up
  copying plain polygons and polylines, and computes
  per-stretch size statistics only when `Animation.breakdown()` is called.

### Fixed

- A perspective camera retains a sphere's visible cap when its tangent circle
  lies before the near plane. Distant spheres keep their projected radius and
  ray intersections as the camera approaches an orthographic view.
- Clipped polygons preserve stroke joins, caps, and dashes on their original
  edges. A supplied `fill_rule` no longer causes a duplicate-keyword error.
- An unknown `pivot` raises `ValueError` where the call is made. Before, any
  value but `"mid"` drew the arrow from its tail, so `pivot="tip"` silently put
  the head past the point it was meant to touch.
- VecView requires svg.py 1.10, which added the `svg.Point` it draws with; it
  claimed to work from 1.4, where rendering a scene fails. NumPy 1.26, the first
  release for Python 3.12, is the floor, and the `examples` extra asks for
  CairoSVG 2.8, which no longer cuts PNGs a pixel short.

## [0.6.0] - 2026-11-27

### Added

- `Scene.line_arrow(layer, path, normal=..., head_w=..., head_len=..., at=1.0)`
  draws a stroked line with a flat head on it, filled with the line's stroke.
  The head takes `head_len` of the path and points along it, at the end (where
  the line stops at its base) or partway (`at=0.5`, line running through), in
  the plane of `normal` or facing the camera. A curved arrow no longer needs a
  head faked with `arrow(shaft_w=0)` and a tangent worked out by hand, which
  also left a zero-width shaft in the polygon.
- Python 3.15 is supported and tested in CI, beside 3.12 to 3.14. The
  development lock takes shapely 2.2, the first release with 3.15 wheels.

## [0.5.0] - 2026-11-09

### Added

- `revolve(profile, *, sweep_deg=(0, 360), axis=(0, 0, 1), origin=(0, 0, 0), n=96)`:
  an `(r, z)` profile, with holes if it has them, turned about an axis into a
  closed solid of faceted walls. A partial turn is capped by the profile as
  faces `"start"` and `"end"`, the section of a cutaway. Facets are named
  `"side-{i}-{j}"` by profile edge and step; facets beside the axis are
  triangles.
- `Scene.line_art(layer, faces, *, crease_deg=30.0, back=None, **style)`: a
  solid's silhouette, creases, and open rims as continuous lines, without the
  seams between facets, so a faceted solid reads as curved and any solid can
  be drawn as a technical drawing. On a closed solid the far side takes the
  `back` style; in a sorted layer, anything in front hides lines exactly.

### Fixed

- `vecview.shapes.__all__` lists `extrude`, which `from vecview.shapes import *`
  missed.

## [0.4.0] - 2026-10-16

### Added

- `path_arrow_shape(path, normal, shaft_w, head_w, head_len)`: a flat arrow
  that follows a path in a plane, its shaft mitred at every vertex and its head
  on the last `head_len` of the path. A two-point path gives exactly
  `arrow_shape`; a path that leaves its plane, folds the shaft, or turns back
  raises `ValueError`.
- `annulus(center, r_in, r_out, n, *, theta0_deg=0)`: a ring footprint,
  `Region(outer, [inner])`, for washers, microrings, and loops. `annulus_sector`
  keeps returning one outline, and a full turn raises, pointing to `annulus`.
- Written documents credit VecView. `Scene.to_svg_document()`, `Scene.save()`
  and the `Animation` equivalents add a Dublin Core `<metadata>` block naming
  `VecView vX, https://github.com/maiani/vecview` as the creator, after any
  `<defs>`. `render()` still returns the drawing alone.
- Written documents put one tag per line, indented, so a regenerated figure's
  diff shows what changed instead of one changed line. `<text>` and
  `<foreignObject>` elements stay whole, where whitespace would render, and the
  markup is otherwise unchanged: every example renders pixel-identically.
- `Region(exterior, holes=())` explicitly represents one connected planar
  region. Disconnected components are lists of regions, not lists of rings. The
  record copies coordinates into read-only arrays; `rings` exposes its
  boundaries. `prism_faces`, `extrude`, and `Scene.polygon` accept regions or
  plain point arrays; `Scene.polygon` refuses holes off the outline's plane,
  outside it, or crossing.
- `Face.holes` and `Face.region` expose interior boundaries. Holed faces render
  as even-odd paths, with correct coverage in depth-sorted layers. Placement,
  animation, edge drawing, and seamless walls preserve their boundaries.
- `examples/aharonov_bohm_ring.py`: a ring and its leads as one shape with a
  hole, threaded by a flux, in the gallery.

### Changed

- Outline booleans always return `list[Region]`; offsets and films return
  one `Region`. `to_plane` lifts arrays to arrays and regions to regions.
  Ambiguous lists of bare rings are rejected.
- A holed extrusion lists its hole walls first, then caps and outer walls, so
  `faces(..., cull=True)` paints a hole's far side under the cap: exact for one
  convex hole and for shallow multi-hole plates; deep or non-convex ones need a
  sorted layer. `prism_walls` draws the hole walls as a path of their own,
  `"{id}-holes"`, before the outer walls, so their stroke stays hidden too. Pick
  the cap by name. Hole-free extrusions keep their order. Hole walls are named
  `"hole{k}_side-{i}"`, so a drawn one's id reads `plate-hole0_sidem3`; edge
  indices still follow the supplied boundaries.
- Planar validation and clipping share a private Shapely backend. Input holes
  must be separated from the exterior and one another; point-touching holes
  produced by booleans are also rejected. `trim_corners` rejects holed faces.
- A depth-sorted layer emits far fewer clip paths. An unstroked flat polygon
  that is partly hidden is redrawn as its visible part -- one `<path>` with the
  same id, classes, and style -- instead of a `<polygon>` with a
  `{id}-visible` clip path. A surface whose fill shows whole is no longer
  clipped where only its stroke's overhang runs under a nearer surface, so a
  stroked mesh seen from where it does not fold over itself gains no clip paths
  at all: a 45 x 45 stroked height field goes from 1774 clip paths and 1.09 MB
  to none and 0.26 MB. Where surfaces cross, half a stroke's width may now lie
  over the nearer one along the edge they meet at.

### Fixed

- `cylinder(..., ends=False)` and `cone(..., end=False)` no longer stroke the
  elliptical rims of the open ends. A stroked open tube is now the unstroked
  body `{id}-body` and its two sides as a separate `{id}-edge` path, so a beam
  of light is outlined along its length only. A sliced open cylinder strokes
  no end arc either.
- The shapes docs gave a wall's id as `wire-side-3`; it is `wire-sidem3`.
- `cut` along the plane of one of the solid's own faces no longer keeps that
  face and adds a cap over it, doubling the cut: the face is dropped and the cap
  takes its place. A face with an edge lying in the plane -- the top of a U cut
  along its inner wall -- is clipped ring by ring instead of folding back on
  itself, so the solid closes up with the right volume.
- `sphere`, `cylinder`, `cone`, and `arrow3d` accept `stroke_linejoin`,
  `stroke_linecap`, and `stroke_miterlimit` instead of raising `TypeError`.
  They apply to the outline paths; circles and ellipses -- spheres and end
  disks -- have no corners or ends, so they are left off there.
- Seamless hole walls now traverse connected edges regardless of input winding.
- Every face uses region-aware half-space clipping, including simple concave
  faces. Repeated cuts can open holes and split faces into disconnected pieces
  without emitting self-intersecting cap polygons.

## [0.3.0] - 2026-10-08

Animation is new in this release, and its API may still change before 1.0.

### Added

- `slot(..., content=element)` -- a slot can hold an svg.py element instead of
  waiting for a consumer to fill it: the element, `w` by `h` in its own
  coordinates from its top-left, is placed with its box aligned on the anchor,
  and follows every camera. VecView places it as given, never parsing, copying,
  or changing it. The examples with mathematical labels now typeset them with
  VecTeX and hold them in slots, in place of `svg.TSpan` subscripts.
- `Animation(scene, *, duration, view_box, fps=30, repeat=1, background=None)`
  -- a scene that moves, sampled at evenly spaced times, rendered by the
  static renderer, and written as one standalone SVG that plays itself with
  native SVG timing. Any argument of any drawing call may be a `Track`, inside
  lists and style keywords too; `place` takes a track of parts, for what
  changes in number, and the active camera may be a track. A call holding a
  track is checked at `t = 0` and kept as made; `Scene.at(t)` and `Part.at(t)`
  give the drawing as it stands at `t`, and a scene with tracks renders as it
  stands at `t = 0`. `Animation` also takes a pure function from seconds to a
  whole `Scene`. Finite playback holds the exact
  frame at `duration`; `repeat=None` loops. What every frame draws alike --
  identical definitions, and the elements every frame draws in the same paint
  order, wherever they fall -- is written once, in place, with its own ids.
  Each stretch that changes is one `<use>` whose `href` steps through its
  distinct contents with discrete timing, each written once in `<defs>` with
  its ids renamed `frame{i}-{id}` (the original kept as `data-vecview-id`);
  a stretch is cut at layer boundaries and per element wherever that is
  estimated to be smaller, a lone element is its own target, and an animation
  that never changes is a static document. `animation.breakdown()` says where
  the file's bytes go, stretch by stretch.
- `vecview.animation`: `Track` with `keyframes` and `map`, the interpolators
  `linear` (numbers and 3D points) and `hold`, the easing `smoothstep`, and
  `rotate` and `scale`, which copy a part turned or scaled about a pivot and
  take tracks too.
- `examples/pendulum.py` -- a pendulum swinging through one seamless period,
  with its equations typeset by VecTeX. See `docs/animation.md`.
- `examples/rotating_dipole.py` -- a rotating electric dipole and the exact
  retarded field it radiates: `E` as arrows and `B_z` as spiral shading over
  the equatorial plane, through one seamless period.
- `class_=` on every drawing call that takes style keywords: one string,
  space-separated, or a sequence of names. An id names one object, a class a
  kind of object -- every gate, every oxygen -- for a stylesheet, a selector in
  the composing tool, or Inkscape to reach together. Each top-level element a
  call emits carries the classes (every face, both strokes of an edge set, every
  slice of a sliced solid, both parts of a line a depth-sorted layer splits) and
  the elements inside a solid's group do not, so a selector matches each object
  once. Names that are not strings raise `TypeError` at the call.
- `Part` and `place` -- objects drawn once, in their own coordinates, and
  placed any number of times: `place(layer, part, at=, rotate=(axis, deg),
  mirror=, scale=, id=, class_=)`. Only rigid motions and a uniform scale, so
  every solid keeps its exact outline; faces stay wound to their normals under a
  mirror. The placement's layer is added to the part's layers, `id` prefixes
  every id in the part, `class_` is added to its classes, and parts nest. A
  part holds only world-space calls: no camera, `<defs>`, screen-space calls, or
  depth sorting, which stay the scene's.
- `extrude(section, along)` -- a planar cross-section in any plane swept along
  any vector, as correctly wound `Face`s named `"start"`, `"end"`, and
  `"side-{i}"`. Wall `i` is built on section edge `i` as given, in either
  winding, so walls can be picked out by edge. `prism_faces` is now the
  special case along `z`, with unchanged output.
- `vecview.outlines` -- footprints and cross-sections built in 2D: `rect`,
  `regular`, `offset`, `film` (a layer of given thickness deposited on a run of
  edges, numbered as `extrude` numbers walls), `union`, `difference`,
  `intersection`, and `to_plane` to lift an outline into 3D. Results are
  counter-clockwise and ordered deterministically; a result with a hole
  raises `ValueError` rather than dropping it.
- `cut(faces, origin, normal)` -- a closed solid cut open by a plane, for a
  cutaway: faces are clipped and keep their names, and the cut is capped by
  faces named `"cut"` (or `"cut-0"`, ...) lying in the plane, so a section can
  be styled apart. Non-convex solids work; a cap with a hole raises.
- `examples/kitaev_chain.py` -- a minimal Kitaev chain after Dvir et
  al., Nature 614, 445 (2023): a gated InSb nanowire running past draped Cr/Au
  contacts, a grounded Al shell of finite thickness that continues onto the
  dielectric, and a Majorana mode on each dot.
- A documentation page for `vecview.outlines`.

### Changed

- Depth-sorted layers render faster, with byte-identical output: exact
  visibility makes its shapely calls in batches -- one tree query, and one
  vectorised intersection for every overlapping pair -- and orders the painting
  of clipped surfaces with a heap. The Dirac cone renders in 0.61 of the time,
  the solenoid in 0.79.
- The examples are self-contained scripts side by side in `examples/`, each
  writing its own SVG to `examples/out`; `examples/gallery/` and the shared
  `_common.py` are gone. `python examples` builds them all, with timings and
  PNG previews, and `--docs` still refreshes `docs/gallery/`.
- `sort_by_depth(layer)` always decides visibility exactly, point by point:
  surfaces are clipped where an opaque surface hides them, lines are split, and
  a surface hidden entirely is dropped. The painter's algorithm keyed on each
  element's mean depth is gone, and with it the need to cut geometry so it
  sorts: a coil wraps an unsliced core. A sorted layer renders in up to a few
  seconds and can double in size, from its clip paths.
- `shapely` and `contourpy` are required dependencies, alongside `numpy` and
  `svg.py`, and the `occlusion` extra is gone: exact visibility always works,
  and robust polygon clipping is needed beyond it, for booleans on outlines.
  Both still load only when first needed.
- An unsliced cylinder or cone names its end disks `{id}-end0` and `{id}-end1`
  and its highlight gradient `{id}-shade`, as a sliced one already did, instead
  of `{id}-body-end0` and `{id}-body-shade`. Slicing no longer renames what a
  consumer selects.
- Rendering raises `ValueError` when two elements share an id, naming every
  id used more than once. Duplicate ids are invalid SVG, and a consumer
  selecting by id -- or a `url(#...)` fill -- would silently reach the wrong
  element. Ids a call derives (`slab-pz`, `{id}-body`, `{id}-profile`) are
  checked too, so a hand-written id that collides with one is caught.
- Every example is rewritten with the new API -- `Part` and `place` for
  repeated and mirrored objects, `extrude` and `outlines` for cross-sections,
  `class_` for every kind of object -- and reads as the obvious way to draw its
  figure. The pictures are unchanged apart from the depth-sorted ones.
- The documentation is checked against the code, page by page: wrong
  signatures, ids, and claims fixed, every runnable snippet run, and the
  missing public API documented.

### Removed

- `sort_by_depth(..., exact=True)`: every sorted layer is exact now, so the
  keyword is gone and passing it raises `TypeError`.

### Fixed

- Text is escaped: a label holding `<`, `>`, or `&` -- `"B < 0"`, `"Smith &
  Jones"` -- made the document unreadable, because svg.py writes text as it is
  given. `text`, `text2d`, and their `svg.TSpan` runs are escaped now, the
  runs copied rather than changed.
- `double_arrow_shape` clamps a `head_len` longer than half the arrow, as
  `arrow_shape` already did, instead of returning a self-crossing polygon.
- `Scene.is_empty` is true exactly when rendering would find nothing to fit a
  viewBox to. A scene holding only `add`, or `rect2d` and `text2d` with
  `grow=False`, was reported non-empty and then failed to render.
- The background `<rect>` takes the viewBox's rounded numbers, so it covers
  the viewBox exactly and no longer carries full-precision floats.

## [0.2.0] - 2026-10-06

### Added

- PyPI release workflow: validate the tag, run CI, build and check
  distributions, then publish with Trusted Publishing.
- `Scene.sort_by_depth(layer)` -- opt one layer in to the painter's algorithm.
  Its world-space elements are drawn back to front, keyed by the mean depth of
  the points that made them; ties keep insertion order and screen-space
  elements go on top. Other layers are untouched, and `with_camera` re-sorts.
- `Scene.sphere` -- the exact outline of a sphere as one `<circle>`, or a
  rotated `<ellipse>` under an oblique camera.
- `Scene.cylinder` and `Scene.cone` -- exact outlines of a cylinder, frustum, or
  cone: two straight sides and two elliptical arcs in one `<path>`, plus the end
  disk that faces the camera. `slices=n` cuts a long cylinder into separately
  sorted lengths that still draw as one seamless solid.
- `Scene.arrow3d` -- a solid arrow, cylindrical shaft and conical head in one
  group.
- `Scene.tube` -- a tube along a world-space curve, as overlapping stroked
  pieces that sort over and under each other without seams.
- `highlight=` on the solids -- a gradient fill lightest toward the upper left;
  spheres of one colour pair share one gradient.
- `Scene.edges` -- the edges of a convex solid, visible ones solid and hidden
  ones dropped or restyled (dashed), optionally one path per edge and trimmed at
  the vertices.
- `Scene.sphere_curve` -- a curve on a sphere, split exactly where it passes
  behind.
- `sort_by_depth(layer, exact=True)` -- exact visibility, with the new
  `occlusion` extra (`shapely`, `contourpy`). Every surface keeps its native
  element, clipped to what no opaque surface hides: exactly between planes, and
  to a sub-pixel contour of the closed-form depths where a sphere, cylinder,
  cone, arrow, or tube is involved. Lines are split where they pass behind a
  surface, and the hidden part dropped or drawn in a `back` style. Opaque
  surfaces are painted so that what hides another comes after it.
- `Scene.polyline(..., back=...)` -- the style of the parts an exact layer
  hides.
- `Scene._repr_svg_`, so a scene displays inline in Jupyter.
- `text` and `text2d` accept a list of `svg.TSpan` runs, for subscripts.
- `arc_shape`, `helix`, `surface_faces`, `convex_polyhedron`, and
  `trim_corners`.
- `examples/gallery/` -- a perovskite cell, the fcc Brillouin zone, C60, the
  Bloch sphere, a gapped Dirac cone, a Néel skyrmion, a solenoid, and crossing
  mirror planes in an exact layer, each from one script;
  `python examples/gallery --docs` builds them all into the new Gallery page.

### Changed

- Use ty for type checking in development and CI instead of mypy.
- **A scene holds objects and cameras; a camera renders them.** Drawing calls
  only record, and nothing is projected until `render`, `save`, `bbox`, or
  `to_svg_document`. As in a 3D application, `scene.cameras` holds named cameras
  and `scene.camera` is the active one (formerly `scene.cam`), set by name or
  directly; the zero-argument `to_svg_document` uses it.
  `Scene(camera=None, *, cameras=None, pad, background)`, and
  `render(camera=None, *, pad, background)`, `save(path, camera=None)`, and
  `bbox(camera=None)` take a camera or a name. `with_camera` returns a copy with
  a different active camera. Output is byte-identical to before.
- Errors that need no camera -- a self-crossing footprint, a one-point tube, a
  highlight without a fill -- still raise at the call; those that need one -- a
  plane seen edge-on, an arrow along the projection ray -- raise on render.
- `Scene.items` and `Scene.defs` are gone; they belonged to one projection, and
  now live on the private canvas a render builds.
- `prism_walls` builds its path through the shared helper; output is unchanged.

## [0.1.2] - 2026-10-05

### Added

- `examples/altermagnetic_dot.py`: a device sketch of an altermagnetic quantum
  dot -- arc-shaped non-convex gates and tapered leads through `prism_walls`,
  Gaussian spin densities, camera-facing spins, a bias circuit, and labels at
  world points -- built once and replayed under four projections with
  `with_camera`.

## [0.1.1] - 2026-10-05

### Changed

- Prose spells the project VecView; the distribution, import, and command names
  stay `vecview`. The sibling projects are now FigWorks (formerly FigForge) and
  VecWire (formerly cirquit).

## [0.1.0] - 2026-10-05

### Added

- `Scene.slot(layer, pt3, w, h, *, id, align, dx, dy)` — reserve an empty,
  screen-aligned group pinned to a projected world point, for upright content
  such as TeX labels. The group is translated to the anchor and records `align`
  as `data-align`; a `w` × `h` box grows the fitted viewBox. The anchor is
  reprojected by `with_camera`, which a hand-placed `rect2d` was not.
- `Scene.silhouette(layer, solid)` — fill the projected convex hull of a solid
  as one polygon. Drawn in the wall colour under the cap, it replaces per-wall
  polygons and the hairline seams between them.
- `Scene.arrow(..., normal="camera")` — an arrow turned about its axis to show
  its widest face, resolved at draw time so a reprojection turns it too. Also
  accepts an explicit normal.
- `Scene.gaussian(layer, center, u, v, a, b, *, id, color)` — a soft Gaussian
  spot lying in a world plane, as one polygon filled by a radial gradient mapped
  through the plane's affine transform.
- `prism_faces(footprint, z0, z1)` — any simple footprint, convex or not,
  extruded along `z`, as correctly wound `Face`s that cull like a box.
  Self-intersecting or self-touching outlines raise `ValueError`.
- `Scene.prism_walls(layer, footprint, z0, z1)` — the camera-facing walls of an
  extrusion as one seamless `<path>`, one strip per run of consecutive facing
  walls. With the cap drawn over it, exact at any height for unstroked walls,
  including non-convex footprints.
- `annulus_sector(center, r_in, r_out, theta0_deg, theta1_deg, n)` — the
  counter-clockwise footprint of an annular sector or pie wedge.
- `ellipse_shape(center, u, v, a, b, n)` — the generalization of `circle_shape`.
- `Camera` is now an abstract base holding only the projection contract
  (`project`, `at`, `depth`, `visible`), with `ParallelCamera` beneath it for
  the affine machinery (`direction`, `screen_basis`, `foreshortening`,
  `plane_matrix`). A future perspective camera would subclass `Camera` directly
  and inherit none of the affine methods, which is the point of the split.
- `OrthographicCamera` — the axonometric camera, aimed by azimuth and elevation,
  with `isometric()` and `dimetric(ratio=...)` constructors, plus `axonometry()`
  to classify a projection from its actual ratios.
- `ObliqueCamera` — cavalier and cabinet projections, which no azimuth and
  elevation can reproduce.
- `Camera.foreshortening()` — the screen length of each unit world axis.
- `Scene.with_camera(cam)` — re-render a finished scene under another
  projection. Recorded world-space calls are replayed, giving output
  byte-identical to building from scratch with that camera.
- `Scene.faces(..., cull=True)` — cull back faces at draw time rather than in
  the caller, so a reprojection selects the right walls instead of keeping the
  original camera's.
- `Camera.plane_matrix()` and `Scene.plane()` — embed flat SVG content in a
  world plane. Exact rather than approximate: a parallel projection restricted
  to a plane is affine, which is what an SVG `matrix` expresses.
- Initial package, extracted from a single-module `vecview.py` used to draw an
  altermagnetic-slab polarizer schematic.
- `Camera.screen_basis(normal)` — the in-plane world directions that move a
  point purely right and purely down on screen, for any plane. Replaces a
  hand-rolled 2×2 solve in the caller.
- `Camera.visible(faces)` and `Camera.faces_camera(normal)` — back-face culling
  by outward normal, replacing hand-listed wall corner pairs and a comment about
  which octant the camera occupies.
- `Camera.direction(vec)` — projects a displacement, ignoring `origin`.
- `Camera.depth(pts)` — signed distance along the view axis, for callers that
  want to order something by depth themselves.
- `box_faces(center, size)` and the `Face` record (`name`, `points`, `normal`) —
  an axis-aligned box as six named, correctly wound faces.
- `in_plane_dir(angle_deg, u, v)` — unit direction at an angle within a plane.
- `Scene.faces(layer, faces, **style)` — draw a group of faces with one style.
  An `id` is suffixed per face (`slab` → `slab-pz`, `slab-px`, …) rather than
  repeated, since duplicate ids are invalid SVG.
- `Scene.to_svg_document()` — a complete SVG document string, the whole surface
  a consumer needs to place a scene without importing this package.
- `Scene.save(path)`, `Scene.is_empty`, and `repr` for `Camera` and `Scene`.
- `Scene(cam, pad=..., background=...)` constructor defaults, so
  `to_svg_document()` needs no arguments.
- Public `unit(v)`.
- Type hints throughout, checked with `mypy --strict`, and a `py.typed` marker.
- Documentation, and a test suite covering projection, geometry, layering, and
  the document contract.

### Changed

- Coordinates that round to `-0.0` are written as `0.0`.
- **Python 3.12 is now the floor.** This drops the split where ruff targeted
  3.11 while mypy targeted 3.12 to parse numpy 2's PEP 695 stubs, and lets the
  private type aliases use `type` statements.
- Rename the distribution and import package from `svg3d` to `vecview`.
- Polygon and polyline coordinates are emitted as `svg.Point` pairs
  (`points="1.5,2.25 3,-4"`) rather than a flat coordinate run.
- Rendering an empty scene now raises `ValueError` instead of producing a
  document with a degenerate viewBox.
- `rect_shape` normalizes its axes, so an unnormalized direction no longer
  silently stretches the rectangle.
- `circle_shape` derives its in-plane basis from the shared helper, making the
  seam position consistent with other in-plane geometry.
