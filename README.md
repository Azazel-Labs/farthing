<div align="center">

# farthing

[![CI](https://github.com/Azazel-Labs/farthing/actions/workflows/ci.yml/badge.svg)](https://github.com/Azazel-Labs/farthing/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Azazel-Labs/farthing)](https://github.com/Azazel-Labs/farthing/releases/latest)
[![crates.io](https://img.shields.io/crates/v/farthing.svg)](https://crates.io/crates/farthing)
[![docs.rs](https://img.shields.io/docsrs/farthing)](https://docs.rs/farthing)
[![Rust 1.96+](https://img.shields.io/badge/rust-1.96%2B-orange?logo=rust)](https://www.rust-lang.org)
[![License: MIT-0](https://img.shields.io/badge/license-MIT--0-blue)](LICENSE)
[![Discord](https://img.shields.io/badge/discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/bdwPUNwJv7)
[![Demo](https://img.shields.io/badge/demo-try_it_in_your_browser-8a2be2)](https://azazel-labs.github.io/farthing/)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.png">
  <img alt="farthing: small change for far things. A little goes a long way: a flight helmet's LOD chain, each level a quarter of the last, at 94,722, 23,679, 5,916 and 1,480 triangles (baked). The last helmet is 1/64 of the first, and looks the same from where it's used." src="docs/images/hero-light.png">
</picture>

**farthing makes far things small.** It builds the LODs, proxies and impostors that stand in
for what's in the distance, and it keeps them looking like the original from where they're
seen. A farthing was the smallest coin. *A little goes a long way.*

It's a pure-Rust, engine-agnostic asset optimizer. It has no `unsafe` code, gives the same
output on any machine and any thread count, and is MIT-0 licensed. Use it as a library, a CLI
or a build step.

## Same triangle budget, *closer to the original.*

Both tools reduced the same helmet to exactly **3,349** triangles, keeping UV seams intact.
farthing's version renders **3.7 dB** closer to the original and its outline is **6×** tighter.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/h2h-dark.png">
  <img alt="DamagedHelmet reduced from 15,452 to 3,349 triangles by meshoptimizer and by farthing, with pixel-error maps against the original. meshoptimizer: 18.4 dB PSNR, silhouette off 1.86%. farthing: 22.1 dB, silhouette off 0.33%." src="docs/images/h2h-light.png">
</picture>

<sub>DamagedHelmet (Khronos glTF sample) · meshoptimizer simplify with attributes, farthing
simplify, matched counts · PSNR and silhouette over three views. This is the widest gap of 24
cases; across all 24 farthing is ahead in 21, by +1.5 dB on average. Every row:
[docs/benchmarks/image-space-vs-meshopt.txt](docs/benchmarks/image-space-vs-meshopt.txt)</sub>

farthing's reducer protects what you actually see: silhouettes, UV seams, shading normals and
texture layout.

## A fraction of the error *at the same triangle count.*

8 assets reduced to 50%, 20%, 5% and 1%, kept only where both tools landed within 3% of the
same count. Each bar is **farthing's error as a share of meshoptimizer's** (geometric mean).
Shorter is better; past the line, meshoptimizer wins.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bench-dark.png">
  <img alt="Bar charts of farthing's error as a share of meshoptimizer's at matched triangle counts. Against attribute-aware meshoptimizer: worst-case distance 0.69x, mean distance 0.41x, UV error 0.27x, normal error 0.89x. Against permissive seams: 0.80x, 0.57x, 0.33x, 0.99x. Against positions-only: 1.17x (a loss), 0.62x, 0.29x, 0.40x. Also +1.5 dB in image space, 100% of triangle targets reached, and 5 to 9 times slower." src="docs/images/bench-light.png">
</picture>

<sub>Khronos glTF sample assets · error measured against the original: sampled two-way
Hausdorff and mean surface distance, 90th-percentile UV error, normal angle · v8 reducer
numbers (current defaults are slightly better) · every case:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#triangle-reduction)</sub>

The price is speed: farthing is 5–9× slower than meshoptimizer because it measures error much
more carefully. That's meant for a build step, not for every frame. A fast mode gets to about
2× of meshoptimizer's speed and still has lower distance and UV error (normals are slightly
worse). A realtime mode is for a frame budget: it reduces a 100k-triangle model to 3k in about
15 ms, 20× faster than meshoptimizer's attribute-aware simplifier, and beats its sloppy
simplifier on every error measure ([details](docs/BENCHMARKS.md#realtime-mode-v21)). On Windows, give a
program that calls it often a caching allocator such as mimalloc: the system heap makes each
call 27 to 30% slower ([measured](docs/BENCHMARKS.md#realtime-mode-and-the-allocator-v22)).

## Each level takes over *where the difference is a pixel.*

farthing measures each level's worst-case error and reports the distance at which that error
shrinks to **one pixel**. Here each level is rendered at exactly that distance on a 1080p
screen, then blown up so you can see the pixels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/switch-dark.png">
  <img alt="FlightHelmet LOD1, LOD2 and LOD3 (a quarter, a sixteenth and a sixty-fourth of the triangles) rendered at their reported switch distances on a 1080p screen next to the original, magnified, with difference maps. 1%, 5% and 16% of pixels differ by more than 10%." src="docs/images/switch-light.png">
</picture>

<sub>FlightHelmet (Khronos glTF sample, CC0) · 1920×1080, 60° vertical FOV, 4× MSAA ·
distances in model units (meters) · error is a sampled two-way Hausdorff distance. LOD3 is a
baked proxy (one new mesh, new UV atlas, color, normal and roughness/metal baked from the
original). Much of its difference is the glass visor, which an opaque proxy can't
reproduce.</sub>

That distance is the level's switch distance, so every LOD comes with the point to use it and
you don't have to tune distances by eye.

## Bigger charts, *packed tighter.*

The same helmet unwrapped from scratch into a 1024² atlas, xatlas tuned for its best result.
farthing cuts it into **3.1× fewer pieces** with **47% less seam length**, and fills **53%
more** of the texture. Blue is unused texture. The bars push each atlas's pieces together.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/atlas-dark.png">
  <img alt="DamagedHelmet unwrapped into a 1024 by 1024 atlas by farthing and by xatlas tuned for its best result, with unused texture shown in blue and a bar of each atlas's pieces pushed together. farthing: 69.7% of the texture used, 277 charts, 13.6% seams, stretch 1.0034. xatlas: 45.7%, 848 charts, 25.7%, 1.0064." src="docs/images/atlas-light.png">
</picture>

<sub>DamagedHelmet (Khronos glTF sample), original UVs discarded · both 1024², 2 px padding ·
xatlas via xatlas-rs-v2: 4 chart iterations, density searched to fill one atlas (brute-force
and bilinear packing tried, no better) · seams = 3D length of UV-seam edges ÷ total edge
length · stretch = normalized Sander L2 (1 = isometric). Every row:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#uv-atlases)</sub>

Far levels need a fresh UV atlas to bake into. Across 8 benchmark assets, farthing makes fewer
charts with shorter seams on all 8 and uses more of the texture on 7 (67% on average, against
59%). Stretch is a near tie: farthing is lower on 5 assets, and every result is within 1% of
isometric. The packer is available on its own as [`snugly`](https://crates.io/crates/snugly).

## One atlas, *every level.*

**Recut** cuts the whole model's surface afresh into charts that survive mipmapping and
resamples every material into one atlas at the artist's texel density. LOD0 keeps every
triangle; each level after it is reduced from the one before and **draws with the same
textures**, so the chain costs one draw call and one texture set at any distance.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/recut-dark.png">
  <img alt="FlightHelmet recut: the original (94,722 triangles, 6 materials) next to LOD0 to LOD3 at 94,722, 33,152, 11,603 and 4,061 triangles, 0.24%, 0.71% and 2.2% off. Each is half shaded and half overlaid with its UV seams in one row and its triangles in the other. All four levels draw with one 2048 by 2048 atlas." src="docs/images/recut-light.png">
</picture>

<sub>FlightHelmet.gltf (Khronos glTF sample, CC0) · 94,722 triangles, 6 materials · recut
chain, step 0.35 · errors are measured two-way Hausdorff distance over the bounding-box
diagonal · drawn with the web demo's engine viewer and its editor overlays. Reproduce:
[demo-web/readme/build.sh](demo-web/readme/build.sh)</sub>

The browser demo's default chain starts with a recut, which first merges the model into one
mesh. The GPU mips the shared atlas as usual.

## Far away, *two triangles.*

Once a model is small on screen, farthing captures it from 144 directions into one texture and
draws it as a single camera-facing card. Each atlas is sized for one texel per screen pixel at
the size it's used. Here each is shown **at exactly that size**, from angles between the
captured ones, then magnified.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/impostor-dark.png">
  <img alt="An octahedral impostor atlas of DamagedHelmet (12 by 12 views), and the 15,452-triangle mesh next to its 2-triangle impostor at 160, 96 and 48 pixels on screen, magnified, with difference maps. 27.5, 28.5 and 25.1 dB." src="docs/images/impostor-light.png">
</picture>

<sub>DamagedHelmet (Khronos glTF sample) · captured and drawn by engine-poc's own wgpu
renderer through farthing's host interface · mesh reference 4× supersampled · octahedral
layout, 12×12 frames, 2× supersampled capture · PSNR over covered pixels · edge = pixels
covered by only one of the two. Reproduce: `farthing-poc-engine impostor_shot DamagedHelmet.glb
out 160 96 48`</sub>

These are octahedral impostors. farthing plans the views, your engine renders them with its
real materials, and farthing assembles a relightable atlas. It ships with a reference shader
that blends between views and marches depth for parallax.

## Detail only *where the pixels are.*

A **cluster DAG** groups the mesh into clusters of at most 128 triangles, then merges and
simplifies groups of them, level by level, with borders that always match. To draw, each part
of the model picks the coarsest clusters whose error stays **under a pixel**. One color per
cluster. The three cuts are for the helmet 800, 200 and 50 pixels tall on a 1080p screen,
magnified to the same size here; the insets show them to scale.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/clusters-dark.png">
  <img alt="FlightHelmet's cluster DAG (1,496 clusters in 8 levels), one color per cluster, cut for the helmet 800, 200 and 50 pixels tall on a 1080p screen at a one-pixel error: 73,677, 29,359 and 10,818 triangles from 577, 233 and 87 clusters. Insets show each cut at its real size." src="docs/images/clusters-light.png">
</picture>

<sub>FlightHelmet.gltf (Khronos glTF sample, CC0) · 1,496 clusters in 8 DAG levels, 188,887
triangles in all · cut for a 60° view 1080 pixels high, 1 px error threshold · the same cut on
the CPU and through the packed GPU form · drawn with the web demo's engine viewer. Reproduce:
[demo-web/readme/build.sh](demo-web/readme/build.sh)</sub>

This is cluster LOD for Nanite-style renderers. The select test is per cluster and needs no
traversal, and the packed form is ready to upload to the GPU.

## From triangles *to Gaussians.*

farthing scatters a **progressive surfel cloud** over the surface, then turns the surfels into
3D Gaussian splats that any splat renderer draws. Every prefix of the cloud covers the whole
surface on its own, so coarser levels are just **shorter prefixes**: 20,000, 5,000 and 1,250
splats here.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/splats-dark.png">
  <img alt="FlightHelmet as a 94,722-triangle mesh, as 20,000 surfels drawn as discs, and as 20,000 3D Gaussian splats shaped by the surface each one covers, with close-ups of the goggles. As 3DGS PLY files, 20,000, 5,000 and 1,250 splats are 1,329, 332 and 83 KB." src="docs/images/splats-light.png">
</picture>

<sub>FlightHelmet.gltf (Khronos glTF sample, CC0) · footprint Gaussians, colors averaged over
each surfel's footprint · as 3DGS PLY: 1,329 KB, 332 KB and 83 KB · surfels drawn as round
discs, Gaussians blended back to front · drawn with the web demo's engine viewer. Reproduce:
[demo-web/readme/build.sh](demo-web/readme/build.sh)</sub>

The splats export as a standard 3DGS `.ply`, each one shaped to the surface patch it stands
for.

## What's in the box

| | What it does | How |
|---|---|---|
| **Reduction** | LODs by ratio, triangle count, error bound or screen size, with a switch distance for each level | Attribute-aware quadric edge collapse (UVs, colors, normals, skin weights, morph targets), silhouette-weighted, with batched parallel rounds. UV seams are permissive or strict. Whole parts are removed when they stop being visible. Symmetry is detected and preserved. Includes a fast mode |
| **Quad reduction** | Lowers quad meshes and keeps them all quads | Removes edge rings, ranked by quadric error, in linear time |
| **Proxies** | Rebuilds a messy kitbash or scene as one closed, manifold mesh | Voxelization with sub-voxel signed boundaries, leak-aware gap sealing, surface nets, then reduction |
| **UV atlases** | Fresh atlases for proxies and far LODs | LSCM + ARAP charts with exact overlap tests, split and merge under stretch limits, packed by `snugly` |
| **Baking** | Moves color, normal, roughness/metal and any custom channel onto the new mesh | farthing finds where each texel comes from on the source surface, and your engine shades it. Supersampled, dilated, MikkTSpace normals. Has a two-phase API for async GPUs |
| **Cluster LOD** | Nanite-style cluster DAGs for per-cluster LOD on the GPU, crack-free for any camera | Meshlets (128 triangles, 255 vertices) grouped by shared border, each group reduced to half with its border locked, levels down to one root. Errors and bounds grow monotonically, so the select test runs per cluster with no traversal. Parallel, deterministic |
| **HLOD** | Turns a whole area (buildings, props, terrain pieces) into one distant proxy with one atlas, or a whole level into a tree of nested cells | Camera-sampled hidden-surface removal, small parts kept whole, merge, then reduction or voxel remesh, unwrap, and a bake from the visible source only. Loose-octree cells, each parent built from its children, switch distances per node and a selection that covers every instance exactly once |
| **Aggregation** | Merges many objects into one draw call | Material classes, island repacking by texel density, texel copy |
| **Impostors** | Cards for the far distance | Octahedral, hemi-octahedral, flipbook or single view, with an optional second depth layer, billboard clouds and progressive surfel clouds, which also export as 3D Gaussian splats (`.ply`) shaped to the surface each one stands for. Reference WGSL included |
| **Visibility & occluders** | Removes what can't be seen and builds occlusion geometry | Camera-sampled ID renders (alpha-aware through your engine), plus conservative self-tuning occluder meshes and boxes |
| **Bones** | Fewer joints and influences for far LODs | Leaf-first removal by skinned error over the clips' poses, influence limiting |
| **Animation** | Skeletal clips for GPU crowds: thousands of units with no per-frame CPU work | glTF clips in and out. Clips baked to a quantized pose palette (`.fanm`) that a vertex shader samples by clip and time, shared by every bone LOD, and vertex animation (`.fvat`) for the farthest levels. Both measured against exact sampling. Reference WGSL included |
| **I/O** | glTF/GLB (skins, morphs, embedded textures) and OBJ; FBX, 3MF, 3DS, PLY, STL, MagicaVoxel and USD in | Optional `io`, `formats` and `usd` features |

**farthing never decides what anything looks like.** It handles geometry, UVs,
correspondence and packing. Anything that needs real materials goes through a small
`RenderHost` trait that your engine implements. That covers baking, impostor captures and
alpha-aware visibility. So world-space, procedural and engine-specific materials all bake
correctly. [`engine-poc/`](engine-poc/) is a minimal wgpu engine that proves the boundary
with procedural materials farthing never sees.

## Try it

**In the browser.** [Open the live demo](https://azazel-labs.github.io/farthing/) (source in
[`demo-web/`](demo-web/)). It runs the whole pipeline in WebAssembly. Drop a
glTF, watch the LOD chain build and bake, and fly out to see the levels switch. Nothing is
uploaded.

**From the command line.** Grab a prebuilt binary from
[Releases](https://github.com/Azazel-Labs/farthing/releases), or build it:

```sh
cargo install farthing-cli

farthing lods model.glb -o lods/ --levels 4 --far-from 3   # LOD chain, far levels baked
farthing lods model.glb -o lods/ --levels 4 --compact      # quantized, meshopt-compressed GLBs
farthing lods model.glb -o lods/ --levels 4 --compact --khr  # smaller, KHR_meshopt_compression
farthing reduce model.glb -o lod.glb --ratio 0.25           # one level
farthing reduce model.glb -o lod.glb --ratio 0.25 --strict-seams --symmetry
farthing remesh scene.glb -o proxy.glb --resolution 128 --triangles 3000
farthing uv far.glb -o far_uv.glb
farthing occluder scene.glb -o occ.glb --triangles 300 --boxes 8
farthing bones character.glb -o char_lod.glb --ratio 0.5 --influences 2
farthing anim character.glb -o character.fanm --vat character.fvat   # crowd animation
farthing quad-reduce character.obj -o character_lod.obj --ratio 0.25
farthing clusters model.glb -o dag.json                     # Nanite-style cluster DAG
farthing hlod block.glb -o far.glb --triangles 2000 --hemisphere   # distant proxy of an area
farthing hlod level.glb -o hlod/ --cells 64 --hemisphere     # nested HLOD cells + hlod.json
farthing splats tree.glb -o tree.ply --count 20000         # foliage as Gaussian splats (--round: old fixed discs)
```

**As a library:**

```sh
cargo add farthing                            # with glTF/OBJ I/O
cargo add farthing --no-default-features      # geometry only
```

| Integration level | How | Use when |
|---|---|---|
| Geometry only | Call `simplify`, `remesh`, `occluder`, `parameterize` and others on `Mesh`/`Scene` values | Offline tools and build steps with no material needs |
| `RenderHost` | Implement the five-method trait (example: [`engine-poc/src/engine.rs`](engine-poc/src/engine.rs)) | Baking, impostors and visibility with your engine's real materials |
| Two-phase bake | `prepare_bake` → shade the samples on your GPU, any thread, any timing → `finish_bake` | Engines that render asynchronously or batch GPU work |
| Files + CLI | glTF/OBJ in, glTF/OBJ and JSON reports out | Asset pipelines, CI, non-Rust tooling |

## Using the library

farthing is a set of functions over two data types. Each function takes plain data, returns
plain data and keeps no global state, so you can call them in any order, from any thread. This
section goes through them in roughly the order an asset pipeline uses them. Every snippet runs
inside a function that returns `farthing::Result<()>`.

### Meshes and scenes

A `Mesh` is an indexed triangle list. Its vertices are *wedges*: one vertex per unique set of
attributes, so a UV seam is two vertices at the same position. GPUs use the same layout, so
you can build a mesh straight from your vertex buffers:

```rust
use farthing::Mesh;

let mut mesh = Mesh::new(positions, indices);       // Vec<Vec3>, Vec<u32>
mesh.normals = Some(normals);                       // all optional: normals, tangents,
mesh.uvs = vec![uv0];                               // any number of UV sets, colors,
mesh.material_ids = vec![0; mesh.triangle_count()]; // skin weights, morph targets
mesh.validate()?;
```

A `Scene` holds meshes, instances with world transforms, skeletons and material *slots*. A
slot is just a name and an id. farthing never knows what a material looks like. The `io`
feature reads and writes glTF, GLB and OBJ. It also reads quantized, meshopt-compressed and
Draco-compressed glTF, such as gltfpack's output, decoded by
[polysmelt](https://crates.io/crates/polysmelt). It bakes texture transforms (offset and scale)
into the UVs; rotated transforms are ignored. The `formats` feature adds every other format
polysmelt reads into triangle meshes: FBX, OBJ with its MTL, COLLADA, SketchUp, 3MF, AMF, 3DS,
PLY, STL, OFF, DXF, X3D and VRML, VRM, MagicaVoxel, DirectX `.x`, LightWave, AC3D,
MilkShape 3D, Blitz3D, MD2, MD3, MD5, IQM, SMD, PMX and PMD, OGRE, OpenFlight, OpenGEX,
Irrlicht and XGL, with WebP, TGA, BMP, GIF, TIFF, PSD and DDS textures. `usd` adds USD
(`.usd`, `.usda`, `.usdc`, `.usdz`). All of them are pure Rust and build for WebAssembly. The `farthing` CLI reads `formats`.

```rust
let scene = farthing::io::load("model.glb")?;                   // .glb, .gltf, .obj (+ `formats`)
let (scene, materials) = farthing::io::load_gltf("model.glb")?; // plus the decoded glTF materials
let (scene, materials) = farthing::io::load_gltf_with(&bytes, |uri| files.get(uri).cloned())?; // no file system
let (scene, materials) = farthing::io::load_model("pack/crate.fbx", files)?; // any format, from (path, bytes) pairs
let scene = farthing::Scene::from_mesh(mesh);                   // one mesh at the origin
```

### Reduction

`simplify` reduces one mesh. The result includes the largest deviation it introduced, in
world units:

```rust
use farthing::reduce::{simplify, SimplifyOptions};

let r = simplify(&mesh, &SimplifyOptions::ratio(0.25))?;
println!("{} triangles, error {}", r.mesh.triangle_count(), r.error);
```

There are three ways to set a target: a share of the triangles (`target_ratio`), a count
(`target_triangles`) or an error bound (`max_error`). With more than one target, `stop` decides
whether reduction ends at the first one met (`StopWhen::Any`) or the last (`StopWhen::All`).
For an object that is never larger than a known size on screen, convert pixels to an error
bound:

```rust
use farthing::reduce::{screen_size_to_max_error, SimplifyOptions};

// 300 px across on screen, allowed to be off by half a pixel.
let max_error = screen_size_to_max_error(mesh.bounds().diagonal(), 300.0, 0.5);
let opts = SimplifyOptions { max_error: Some(max_error), ..Default::default() };
```

The defaults are what scored best in the benchmarks. These are the options you're most
likely to change:

```rust
use farthing::reduce::{Quality, SeamMode, SimplifyOptions, Symmetry};

let opts = SimplifyOptions {
    target_ratio: Some(0.1),
    seams: SeamMode::Strict,   // UV islands keep their exact outlines (may stop short of the target)
    symmetry: Symmetry::Auto,  // find a mirror plane and keep both halves identical
    lock_border: true,         // open edges stay put, so tiles and modular pieces still line up
    error_normalization: 1.0,  // classic QEM: protects small features, costs overall fidelity
    quality: Quality::Fast,    // several times faster; skips symmetry and part removal
                               // (Quality::Realtime: a frame budget, ~15 ms for 100k tris)
    ..Default::default()
};
```

A few more options:

- `vertex_importance` scales the cost of collapsing each vertex.
- `locked_vertices` pins vertices in place.
- `transparent_materials` lists glass and visors, so parts behind them still count as visible.

The result also maps vertices both ways:

- `vertex_remap` gives, for each input vertex, the output vertex it collapsed into. Use it to
  geomorph between levels.
- `source_vertex` gives, for each output vertex, the input vertex it copies. Use it to carry
  your own vertex data across.

`simplify_scene` reduces every mesh of a scene in parallel.

### LOD chains and switch distances

`lod_chain` reduces each level from the one before and adds up the errors, so every level
reports how far it is from the original:

```rust
use farthing::reduce::{lod_chain, SimplifyOptions};

let levels = lod_chain(&mesh, &[0.25, 0.0625, 0.015625], &SimplifyOptions::default())?;
let (screen_height, fov_y) = (1080.0, 60f32.to_radians());
for (i, level) in levels.iter().enumerate() {
    // The distance at which this level's error covers one pixel: switch to it from there out.
    let switch = level.error * screen_height / (2.0 * (fov_y / 2.0).tan());
    println!("LOD{i}: {} triangles, from {switch:.1} m", level.triangles);
}
```

Errors are in the mesh's own units. For an instance drawn at a scale, multiply by the scale.

### New UVs for far levels

Far away, an original's UV layout wastes texture: every material keeps its own islands, and
the seams between them keep the reducer from simplifying further. Drop the attributes, reduce
the bare geometry, and give it one fresh atlas:

```rust
use farthing::reduce::{repair, simplify, SimplifyOptions};
use farthing::uv::{parameterize, ParamOptions};

let (flat, _) = scene.flatten();               // every instance in world space
let mut far = repair::geometry_only(&flat);    // positions only: no seams to hold it back
far.material_ids.iter_mut().for_each(|m| *m = 0);
let opts = SimplifyOptions { target_triangles: Some(500), ..Default::default() };
let mut far = simplify(&far, &opts)?.mesh;
far.compute_normals(60.0);                     // hard edges above 60°

let uv = parameterize(&far, &ParamOptions { atlas_size: 512, padding: 2, ..Default::default() })?;
println!("{} charts, {:.0}% of the atlas used", uv.charts, uv.utilization * 100.0);
```

`parameterize` returns the mesh split along chart boundaries, with the new UVs in set 0. Every
chart gets the same texel density. Set `texels_per_unit` to choose that density yourself.
`ParamOptions::planar()` is a faster unwrap for boxy shapes.

### Baking through your engine

The new mesh needs textures made from the original's materials. farthing works out where each
texel comes from on the source surface, and your engine decides what that point looks like,
through the `RenderHost` trait:

```rust
use farthing::glam::Vec4;
use farthing::host::*;
use farthing::image::Image;
use farthing::MaterialId;

struct MyEngine { /* your materials */ }

impl RenderHost for MyEngine {
    fn material_info(&self, _material: MaterialId) -> MaterialInfo {
        MaterialInfo::default() // opaque, one-sided
    }
    fn bake_surface(&mut self, req: &SurfaceBakeRequest) -> farthing::Result<ChannelImages> {
        // One optional sample per texel: the source surface's world position, normal,
        // tangent, both UV sets and vertex color at that texel, and its material.
        let mut color = Image::new(req.width, req.height, Vec4::ZERO);
        for (i, s) in req.samples.iter().enumerate() {
            if let Some(s) = s {
                color.pixels[i] = self.shade(s.material, s.uv[0], s.position);
            }
        }
        let mut out = ChannelImages::new();
        let image = ChannelImage { image: color, encoding: ChannelEncoding::Color };
        out.insert(channels::BASE_COLOR.into(), image);
        Ok(out)
    }
    fn render_views(&mut self, _req: &ViewRenderRequest) -> farthing::Result<Vec<ViewImages>> {
        todo!("only impostors need this")
    }
    fn create_material(&mut self, _desc: &BakedMaterialDesc) -> farthing::Result<MaterialId> {
        todo!("only needed when you ask farthing to make the material")
    }
}
```

Your engine shades points instead of handing over textures. That's why world-space,
triplanar and procedural materials bake correctly. `GeometryOnlyHost` is a host with no
materials. It is enough for reduction, proxies, occluders, bones and visibility. With a host
in hand, bake:

```rust
use farthing::bake::{bake_with_host, compute_tangents, BakeOptions};
use farthing::glam::Mat4;
use farthing::host::channels;

let mut far = uv.mesh;
compute_tangents(&mut far, 0)?;                // MikkTSpace, for the baked normal map
let opts = BakeOptions {
    width: 512,
    height: 512,
    channels: vec![channels::BASE_COLOR.into(), channels::NORMAL.into(), channels::ORM.into()],
    ..Default::default()
};
let baked = bake_with_host(&mut engine, &far, Mat4::IDENTITY, &scene, &opts)?;
let color = &baked.textures[channels::BASE_COLOR].image;
```

A few things the bake handles for you:

- **Normals.** Return them as `ChannelEncoding::NormalWorld` and farthing converts them to
  the new mesh's tangent space.
- **Quality.** Each texel is supersampled (2×2 by default), and the edges are dilated into
  the gutters.
- **Re-baking.** `baked.correspondence` keeps the traced map from texels to the source
  surface, so you can bake more channels later without tracing again. It costs about 45
  bytes a sample; set `keep_correspondence: false` when you will not re-bake.
- **Memory.** The bake traces and shades a band of rows at a time, so a large atlas holds
  little more than its finished textures. `bake_rows_with_host` hands you finished rows
  instead, if you store textures in another form (say 8-bit) and never want the float images.
- **Textures you already have.** If your materials are already flat images in the source
  UVs, `bake_flattened` copies texels and needs no host at all.

If your engine shades on a GPU queue, on another thread or across an FFI boundary, split the
bake in two:

```rust
use farthing::bake::{finish_bake, prepare_bake};

let prepared = prepare_bake(&far, Mat4::IDENTITY, &scene, &opts)?;
let shaded = gpu.shade(&prepared.request).await; // ChannelImages; any time, any thread
let baked = finish_bake(prepared, shaded)?;
```

### Proxies and occluders

`remesh` turns a whole scene into one closed, manifold mesh. It works on kitbashes, piles of
intersecting parts and buildings with interiors you'll never see, and gives a clean stand-in
for the far distance. Unwrap and bake it as above.

```rust
use farthing::voxel::{remesh, RemeshOptions};

let proxy = remesh(&scene, &RemeshOptions {
    resolution: 128,              // voxels along the longest side
    close_gaps: 2,                // seal leaks up to two voxels wide
    target_triangles: Some(3000),
    ..Default::default()
})?;
```

`occluder` builds a low-poly mesh that stays inside the original, for occlusion culling.
`box_occluders` returns a few boxes instead:

```rust
use farthing::voxel::{box_occluders, occluder, OccluderOptions};

let occ = occluder(&scene, &OccluderOptions { target_triangles: 300, ..Default::default() })?;
let boxes = box_occluders(&scene, 64, 8)?;    // up to 8 boxes from a 64-voxel grid
```

### Impostors

Once a model is a few dozen pixels on screen, a camera-facing card showing a picture of it
costs less than any mesh. Give farthing the size on screen where the impostor takes over. It
plans the cameras, has your engine render them, and packs the atlas:

```rust
use farthing::impostor::{build_impostor, frame_size_for_screen, ImpostorKind};

let frame = frame_size_for_screen(96.0);       // 96 px across when the impostor takes over
let kind = ImpostorKind::Octahedral { frames_per_side: 12, hemisphere: false };
let imp = build_impostor(&mut engine, &scene, &kind, frame, false)?;
// imp.atlas: color, normal and height atlases. imp.quad: the card.
// imp.params: serialize it next to the atlas for the shader.
```

Other kinds of impostor:

- `hemisphere: true`, for objects never seen from below.
- `ImpostorKind::Flipbook`, a ring of views around the object.
- `ImpostorKind::SingleView`, one view from a fixed direction.
- `build_layered_impostor`, which captures a second depth layer for concave props.
- `billboard_cloud` and `progressive_surfel_cloud`, for shapes one card can't hold.
- `impostor::splats`, which turns a surfel cloud into 3D Gaussians and writes the standard
  3D Gaussian Splatting `.ply`, for foliage in any splat renderer. With footprints from
  `impostor::footprint`, each splat takes the shape of the patch of surface its surfel stands
  for: stretched along leaf strips, as opaque as the patch is covered (so coarse levels of
  sparse foliage stay see-through), and thicker and rougher where the normals spread.
  Colors come from your engine, evaluated at each surfel's source point or averaged over its
  patch (`average_surfel_channel`).

The reference shader is
[`shaders/octahedral_impostor.wgsl`](crates/farthing/shaders/octahedral_impostor.wgsl).

### Merging objects

`aggregate` merges a scene into one mesh with one atlas per material class, so a room full
of props becomes one draw call. Then copy each texture into the atlas:

```rust
use farthing::aggregate::{aggregate, copy_texels, AggregateOptions};

let infos: Vec<_> = scene.materials.iter().map(|m| engine.material_info(m.id)).collect();
let merged = aggregate(&scene, &infos, &AggregateOptions { atlas_size: 2048, ..Default::default() })?;
let color = copy_texels(&merged, &flattened, channels::BASE_COLOR)?; // flattened: FlattenedTextures
```

### Cluster|Meshlet LOD

`build_cluster_dag` builds the cluster hierarchy that Nanite-style renderers select from per
cluster: meshlets at the bottom, coarser clusters above, one root at the top. Every cluster
indexes the source mesh's vertex buffer, so all levels share it.

```rust
use farthing::cluster::{build_cluster_dag, ClusterOptions, LodView};

let dag = build_cluster_dag(&mesh, &ClusterOptions::default())?; // or ClusterOptions::fast()
// Per cluster: indices, bounds, normal cone, lod_error/lod_bounds, parent_error/parent_bounds.
// On the GPU: draw a cluster when its own error projects under the threshold and its parent's
// doesn't. Errors and bounds only grow towards the roots, so any camera gets a crack-free cut.
let visible = dag.select(&LodView { eye, pixels_per_radian, threshold: 1.0 });
let (vertices, local_indices) = dag.clusters[0].meshlet(); // u8 meshlet layout
```

Compared with a DAG built the way meshoptimizer's `clusterlod.h` builds one, at equal *measured*
on-screen error: on the 135k-triangle dragon it needs 1.7–4× fewer triangles (up to 16× in
fast mode), and it always reaches a single root. On small assets the results are mixed, and
meshoptimizer wins on the Lantern. See [BENCHMARKS](docs/BENCHMARKS.md#cluster-lod-dags-v16).

### Distant LOD for a whole area (HLOD)

`build_hlod` turns everything in a scene into one stand-in for the far distance. Before
merging, it renders the scene from a ring of cameras and removes what none of them see: the
insides of crates, the floors under walls, faces pressed together. Pebbles and bolts too small to
matter at that distance are kept or dropped whole, never as shards. The rest is merged, reduced
(or voxel-remeshed into one shell), unwrapped, and baked from the visible source, so hidden
geometry never bleeds into the atlas.

```rust
use farthing::hlod::{build_hlod, HlodGeometry, HlodOptions};

let hlod = build_hlod(&mut engine, &scene, &HlodOptions {
    target_triangles: Some(2000),
    geometry: HlodGeometry::Reduce,       // or HlodGeometry::Remesh(RemeshOptions { .. })
    ..Default::default()                  // 64 cameras, 1024² atlas, color + normal + ORM
})?;
// hlod.mesh: world-space proxy. hlod.bake: its textures. hlod.hidden_triangles: what was culled.
```

Set `bake: None` to get the unwrapped mesh and bake in your engine, and `visibility: None` to
keep everything. Use `CameraSet::Hemisphere` for things standing on the ground, so their
undersides go too.

**Nested cells.** `build_hlod_tree` partitions a whole level and builds a tree of proxies, as
world-partition HLOD layers do. Every instance goes to one cell of a loose octree (or a
quadtree over XZ) by the center of its bounds. Instances too large for a cell go up to the first
level whose cells fit them. Each leaf cell gets a proxy of its instances, and each parent gets
a proxy of its children's proxies (or of the source, with `ParentSource::Source`). Cells double
in size per level, and so does the error budget. Every node gets the same triangle budget, at
most half its input, so each level is coarser than the one below. Hidden-surface removal for a
node sees everything it replaces at once.

```rust
use farthing::cluster::LodView;
use farthing::hlod::{build_hlod_tree, HlodOptions, HlodTreeOptions};

let tree = build_hlod_tree(&mut engine, &scene, &HlodTreeOptions {
    cell_size: 64.0,                      // leaf cells; level l is 64 × 2^l
    proxy: HlodOptions { target_triangles: Some(2000), ..Default::default() },
    ..Default::default()
})?;
// Per node: bounds, the instances it replaces, its proxy (mesh + bake + engine material),
// and an error in world units: draw it beyond node.switch_distance(pixels_per_radian, 1.0).
let cut = tree.select(&LodView { eye, pixels_per_radian, threshold: 1.0 });
// cut.nodes: proxies to draw. cut.instances: originals to draw. Each instance exactly once.
```

A node's error uses the same convention as cluster LOD, and counts one atlas texel as error
too, so a proxy never shows while its texels are bigger than the pixel threshold. Built from
children, errors add up level by level. `build_hlod_tree_with` hands each node to a callback as
soon as the builder no longer needs it, so an exporter can write proxies out and free them as it
goes. The CLI's `--cells` writes one glTF per node and an `hlod.json` manifest with each node's
bounds, instances, error and switch distance.

### Visibility

Remove what no camera can see, such as the underside of a building or the inside of a closed
box:

```rust
use farthing::visibility::{compute_visibility, cull_invisible, CameraSet, VisibilityOptions};

let vis = compute_visibility(&mut engine, &scene, &VisibilityOptions {
    cameras: CameraSet::Hemisphere { count: 64, distance_factor: 2.5 },
    resolution: 256,
})?;
let (culled, removed) = cull_invisible(&scene, &vis, 1); // keep one ring around what was seen
```

The default `render_ids` is a CPU ray caster that treats alpha-tested materials as opaque.
Override it in your host to let cutouts through. `CameraSet::Points` places cameras along a
play path instead.

### Skinned meshes

A character's far levels need fewer bones and fewer influences per vertex:

```rust
use farthing::bones::*;

let opts = BoneReductionOptions { ratio: Some(0.5), ..Default::default() };
let plan = plan_bone_reduction(&skeleton, &[&mesh], None, &opts)?;
apply_bone_reduction(&mut mesh, &plan);
let (skeleton, remap) = compact_skeleton(&skeleton, &plan);
remap_joint_indices(&mut mesh, &remap);
limit_influences(&mut mesh, 2);
```

Pass animation poses as the third argument (`farthing::anim::sample_poses`) and each bone's
removal error is measured in motion, not just from the bind pose.

### Animation for crowds

A crowd shares one pose palette per skeleton. A unit's state is just its clip and start time,
so the CPU writes to the GPU only when a unit changes clip:

```rust
use farthing::anim::{bake, vat};

let palette = bake::bake(&skeleton, &bake::BakeOptions::default());
std::fs::write("fox.fanm", palette.to_bytes())?;
let err = bake::measure(&palette, &skeleton, &mesh)?;   // worst vertex move per clip
let far = vat::bake_vat(&skeleton, &far_mesh, &bake::BakeOptions::default())?;
std::fs::write("fox.fvat", far.to_bytes())?;
```

Every bone LOD reads the same palette: `apply_bone_reduction` re-links vertices to kept joints
without renumbering them, so don't compact the skeleton of a level that shares one.
`bake::REFERENCE_SHADER` is the palette lookup in WGSL. `engine-poc` draws whole crowds this
way: a compute pass culls the units and picks each one's level by its size on screen, then
one indirect instanced draw per level. The browser demo's *GPU crowd* example runs it on the
[Fox](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Fox).

### Writing results

```rust
use farthing::io::{save_glb, save_glb_with, ExportTextures, GlbOptions};
use farthing::reduce::optimize::optimize_mesh;

optimize_mesh(&mut far);                       // vertex cache, overdraw and vertex fetch order
let out = farthing::Scene::from_mesh(far);
let mut tex = ExportTextures::default();
tex.base_color.insert(0, baked.textures[channels::BASE_COLOR].image.clone());
tex.normal.insert(0, baked.textures[channels::NORMAL].image.clone());
save_glb(&out, "far.glb", &tex)?;              // glb_bytes(&out, &tex) for memory
```

`GlbOptions::compact()` writes a small GLB the way gltfpack's `-cc` does, through polysmelt's
meshopt encoder:

- every stream quantized, at low-end bits by default (`GlbOptions::LOW_END`): 12-bit
  positions and UVs, 8-bit normals, tangents, colors and joint weights, 10-bit rotation keys
  and 14-bit translation and scale keys;
- identical vertices welded, and meshes in vertex cache order aiming for strips;
- `EXT_meshopt_compression` on vertices, indices, animation keys and inverse bind matrices.

Positions stay floats through the exponential filter, so skinned and morphed meshes are
quantized as well, and no node matrix changes. Animation tracks that hardly move keep a single
key. three.js reads the result with `GLTFLoader.setMeshoptDecoder`, and the CLI writes it with
`--compact`. Some tools (Blender among them) can't open it, so keep plain GLB for authoring
round trips. Every export uses 16-bit indices when a mesh has fewer than 65,536 vertices.

`GlbOptions` fields:

| Field | Meaning |
|---|---|
| `quantize` | Quantize every stream. Without `compress`: `KHR_mesh_quantization` integers instead (16-bit positions folded into node matrices, 8-bit normals). |
| `bits` | polysmelt's `Quantization`: bits per stream (`position`, `texcoord`, `normal`, `tangent`, `color`, `weights`, `morph`, `rotation`, `translation`, `scale`), plus an `ExpMode` for each exponential stream. Defaults to `LOW_END`. |
| `compress` | meshopt compression. |
| `codec` | `MeshoptCodec::Ext` (the default, widest reader support) or `MeshoptCodec::Khr { level }`. |
| `optimize` | Reorder for the GPU and for compression. |
| `order` | `TriangleOrder::Strip` (the default, smallest) or `TriangleOrder::Cache` (gltfpack's `-c`). |

`MeshoptCodec::Khr { level }` writes `KHR_meshopt_compression`: version 1 of the vertex
codec, plus the color filter for quantized vertex colors. `level` sets encoder effort, from 0
to 3. Level 3 also tries the XOR deltas that suit floats. On the glTF sample models polysmelt
measures, it came out 4–7% smaller than EXT, and 17% smaller on a morph-heavy one. Loading the KHR extension needs three.js r183 or
later, while EXT works in any three.js with a meshopt decoder. `GlbOptions::compact_khr()`
(CLI: `--compact --khr`) is `compact()` with `MeshoptCodec::KHR` (level 3).

```rust
save_glb_with(&out, "far.glb", &tex, &GlbOptions::compact())?;
save_glb_with(&out, "far_khr.glb", &tex, &GlbOptions::compact_khr())?;

// Any glTF or GLB, compressed already or not, re-encoded, with stats per stream.
let (glb, report) = farthing::io::compress_glb_report(&bytes, &GlbOptions::compact_khr())?;
```

`compress_glb` gives the same bytes on every platform and thread count while
`farthing::io::ENCODER_VERSION` stays the same, so put that version in the key of any cache
of compressed output. In the CLI, `--glb-options settings.json` reads `GlbOptions` from a JSON
file, for example `{ "quantize": true, "compress": true, "optimize": true, "bits": { "position": 14 } }`.

The option structs implement `serde`, so pipeline settings can live in your asset database.
Work runs on rayon's thread pool, and the output is the same on any thread count.

## Honest limits

- **Speed.** The default reducer is 5–7× slower than meshoptimizer on small assets and 2–3×
  on large ones. About 90% of the work runs in parallel. Fast mode gets to about 2× of
  meshoptimizer.
- **Cluster DAG build speed.** Per core, 1.2× (fast) to 2.9× (default) slower than a serial
  meshoptimizer `clusterlod.h`-style build. On large meshes the parallel build is faster from a
  few threads up; on small ones (the 15k-triangle helmet) only fast mode catches up. On Windows, link
  [mimalloc](https://crates.io/crates/mimalloc) as the global allocator: the system heap
  limits parallel scaling.
- **Worst-case distance against positions-only reducers.** Ranking by area-weighted error
  trades a little worst-case distance for much better mean, UV and normal fidelity. Set
  `error_normalization = 1.0` for classic QEM when only the outline matters.
- **Very aggressive targets** (1% and below). farthing leads on every quality average but
  reaches fewer targets (73% against 88%), and has the higher worst case on some large assets:
  a watch's strap lugs at 1% (16% against 4.7%), CarConcept.
- **Proxies** can trail marching cubes on worst-case distance (the dragon: 1.39% vs 0.87%,
  though marching cubes leaves 6% of it open). The loss is in the final reduction to 3,000
  triangles, not the contouring. farthing's proxies are always closed and manifold.
- **Opaque proxies can't reproduce transmission or refraction**, as the visor above shows.

The details, and what was tried and reverted, are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
Technique sources are in [PROVENANCE.md](PROVENANCE.md), and ideas borrowed from other sciences
are in [docs/research/](docs/research/README.md).

## Layout

```
crates/farthing/       the library: data model at the root, then io/ reduce/ uv/ bake/
                       aggregate/ voxel/ visibility/ impostor/ bones/ anim/, reference WGSL
                       in shaders/
crates/farthing-cli/   the `farthing` binary
demo-web/              WebAssembly browser demo (separate workspace)
engine-poc/            wgpu engine implementing RenderHost (separate workspace)
bench-compare/         head-to-head vs meshoptimizer, xatlas, baby_shark (separate workspace)
docs/                  BENCHMARKS.md, raw benchmark data, figures
```

License: [MIT-0](LICENSE) (MIT No Attribution).
