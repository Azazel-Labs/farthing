use crate::anim::{Curve, Interpolation};
use crate::image::Texture;
use crate::reduce::optimize::optimize_mesh;
use crate::{Error, Mesh, Result, Scene};
use glam::{Mat4, Vec3};
use polysmelt::gltf::CompressOptions;
pub use polysmelt::gltf::CompressReport;
pub use polysmelt::meshopt::{ExpMode, Quantization, TriangleOrder};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::path::Path;

/// Optional textures to embed per material slot, so outputs open in any glTF viewer.
#[derive(Clone, Debug, Default)]
pub struct ExportTextures {
    /// slot index → base color, sampled with UV set 0. Written as sRGB (converted if the
    /// texture holds linear bytes); build one from a bake with [`Texture::from_image`].
    pub base_color: BTreeMap<u32, Texture>,
    /// slot index → tangent-space normal map stored as glTF does (xyz · 0.5 + 0.5; see
    /// [`Texture::from_signed_normals`]).
    pub normal: BTreeMap<u32, Texture>,
    /// slot index → alpha cutoff, for alpha-tested outputs (impostors, cards).
    pub alpha_cutoff: BTreeMap<u32, f32>,
    /// slot index → base color factor (linear RGBA; multiplies the base color texture).
    /// Default white.
    pub base_color_factor: BTreeMap<u32, glam::Vec4>,
    /// slot index → glTF metallic-roughness texture (linear data: G = roughness,
    /// B = metalness), sampled with UV set 0.
    pub metallic_roughness: BTreeMap<u32, Texture>,
    /// slot index → (metallic, roughness) factors. Default (0, 0.8) without a texture,
    /// (1, 1) with one.
    pub metallic_roughness_factor: BTreeMap<u32, glam::Vec2>,
}

/// Which meshoptimizer compression extension [`GlbOptions::compress`] writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshoptCodec {
    /// `EXT_meshopt_compression`, attribute codec version 0: what most viewers read today.
    #[default]
    Ext,
    /// `KHR_meshopt_compression`, attribute codec version 1: smaller vertex data, and the
    /// `COLOR` filter for quantized vertex colors (three.js r183 or later). `level` is how hard
    /// the encoder searches, as meshoptimizer's `meshopt_encodeVertexBufferLevel`: 0 is
    /// fastest, 2 is its default and 3 also tries the 32-bit XOR deltas that suit floats
    /// (higher values encode as 3).
    Khr {
        /// Encoder effort, 0 to 3.
        level: u8,
    },
}

impl MeshoptCodec {
    /// `KHR_meshopt_compression` at level 3, the smallest output.
    pub const KHR: MeshoptCodec = MeshoptCodec::Khr { level: 3 };

    /// The glTF extension name.
    pub fn extension(self) -> &'static str {
        match self {
            MeshoptCodec::Ext => "EXT_meshopt_compression",
            MeshoptCodec::Khr { .. } => "KHR_meshopt_compression",
        }
    }
}

/// How [`glb_bytes_with`] encodes geometry. The default writes plain float attributes that
/// any glTF reader opens; [`GlbOptions::compact`] and [`GlbOptions::compact_khr`] turn
/// everything on. With `serde`, fields left out of a settings file take their defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct GlbOptions {
    /// Quantized attributes. With `compress`, every stream is quantized to [`GlbOptions::bits`]
    /// through meshoptimizer's filters, as gltfpack does ([`compress_glb`]): positions and
    /// texture coordinates stay floats through the exponential filter, so skinned and morphed
    /// meshes are quantized too and no node matrix changes; normals and tangents go through
    /// the octahedral filter, colors through the `COLOR` filter (`KHR_meshopt_compression`),
    /// joint weights to bytes, morph target deltas through the exponential filter, rotation
    /// keys through the quaternion filter and translation and scale keys through the
    /// exponential one, and animation tracks that hardly move keep one key. Without
    /// `compress`: `KHR_mesh_quantization` integers, positions as 16-bit (the dequantizing
    /// scale and offset folded into each instance's node matrix; skinned and morphed meshes
    /// keep float positions), normals and tangents as 8-bit, and texture coordinates and
    /// colors within [0, 1] as 16-bit normalized.
    pub quantize: bool,
    /// Bits per stream when `quantize` and `compress` are both on: polysmelt's
    /// [`Quantization`], whose fields mean what gltfpack's `-vp -vt -vn -vc -ar -at -as` flags
    /// do, with an exponent mode per exponential stream. The default is
    /// [`GlbOptions::LOW_END`].
    pub bits: Quantization,
    /// meshoptimizer compression (the extension [`GlbOptions::codec`] picks): vertex, index,
    /// animation and inverse bind matrix data through meshoptimizer's codecs, by
    /// [`compress_glb`]. The file then requires the extension (three.js:
    /// `GLTFLoader.setMeshoptDecoder`).
    pub compress: bool,
    /// The compression extension `compress` writes.
    pub codec: MeshoptCodec,
    /// Reorder meshes for the GPU and for compression. With `compress`, identical vertices
    /// are welded and each mesh goes in vertex cache order aiming for
    /// [`GlbOptions::order`], then its vertices by first use, as gltfpack does. Without:
    /// [`optimize_mesh`] (vertex cache, overdraw and vertex fetch order).
    pub optimize: bool,
    /// The triangle order `optimize` aims for when compressing: [`TriangleOrder::Strip`] (the
    /// default) compresses smallest, as gltfpack's `-cc`; [`TriangleOrder::Cache`] suits the
    /// GPU's vertex cache best, as gltfpack's `-c`.
    pub order: TriangleOrder,
}

impl Default for GlbOptions {
    /// Plain floats, uncompressed, in the order given; [`GlbOptions::LOW_END`] bits and strip
    /// order ready for when quantization, compression and reordering are turned on.
    fn default() -> Self {
        GlbOptions {
            quantize: false,
            bits: Self::LOW_END,
            compress: false,
            codec: MeshoptCodec::Ext,
            optimize: false,
            order: TriangleOrder::Strip,
        }
    }
}

impl GlbOptions {
    /// Bits for low-end targets: 12-bit positions and texture coordinates, 8-bit normals,
    /// tangents, colors and joint weights, 12-bit morph target position deltas, 10-bit
    /// rotation keys and 14-bit translation and scale keys, with gltfpack's `-cc` exponent
    /// modes.
    pub const LOW_END: Quantization = Quantization {
        position: 12,
        texcoord: 12,
        normal: 8,
        tangent: 8,
        color: 8,
        weights: 8,
        morph: 12,
        rotation: 10,
        translation: 14,
        scale: 14,
        ..Quantization::DEFAULT
    };

    /// Quantized at [`GlbOptions::LOW_END`] bits, compressed with `EXT_meshopt_compression`
    /// and reordered in strip order: the smallest files the most viewers read (three.js,
    /// Babylon.js and others that read gltfpack's output; gltfpack's `-cc`).
    pub fn compact() -> Self {
        GlbOptions {
            quantize: true,
            compress: true,
            optimize: true,
            ..Self::default()
        }
    }

    /// [`GlbOptions::compact`] with `KHR_meshopt_compression` ([`MeshoptCodec::KHR`], level 3):
    /// smaller still, for viewers that read the newer extension (three.js r183 or later;
    /// gltfpack's `-cz`).
    pub fn compact_khr() -> Self {
        GlbOptions {
            codec: MeshoptCodec::KHR,
            ..Self::compact()
        }
    }

    /// What polysmelt compresses with under these options (`compress` aside: [`compress_glb`]
    /// always compresses).
    pub fn compress_options(&self) -> CompressOptions {
        let mut o = match self.codec {
            MeshoptCodec::Ext => CompressOptions::EXT,
            MeshoptCodec::Khr { level } => CompressOptions::KHR.level(level.min(3)),
        };
        if self.quantize {
            o = o.quantize(self.bits);
        }
        if self.optimize {
            o = o.reorder(self.order);
        }
        o
    }
}

/// Re-encodes any glTF or GLB (already compressed or not) with meshoptimizer compression under
/// `options`, as gltfpack would: the extension [`GlbOptions::codec`] picks, quantized to
/// [`GlbOptions::bits`] when `quantize` is on and reordered when `optimize` is (`compress`
/// itself is implied). The same input and options give the same bytes on every platform and
/// thread count while [`ENCODER_VERSION`] stays the same.
pub fn compress_glb(bytes: &[u8], options: &GlbOptions) -> Result<Vec<u8>> {
    compress_glb_report(bytes, options).map(|(glb, _)| glb)
}

/// [`compress_glb`], with what each encoded buffer view holds: its semantic, element count,
/// bytes before, after quantizing and after encoding, bits, filter and exponent mode.
pub fn compress_glb_report(
    bytes: &[u8],
    options: &GlbOptions,
) -> Result<(Vec<u8>, CompressReport)> {
    polysmelt::gltf::compress_report(bytes, options.compress_options())
        .map_err(|e| Error::InvalidInput(e.to_string()))
}

/// The version of what [`compress_glb`] writes: two runs with the same input, options and
/// `ENCODER_VERSION` give the same bytes, so it belongs in the key of a cache of compressed
/// output.
pub const ENCODER_VERSION: u32 = polysmelt::meshopt::ENCODER_VERSION;

const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;
const I8: u32 = 5120;
const U16: u32 = 5123;
const U32: u32 = 5125;
const F32: u32 = 5126;

struct Bin {
    data: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    /// An accessor uses a type only `KHR_mesh_quantization` allows.
    quantized: bool,
}

fn align4(n: usize) -> usize {
    n.div_ceil(4) * 4
}

impl Bin {
    fn view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        self.data.resize(align4(self.data.len()), 0);
        let offset = self.data.len();
        self.data.extend_from_slice(bytes);
        let mut v = json!({ "buffer": 0, "byteOffset": offset, "byteLength": bytes.len() });
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.views.push(v);
        self.views.len() - 1
    }
    /// A view of `stride`-byte elements; `target` is set for vertex attributes, which also
    /// get a byte stride.
    fn elements_view(&mut self, bytes: &[u8], stride: usize, target: Option<u32>) -> usize {
        let view = self.view(bytes, target);
        if target.is_some() {
            self.views[view]["byteStride"] = json!(stride);
        }
        view
    }
    /// A vertex attribute view of `stride`-byte elements.
    fn attribute_view(&mut self, bytes: &[u8], stride: usize) -> usize {
        self.elements_view(bytes, stride, Some(ARRAY_BUFFER))
    }
    /// Floats in elements of `comps`, outside vertex data (animation keys, matrices).
    fn floats_view(&mut self, data: &[f32], comps: usize) -> usize {
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        self.elements_view(&bytes, 4 * comps, None)
    }
    fn accessor(
        &mut self,
        view: usize,
        component: u32,
        normalized: bool,
        count: usize,
        kind: &str,
    ) -> usize {
        let mut a =
            json!({ "bufferView": view, "componentType": component, "count": count, "type": kind });
        if normalized {
            a["normalized"] = json!(true);
        }
        self.accessors.push(a);
        self.accessors.len() - 1
    }
    fn accessor_f32(&mut self, data: &[f32], comps: usize, kind: &str, minmax: bool) -> usize {
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let view = self.attribute_view(&bytes, 4 * comps);
        let count = data.len() / comps;
        let a = self.accessor(view, F32, false, count, kind);
        if minmax && count > 0 {
            let mut min = vec![f32::INFINITY; comps];
            let mut max = vec![f32::NEG_INFINITY; comps];
            for c in data.chunks_exact(comps) {
                for i in 0..comps {
                    min[i] = min[i].min(c[i]);
                    max[i] = max[i].max(c[i]);
                }
            }
            self.accessors[a]["min"] = json!(min);
            self.accessors[a]["max"] = json!(max);
        }
        a
    }
    /// 16-bit components, `comps` used of each element's `padded` (padding is zero).
    fn accessor_u16(
        &mut self,
        data: &[u16],
        comps: usize,
        padded: usize,
        kind: &str,
        normalized: bool,
    ) -> usize {
        let bytes: Vec<u8> = data
            .chunks_exact(comps)
            .flat_map(|c| (0..padded).flat_map(|i| c.get(i).copied().unwrap_or(0).to_le_bytes()))
            .collect();
        let view = self.attribute_view(&bytes, 2 * padded);
        self.accessor(view, U16, normalized, data.len() / comps, kind)
    }
    /// Unit vectors (with a fourth component for tangents) as normalized bytes.
    fn accessor_unit8(&mut self, v: &[[f32; 4]], kind: &str) -> usize {
        let bytes: Vec<u8> = v
            .iter()
            .flat_map(|&[x, y, z, w]| {
                let n = Vec3::new(x, y, z).normalize_or_zero();
                [n.x, n.y, n.z, w].map(|c| (c.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8)
            })
            .collect();
        let view = self.attribute_view(&bytes, 4);
        self.quantized = true;
        self.accessor(view, I8, true, v.len(), kind)
    }
    /// Triangle indices, 16-bit when every vertex fits.
    fn accessor_indices(&mut self, data: &[u32], vertex_count: usize) -> usize {
        // WebGL 2 always treats 65535 as a primitive restart in 16-bit indices.
        let (component, stride) = if vertex_count <= 0xffff {
            (U16, 2)
        } else {
            (U32, 4)
        };
        let bytes: Vec<u8> = if stride == 2 {
            data.iter()
                .flat_map(|&i| (i as u16).to_le_bytes())
                .collect()
        } else {
            data.iter().flat_map(|i| i.to_le_bytes()).collect()
        };
        let view = self.view(&bytes, Some(ELEMENT_ARRAY_BUFFER));
        self.accessor(view, component, false, data.len(), "SCALAR")
    }
    /// An animation sampler: its key times (one accessor per distinct run of times, shared)
    /// and its values, flattened to `comps` floats each.
    fn sampler<T: Copy>(
        &mut self,
        times_cache: &mut HashMap<Vec<u32>, usize>,
        curve: &Curve<T>,
        comps: usize,
        flatten: impl Fn(T) -> Vec<f32>,
    ) -> Value {
        let key: Vec<u32> = curve.times.iter().map(|t| t.to_bits()).collect();
        let input = match times_cache.get(&key) {
            Some(&a) => a,
            None => {
                let view = self.floats_view(&curve.times, 1);
                let a = self.accessor(view, F32, false, curve.times.len(), "SCALAR");
                let (lo, hi) = (curve.times[0], curve.times[curve.times.len() - 1]);
                self.accessors[a]["min"] = json!([lo]);
                self.accessors[a]["max"] = json!([hi]);
                times_cache.insert(key, a);
                a
            }
        };
        let values: Vec<f32> = curve.values.iter().flat_map(|&v| flatten(v)).collect();
        let kind = if comps == 4 { "VEC4" } else { "VEC3" };
        let view = self.floats_view(&values, comps);
        let output = self.accessor(view, F32, false, curve.values.len(), kind);
        let interpolation = match curve.interpolation {
            Interpolation::Step => "STEP",
            Interpolation::Linear => "LINEAR",
            Interpolation::CubicSpline => "CUBICSPLINE",
        };
        json!({ "input": input, "output": output, "interpolation": interpolation })
    }
    fn accessor_mat4(&mut self, mats: &[Mat4]) -> usize {
        let data: Vec<f32> = mats.iter().flat_map(|m| m.to_cols_array()).collect();
        let view = self.floats_view(&data, 16);
        self.accessor(view, F32, false, mats.len(), "MAT4")
    }
}

/// Positions as 16-bit integers in a cube over the mesh's bounds, and the matrix that maps
/// them back.
fn quantize_positions(p: &[Vec3]) -> (Vec<u16>, Mat4) {
    let (min, max) = p
        .iter()
        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let extent = (max - min).max_element();
    let scale = if extent > 0.0 { extent / 65535.0 } else { 1.0 };
    let q = p
        .iter()
        .flat_map(|&v| {
            ((v - min) / scale)
                .round()
                .clamp(Vec3::ZERO, Vec3::splat(65535.0))
                .to_array()
        })
        .map(|c| c as u16)
        .collect();
    (
        q,
        Mat4::from_translation(min) * Mat4::from_scale(Vec3::splat(scale)),
    )
}

/// Components within [0, 1] as 16-bit normalized integers.
fn unorm16(v: impl IntoIterator<Item = f32>) -> Option<Vec<u16>> {
    v.into_iter()
        .map(|c| {
            (0.0..=1.0)
                .contains(&c)
                .then(|| (c * 65535.0).round() as u16)
        })
        .collect()
}

fn png_bytes(tex: &Texture, srgb: bool) -> Result<Vec<u8>> {
    use image::ImageEncoder;
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(
            &tex.rgba8_as(srgb),
            tex.width,
            tex.height,
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|e| Error::Image(e.to_string()))?;
    Ok(out)
}

/// Writes a binary glTF. Each mesh becomes one glTF mesh with one primitive per material
/// slot used (vertex accessors shared). Instances become nodes; skeletons become joint nodes
/// (with their rest transforms), and their clips animations.
/// Attributes are floats, and indices 16-bit when a mesh has at most 65,535 vertices.
pub fn save_glb(scene: &Scene, path: impl AsRef<Path>, textures: &ExportTextures) -> Result<()> {
    save_glb_with(scene, path, textures, &GlbOptions::default())
}

/// [`save_glb`] with quantization, compression or reordering ([`GlbOptions`]).
pub fn save_glb_with(
    scene: &Scene,
    path: impl AsRef<Path>,
    textures: &ExportTextures,
    options: &GlbOptions,
) -> Result<()> {
    std::fs::write(path.as_ref(), glb_bytes_with(scene, textures, options)?)?;
    Ok(())
}

/// [`save_glb`] into memory: the bytes of a binary glTF.
pub fn glb_bytes(scene: &Scene, textures: &ExportTextures) -> Result<Vec<u8>> {
    glb_bytes_with(scene, textures, &GlbOptions::default())
}

/// [`save_glb_with`] into memory.
pub fn glb_bytes_with(
    scene: &Scene,
    textures: &ExportTextures,
    options: &GlbOptions,
) -> Result<Vec<u8>> {
    if options.compress {
        // Floats in scene order, then quantized, reordered and encoded in one place.
        let plain = write_glb(scene, textures, false, false)?;
        return compress_glb(&plain, options);
    }
    write_glb(scene, textures, options.quantize, options.optimize)
}

/// A GLB without compression: `KHR_mesh_quantization` integers when `quantize`, meshes
/// through [`optimize_mesh`] when `optimize`.
fn write_glb(
    scene: &Scene,
    textures: &ExportTextures,
    quantize: bool,
    optimize: bool,
) -> Result<Vec<u8>> {
    let mut bin = Bin {
        data: Vec::new(),
        views: Vec::new(),
        accessors: Vec::new(),
        quantized: false,
    };
    let mut images = Vec::new();
    let mut gl_textures = Vec::new();

    let materials: Vec<Value> = scene
        .materials
        .iter()
        .enumerate()
        .map(|(slot, m)| -> Result<Value> {
            let factor = textures
                .base_color_factor
                .get(&(slot as u32))
                .copied()
                .unwrap_or(glam::Vec4::ONE);
            let mr_tex = textures.metallic_roughness.get(&(slot as u32));
            let mr = textures
                .metallic_roughness_factor
                .get(&(slot as u32))
                .copied()
                .unwrap_or(if mr_tex.is_some() { glam::Vec2::ONE } else { glam::Vec2::new(0.0, 0.8) });
            let mut mat = json!({
                "name": m.name,
                "pbrMetallicRoughness": { "baseColorFactor": factor.to_array(), "metallicFactor": mr.x, "roughnessFactor": mr.y }
            });
            if let Some(img) = mr_tex {
                let view = bin.view(&png_bytes(img, false)?, None);
                images.push(json!({ "bufferView": view, "mimeType": "image/png" }));
                gl_textures.push(json!({ "source": images.len() - 1 }));
                mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = json!({ "index": gl_textures.len() - 1 });
            }
            if let Some(img) = textures.base_color.get(&(slot as u32)) {
                let view = bin.view(&png_bytes(img, true)?, None);
                images.push(json!({ "bufferView": view, "mimeType": "image/png" }));
                gl_textures.push(json!({ "source": images.len() - 1 }));
                mat["pbrMetallicRoughness"]["baseColorTexture"] = json!({ "index": gl_textures.len() - 1 });
            }
            if let Some(img) = textures.normal.get(&(slot as u32)) {
                let view = bin.view(&png_bytes(img, false)?, None);
                images.push(json!({ "bufferView": view, "mimeType": "image/png" }));
                gl_textures.push(json!({ "source": images.len() - 1 }));
                mat["normalTexture"] = json!({ "index": gl_textures.len() - 1 });
            }
            if let Some(c) = textures.alpha_cutoff.get(&(slot as u32)) {
                mat["alphaMode"] = json!("MASK");
                mat["alphaCutoff"] = json!(c);
                mat["doubleSided"] = json!(true);
            }
            Ok(mat)
        })
        .collect::<Result<_>>()?;

    let optimized: Vec<Mesh>;
    let source = if optimize {
        optimized = scene
            .meshes
            .iter()
            .map(|m| {
                let mut m = m.clone();
                if m.triangle_count() > 0 {
                    optimize_mesh(&mut m);
                }
                m
            })
            .collect();
        &optimized
    } else {
        &scene.meshes
    };
    let mut meshes = Vec::new();
    // Per mesh, the matrix that maps its quantized positions back.
    let mut dequant: Vec<Option<Mat4>> = Vec::new();
    for (mi, mesh) in source.iter().enumerate() {
        mesh.validate()?;
        let flat3 = |v: &[glam::Vec3]| v.iter().flat_map(|p| p.to_array()).collect::<Vec<f32>>();
        let q = quantize;
        // Skinning ignores the node matrix the dequantization rides on, and morph deltas
        // would need it too.
        let skinned = mesh.skin.is_some()
            || scene
                .instances
                .iter()
                .any(|i| i.mesh == mi && i.skeleton.is_some());
        let integer_positions =
            q && !skinned && mesh.morph_targets.is_empty() && mesh.vertex_count() > 0;
        let mut attrs = serde_json::Map::new();
        let position = if integer_positions {
            let (qp, m) = quantize_positions(&mesh.positions);
            dequant.push(Some(m));
            let a = bin.accessor_u16(&qp, 3, 4, "VEC3", false);
            let (mut min, mut max) = ([u16::MAX; 3], [0u16; 3]);
            for c in qp.chunks_exact(3) {
                for i in 0..3 {
                    min[i] = min[i].min(c[i]);
                    max[i] = max[i].max(c[i]);
                }
            }
            bin.accessors[a]["min"] = json!(min);
            bin.accessors[a]["max"] = json!(max);
            bin.quantized = true;
            a
        } else {
            dequant.push(None);
            bin.accessor_f32(&flat3(&mesh.positions), 3, "VEC3", true)
        };
        attrs.insert("POSITION".into(), json!(position));
        if let Some(n) = &mesh.normals {
            let a = if q {
                let v: Vec<[f32; 4]> = n.iter().map(|v| [v.x, v.y, v.z, 0.0]).collect();
                bin.accessor_unit8(&v, "VEC3")
            } else {
                bin.accessor_f32(&flat3(n), 3, "VEC3", false)
            };
            attrs.insert("NORMAL".into(), json!(a));
        }
        if let Some(t) = &mesh.tangents {
            let a = if q {
                let v: Vec<[f32; 4]> = t.iter().map(|v| v.to_array()).collect();
                bin.accessor_unit8(&v, "VEC4")
            } else {
                let d: Vec<f32> = t.iter().flat_map(|v| v.to_array()).collect();
                bin.accessor_f32(&d, 4, "VEC4", false)
            };
            attrs.insert("TANGENT".into(), json!(a));
        }
        for (i, uv) in mesh.uvs.iter().enumerate() {
            let d: Vec<f32> = uv.iter().flat_map(|v| v.to_array()).collect();
            let a = match unorm16(d.iter().copied()).filter(|_| q) {
                Some(u) => bin.accessor_u16(&u, 2, 2, "VEC2", true),
                None => bin.accessor_f32(&d, 2, "VEC2", false),
            };
            attrs.insert(format!("TEXCOORD_{i}"), json!(a));
        }
        if let Some(c) = &mesh.colors {
            let d: Vec<f32> = c.iter().flat_map(|v| v.to_array()).collect();
            let a = match unorm16(d.iter().copied()).filter(|_| q) {
                Some(u) => bin.accessor_u16(&u, 4, 4, "VEC4", true),
                None => bin.accessor_f32(&d, 4, "VEC4", false),
            };
            attrs.insert("COLOR_0".into(), json!(a));
        }
        if let Some(s) = &mesh.skin {
            let j: Vec<u16> = s.joints.iter().flatten().copied().collect();
            attrs.insert(
                "JOINTS_0".into(),
                json!(bin.accessor_u16(&j, 4, 4, "VEC4", false)),
            );
            let d: Vec<f32> = s.weights.iter().flatten().copied().collect();
            attrs.insert(
                "WEIGHTS_0".into(),
                json!(bin.accessor_f32(&d, 4, "VEC4", false)),
            );
        }
        let targets: Vec<Value> = mesh
            .morph_targets
            .iter()
            .map(|t| json!({ "POSITION": bin.accessor_f32(&flat3(&t.position_deltas), 3, "VEC3", true) }))
            .collect();
        // One primitive per material slot.
        let mut by_slot: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for t in 0..mesh.triangle_count() {
            by_slot
                .entry(mesh.material_ids[t])
                .or_default()
                .extend_from_slice(&mesh.triangle(t));
        }
        let prims: Vec<Value> = by_slot
            .into_iter()
            .map(|(slot, idx)| {
                let indices = bin.accessor_indices(&idx, mesh.vertex_count());
                let mut p = json!({ "attributes": attrs.clone(), "indices": indices, "mode": 4 });
                if (slot as usize) < materials.len() {
                    p["material"] = json!(slot);
                }
                if !targets.is_empty() {
                    p["targets"] = json!(targets);
                }
                p
            })
            .collect();
        let mut m = json!({ "primitives": prims });
        if !mesh.morph_targets.is_empty() {
            m["extras"] = json!({ "targetNames": mesh.morph_targets.iter().map(|t| t.name.clone()).collect::<Vec<_>>() });
        }
        meshes.push(m);
    }

    // Nodes: skeleton joints first, then instances.
    let mut nodes: Vec<Value> = Vec::new();
    let mut scene_roots: Vec<usize> = Vec::new();
    let mut skins = Vec::new();
    let mut animations: Vec<Value> = Vec::new();
    let mut times_cache = HashMap::new();
    for sk in &scene.skeletons {
        let base = nodes.len();
        for joint in &sk.joints {
            let r = joint.rest;
            let mut node = json!({ "name": joint.name });
            if r.translation != Vec3::ZERO {
                node["translation"] = json!(r.translation.to_array());
            }
            if r.rotation != glam::Quat::IDENTITY {
                node["rotation"] = json!(r.rotation.to_array());
            }
            if r.scale != Vec3::ONE {
                node["scale"] = json!(r.scale.to_array());
            }
            nodes.push(node);
        }
        for clip in &sk.animations {
            let mut samplers = Vec::new();
            let mut channels = Vec::new();
            for track in clip.tracks.iter().filter(|t| t.joint < sk.joints.len()) {
                let node = base + track.joint;
                let mut add = |sampler: Value, path: &str| {
                    channels.push(json!({ "sampler": samplers.len(), "target": { "node": node, "path": path } }));
                    samplers.push(sampler);
                };
                if let Some(c) = track.translation.as_ref().filter(|c| c.is_valid()) {
                    add(
                        bin.sampler(&mut times_cache, c, 3, |v| v.to_array().to_vec()),
                        "translation",
                    );
                }
                if let Some(c) = track.rotation.as_ref().filter(|c| c.is_valid()) {
                    add(
                        bin.sampler(&mut times_cache, c, 4, |v| v.to_array().to_vec()),
                        "rotation",
                    );
                }
                if let Some(c) = track.scale.as_ref().filter(|c| c.is_valid()) {
                    add(
                        bin.sampler(&mut times_cache, c, 3, |v| v.to_array().to_vec()),
                        "scale",
                    );
                }
            }
            if !channels.is_empty() {
                animations
                    .push(json!({ "name": clip.name, "samplers": samplers, "channels": channels }));
            }
        }
        for (j, joint) in sk.joints.iter().enumerate() {
            match joint.parent {
                Some(p) => {
                    let children = nodes[base + p]
                        .get("children")
                        .cloned()
                        .unwrap_or(json!([]));
                    let mut c: Vec<usize> = serde_json::from_value(children).unwrap_or_default();
                    c.push(base + j);
                    nodes[base + p]["children"] = json!(c);
                }
                None => scene_roots.push(base + j),
            }
        }
        let ibm = bin.accessor_mat4(&sk.joints.iter().map(|j| j.inverse_bind).collect::<Vec<_>>());
        skins.push(json!({ "name": sk.name, "joints": (base..base + sk.joints.len()).collect::<Vec<_>>(), "inverseBindMatrices": ibm }));
    }
    for inst in &scene.instances {
        let mut n = json!({ "name": inst.name, "mesh": inst.mesh });
        let transform = match dequant.get(inst.mesh).copied().flatten() {
            Some(d) => inst.transform * d,
            None => inst.transform,
        };
        if transform != Mat4::IDENTITY {
            n["matrix"] = json!(transform.to_cols_array());
        }
        if let Some(s) = inst.skeleton {
            n["skin"] = json!(s);
        }
        nodes.push(n);
        scene_roots.push(nodes.len() - 1);
    }

    bin.data.resize(align4(bin.data.len()), 0);
    let buffers = vec![json!({ "byteLength": bin.data.len() })];
    let mut extensions = Vec::new();
    if bin.quantized {
        extensions.push("KHR_mesh_quantization");
    }
    let mut doc = json!({
        "asset": { "version": "2.0", "generator": "farthing" },
        "scene": 0,
        "scenes": [{ "nodes": scene_roots }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": bin.accessors,
        "bufferViews": bin.views,
        "buffers": buffers,
    });
    if !extensions.is_empty() {
        doc["extensionsUsed"] = json!(extensions);
        doc["extensionsRequired"] = json!(extensions);
    }
    if !skins.is_empty() {
        doc["skins"] = json!(skins);
    }
    if !animations.is_empty() {
        doc["animations"] = json!(animations);
    }
    if !images.is_empty() {
        doc["images"] = json!(images);
        doc["textures"] = json!(gl_textures);
        doc["samplers"] = json!([{ "magFilter": 9729, "minFilter": 9987 }]);
        for t in doc["textures"].as_array_mut().unwrap() {
            t["sampler"] = json!(0);
        }
    }

    let mut json_bytes =
        serde_json::to_vec(&doc).map_err(|e| Error::InvalidInput(e.to_string()))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.data.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.data.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin.data);
    Ok(out)
}
