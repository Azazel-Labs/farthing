//! glTF and OBJ import and export (feature `io`, on by default).
//!
//! Load and save [`Scene`]s as glTF 2.0 (`.gltf` / `.glb`) and Wavefront OBJ. With the
//! `formats` feature, also load FBX, OBJ with its MTL, COLLADA, SketchUp, X3D and the other
//! mesh formats polysmelt reads, and with `usd`, USD ([`MODEL_EXTENSIONS`], [`load_model`]).
//!
//! Material handling follows the farthing boundary: scenes only carry named material slots.
//! [`GltfMaterial`] exposes the glTF material description as a *host-side convenience*, so a
//! simple engine (like the PoC engine) can build its own materials from a glTF file.

#![forbid(unsafe_code)]
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::type_complexity
)]

mod gltf_export;
mod gltf_import;
mod model;
mod obj;
mod obj_quads;

pub use gltf_export::{
    CompressReport, ENCODER_VERSION, ExpMode, ExportTextures, GlbOptions, MeshoptCodec,
    Quantization, TriangleOrder, compress_glb, compress_glb_report, glb_bytes, glb_bytes_with,
    save_glb, save_glb_with,
};
pub use gltf_import::{GltfMaterial, load_gltf, load_gltf_slice, load_gltf_with};
pub use model::{MODEL_EXTENSIONS, load_model};
pub use obj::{load_obj, save_obj};
pub use obj_quads::{load_obj_quads, save_obj_quads};

use crate::{Error, Result, Scene};
use std::path::Path;

/// Loads `.glb`, `.gltf` or `.obj` by extension, and with the `formats` and `usd` features the
/// rest of [`MODEL_EXTENSIONS`]. OBJ keeps quads' triangulation and materials as [`load_obj`]
/// reads them.
pub fn load(path: impl AsRef<Path>) -> Result<Scene> {
    let path = path.as_ref();
    match ext(path).as_str() {
        "glb" | "gltf" => Ok(load_gltf(path)?.0),
        "obj" => load_obj(path),
        #[cfg(feature = "formats")]
        other => model::load_file(path, other),
        #[cfg(not(feature = "formats"))]
        other => Err(Error::InvalidInput(format!(
            "unsupported input format `{other}` (use .glb, .gltf or .obj)"
        ))),
    }
}

/// Saves `.glb` or `.obj` by extension.
pub fn save(scene: &Scene, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    match ext(path).as_str() {
        "glb" => save_glb(scene, path, &ExportTextures::default()),
        "obj" => save_obj(scene, path),
        other => Err(Error::InvalidInput(format!(
            "unsupported output format `{other}` (use .glb or .obj)"
        ))),
    }
}

fn ext(path: &Path) -> String {
    model::extension(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glam::{Mat4, Vec2, Vec3, Vec4};
    use crate::{Instance, Joint, Mesh, MorphTarget, Skeleton, Skin, Transform};

    fn sample_scene() -> Scene {
        let mut m = Mesh::new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(1.0, 1.0, 0.0)],
            vec![0, 1, 2, 2, 1, 3],
        );
        m.material_ids = vec![0, 1];
        m.normals = Some(vec![Vec3::Z; 4]);
        m.uvs = vec![vec![Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::ONE]];
        m.colors = Some(vec![Vec4::ONE; 4]);
        m.skin = Some(Skin {
            joints: vec![[0, 1, 0, 0]; 4],
            weights: vec![[0.5, 0.5, 0.0, 0.0]; 4],
        });
        m.morph_targets = vec![MorphTarget {
            name: "up".into(),
            position_deltas: vec![Vec3::Z; 4],
            normal_deltas: None,
        }];
        let mut s = Scene::from_mesh(m);
        s.materials[1].name = "second".into();
        s.skeletons.push(Skeleton {
            name: "rig".into(),
            joints: vec![
                Joint {
                    name: "root".into(),
                    parent: None,
                    inverse_bind: Mat4::IDENTITY,
                    rest: Transform::IDENTITY,
                },
                Joint {
                    name: "tip".into(),
                    parent: Some(0),
                    inverse_bind: Mat4::from_translation(-Vec3::Y),
                    rest: Transform {
                        translation: Vec3::Y,
                        ..Transform::IDENTITY
                    },
                },
            ],
            animations: Vec::new(),
        });
        s.instances[0] = Instance {
            name: "quad".into(),
            mesh: 0,
            transform: Mat4::from_translation(Vec3::X),
            skeleton: Some(0),
        };
        s
    }

    #[test]
    fn glb_roundtrip() {
        let s = sample_scene();
        let dir = std::env::temp_dir().join("farthing_io_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("rt.glb");
        save(&s, &p).unwrap();
        let (back, mats) = load_gltf(&p).unwrap();
        assert_eq!(back.triangle_count(), 2);
        assert_eq!(mats.len(), 2);
        assert_eq!(back.materials[1].name, "second");
        let m = &back.meshes[back.instances[0].mesh];
        m.validate().unwrap();
        assert!(m.skin.is_some() && m.normals.is_some() && m.colors.is_some());
        assert_eq!(m.morph_targets.len(), 1);
        assert_eq!(back.skeletons[0].joints.len(), 2);
        assert_eq!(back.skeletons[0].joints[1].parent, Some(0));
        let ib = back.skeletons[0].joints[1].inverse_bind;
        assert!((ib.w_axis.truncate() + Vec3::Y).length() < 1e-5);
        assert!((back.bounds().min.x - 1.0).abs() < 1e-5);
    }

    #[test]
    fn glb_roundtrip_in_memory() {
        let s = sample_scene();
        let bytes = glb_bytes(&s, &ExportTextures::default()).unwrap();
        let (back, mats) = load_gltf_slice(&bytes).unwrap();
        assert_eq!(back.triangle_count(), 2);
        assert_eq!(mats.len(), 2);
        assert_eq!(back.skeletons[0].joints.len(), 2);
    }

    fn glb_json(glb: &[u8]) -> serde_json::Value {
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&glb[20..20 + json_len]).unwrap()
    }

    /// Skinned and morphed: positions stay float, everything else quantizes and compresses.
    #[test]
    fn compact_glb_roundtrip_skinned() {
        let s = sample_scene();
        for opts in [
            GlbOptions::compact(),
            GlbOptions::compact_khr(),
            GlbOptions {
                quantize: true,
                ..Default::default()
            },
            GlbOptions {
                compress: true,
                ..Default::default()
            },
            GlbOptions {
                compress: true,
                codec: MeshoptCodec::Khr { level: 0 },
                ..Default::default()
            },
            GlbOptions {
                optimize: true,
                ..Default::default()
            },
        ] {
            let bytes = glb_bytes_with(&s, &ExportTextures::default(), &opts).unwrap();
            let (back, mats) = load_gltf_slice(&bytes).unwrap();
            assert_eq!(back.triangle_count(), 2);
            assert_eq!(mats.len(), 2);
            let m = &back.meshes[back.instances[0].mesh];
            m.validate().unwrap();
            assert!(m.skin.is_some() && m.colors.is_some() && m.uvs.len() == 1);
            assert_eq!(m.morph_targets.len(), 1);
            assert!(
                m.normals
                    .as_ref()
                    .unwrap()
                    .iter()
                    .all(|n| n.dot(Vec3::Z) > 0.999)
            );
            assert!((back.bounds().min.x - 1.0).abs() < 1e-5);
            let mut uvs = m.uvs[0]
                .iter()
                .map(|u| (u * 2.0).round())
                .collect::<Vec<_>>();
            uvs.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
            uvs.dedup();
            assert_eq!(
                uvs,
                [Vec2::ZERO, Vec2::Y * 2.0, Vec2::X * 2.0, Vec2::ONE * 2.0]
            );
            let colors = m.colors.as_ref().unwrap();
            assert!(
                colors
                    .iter()
                    .all(|c| (*c - Vec4::ONE).abs().max_element() < 1e-3)
            );
        }
    }

    /// Animation keys and inverse bind matrices compress too: exact without quantization,
    /// through the quaternion and exponential filters with it, under both extensions.
    #[test]
    fn compressed_glb_animation_roundtrip() {
        use crate::anim::{Animation, Curve, Interpolation, Track};
        use crate::glam::Quat;
        let mut s = sample_scene();
        let times: Vec<f32> = (0..30).map(|i| i as f32 / 30.0).collect();
        let mut track = Track::new(1);
        track.translation = Some(Curve {
            interpolation: Interpolation::Linear,
            times: times.clone(),
            values: times
                .iter()
                .map(|t| Vec3::new(t.sin() * 3.0, 1.0 + t * 0.25, -0.01 * t))
                .collect(),
        });
        track.rotation = Some(Curve {
            interpolation: Interpolation::Linear,
            times: times.clone(),
            values: times
                .iter()
                .map(|t| Quat::from_euler(glam::EulerRot::XYZ, t * 2.0, -t, t * 0.5))
                .collect(),
        });
        track.scale = Some(Curve {
            interpolation: Interpolation::Step,
            times: times.clone(),
            values: times.iter().map(|t| Vec3::splat(1.0 + t)).collect(),
        });
        s.skeletons[0].animations.push(Animation {
            name: "wave".into(),
            tracks: vec![track],
        });
        for (opts, ext, tolerance) in [
            (
                GlbOptions {
                    compress: true,
                    ..Default::default()
                },
                "EXT_meshopt_compression",
                0.0_f32,
            ),
            (
                GlbOptions {
                    compress: true,
                    codec: MeshoptCodec::KHR,
                    ..Default::default()
                },
                "KHR_meshopt_compression",
                0.0,
            ),
            (GlbOptions::compact(), "EXT_meshopt_compression", 1e-3),
            (GlbOptions::compact_khr(), "KHR_meshopt_compression", 1e-3),
        ] {
            let bytes = glb_bytes_with(&s, &ExportTextures::default(), &opts).unwrap();
            let doc = glb_json(&bytes);
            assert_eq!(
                doc["extensionsRequired"]
                    .as_array()
                    .unwrap()
                    .last()
                    .unwrap(),
                ext
            );
            assert_eq!(doc["buffers"][1]["extensions"][ext]["fallback"], true);
            // Only vertex attributes carry a stride, and every view but images is compressed.
            for v in doc["bufferViews"].as_array().unwrap() {
                assert!(v["extensions"][ext].is_object(), "{v}");
                assert_eq!(v["byteStride"].is_null(), v["target"] != 34962, "{v}");
            }
            let (back, _) = load_gltf_slice(&bytes).unwrap();
            let (a, b) = (&s.skeletons[0], &back.skeletons[0]);
            assert_eq!(a.joints[1].inverse_bind, b.joints[1].inverse_bind);
            let (ta, tb) = (&a.animations[0].tracks[0], &b.animations[0].tracks[0]);
            let (ra, rb) = (ta.rotation.as_ref().unwrap(), tb.rotation.as_ref().unwrap());
            assert_eq!(ra.times, rb.times);
            for (x, y) in ra.values.iter().zip(&rb.values) {
                assert!(x.dot(*y).abs() > 1.0 - tolerance.max(1e-6), "{x} {y}");
            }
            for (ca, cb) in [
                (
                    ta.translation.as_ref().unwrap(),
                    tb.translation.as_ref().unwrap(),
                ),
                (ta.scale.as_ref().unwrap(), tb.scale.as_ref().unwrap()),
            ] {
                assert_eq!(ca.interpolation, cb.interpolation);
                for (x, y) in ca.values.iter().zip(&cb.values) {
                    assert!(
                        (*x - *y).abs().max_element() <= tolerance * x.abs().max_element().max(1.0),
                        "{x} {y}"
                    );
                }
            }
        }
    }

    /// A static terrain-like grid: 12-bit positions through the exponential filter, u16
    /// indices, octahedral normals, meshopt compression; every vertex comes back within
    /// quantization error and the node keeps its transform.
    #[test]
    fn compact_glb_roundtrip_grid() {
        let n = 24;
        let mut p = Vec::new();
        let mut uv = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let (fx, fy) = (x as f32 / (n - 1) as f32, y as f32 / (n - 1) as f32);
                p.push(Vec3::new(
                    fx * 10.0 - 3.0,
                    (fx * 7.0).sin() * (fy * 5.0).cos(),
                    fy * 6.0,
                ));
                uv.push(Vec2::new(fx, fy));
            }
        }
        let mut idx = Vec::new();
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i = (y * n + x) as u32;
                let n = n as u32;
                idx.extend([i, i + n, i + 1, i + 1, i + n, i + n + 1]);
            }
        }
        let mut m = Mesh::new(p.clone(), idx);
        assert_eq!(m.compute_normals(180.0), 0);
        m.uvs = vec![uv];
        let normals = m.normals.clone().unwrap();
        let mut s = Scene::from_mesh(m);
        s.instances[0].transform = Mat4::from_translation(Vec3::new(5.0, 0.0, -2.0));

        let plain = glb_bytes(&s, &ExportTextures::default()).unwrap();
        let compact =
            glb_bytes_with(&s, &ExportTextures::default(), &GlbOptions::compact()).unwrap();
        assert!(
            compact.len() * 2 < plain.len(),
            "{} vs {}",
            compact.len(),
            plain.len()
        );

        // The newer codec (version 1, level 3) beats the first on the same data.
        let khr =
            glb_bytes_with(&s, &ExportTextures::default(), &GlbOptions::compact_khr()).unwrap();
        assert!(
            khr.len() < compact.len(),
            "{} vs {}",
            khr.len(),
            compact.len()
        );
        let (back, _) = load_gltf_slice(&khr).unwrap();
        assert_eq!(back.triangle_count(), s.triangle_count());

        let doc = glb_json(&compact);
        for ext in ["KHR_mesh_quantization", "EXT_meshopt_compression"] {
            assert!(
                doc["extensionsRequired"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|e| e == ext)
            );
        }
        let prim = &doc["meshes"][0]["primitives"][0];
        let component = |a: &serde_json::Value| {
            doc["accessors"][a.as_u64().unwrap() as usize]["componentType"].clone()
        };
        assert_eq!(component(&prim["indices"]), 5123);
        assert_eq!(component(&prim["attributes"]["POSITION"]), 5126);
        assert_eq!(component(&prim["attributes"]["NORMAL"]), 5120);
        let filters: Vec<_> = doc["bufferViews"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v["extensions"]["EXT_meshopt_compression"]["filter"].as_str())
            .collect();
        assert!(filters.contains(&"EXPONENTIAL") && filters.contains(&"OCTAHEDRAL"));

        let (back, _) = load_gltf_slice(&compact).unwrap();
        assert_eq!(back.triangle_count(), s.triangle_count());
        let inst = &back.instances[0];
        let bm = &back.meshes[inst.mesh];
        bm.validate().unwrap();
        assert_eq!(bm.vertex_count(), p.len());
        assert_eq!(inst.transform, s.instances[0].transform);
        // 12 bits of mantissa on the largest coordinate, 7.
        let tolerance = 8.0 / 2048.0;
        for (i, &q) in bm.positions.iter().enumerate() {
            let w = inst.transform.transform_point3(q) - Vec3::new(5.0, 0.0, -2.0);
            let (j, d) = p
                .iter()
                .enumerate()
                .map(|(j, o)| (j, o.distance(w)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert!(d < tolerance, "vertex {i} is {d} away");
            let nb = inst
                .transform
                .transform_vector3(bm.normals.as_ref().unwrap()[i])
                .normalize();
            assert!(nb.dot(normals[j]) > 0.99);
        }
    }

    /// Settings files: fields left out take their defaults, and the low-end bits are the
    /// defaults.
    #[test]
    fn glb_options_serialize() {
        let o: GlbOptions =
            serde_json::from_str(r#"{ "quantize": true, "bits": { "position": 14 } }"#).unwrap();
        assert!(o.quantize && !o.compress);
        assert_eq!(o.bits.position, 14);
        assert_eq!(o.bits.normal, GlbOptions::LOW_END.normal);
        assert_eq!(o.order, TriangleOrder::Strip);
        let khr = GlbOptions::compact_khr();
        let text = serde_json::to_string(&khr).unwrap();
        assert_eq!(serde_json::from_str::<GlbOptions>(&text).unwrap(), khr);
        assert_eq!(GlbOptions::compact().bits, GlbOptions::LOW_END);
    }

    /// `compress_glb` re-encodes any GLB, compressed already or not, the same way each time,
    /// and reports each stream.
    #[test]
    fn compress_glb_reencodes() {
        let s = sample_scene();
        let plain = glb_bytes(&s, &ExportTextures::default()).unwrap();
        let ext = compress_glb(&plain, &GlbOptions::compact()).unwrap();
        let (khr, report) = compress_glb_report(&ext, &GlbOptions::compact_khr()).unwrap();
        let again = compress_glb(&ext, &GlbOptions::compact_khr()).unwrap();
        assert!(
            khr == again,
            "the same input and options give the same bytes"
        );
        assert_eq!(report.bytes_after, khr.len());
        assert!(!report.views.is_empty());
        assert!(
            glb_json(&khr)["extensionsRequired"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e == "KHR_meshopt_compression")
        );
        let (back, _) = load_gltf_slice(&khr).unwrap();
        assert_eq!(back.triangle_count(), 2);
        assert!(compress_glb(b"not a glb", &GlbOptions::compact()).is_err());
    }

    /// A `.gltf` whose buffer is a separate file, resolved by name (as from a zip archive),
    /// and the same buffer embedded as a base64 data URI.
    #[test]
    fn gltf_external_and_data_uri_buffers() {
        let glb = glb_bytes(&sample_scene(), &ExportTextures::default()).unwrap();
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let mut doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
        let bin = glb[20 + json_len + 8..].to_vec();

        doc["buffers"][0]["uri"] = "my%20mesh.bin".into();
        let text = serde_json::to_vec(&doc).unwrap();
        let (back, _) =
            load_gltf_with(&text, |name| (name == "my mesh.bin").then(|| bin.clone())).unwrap();
        assert_eq!(back.triangle_count(), 2);
        assert!(
            load_gltf_slice(&text).is_err(),
            "external file without a resolver"
        );

        let b64 = {
            const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut s = String::new();
            for c in bin.chunks(3) {
                let n = (c[0] as u32) << 16
                    | (*c.get(1).unwrap_or(&0) as u32) << 8
                    | *c.get(2).unwrap_or(&0) as u32;
                for k in 0..4 {
                    s.push(if k <= c.len() {
                        T[(n >> (18 - 6 * k) & 63) as usize] as char
                    } else {
                        '='
                    });
                }
            }
            s
        };
        doc["buffers"][0]["uri"] = format!("data:application/octet-stream;base64,{b64}").into();
        let (back, _) = load_gltf_slice(&serde_json::to_vec(&doc).unwrap()).unwrap();
        assert_eq!(back.triangle_count(), 2);
    }

    /// A quad drawn twice, with u16 normalized UVs on set 0 (`KHR_mesh_quantization`, decoded
    /// by polysmelt) and float UVs on set 1: with a material whose texture transforms bake into
    /// both sets, and with one whose rotated transform cannot (it is ignored).
    #[test]
    fn texture_transforms_bake_into_uvs() {
        use serde_json::json;
        const TRANSFORM: &str = "KHR_texture_transform";
        const QUANTIZATION: &str = "KHR_mesh_quantization";
        let uv = [[0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let mut bin = Vec::new();
        for [u, v] in uv {
            bin.extend([u, v, 0.0f32].iter().flat_map(|f| f.to_le_bytes()));
        }
        for [u, v] in uv {
            bin.extend(
                [u, v]
                    .map(|f| (f * 65535.0) as u16)
                    .iter()
                    .flat_map(|q| q.to_le_bytes()),
            );
        }
        for [u, v] in uv {
            bin.extend([u, v].iter().flat_map(|f| f.to_le_bytes()));
        }
        let prim = |material: u32| json!({ "attributes": { "POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 2 }, "indices": 3, "material": material });
        bin.extend([0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()));
        let transform = json!({ "offset": [0.5, 0.25], "scale": [2.0, 4.0] });
        let doc = json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": [TRANSFORM, QUANTIZATION],
            "extensionsRequired": [TRANSFORM, QUANTIZATION],
            "buffers": [{ "uri": "b.bin", "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 48 },
                { "buffer": 0, "byteOffset": 48, "byteLength": 16 },
                { "buffer": 0, "byteOffset": 64, "byteLength": 32 },
                { "buffer": 0, "byteOffset": 96, "byteLength": 12 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                  "min": [0, 0, 0], "max": [1, 1, 0] },
                { "bufferView": 1, "componentType": 5123, "normalized": true, "count": 4, "type": "VEC2" },
                { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR" }
            ],
            "materials": [
                {
                    "pbrMetallicRoughness": {
                        "baseColorTexture": { "index": 0, "extensions": { TRANSFORM: transform } }
                    },
                    "normalTexture": { "index": 0, "extensions": { TRANSFORM: transform } },
                    "emissiveTexture": {
                        "index": 0,
                        "extensions": { TRANSFORM: { "offset": [1.0, 0.0], "texCoord": 1 } }
                    }
                },
                {
                    "pbrMetallicRoughness": {
                        "baseColorTexture": {
                            "index": 0,
                            "extensions": { TRANSFORM: { "offset": [0.5, 0.0], "rotation": 0.3 } }
                        }
                    }
                }
            ],
            "textures": [{ "source": 0 }],
            "images": [{ "uri": "t.png" }],
            "meshes": [{ "primitives": [prim(0), prim(1)] }],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }]
        });
        let text = serde_json::to_vec(&doc).unwrap();
        let (scene, _) =
            load_gltf_with(&text, |name| (name == "b.bin").then(|| bin.clone())).unwrap();
        let m = &scene.meshes[0];
        m.validate().unwrap();
        assert_eq!(m.uvs.len(), 2);
        // Each primitive's corners, by material.
        let corners = |set: usize, material: u32| -> Vec<Vec2> {
            let mut c: Vec<Vec2> = m
                .indices
                .chunks_exact(3)
                .zip(&m.material_ids)
                .filter(|(_, id)| **id == material)
                .flat_map(|(t, _)| t.iter().map(|&i| m.uvs[set][i as usize]))
                .collect();
            c.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
            c.dedup_by(|a, b| a.distance(*b) < 1e-4);
            c
        };
        let want = |f: fn(Vec2) -> Vec2| -> Vec<Vec2> {
            let mut w: Vec<Vec2> = uv.iter().map(|&p| f(Vec2::from_array(p))).collect();
            w.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
            w
        };
        let near = |a: Vec<Vec2>, b: Vec<Vec2>| {
            let ok = a.len() == b.len() && a.iter().zip(&b).all(|(p, q)| p.distance(*q) < 1e-4);
            assert!(ok, "{a:?} vs {b:?}");
        };
        near(
            corners(0, 0),
            want(|p| p * Vec2::new(2.0, 4.0) + Vec2::new(0.5, 0.25)),
        );
        near(corners(1, 0), want(|p| p + Vec2::X));
        near(corners(0, 1), want(|p| p));
        near(corners(1, 1), want(|p| p));
    }

    #[test]
    fn obj_roundtrip() {
        let s = sample_scene();
        let p = std::env::temp_dir().join("farthing_io_rt.obj");
        save(&s, &p).unwrap();
        let back = load(&p).unwrap();
        assert_eq!(back.triangle_count(), 2);
        back.meshes[0].validate().unwrap();
    }
}
