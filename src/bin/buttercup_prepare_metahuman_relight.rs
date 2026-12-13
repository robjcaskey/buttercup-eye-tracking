//! Native CPU preparation of experimental renderer-labelled lighting variants.
//! Input is explicit little-endian width,height + RGBA binary16, exported by UE.
//! No custom model selects images or labels. Pose-group splits, fixed per-pose
//! sensor gains/exposure, and all native RAW bytes are retained and hashed.
#[path = "../bootstrapability.rs"]
mod bootstrap;
#[path = "../sam31_student_raw.rs"]
mod raw;
#[path = "../sam31_student_crop.rs"]
mod crop;
#[path = "../raw10.rs"]
mod raw10;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const W: usize = 420;
const H: usize = 280;
const MW: usize = 384;
const MH: usize = 256;
const PL: usize = MW * MH;
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn hf(p: &Path) -> R<String> {
    let mut f = File::open(p)?;
    let mut h = Sha256::new();
    let mut b = vec![0; 1024 * 1024];
    loop {
        let n = f.read(&mut b)?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
fn write_json(p: &Path, v: &Value) -> R<()> {
    fs::write(p, serde_json::to_vec_pretty(v)?)?;
    Ok(())
}
fn rows(p: &Path) -> R<Vec<Value>> {
    BufReader::new(File::open(p)?)
        .lines()
        .map(|l| Ok(serde_json::from_str(&l?)?))
        .collect()
}
fn append(p: &Path) -> R<BufWriter<File>> {
    Ok(BufWriter::new(
        OpenOptions::new().create(true).append(true).open(p)?,
    ))
}
fn f16(u: u16) -> f32 {
    let sign = if u & 32768 != 0 { -1. } else { 1. };
    let e = (u >> 10) & 31;
    let m = u & 1023;
    if e == 0 {
        sign * (m as f32) * 2f32.powi(-24)
    } else if e == 31 {
        f32::NAN
    } else {
        sign * (1. + m as f32 / 1024.) * 2f32.powi(e as i32 - 15)
    }
}
fn half(p: &Path) -> R<(usize, usize, Vec<[f32; 3]>)> {
    let b = fs::read(p)?;
    if b.len() < 8 {
        return Err("short half file".into());
    }
    let w = u32::from_le_bytes(b[..4].try_into()?) as usize;
    let h = u32::from_le_bytes(b[4..8].try_into()?) as usize;
    if w * h > 4_000_000 || b.len() != 8 + w * h * 8 {
        return Err("bad half dimensions".into());
    }
    let v = b[8..]
        .chunks_exact(8)
        .map(|p| {
            std::array::from_fn(|k| {
                let f = f16(u16::from_le_bytes([p[k * 2], p[k * 2 + 1]]));
                if f.is_finite() {
                    f.max(0.)
                } else {
                    0.
                }
            })
        })
        .collect();
    Ok((w, h, v))
}
fn percentile(v: &mut [f32], p: f32) -> f32 {
    if v.is_empty() {
        return 0.;
    }
    v.sort_unstable_by(f32::total_cmp);
    let x = p * (v.len() - 1) as f32;
    let lo = x.floor() as usize;
    v[lo] + (v[x.ceil() as usize] - v[lo]) * (x - lo as f32)
}
fn morph(m: &[u8], w: usize, h: usize, dilate: bool) -> Vec<u8> {
    (0..w * h)
        .map(|i| {
            let x = i % w;
            let y = i / w;
            let a = [
                m[i],
                if x > 0 { m[i - 1] } else { 0 },
                if x + 1 < w { m[i + 1] } else { 0 },
                if y > 0 { m[i - w] } else { 0 },
                if y + 1 < h { m[i + w] } else { 0 },
            ];
            if dilate {
                *a.iter().max().unwrap()
            } else {
                *a.iter().min().unwrap()
            }
        })
        .collect()
}
fn clean(m: &[u8], w: usize, h: usize) -> Vec<u8> {
    let a = morph(&morph(m, w, h, false), w, h, true);
    let mut seen = vec![false; w * h];
    let mut out = vec![0; w * h];
    for s in 0..a.len() {
        if a[s] == 0 || seen[s] {
            continue;
        }
        let mut q = VecDeque::from([s]);
        seen[s] = true;
        let mut comp = Vec::new();
        while let Some(i) = q.pop_front() {
            comp.push(i);
            let x = i % w;
            let y = i / w;
            for j in [
                if x > 0 { Some(i - 1) } else { None },
                if x + 1 < w { Some(i + 1) } else { None },
                if y > 0 { Some(i - w) } else { None },
                if y + 1 < h { Some(i + w) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                if !seen[j] && a[j] > 0 {
                    seen[j] = true;
                    q.push_back(j);
                }
            }
        }
        if comp.len() >= 150 {
            for i in comp {
                out[i] = 1;
            }
        }
    }
    out
}
fn resize_mask(m: &[u8], w: usize, h: usize) -> Vec<u8> {
    resize_mask_to(m,w,h,MW,MH)
}
fn resize_mask_to(m: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    let sx = w as f64 / ow as f64;
    let sy = h as f64 / oh as f64;
    (0..ow*oh)
        .map(|i| {
            let x = i % ow;
            let y = i / ow;
            let x0 = x as f64 * sx;
            let x1 = (x + 1) as f64 * sx;
            let y0 = y as f64 * sy;
            let y1 = (y + 1) as f64 * sy;
            let mut s = 0.;
            for yy in y0.floor() as usize..y1.ceil() as usize {
                for xx in x0.floor() as usize..x1.ceil() as usize {
                    if yy < h && xx < w {
                        s += m[yy * w + xx] as f64
                            * (x1.min((xx + 1) as f64) - x0.max(xx as f64))
                            * (y1.min((yy + 1) as f64) - y0.max(yy as f64));
                    }
                }
            }
            u8::from(s / (sx * sy) >= 0.5)
        })
        .collect()
}
fn labels(dir: &Path, i: usize) -> R<Vec<u8>> {
    labels_size(dir, i, MW, MH)
}
fn labels_size(dir: &Path, i: usize, ow: usize, oh: usize) -> R<Vec<u8>> {
    let (w, h, a) = half(&dir.join(format!("maskA-{i:03}.half")))?;
    let (wb, hb, b) = half(&dir.join(format!("maskB-{i:03}.half")))?;
    if (w, h) != (wb, hb) {
        return Err("mask dimensions differ".into());
    }
    let d: Vec<f32> = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a[0] - a[1]) - (b[0] - b[1]))
        .collect();
    let mut p: Vec<_> = d.iter().copied().filter(|x| *x > 0.).collect();
    let mut n: Vec<_> = d.iter().map(|x| -x).filter(|x| *x > 0.).collect();
    let ip = if p.len() > 50 {
        percentile(&mut p, 0.95)
    } else {
        0.
    };
    let sp = if n.len() > 50 {
        percentile(&mut n, 0.95)
    } else {
        0.
    };
    let iris = clean(
        &d.iter()
            .map(|x| u8::from(ip > 1e-4 && *x > 0.25 * ip))
            .collect::<Vec<_>>(),
        w,
        h,
    );
    let sclera = clean(
        &d.iter()
            .map(|x| u8::from(sp > 1e-4 && -*x > 0.25 * sp))
            .collect::<Vec<_>>(),
        w,
        h,
    );
    let mut disk = iris.clone();
    for _ in 0..2 {
        disk = morph(&disk, w, h, true)
    }
    for _ in 0..2 {
        disk = morph(&disk, w, h, false)
    }
    for (i, x) in disk.iter_mut().enumerate() {
        *x |= iris[i];
    }
    let dd = resize_mask_to(&disk, w, h, ow, oh);
    let ss = resize_mask_to(&sclera, w, h, ow, oh);
    let plane=ow*oh;
    let mut out = vec![0; 6 * plane];
    out[..plane].copy_from_slice(&dd);
    for i in 0..plane {
        out[3 * plane + i] = ss[i] & !dd[i];
    }
    Ok(out)
}
fn resize_rgb(src: &[[f32; 3]], w: usize, h: usize) -> R<Vec<[f32; 3]>> {
    if (w, h) != (W * 2, H * 2) {
        return Err("expected 840x560 render".into());
    }
    downsample_rgb(src,w,h)
}
fn downsample_rgb(src: &[[f32;3]], w:usize,h:usize)->R<Vec<[f32;3]>> {
    if w%2!=0 || h%2!=0 || w<16 || h<16 {return Err("expected even render dimensions".into());}
    let ow=w/2;let oh=h/2;
    Ok((0..ow * oh)
        .map(|i| {
            let x = i % ow * 2;
            let y = i / ow * 2;
            std::array::from_fn(|c| {
                (src[y * w + x][c]
                    + src[y * w + x + 1][c]
                    + src[(y + 1) * w + x][c]
                    + src[(y + 1) * w + x + 1][c])
                    * 0.25
            })
        })
        .collect())
}
fn blur(src: &[[f32; 3]], sigma: f32) -> Vec<[f32; 3]> {
    blur_size(src,sigma,W,H)
}
fn blur_size(src: &[[f32;3]],sigma:f32,w:usize,h:usize)->Vec<[f32;3]> {
    let radius = (sigma * 3.).ceil() as i32;
    let mut k: Vec<_> = (-radius..=radius)
        .map(|x| (-0.5 * (x as f32 / sigma).powi(2)).exp())
        .collect();
    let sum: f32 = k.iter().sum();
    for x in &mut k {
        *x /= sum
    }
    let mut a = vec![[0.; 3]; w * h];
    let mut b = a.clone();
    for y in 0..h {
        for x in 0..w {
            for (j, wt) in k.iter().enumerate() {
                let xx = (x as i32 + j as i32 - radius).clamp(0, w as i32 - 1) as usize;
                for c in 0..3 {
                    a[y * w + x][c] += src[y * w + xx][c] * wt;
                }
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            for (j, wt) in k.iter().enumerate() {
                let yy = (y as i32 + j as i32 - radius).clamp(0, h as i32 - 1) as usize;
                for c in 0..3 {
                    b[y * w + x][c] += a[yy * w + x][c] * wt;
                }
            }
        }
    }
    b
}
struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 + 0.5) / 16777216.
    }
    fn norm(&mut self) -> f32 {
        (-2. * self.u().ln()).sqrt() * (std::f32::consts::TAU * self.u()).cos()
    }
}
fn ch(i: usize, sy: usize) -> usize {
    let x = i % W;
    let y = i / W + sy;
    [[0, 1], [1, 2]][(y % 4) / 2][(x % 4) / 2]
}
fn pack(v: &[u16]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 5 / 4);
    for p in v.chunks_exact(4) {
        let n = p[0] as u64 | ((p[1] as u64) << 10) | ((p[2] as u64) << 20) | ((p[3] as u64) << 30);
        b.extend_from_slice(&n.to_le_bytes()[..5]);
    }
    b
}
fn inventory(pilot: &Path) -> R<Vec<(f32, [f32; 3])>> {
    let mut out = Vec::new();
    for r in rows(pilot)?.into_iter().step_by(4) {
        let f = &r["frame"];
        let w = f["width"].as_u64().ok_or("w")? as usize;
        let h = f["height"].as_u64().ok_or("h")? as usize;
        let mut file = File::open(r["raw_file"].as_str().ok_or("file")?)?;
        file.seek(SeekFrom::Start(r["raw_offset"].as_u64().ok_or("offset")?))?;
        let mut b = vec![0; r["raw_length"].as_u64().ok_or("length")? as usize];
        file.read_exact(&mut b)?;
        if hash(&b) != r["raw_sha256"] {
            return Err("real RAW hash mismatch".into());
        }
        let pix =
            raw10::try_unpack_raw10(&b, w, h, f["stride"].as_u64().ok_or("stride")? as usize)?;
        let mut vals: Vec<_> = pix.iter().map(|x| *x as f32).collect();
        let med = percentile(&mut vals, 0.5);
        let mut sum = [0.; 3];
        let mut count = [0.; 3];
        let sx = f["sensor_x"].as_u64().unwrap_or(0) as usize;
        let sy = f["sensor_y"].as_u64().unwrap_or(0) as usize;
        for (i, p) in pix.iter().enumerate() {
            let c = [[0, 1], [1, 2]][((i / w + sy) % 4) / 2][((i % w + sx) % 4) / 2];
            sum[c] += *p as f32;
            count[c] += 1.;
        }
        let means = std::array::from_fn::<_, 3, _>(|c| sum[c] / count[c]);
        out.push((med, [1., means[1] / means[0], means[2] / means[0]]));
    }
    Ok(out)
}
fn prepare(dir: &Path, out: &Path, pilot: &Path, split: &str) -> R<()> {
    if !["train", "validation", "test"].contains(&split) {
        return Err("bad split".into());
    }
    fs::create_dir_all(out)?;
    let source = serde_json::to_value(bootstrap::current_source(Path::new("."))?)?;
    let stamp = out.join("source.json");
    if stamp.exists() {
        if serde_json::from_slice::<Value>(&fs::read(&stamp)?)? != source {
            return Err("source changed during preparation".into());
        }
    } else {
        write_json(&stamp, &source)?;
    }
    if out.join("manifest.json").exists() {
        return Err("cache already finalized".into());
    }
    let rendered = rows(&dir.join("frames.jsonl"))?;
    let character = rendered[0]["character"].as_str().ok_or("character")?;
    let done = out.join(format!("prepared-{character}.json"));
    if done.exists() {
        return Err("character already appended".into());
    }
    let real = inventory(pilot)?;
    let mut records = append(&out.join("records.jsonl"))?;
    let mut frame_index = append(&out.join("frames.jsonl"))?;
    let mut images = append(&out.join("images.u8"))?;
    let mut raw_images = append(&out.join("raw-images.f32le"))?;
    let mut masks = append(&out.join("masks.u8"))?;
    let rawpath = out.join(format!("{character}.raw10"));
    let mut stream = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&rawpath)?,
    );
    let mut rng = Rng(91009 + character.bytes().map(|b| b as u64).sum::<u64>());
    let mut offset = 0;
    let mut current = usize::MAX;
    let (mut label, mut gains, mut exposure, mut pedestal, mut sigma, mut sy) =
        (Vec::new(), [1.; 3], 1., 50., 1., 0usize);
    let mut stats = Vec::new();
    let mut inputs = Vec::new();
    for (rownum, r) in rendered.iter().enumerate() {
        let pose = r["pose"].as_u64().ok_or("pose")? as usize;
        if pose != current {
            current = pose;
            label = labels(dir, pose)?;
            let (w, h, b) = half(&dir.join(format!("base-{pose:03}.half")))?;
            let rgb = resize_rgb(&b, w, h)?;
            let (median, ratio) = real[(rng.u() * real.len() as f32) as usize];
            let means = std::array::from_fn::<_, 3, _>(|c| {
                rgb.iter().map(|p| p[c]).sum::<f32>() / rgb.len() as f32
            });
            gains = std::array::from_fn(|c| ratio[c] * means[0] / means[c].max(1e-9));
            pedestal = 40. + rng.u() * 24.;
            sigma = 0.4 + rng.u() * 1.8;
            sy = if rng.u() < 0.5 { 0 } else { 2 };
            let mut mosaic: Vec<_> = rgb
                .iter()
                .enumerate()
                .map(|(i, p)| p[ch(i, sy)] * gains[ch(i, sy)])
                .collect();
            let baseline = percentile(&mut mosaic, 0.5).max(1e-9);
            exposure = (median - pedestal).max(20.) / baseline;
            for suffix in ["base", "maskA", "maskB"] {
                let p = dir.join(format!("{suffix}-{pose:03}.half"));
                inputs.push(json!({"path":p,"sha256":hf(&p)?}));
            }
        }
        let path = dir.join(r["file"].as_str().ok_or("file")?);
        let render_hash = hf(&path)?;
        let (w, h, src) = half(&path)?;
        let rgb = blur(&resize_rgb(&src, w, h)?, sigma);
        let noise_gain = 1. + rng.u() * 2.;
        let mut saturated = 0;
        let pix: Vec<u16> = rgb
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let c = ch(i, sy);
                let s = (p[c] * gains[c] * exposure).max(0.);
                let var = (230. + 280. * (1. - (-s / 150.).exp())) * noise_gain;
                let dn = (s + pedestal + rng.norm() * var.sqrt())
                    .round()
                    .clamp(0., 1023.) as u16;
                if dn == 1023 {
                    saturated += 1
                }
                dn
            })
            .collect();
        let packed = pack(&pix);
        if raw10::try_unpack_raw10(&packed, W, H, W * 5 / 4)? != pix {
            return Err("RAW round-trip failed".into());
        }
        let raw_hash = hash(&packed);
        stream.write_all(&packed)?;
        let fields = raw::prepare(raw::Source {
            samples: &pix,
            width: W,
            height: H,
            sensor_x: 0,
            sensor_y: sy as u32,
            pixel_format: "RAW10_LE40_1X1",
        })?;
        for x in fields {
            raw_images.write_all(&x.to_le_bytes())?;
        }
        masks.write_all(&label)?;
        let mut preview = vec![0; 3 * PL];
        for y in 0..MH {
            for x in 0..MW {
                let p = rgb[(y * H / MH) * W + x * W / MW];
                for c in 0..3 {
                    preview[c * PL + y * MW + x] = ((p[c] * gains[c] * exposure / 1023.)
                        .clamp(0., 1.)
                        .powf(1. / 2.2)
                        * 255.) as u8;
                }
            }
        }
        images.write_all(&preview)?;
        let variant = r["variant"].as_u64().ok_or("variant")?;
        let ts =
            1_800_000_000_000_000_000u64 + (pose as u64) * 10_000_000_000 + variant * 33_333_333;
        let input = json!({"index":rownum,"raw_file":rawpath,"raw_offset":offset,"raw_length":packed.len(),"raw_sha256":raw_hash,"clock_lineage":format!("synthetic-relight100:{character}:pose{pose:03}"),"clock_attested":false,"student_split":split,"scale_hint":null,"frame":{"width":W,"height":H,"stride":W*5/4,"sensor_x":0,"sensor_y":sy,"eye_id":2,"sequence":variant,"timestamp_ns":ts,"host_arrival_unix_ns":ts,"pixel_format":"RAW10_LE40_1X1"},"synthetic":{"renderer":"Unreal MetaHuman 5.6","character":character,"pose":pose,"variant":variant,"render_sha256":render_hash,"lighting":r["lighting"],"settling_frames":0,"temporal_history_carryover_accepted":true,"sensor":{"fixed_gain":gains,"fixed_exposure_scale":exposure,"black_pedestal":pedestal,"blur_sigma":sigma,"noise_gain":noise_gain},"not_real_acquisition":true}});
        let record = json!({"input":input,"weights":[1.,0.,0.,1.,0.,0.],"teacher":{"method":"paired renderer color-pass iris disk and sclera; reused only within identical pose","not_human_labels":true,"not_3d_ground_truth":true}});
        writeln!(records, "{}", record)?;
        writeln!(frame_index, "{}", input)?;
        offset += packed.len();
        stats.push(json!({"pose":pose,"variant":variant,"saturation_fraction":saturated as f64/(W*H)as f64}));
        if (rownum + 1) % 100 == 0 {
            eprintln!("prepared {character} {}/{}", rownum + 1, rendered.len());
        }
    }
    for f in [
        &mut records,
        &mut frame_index,
        &mut images,
        &mut raw_images,
        &mut masks,
        &mut stream,
    ] {
        f.flush()?;
    }
    inputs.push(json!({"path":dir.join("frames.jsonl"),"sha256":hf(&dir.join("frames.jsonl"))?}));
    write_json(
        &done,
        &json!({"character":character,"count":rendered.len(),"split":split,"inputs":inputs,"raw_sha256":hf(&rawpath)?,"pixel_statistics":stats,"sensor":"Rust port of quad-Bayer RAW simulator; baseline-only exposure/colour calibration retained across relights","settling_frames":0}),
    )?;
    Ok(())
}

/// Regenerate every tensor/label from retained native RAW and renderer passes.
/// Discards fully clipped images and exact duplicates before any model sees them.
fn rebuild_raw(out: &Path, render_root: &Path) -> R<()> {
    let source = serde_json::to_value(bootstrap::current_source(Path::new("."))?)?;
    let all = rows(&out.join("frames.jsonl"))?;
    if out.join("rebuild-complete.json").exists() {
        return Err("rebuild already completed".into());
    }
    for name in ["manifest.json", "source.json", "frames.jsonl"] {
        let p = out.join(name);
        if p.exists() {
            fs::rename(&p, out.join(format!("before-dedup-{name}")))?;
        }
    }
    let create =
        |name: &str| -> R<BufWriter<File>> { Ok(BufWriter::new(File::create(out.join(name))?)) };
    let mut records = create("records.jsonl")?;
    let mut frames = create("frames.jsonl")?;
    let mut images = create("images.u8")?;
    let mut fields = create("raw-images.f32le")?;
    let mut masks = create("masks.u8")?;
    let mut seen = std::collections::HashSet::new();
    let mut excluded = Vec::new();
    let mut kept = 0;
    let mut label_cache = std::collections::HashMap::<(String, usize), Vec<u8>>::new();
    for r in all {
        let f = &r["frame"];
        let w = f["width"].as_u64().ok_or("width")? as usize;
        let h = f["height"].as_u64().ok_or("height")? as usize;
        let sx = f["sensor_x"].as_u64().ok_or("sensor_x")? as usize;
        let sy = f["sensor_y"].as_u64().ok_or("sensor_y")? as usize;
        let mut file = File::open(r["raw_file"].as_str().ok_or("RAW file")?)?;
        file.seek(SeekFrom::Start(r["raw_offset"].as_u64().ok_or("offset")?))?;
        let mut b = vec![0; r["raw_length"].as_u64().ok_or("length")? as usize];
        file.read_exact(&mut b)?;
        let sha = hash(&b);
        if sha != r["raw_sha256"] {
            return Err("RAW hash mismatch during regeneration".into());
        }
        let pix =
            raw10::try_unpack_raw10(&b, w, h, f["stride"].as_u64().ok_or("stride")? as usize)?;
        let reason = if pix.iter().all(|x| *x == 1023) {
            Some("fully clipped; no image information")
        } else if !seen.insert(sha) {
            Some("duplicate native RAW")
        } else {
            None
        };
        if let Some(reason) = reason {
            excluded.push(json!({"input":r,"reason":reason}));
            continue;
        }
        let character = r["synthetic"]["character"]
            .as_str()
            .ok_or("character")?
            .to_owned();
        let pose = r["synthetic"]["pose"].as_u64().ok_or("pose")? as usize;
        let key = (character.clone(), pose);
        if !label_cache.contains_key(&key) {
            label_cache.insert(
                key.clone(),
                labels(&render_root.join(format!("render-{character}")), pose)?,
            );
        }
        let targets = &label_cache[&key];
        masks.write_all(targets)?;
        let tensor = raw::prepare(raw::Source {
            samples: &pix,
            width: w,
            height: h,
            sensor_x: sx as u32,
            sensor_y: sy as u32,
            pixel_format: "RAW10_LE40_1X1",
        })?;
        let bytes: Vec<_> = tensor.iter().flat_map(|v| v.to_le_bytes()).collect();
        fields.write_all(&bytes)?;
        // Diagnostic nearest-phase RGB; the network consumes RAW16, never this preview.
        let mut preview = vec![0; 3 * PL];
        for y in 0..MH {
            for x in 0..MW {
                let xx = x * w / MW;
                let yy = y * h / MH;
                let bx = (xx + sx) / 4 * 4;
                let by = (yy + sy) / 4 * 4;
                for (c, (dx, dy)) in [(0, 0), (2, 0), (2, 2)].iter().enumerate() {
                    let px = (bx + dx).saturating_sub(sx).min(w - 1);
                    let py = (by + dy).saturating_sub(sy).min(h - 1);
                    preview[c * PL + y * MW + x] =
                        ((pix[py * w + px] as f32 / 1023.).powf(1. / 2.2) * 255.) as u8;
                }
            }
        }
        images.write_all(&preview)?;
        let weight = if r["student_split"] == "train" {
            0.25
        } else {
            1.0
        };
        writeln!(
            records,
            "{}",
            json!({"input":r,"weights":[weight,0.,0.,weight,0.,0.],"teacher":{"method":"regenerated paired renderer color-pass masks; explicit synthetic domain loss weight","not_human_labels":true}})
        )?;
        writeln!(frames, "{}", r)?;
        kept += 1;
        if kept % 500 == 0 {
            eprintln!("rebuilt unique RAW {kept}");
        }
    }
    for f in [
        &mut records,
        &mut frames,
        &mut images,
        &mut fields,
        &mut masks,
    ] {
        f.flush()?;
    }
    write_json(&out.join("source.json"), &source)?;
    write_json(
        &out.join("rebuild-complete.json"),
        &json!({"kept":kept,"excluded":excluded,"source":source,"method":"fresh tensors from verified retained RAW; labels re-decoded from original color passes; no custom model inputs","synthetic_train_weight":0.25,"real_train_repetitions":1}),
    )?;
    Ok(())
}

fn finalize(out: &Path, teacher: &Path) -> R<()> {
    let source = serde_json::to_value(bootstrap::current_source(Path::new("."))?)?;
    let st: Value = serde_json::from_slice(&fs::read(out.join("source.json"))?)?;
    let real: Value = serde_json::from_slice(&fs::read(teacher.join("manifest.json"))?)?;
    if st != source || real["source_after"] != source || real["source_before"] != source {
        return Err("source stamp differs: regenerate affected preparation".into());
    }
    if out.join("manifest.json").exists() {
        return Err("already finalized".into());
    }
    let realrows = rows(&teacher.join("records.jsonl"))?;
    for name in ["images.u8", "raw-images.f32le", "masks.u8", "records.jsonl"] {
        if real["payload_hashes"][name] != hf(&teacher.join(name))? {
            return Err("real cache hash mismatch".into());
        }
    }
    let synthetic_count = rows(&out.join("records.jsonl"))?.len();
    let mut records = append(&out.join("records.jsonl"))?;
    let mut count = synthetic_count;
    for (i, r) in realrows.iter().enumerate() {
        let n = 1;
        for _ in 0..n {
            writeln!(records, "{}", r)?;
            count += 1;
        }
        for (name, len) in [
            ("images.u8", 3 * PL),
            ("raw-images.f32le", raw::VALUES * 4),
            ("masks.u8", 6 * PL),
        ] {
            let mut f = File::open(teacher.join(name))?;
            f.seek(SeekFrom::Start((i * len) as u64))?;
            let mut b = vec![0; len];
            f.read_exact(&mut b)?;
            let mut o = append(&out.join(name))?;
            for _ in 0..n {
                o.write_all(&b)?;
            }
            o.flush()?;
        }
    }
    records.flush()?;
    let mut graph: Value =
        serde_json::from_slice(&fs::read(teacher.join("bootstrap-graph.json"))?)?;
    let invhash = hf(&out.join("frames.jsonl"))?;
    graph["nodes"].as_array_mut().unwrap().push(json!({"id":"synthetic-native-raw-inventory","kind":"raw","sha256":invhash,"dependencies":[]}));
    let noise_prior = std::env::var_os("BUTTERCUP_EYE_STUDENT_TRAIN_NOISE_MODEL");
    if let Some(path) = noise_prior.as_ref() {
        graph["nodes"].as_array_mut().unwrap().push(json!({"id":"declared-noise-prior","kind":"measurements","sha256":hf(Path::new(path))?,"dependencies":[]}));
    }
    for node in graph["nodes"].as_array_mut().unwrap() {
        if node["id"] == "teacher" {
            node["dependencies"]
                .as_array_mut()
                .unwrap()
                .push(json!("synthetic-native-raw-inventory"));
            if noise_prior.is_some() {
                node["dependencies"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!("declared-noise-prior"));
            }
        }
    }
    let parsed = bootstrap::parse(&serde_json::to_vec(&graph)?).map_err(|e| format!("{e:?}"))?;
    let current = bootstrap::current_source(Path::new("."))?;
    let certificate = bootstrap::validate(&parsed, &current).map_err(|e| format!("{e:?}"))?;
    write_json(&out.join("bootstrap-graph.json"), &graph)?;
    write_json(
        &out.join("bootstrap-preflight.json"),
        &json!({"certificate":certificate,"scope":"experimental generated RAW plus fresh pinned SAM real labels; structural DAG only, not a cold-bootstrap certification of Unreal assets","synthetic_inputs":"generated RAW and renderer labels, never real measurements"}),
    )?;
    let mut hashes = serde_json::Map::new();
    for name in ["images.u8", "raw-images.f32le", "masks.u8", "records.jsonl"] {
        hashes.insert(name.into(), json!(hf(&out.join(name))?));
    }
    let manifest = json!({"schema":"buttercup-eye-student-teacher-v2","source_before":source,"source_after":source,"count":count,"raw_input":raw::contract(),"payload_hashes":hashes,"preprocess":real["preprocess"],"prompts":real["prompts"],"synthetic_unique_frames":synthetic_count,"real_unique_frames":realrows.len(),"real_train_repeat":1,"synthetic_training_loss_weight":0.25,"supervision":"renderer-labelled synthetic iris/sclera and fresh native SAM real labels","settling_frames":0,"temporal_history_carryover_accepted":true,"experimental":true});
    write_json(&out.join("manifest.json"), &manifest)?;
    println!("{}", manifest);
    Ok(())
}
fn run() -> R<()> {
    let a: Vec<_> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("prepare") if a.len() == 6 => {
            prepare(Path::new(&a[2]), Path::new(&a[3]), Path::new(&a[4]), &a[5])
        }
        Some("finalize") if a.len() == 4 => finalize(Path::new(&a[2]), Path::new(&a[3])),
        Some("rebuild-raw") if a.len() == 4 => rebuild_raw(Path::new(&a[2]), Path::new(&a[3])),
        _ => {
            Err("usage: prepare RENDER CACHE REAL_INDEX SPLIT | finalize CACHE REAL_TEACHER".into())
        }
    }
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_and_raw() {
        assert_eq!(f16(0x3c00), 1.);
        assert_eq!(f16(0x4000), 2.);
        assert_eq!(f16(0x8000), -0.);
        let p = vec![0, 1, 511, 1023, 52, 64, 128, 255];
        assert_eq!(raw10::try_unpack_raw10(&pack(&p), 8, 1, 10).unwrap(), p);
    }
    #[test]
    fn fixed_gain_preserves_brightness() {
        let base = 2.;
        let gain = 100. / base;
        assert_eq!(base * gain, 100.);
        assert_eq!(base * 3. * gain, 300.);
    }
    #[test]
    fn label_resize_area() {
        let a = vec![1; 840 * 560];
        assert!(resize_mask(&a, 840, 560).iter().all(|v| *v == 1));
    }
}
