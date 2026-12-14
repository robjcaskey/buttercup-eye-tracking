//! Shared native/Wasm RAW presentation. Callers validate RAW dimensions first.
pub fn percentile_range(values: &[u16]) -> (u16, u16) {
    let mut histogram = [0u32; 1024];
    for &value in values {
        histogram[value.min(1023) as usize] += 1;
    }
    let count = values.len() as u32;
    let low_target = count / 100;
    let high_target = count * 99 / 100;
    let mut cumulative = 0u32;
    let mut low = 0u16;
    let mut high = 1023u16;
    for (index, &hits) in histogram.iter().enumerate() {
        cumulative += hits;
        if cumulative >= low_target {
            low = index as u16;
            break;
        }
    }
    cumulative = 0;
    for (index, &hits) in histogram.iter().enumerate() {
        cumulative += hits;
        if cumulative >= high_target {
            high = index as u16;
            break;
        }
    }
    (low, high.max(low + 1))
}

pub fn quad_luma_preview(
    values: &[u16],
    width: usize,
    height: usize,
    contrast_percent: u16,
) -> Vec<u32> {
    let luma = (0..values.len())
        .map(|index| {
            let x = index % width;
            let y = index / width;
            let quad_x = x & !3;
            let quad_y = y & !3;
            let mut sum = 0u32;
            let mut count = 0u32;
            for yy in quad_y..(quad_y + 4).min(height) {
                for xx in quad_x..(quad_x + 4).min(width) {
                    sum += values[yy * width + xx] as u32;
                    count += 1;
                }
            }
            (sum / count.max(1)) as u16
        })
        .collect::<Vec<_>>();
    let (low, high) = percentile_range(&luma);
    luma.into_iter()
        .map(|value| {
            let baseline =
                value.saturating_sub(low) as f64 * 255.0 / high.saturating_sub(low).max(1) as f64;
            let gray = (128.0 + (baseline - 128.0) * contrast_percent as f64 / 100.0)
                .round()
                .clamp(0.0, 255.0) as u32;
            (gray << 16) | (gray << 8) | gray
        })
        .collect()
}

pub fn raw10_luma_preview(values: &[u16], contrast_percent: u16) -> Vec<u32> {
    let (low, high) = percentile_range(values);
    values
        .iter()
        .map(|&value| {
            let baseline =
                value.saturating_sub(low) as f64 * 255.0 / high.saturating_sub(low).max(1) as f64;
            let gray = (128.0 + (baseline - 128.0) * contrast_percent as f64 / 100.0)
                .round()
                .clamp(0.0, 255.0) as u32;
            (gray << 16) | (gray << 8) | gray
        })
        .collect()
}

pub fn raw10_color_preview(
    values: &[u16],
    width: usize,
    sensor_x: u32,
    sensor_y: u32,
    contrast_percent: u16,
) -> Vec<u32> {
    let (low, high) = percentile_range(values);
    values
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let x = index % width;
            let y = index / width;
            let baseline =
                value.saturating_sub(low) as f64 * 255.0 / high.saturating_sub(low).max(1) as f64;
            let level = (128.0 + (baseline - 128.0) * contrast_percent as f64 / 100.0)
                .round()
                .clamp(0.0, 255.0) as u32;
            let quad_x_even = (((x as u32 + sensor_x) / 2) & 1) == 0;
            let quad_y_even = (((y as u32 + sensor_y) / 2) & 1) == 0;
            match (quad_y_even, quad_x_even) {
                (true, true) => level << 16,
                (false, false) => level,
                _ => level << 8,
            }
        })
        .collect()
}

#[derive(Default)]
pub struct DisplayColorBalance {
    white_balance: Option<[f64; 3]>,
    luma_range: Option<[f64; 2]>,
    median_reference: Option<f64>,
}

impl DisplayColorBalance {
    fn smooth_white_balance(&mut self, candidate: [f64; 3]) -> [f64; 3] {
        // CFA channel means are noisy in a small eye ROI. A per-frame white
        // balance makes that noise look like an illuminant toggling on and off,
        // so retain a display-only estimate across frames and reconnects.
        const ALPHA: f64 = 0.02;
        let mut balance = self.white_balance.unwrap_or(candidate);
        for channel in 0..3 {
            balance[channel] += (candidate[channel] - balance[channel]) * ALPHA;
        }
        self.white_balance = Some(balance);
        balance
    }

    /// Display-only brightness steadying (Rob 2026-12-13: the preview pulsed
    /// as a video on the screen lit his face). Each frame is scaled so its
    /// median above the dark end follows a slow reference; the reference
    /// still follows lasting light changes over ~10 s. ALPHA and the gain
    /// clamp are UNSOURCED. Tracking never sees this.
    fn steady_gain(&mut self, median_above_dark: f64) -> f64 {
        const ALPHA: f64 = 0.01;
        let median = median_above_dark.max(1.0);
        let mut reference = self.median_reference.unwrap_or(median);
        reference += (median - reference) * ALPHA;
        self.median_reference = Some(reference);
        (reference / median).clamp(0.25, 4.0)
    }

    fn smooth_luma_range(&mut self, low: u16, high: u16) -> (f64, f64) {
        // Percentile endpoints also move as the eyelid and pupil cross the ROI.
        // Follow real illumination/exposure changes over several frames instead
        // of renormalizing the entire preview for every image.
        const ALPHA: f64 = 0.05;
        let candidate = [low as f64, high as f64];
        let mut range = self.luma_range.unwrap_or(candidate);
        for endpoint in 0..2 {
            range[endpoint] += (candidate[endpoint] - range[endpoint]) * ALPHA;
        }
        if range[1] < range[0] + 1.0 {
            range[1] = range[0] + 1.0;
        }
        self.luma_range = Some(range);
        (range[0], range[1])
    }
}

pub fn color_preview(
    values: &[u16],
    width: usize,
    height: usize,
    sensor_x: u32,
    sensor_y: u32,
    contrast_percent: u16,
    mut display_balance: Option<&mut DisplayColorBalance>,
) -> Vec<u32> {
    if width < 4 || height < 4 || width & 1 != 0 || height & 1 != 0 {
        return quad_luma_preview(values, width, height, contrast_percent);
    }

    // IMX582 full-resolution 1x1 readout is Quad Bayer: each conventional
    // RGGB sample is a physical 2x2 same-color group. Treating adjacent sensor
    // pixels as ordinary RGGB creates the visible every-other-pixel lattice.
    // Average each native color group, demosaic the resulting half-resolution
    // RGGB plane, then bilinearly enlarge only this display copy. Tracking,
    // autofocus, recording, and transport continue to use untouched RAW10.
    let quad_width = width / 2;
    let quad_height = height / 2;
    let mut quad = vec![0.0; quad_width * quad_height];
    for quad_y in 0..quad_height {
        for quad_x in 0..quad_width {
            let x = quad_x * 2;
            let y = quad_y * 2;
            quad[quad_y * quad_width + quad_x] = (values[y * width + x] as f64
                + values[y * width + x + 1] as f64
                + values[(y + 1) * width + x] as f64
                + values[(y + 1) * width + x + 1] as f64)
                * 0.25;
        }
    }

    let at = |x: isize, y: isize| -> f64 {
        let x = x.clamp(0, quad_width.saturating_sub(1) as isize) as usize;
        let y = y.clamp(0, quad_height.saturating_sub(1) as isize) as usize;
        quad[y * quad_width + x]
    };
    let mut quad_rgb = Vec::with_capacity(quad.len());
    for y in 0..quad_height {
        for x in 0..quad_width {
            let xe = ((x as u32 + sensor_x / 2) & 1) == 0;
            let ye = ((y as u32 + sensor_y / 2) & 1) == 0;
            let c = at(x as isize, y as isize);
            let horizontal =
                (at(x as isize - 1, y as isize) + at(x as isize + 1, y as isize)) * 0.5;
            let vertical = (at(x as isize, y as isize - 1) + at(x as isize, y as isize + 1)) * 0.5;
            let diagonal = (at(x as isize - 1, y as isize - 1)
                + at(x as isize + 1, y as isize - 1)
                + at(x as isize - 1, y as isize + 1)
                + at(x as isize + 1, y as isize + 1))
                * 0.25;
            quad_rgb.push(match (ye, xe) {
                (true, true) => [c, (horizontal + vertical) * 0.5, diagonal],
                (true, false) => [horizontal, c, vertical],
                (false, true) => [vertical, c, horizontal],
                (false, false) => [diagonal, (horizontal + vertical) * 0.5, c],
            });
        }
    }

    let mut channel_means = [0.0; 3];
    for pixel in &quad_rgb {
        for channel in 0..3 {
            channel_means[channel] += pixel[channel];
        }
    }
    for mean in &mut channel_means {
        *mean /= quad_rgb.len().max(1) as f64;
    }
    let white_balance_candidate = [
        (channel_means[1] / channel_means[0].max(1.0)).clamp(0.25, 4.0),
        1.0,
        (channel_means[1] / channel_means[2].max(1.0)).clamp(0.25, 4.0),
    ];
    let white_balance = display_balance
        .as_deref_mut()
        .map(|balance| balance.smooth_white_balance(white_balance_candidate))
        .unwrap_or(white_balance_candidate);

    // Keep chroma deliberately lower-bandwidth than luma. Raw sensor noise in
    // each same-color group otherwise survives as a larger Quad Bayer lattice
    // even after the CFA phase itself is decoded correctly.
    let mut quad_chroma = vec![[0.0; 3]; quad_rgb.len()];
    const CHROMA_RADIUS: isize = 2;
    for y in 0..quad_height {
        for x in 0..quad_width {
            let mut sum = [0.0; 3];
            let mut samples = 0.0;
            for dy in -CHROMA_RADIUS..=CHROMA_RADIUS {
                let yy = (y as isize + dy).clamp(0, quad_height as isize - 1) as usize;
                for dx in -CHROMA_RADIUS..=CHROMA_RADIUS {
                    let xx = (x as isize + dx).clamp(0, quad_width as isize - 1) as usize;
                    let pixel = quad_rgb[yy * quad_width + xx];
                    for channel in 0..3 {
                        sum[channel] += pixel[channel] * white_balance[channel];
                    }
                    samples += 1.0;
                }
            }
            let local_luma = ((sum[0] + sum[1] * 2.0 + sum[2]) * 0.25 / samples).max(1.0);
            quad_chroma[y * quad_width + x] = [
                sum[0] / samples / local_luma,
                sum[1] / samples / local_luma,
                sum[2] / samples / local_luma,
            ];
        }
    }

    let quad_pixel = |x: isize, y: isize| -> [f64; 3] {
        let x = x.clamp(0, quad_width.saturating_sub(1) as isize) as usize;
        let y = y.clamp(0, quad_height.saturating_sub(1) as isize) as usize;
        quad_chroma[y * quad_width + x]
    };

    let integral_stride = width + 1;
    let mut integral = vec![0u32; integral_stride * (height + 1)];
    for y in 0..height {
        let mut row_sum = 0u32;
        for x in 0..width {
            row_sum += values[y * width + x] as u32;
            integral[(y + 1) * integral_stride + x + 1] =
                integral[y * integral_stride + x + 1] + row_sum;
        }
    }
    let neutral_luma = |x: usize, y: usize| -> f64 {
        let x0 = x.saturating_sub(1).min(width - 4);
        let y0 = y.saturating_sub(1).min(height - 4);
        let x1 = x0 + 4;
        let y1 = y0 + 4;
        let sum = integral[y1 * integral_stride + x1] + integral[y0 * integral_stride + x0]
            - integral[y0 * integral_stride + x1]
            - integral[y1 * integral_stride + x0];
        sum as f64 / 16.0
    };
    let mut rgb = Vec::with_capacity(values.len());
    let mut luma = Vec::with_capacity(values.len());
    for y in 0..height {
        let source_y = (y as f64 + 0.5) * 0.5 - 0.5;
        let y0 = source_y.floor() as isize;
        let fy = source_y - y0 as f64;
        for x in 0..width {
            let source_x = (x as f64 + 0.5) * 0.5 - 0.5;
            let x0 = source_x.floor() as isize;
            let fx = source_x - x0 as f64;
            let p00 = quad_pixel(x0, y0);
            let p10 = quad_pixel(x0 + 1, y0);
            let p01 = quad_pixel(x0, y0 + 1);
            let p11 = quad_pixel(x0 + 1, y0 + 1);
            let mut pixel = [0.0; 3];
            let local_luma = neutral_luma(x, y);
            for channel in 0..3 {
                pixel[channel] = ((p00[channel] * (1.0 - fx) + p10[channel] * fx) * (1.0 - fy)
                    + (p01[channel] * (1.0 - fx) + p11[channel] * fx) * fy)
                    * local_luma;
            }
            luma.push(local_luma as u16);
            rgb.push(pixel);
        }
    }
    if let Some(balance) = display_balance.as_deref_mut() {
        let (dark, _) = percentile_range(&luma);
        let mut sorted = luma.clone();
        let middle = sorted.len() / 2;
        let median = *sorted.select_nth_unstable(middle).1;
        let gain = balance.steady_gain(f64::from(median.saturating_sub(dark)));
        let dark = f64::from(dark);
        for pixel in &mut rgb {
            for channel in pixel.iter_mut() {
                *channel = dark + (*channel - dark) * gain;
            }
        }
        for value in &mut luma {
            *value = (dark + (f64::from(*value) - dark) * gain).round().clamp(0.0, 65535.0) as u16;
        }
    }
    let (candidate_low, candidate_high) = percentile_range(&luma);
    let (low, high) = display_balance
        .as_deref_mut()
        .map(|balance| balance.smooth_luma_range(candidate_low, candidate_high))
        .unwrap_or((candidate_low as f64, candidate_high as f64));
    let span = (high - low).max(1.0);
    rgb.into_iter()
        .map(|pixel| {
            let channel = |value: f64| {
                let baseline = (value - low) * 255.0 / span;
                (128.0 + (baseline - 128.0) * contrast_percent as f64 / 100.0)
                    .round()
                    .clamp(0.0, 255.0) as u32
            };
            (channel(pixel[0]) << 16) | (channel(pixel[1]) << 8) | channel(pixel[2])
        })
        .collect()
}

/// ABYSS pupil view (2026-11-14; levels rule from the pupil-visibility study, refit on Rob's own lighting). Per 4x4
/// quad-Bayer cell R/G/B means (black 50), f = 0.58 lnR + 0.30 lnG - 0.11 lnB (LDA fit of pupil vs iris), 3x3 median
/// on the cell grid. The iris disc is found without any detector: darkest-circle search (disc mean vs surrounding
/// ring, square approximations via summed-area tables, glint cells excluded). Levels black = p2 and white = p75 of
/// the disc, logistic S-curve gain 4, so the iris stays mid-to-light grey and only the pupil goes black. With no
/// usable disc it falls back to the dark Otsu class of the central box. Glints are cyan. Presentation only.
pub fn raw10_abyss_preview(values: &[u16], width: usize, height: usize, sensor_x: u32, sensor_y: u32) -> Vec<u32> {
    if width < 16 || height < 16 || values.len() < width * height {
        return vec![0; width * height];
    }
    let (cw, ch) = (width / 4, height / 4);
    let colour = |x: usize, y: usize| -> usize {
        let qy = ((y as u32 + sensor_y) % 4) / 2;
        let qx = ((x as u32 + sensor_x) % 4) / 2;
        match (qy, qx) { (0, 0) => 0, (1, 1) => 2, _ => 1 }
    };
    let mut raw_f = vec![0f32; cw * ch];
    let mut peak = vec![0u16; cw * ch];
    for cy in 0..ch {
        for cx in 0..cw {
            let mut sum = [0f32; 3];
            let mut count = [0f32; 3];
            for dy in 0..4 {
                for dx in 0..4 {
                    let (x, y) = (cx * 4 + dx, cy * 4 + dy);
                    let v = values[y * width + x];
                    let c = colour(x, y);
                    sum[c] += (v as f32 - 50.0).max(0.5);
                    count[c] += 1.0;
                    peak[cy * cw + cx] = peak[cy * cw + cx].max(v);
                }
            }
            let m = |c: usize| (sum[c] / count[c].max(1.0)).max(0.5);
            raw_f[cy * cw + cx] = 0.58 * m(0).ln() + 0.30 * m(1).ln() - 0.11 * m(2).ln();
        }
    }
    let mut sorted_peak = peak.clone();
    sorted_peak.sort_unstable();
    let median = sorted_peak[sorted_peak.len() / 2] as f32;
    let glint: Vec<bool> = peak.iter().map(|&p| p >= 1000 || (p as f32 - 50.0) > 3.0 * (median - 50.0).max(20.0)).collect();
    // 3x3 median over non-glint neighbours
    let mut fq = raw_f.clone();
    for cy in 0..ch {
        for cx in 0..cw {
            let mut v: Vec<f32> = Vec::with_capacity(9);
            for yy in cy.saturating_sub(1)..(cy + 2).min(ch) {
                for xx in cx.saturating_sub(1)..(cx + 2).min(cw) {
                    if !glint[yy * cw + xx] { v.push(raw_f[yy * cw + xx]); }
                }
            }
            if !v.is_empty() {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                fq[cy * cw + cx] = v[v.len() / 2];
            }
        }
    }
    // summed-area tables of valid feature and valid count
    let (sw, sh) = (cw + 1, ch + 1);
    let mut s_f = vec![0f64; sw * sh];
    let mut s_n = vec![0f64; sw * sh];
    for y in 0..ch {
        for x in 0..cw {
            let ok = !glint[y * cw + x];
            let i = (y + 1) * sw + x + 1;
            s_f[i] = if ok { fq[y * cw + x] as f64 } else { 0.0 } + s_f[i - 1] + s_f[i - sw] - s_f[i - sw - 1];
            s_n[i] = if ok { 1.0 } else { 0.0 } + s_n[i - 1] + s_n[i - sw] - s_n[i - sw - 1];
        }
    }
    let rect = |t: &[f64], x0: i64, y0: i64, x1: i64, y1: i64| -> f64 {
        let (x0, y0) = (x0.clamp(0, cw as i64) as usize, y0.clamp(0, ch as i64) as usize);
        let (x1, y1) = (x1.clamp(0, cw as i64) as usize, y1.clamp(0, ch as i64) as usize);
        if x1 <= x0 || y1 <= y0 { return 0.0; }
        t[y1 * sw + x1] - t[y0 * sw + x1] - t[y1 * sw + x0] + t[y0 * sw + x0]
    };
    let mut best: Option<(f64, i64, i64, f32)> = None;
    for r in 8..=28usize {
        let rf = r as f64;
        let a = (0.815 * rf).round() as i64;           // square of equal area to the disc |d| < 0.92 R
        let ri = (0.957 * rf).round() as i64;          // ring 1.08 R .. 1.35 R as a square annulus of equal areas
        let ro = (1.196 * rf).round() as i64;
        let (area_in, area_ring) = (((2 * a) * (2 * a)) as f64, ((2 * ro) * (2 * ro) - (2 * ri) * (2 * ri)) as f64);
        for cy in 0..ch as i64 {
            for cx in 0..cw as i64 {
                let n_in = rect(&s_n, cx - a, cy - a, cx + a, cy + a);
                if n_in < 0.6 * area_in { continue; }
                let n_out = rect(&s_n, cx - ro, cy - ro, cx + ro, cy + ro) - rect(&s_n, cx - ri, cy - ri, cx + ri, cy + ri);
                if n_out < 0.5 * area_ring { continue; }
                let mean_in = rect(&s_f, cx - a, cy - a, cx + a, cy + a) / n_in;
                let mean_out = (rect(&s_f, cx - ro, cy - ro, cx + ro, cy + ro) - rect(&s_f, cx - ri, cy - ri, cx + ri, cy + ri)) / n_out;
                let score = mean_out - mean_in;
                if best.map_or(true, |b| score > b.0) { best = Some((score, cx, cy, rf as f32)); }
            }
        }
    }
    let percentile = |mut v: Vec<f32>, p: f32| -> f32 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[((v.len() - 1) as f32 * p) as usize]
    };
    let mut levels: Option<(f32, f32)> = None;
    if let Some((score, bx, by, br)) = best {
        if score > 0.0 {
            let mut inside = Vec::new();
            for y in 0..ch {
                for x in 0..cw {
                    let d = ((x as f32 - bx as f32).powi(2) + (y as f32 - by as f32).powi(2)).sqrt();
                    if d < 0.92 * br && !glint[y * cw + x] { inside.push(fq[y * cw + x]); }
                }
            }
            if inside.len() >= 30 { levels = Some((percentile(inside.clone(), 0.02), percentile(inside, 0.75))); }
        }
    }
    let (lo, hi) = levels.unwrap_or_else(|| {
        let mut central = Vec::new();
        for y in ch / 6..ch - ch / 6 {
            for x in cw / 5..cw - cw / 5 {
                if !glint[y * cw + x] { central.push(fq[y * cw + x]); }
            }
        }
        if central.len() < 4 { central = fq.clone(); }
        central.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let lo = central[(central.len() - 1) * 2 / 100];
        // Otsu threshold over the central histogram; white point = p80 of the dark class
        let (min, max) = (central[0], central[central.len() - 1]);
        let bins = 64usize;
        let mut hist = vec![0f64; bins];
        for &v in &central { hist[(((v - min) / (max - min).max(1e-6)) * (bins as f32 - 1.0)) as usize] += 1.0; }
        let total: f64 = hist.iter().sum();
        let sum_all: f64 = hist.iter().enumerate().map(|(i, h)| i as f64 * h).sum();
        let (mut w0, mut s0, mut best_t, mut best_v) = (0.0, 0.0, 0usize, -1.0);
        for (i, h) in hist.iter().enumerate() {
            w0 += h; s0 += i as f64 * h;
            let w1 = total - w0;
            if w0 == 0.0 || w1 == 0.0 { continue; }
            let between = w0 * w1 * (s0 / w0 - (sum_all - s0) / w1).powi(2);
            if between > best_v { best_v = between; best_t = i; }
        }
        let cut = min + (best_t as f32 + 1.0) / bins as f32 * (max - min);
        let dark: Vec<f32> = central.iter().copied().filter(|&v| v <= cut).collect();
        let hi = if dark.len() >= 4 { percentile(dark, 0.80) } else { central[(central.len() - 1) * 8 / 10] };
        (lo, hi)
    });
    let span = (hi - lo).max(1e-3);
    let gain = 4.0f32;
    let logistic = |t: f32| 1.0 / (1.0 + (-gain * (t - 0.5)).exp());
    let (l0, l1) = (logistic(0.0), logistic(1.0));
    let sample = |fx: f32, fy: f32| -> f32 {
        let x = (fx - 0.5).clamp(0.0, (cw - 1) as f32);
        let y = (fy - 0.5).clamp(0.0, (ch - 1) as f32);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
        let (tx, ty) = (x - x0 as f32, y - y0 as f32);
        let a = fq[y0 * cw + x0] * (1.0 - tx) + fq[y0 * cw + x1] * tx;
        let b = fq[y1 * cw + x0] * (1.0 - tx) + fq[y1 * cw + x1] * tx;
        a * (1.0 - ty) + b * ty
    };
    let mut out = vec![0u32; width * height];
    for y in 0..height {
        for x in 0..width {
            let (cx, cy) = ((x / 4).min(cw - 1), (y / 4).min(ch - 1));
            if glint[cy * cw + cx] {
                out[y * width + x] = 0x0030_e5f2;
                continue;
            }
            let t = (sample((x as f32 + 0.5) / 4.0, (y as f32 + 0.5) / 4.0) - lo) / span;
            let g = (((logistic(t) - l0) / (l1 - l0)).clamp(0.0, 1.0) * 255.0).round() as u32;
            out[y * width + x] = (g << 16) | (g << 8) | g;
        }
    }
    out
}
