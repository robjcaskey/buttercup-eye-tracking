//! Pluggable eye acquisition (Rob 2026-12-12: "abstract it a bit so that we can drive it from an oracle during frame generation without
//! needing MediaPipe at all ... In the future we want to have pluggable models for that part, so we can eventually have our own global model
//! instead of MediaPipe, search based on likely placement from prior motion vectors etc.").
//!
//! An `Acquirer` answers one question for the region follower: where are the eyes in this read? The follower calls it
//! - for a GLOBAL read (lost lock, gross context motion): today native MediaPipe on the 4x4-binned full-field frame (viewer main.rs
//!   reacquire_with_mediapipe 32170-32209);
//! - for a FINE set (the eye crops, including a readmission probe crop): today the SAM / eye-student segmenter, whose detections feed
//!   observe_projected_pivot (main.rs 36963-36971) and the readmission probes (main.rs 29589-29929).
//!
//! The boundary is pure data on the sensor clock and in native sensor pixels: no image type, no wall clock, no Instant. An implementation binds
//! its own pixels (the viewer: the captured frame; a simulation: the scene's ground truth) and reports when its answer is ready
//! (`ready_ns`), so a simulated host advances its own clock and a live host can check the same latency. Camera timings (the global capture,
//! the fine stream restart) are the host's, not the acquirer's.
//!
//! Implementations here: `PriorMotionSearch`, a model-free stub of the future direction (predict from prior motion, search there, delegate
//! the local look to an inner acquirer). The render session's ground-truth oracle lives in Stargate pathtracer src/session/src/tracking.rs.
//! A learned global model implements `acquire` on `Request::frame` = `CoarseGlobal`, optionally using `priors` / `search` as hints.
use crate::SensorRect;

/// which read the acquirer looks at
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frame {
    /// the full sensor read binned `binning` x `binning` (Podbay CAPTURE_GLOBAL: 4x4, 1000 x 750 out); the fine stream is stopped for it
    CoarseGlobal { binning: u32 },
    /// one fine set: only the pixels of `Request::crops` exist
    FineSet,
}

/// why the follower asks
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// no tracking lock (main.rs 32959-32970)
    LostLock,
    /// the band context saw gross motion twice or a crop reached the sensor edge (main.rs observe_context)
    ContextMotion,
    /// an ordinary fine set (segmenter detections that keep the crops on the eyes)
    Follow,
    /// a fine set whose crops include a readmission probe for an evicted eye (main.rs propose_readmission)
    Readmission,
}

/// what the follower last knew of one eye (identity 0 = subject-right = smaller sensor x, Buttercup's)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyePrior {
    pub identity: u64,
    /// source (exposure) time of the last detection
    pub seen_ns: u64,
    pub cap_px: [f64; 2],
    pub pivot_px: [f64; 2],
    pub cap_radius_px: f64,
    /// projected motion at `seen_ns` (sensor px / s; zero = none supported)
    pub velocity_px_s: [f64; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub purpose: Purpose,
    /// when the follower asked (sensor clock ns)
    pub requested_ns: u64,
    /// the exposure the acquirer reads (the coarse frame's capture, or the fine set's)
    pub frame_ns: u64,
    pub frame: Frame,
    pub sensor_size: [u32; 2],
    /// the fine band (y, rows) live at the request
    pub band: (u32, u32),
    /// FineSet: the eye crops of this set per identity (a readmission probe is one of them); CoarseGlobal: the crops before the read
    pub crops: Vec<(u64, SensorRect)>,
    /// where to look per identity; empty = anywhere in the read
    pub search: Vec<(u64, SensorRect)>,
    pub priors: Vec<EyePrior>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub identity: u64,
    /// iris-cap (limbus) centre and projected rotation centre, sensor px at `Acquisition::frame_ns`
    pub cap_px: [f64; 2],
    pub pivot_px: [f64; 2],
    pub cap_radius_px: f64,
    /// 0..1, the acquirer's own scale
    pub confidence: f64,
}

/// why an identity was not found
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    /// not on the sensor
    OutsideField,
    /// not inside its crop (fine set) or its search window
    OutsideSearch,
    LidsClosed,
    MotionBlur,
    /// visible but the model did not find it (its own failure rate, an occlusion, a dropout)
    ModelMiss,
    /// a prior-driven acquirer without a usable prior
    NoPrior,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Acquisition {
    pub frame_ns: u64,
    /// when the host has the answer (>= frame_ns): the model's latency
    pub ready_ns: u64,
    pub detections: Vec<Detection>,
    pub misses: Vec<(u64, Miss)>,
}
impl Acquisition {
    pub fn found(&self, identity: u64) -> Option<&Detection> { self.detections.iter().find(|d| d.identity == identity) }
    /// every identity asked for was found
    pub fn complete(&self) -> bool { self.misses.is_empty() && !self.detections.is_empty() }
    pub fn latency_ns(&self, request: &Request) -> u64 { self.ready_ns.saturating_sub(request.requested_ns) }
}

/// the plug point: the follower calls acquisition only through this
pub trait Acquirer {
    /// a stable name for logs ("oracle", "prior-motion", "mediapipe", ...)
    fn name(&self) -> &'static str;
    /// the identities of `request.priors` / `request.crops` / `request.search` (or both eyes 0 and 1 when all are empty), found or missed
    fn acquire(&mut self, request: &Request) -> Acquisition;
}

/// Prior-motion search (the stub of the future direction). RULE: for each eye with a prior no older than `max_horizon_ns`, predict its cap at
/// the read as cap + velocity x age, and search a square window of half-size base_px + growth_px_s x age + 0.5 |velocity| x age around the
/// prediction (clipped to the sensor); the inner acquirer looks only there. An eye without a usable prior is `Miss::NoPrior` (this
/// acquirer never searches blind). Its latency is the inner acquirer's (the prediction itself is free).
pub struct PriorMotionSearch<A: Acquirer> {
    pub inner: A,
    pub base_px: f64,
    pub growth_px_s: f64,
    pub max_horizon_ns: u64,
}
impl<A: Acquirer> PriorMotionSearch<A> {
    /// the search window of one prior at `frame_ns`, None when the prior is too old or not finite
    pub fn window(&self, p: &EyePrior, frame_ns: u64, sensor: [u32; 2]) -> Option<SensorRect> {
        let age_ns = frame_ns.checked_sub(p.seen_ns)?;
        if age_ns > self.max_horizon_ns { return None; }
        let age = age_ns as f64 * 1e-9;
        let c = [p.cap_px[0] + p.velocity_px_s[0] * age, p.cap_px[1] + p.velocity_px_s[1] * age];
        let half = self.base_px + self.growth_px_s * age + 0.5 * p.velocity_px_s[0].hypot(p.velocity_px_s[1]) * age;
        if !(c[0].is_finite() && c[1].is_finite() && half.is_finite() && half > 0.0) { return None; }
        let x0 = (c[0] - half).max(0.0); let y0 = (c[1] - half).max(0.0);
        let x1 = (c[0] + half).min(sensor[0] as f64); let y1 = (c[1] + half).min(sensor[1] as f64);
        if x1 <= x0 || y1 <= y0 { return None; }
        Some(SensorRect { x: x0 as u32, y: y0 as u32, width: (x1 - x0).ceil() as u32, height: (y1 - y0).ceil() as u32 })
    }
}
impl<A: Acquirer> Acquirer for PriorMotionSearch<A> {
    fn name(&self) -> &'static str { "prior-motion" }
    fn acquire(&mut self, request: &Request) -> Acquisition {
        let ids: Vec<u64> = if request.priors.is_empty() { vec![0, 1] } else { request.priors.iter().map(|p| p.identity).collect() };
        let mut search = vec![]; let mut misses = vec![];
        for id in ids {
            match request.priors.iter().find(|p| p.identity == id).and_then(|p| self.window(p, request.frame_ns, request.sensor_size)) {
                Some(w) => search.push((id, w)),
                None => misses.push((id, Miss::NoPrior)),
            }
        }
        if search.is_empty() { return Acquisition { frame_ns: request.frame_ns, ready_ns: request.frame_ns, detections: vec![], misses }; }
        let inner_request = Request { search, ..request.clone() };
        let mut a = self.inner.acquire(&inner_request);
        a.misses.extend(misses);
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// a perfect detector: the eyes are at fixed points; it honours the search windows
    struct Fixed([[f64; 2]; 2]);
    impl Acquirer for Fixed {
        fn name(&self) -> &'static str { "fixed" }
        fn acquire(&mut self, r: &Request) -> Acquisition {
            let mut a = Acquisition { frame_ns: r.frame_ns, ready_ns: r.frame_ns + 17_000_000, detections: vec![], misses: vec![] };
            for (id, w) in &r.search {
                let c = self.0[*id as usize];
                let inside = c[0] >= w.x as f64 && c[0] < (w.x + w.width) as f64 && c[1] >= w.y as f64 && c[1] < (w.y + w.height) as f64;
                if inside { a.detections.push(Detection { identity: *id, cap_px: c, pivot_px: c, cap_radius_px: 70.0, confidence: 1.0 }); } else { a.misses.push((*id, Miss::OutsideSearch)); }
            }
            a
        }
    }
    fn req(priors: Vec<EyePrior>, frame_ns: u64) -> Request {
        Request { purpose: Purpose::LostLock, requested_ns: frame_ns, frame_ns, frame: Frame::CoarseGlobal { binning: 4 }, sensor_size: [8000, 6000], band: (2000, 576), crops: vec![], search: vec![], priors }
    }
    fn prior(id: u64, cap: [f64; 2], v: [f64; 2]) -> EyePrior { EyePrior { identity: id, seen_ns: 1_000_000_000, cap_px: cap, pivot_px: cap, cap_radius_px: 70.0, velocity_px_s: v } }

    #[test]
    fn prior_motion_finds_an_eye_that_kept_moving() {
        // eye 0 moved 300 px right in 0.5 s at 600 px/s: the extrapolated window holds it, a stationary window (v = 0) would not
        let mut s = PriorMotionSearch { inner: Fixed([[3300.0, 3000.0], [3800.0, 3000.0]]), base_px: 140.0, growth_px_s: 40.0, max_horizon_ns: 2_000_000_000 };
        let a = s.acquire(&req(vec![prior(0, [3000.0, 3000.0], [600.0, 0.0]), prior(1, [3800.0, 3000.0], [0.0, 0.0])], 1_500_000_000));
        assert!(a.complete(), "{a:?}");
        assert_eq!(a.latency_ns(&req(vec![], 1_500_000_000)), 17_000_000);
        let a = s.acquire(&req(vec![prior(0, [3000.0, 3000.0], [0.0, 0.0])], 1_500_000_000));
        assert_eq!(a.misses, vec![(0, Miss::OutsideSearch)]);
    }

    #[test]
    fn prior_motion_never_searches_blind() {
        let mut s = PriorMotionSearch { inner: Fixed([[3000.0, 3000.0], [3800.0, 3000.0]]), base_px: 140.0, growth_px_s: 40.0, max_horizon_ns: 2_000_000_000 };
        let a = s.acquire(&req(vec![prior(0, [3000.0, 3000.0], [0.0, 0.0])], 4_000_000_000));   // 3 s old prior
        assert_eq!(a.misses, vec![(0, Miss::NoPrior)]);
        assert!(a.detections.is_empty());
    }
}
