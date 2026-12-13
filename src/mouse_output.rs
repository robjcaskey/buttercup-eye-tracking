//! Opt-in, absolute desktop pointer output, plus explicit look-and-click.
//! No acceleration or easing; selection is explicit or opt-in dwell at fresh gaze.
//!
//! Device lifetime is the enable switch: OFF drops the pointer connection. An
//! open/setup/write failure is fail-closed; there is no permission escalation.
use serde_json::{json, Value};
use std::io;
use std::time::{Duration, Instant};

mod kde;
mod gnome;
mod dwell;
mod linux;
mod wayland;

pub(crate) enum DesktopPointer {
    Uinput(linux::UinputPointer),
    Wayland(wayland::WaylandPointer),
}

impl DesktopPointer {
    fn create() -> io::Result<Self> {
        match std::env::var("BUTTERCUP_POINTER_BACKEND").as_deref() {
            Ok("wayland") => wayland::WaylandPointer::create().map(Self::Wayland),
            Ok("uinput") | Err(std::env::VarError::NotPresent) =>
                linux::UinputPointer::create().map(Self::Uinput),
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput,
                "BUTTERCUP_POINTER_BACKEND must be wayland or uinput")),
        }
    }
}

impl Pointer for DesktopPointer {
    fn backend(&self) -> &'static str {
        match self { Self::Uinput(_) => "/dev/uinput", Self::Wayland(p) => p.backend() }
    }
    fn position(&mut self, point: [i32; 2]) -> io::Result<()> {
        match self { Self::Uinput(p) => p.position(point), Self::Wayland(p) => p.position(point) }
    }
    fn click(&mut self, point: [i32; 2], button: Button) -> io::Result<()> {
        match self { Self::Uinput(p) => p.click(point, button), Self::Wayland(p) => p.click(point, button) }
    }
}

pub(crate) const DEVICE_NAME: &str = "Buttercup Gaze Pointer";
pub(crate) const DEVICE_IDENTIFIER: &str = "0:0:Buttercup_Gaze_Pointer";
pub(crate) const AXIS_MAX: i32 = 65_535;
// A liveness bound, not a measured sensor-to-host latency or gaze confidence.
pub(crate) const MAX_SOURCE_AGE: Duration = Duration::from_millis(500);

pub(crate) trait Pointer: Send {
    fn backend(&self) -> &'static str { "/dev/uinput" }
    fn position(&mut self, point: [i32; 2]) -> io::Result<()>;
    /// Move to `point`, press and release `button` in one atomic report.
    fn click(&mut self, point: [i32; 2], button: Button) -> io::Result<()>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Button {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Source {
    pub eye: usize,
    pub authority: u64,
    pub sign_epoch: u64,
    pub timestamp_ns: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct Sample {
    pub source: Source,
    /// Age of this solve's exact RAW source arrival, not its publication time.
    pub age: Duration,
    pub target: (f64, f64),
}

pub(crate) struct Controller<D = DesktopPointer> {
    device: Option<D>,
    generation: u64,
    enabled_at: Option<Instant>,
    last_source: Option<Source>,
    last_target: Option<(f64, f64)>,
    emitted: u64,
    pause: &'static str,
    error: Option<String>,
    /// Click-only device for look-and-click while pointer movement is OFF.
    /// Opened ahead of use so the compositor has registered it.
    click_device: Option<D>,
    clicks: u64,
    dwell: dwell::Dwell,
}

impl<D> Default for Controller<D> {
    fn default() -> Self {
        Self {
            device: None,
            generation: 0,
            enabled_at: None,
            last_source: None,
            last_target: None,
            emitted: 0,
            pause: "off",
            error: None,
            click_device: None,
            clicks: 0,
            dwell: dwell::Dwell::default(),
        }
    }
}

impl<D: Pointer> Controller<D> {
    fn startup_with(value: &str, now: Instant, open: impl FnOnce() -> io::Result<D>) -> Result<Self, String> {
        let enabled = match value {
            "0" => false,
            "1" => true,
            _ => return Err("BUTTERCUP_MOUSE_OUTPUT_ON_START must be 0 or 1".into()),
        };
        let mut controller = Self::default();
        controller.set_enabled_with(enabled, now, open)?;
        Ok(controller)
    }

    pub(crate) fn enabled_generation(&self) -> Option<u64> {
        self.device.as_ref().map(|_| self.generation)
    }

    pub(crate) fn invalidate_global_settings(&mut self) {
        self.dwell.interrupt();
        self.last_target = None;
        if self.device.is_some() {
            self.pause = "paused: global gaze settings changed";
        }
        // Preserve last_source: a new display setting or repeated RAW source
        // is not a fresh observation, nor a reason to reopen the uinput device.
    }

    fn disable(&mut self) {
        self.dwell.reset();
        self.device = None;
        self.generation = self.generation.wrapping_add(1);
        self.enabled_at = None;
        self.last_source = None;
        self.last_target = None;
        self.pause = "off";
    }

    fn set_enabled_with(
        &mut self,
        enabled: bool,
        now: Instant,
        open: impl FnOnce() -> io::Result<D>,
    ) -> Result<(), String> {
        if !enabled {
            self.disable();
            self.error = None;
            return Ok(());
        }
        if self.device.is_some() {
            return Ok(());
        }
        match open() {
            Ok(device) => {
                self.device = Some(device);
                self.generation = self.generation.wrapping_add(1);
                self.enabled_at = Some(now);
                self.last_source = None;
                self.last_target = None;
                self.error = None;
                self.pause = "waiting for fresh signed gaze";
                Ok(())
            }
            Err(error) => {
                self.disable();
                let message = enable_error(&error);
                self.error = Some(message.clone());
                Err(message)
            }
        }
    }

    pub(crate) fn snapshot(&self) -> Value {
        let backend = self.device.as_ref().or(self.click_device.as_ref()).map(Pointer::backend);
        json!({
            "enabled": self.device.is_some(),
            "device": backend,
            "device_name": DEVICE_NAME,
            "input_identifier": (backend == Some("/dev/uinput")).then_some(DEVICE_IDENTIFIER),
            "mode": "absolute", "clicks": if self.dwell.delay.is_some() { "dwell and explicit look-and-click" } else { "look-and-click on request" },
            "dwell_ms": self.dwell.delay.map(|d|d.as_millis()),
            "click_device_ready": self.device.is_some() || self.click_device.is_some(), "emitted_clicks": self.clicks,
            "status": if self.error.is_some() { "error" } else { self.pause },
            "error": self.error, "emitted_positions": self.emitted,
            "last_unclamped_target": self.last_target,
            "last_source_timestamp_ns": self.last_source.map(|s| s.timestamp_ns.to_string()),
            "maximum_source_arrival_age_ms": MAX_SOURCE_AGE.as_millis(),
        })
    }

    pub(crate) fn label(&self) -> String {
        if let Some(error) = &self.error {
            format!("MOUSE OFF: {error}")
        } else if self.device.is_some() {
            format!("MOUSE ON: {}", self.pause)
        } else {
            "MOUSE OFF / Super+Shift+M".into()
        }
    }

    /// Target last emitted while pointer movement is ON and still tracking.
    pub(crate) fn fresh_target(&self) -> Option<(f64, f64)> {
        (self.device.is_some() && self.pause == "tracking").then_some(self.last_target).flatten()
    }

    /// Caller snapshots the generation before projecting. A concurrent OFF (or
    /// OFF/ON) invalidates that work, even when a camera-control lease is held.
    pub(crate) fn update(
        &mut self,
        generation: u64,
        now: Instant,
        sample: Result<Sample, &'static str>,
    ) -> Option<String> {
        if self.device.is_none() || self.generation != generation {
            return None;
        }
        let sample = match sample {
            Ok(sample) => sample,
            Err(reason) => {
                self.dwell.interrupt();
                self.pause = reason;
                return None;
            }
        };
        if sample.age > MAX_SOURCE_AGE {
            self.dwell.interrupt();
            self.pause = "paused: stale gaze source";
            return None;
        }
        if now
            .checked_sub(sample.age)
            .zip(self.enabled_at)
            .is_none_or(|(arrived, enabled)| arrived < enabled)
        {
            self.dwell.interrupt();
            self.pause = "waiting for gaze captured after enabling";
            return None;
        }
        if self.last_source.is_some_and(|last| {
            last.eye == sample.source.eye
                && last.authority == sample.source.authority
                && sample.source.timestamp_ns <= last.timestamp_ns
        }) {
            // Do not fight a physical mouse by re-emitting a held prediction.
            return None;
        }
        let Some(point) = absolute_position(sample.target) else {
            self.dwell.interrupt();
            self.pause = "paused: non-finite monitor target";
            return None;
        };
        if let Err(error) = self.device.as_mut().expect("enabled").position(point) {
            self.disable();
            let message = format!("Mouse movement OFF: pointer write failed: {error}");
            self.error = Some(message.clone());
            return Some(message);
        }
        if self.dwell.observe(now,sample.source,sample.age,sample.target) {
            if let Err(error)=self.device.as_mut().expect("enabled").click(point,Button::Left) {
                self.disable();
                let message=format!("Mouse movement OFF: dwell click failed: {error}");
                self.error=Some(message.clone());return Some(message);
            }
            self.clicks+=1;
        }
        self.last_source = Some(sample.source);
        self.last_target = Some(sample.target);
        self.emitted += 1;
        self.pause = "tracking";
        None
    }
}

impl<D: Pointer> Controller<D> {
    /// Click at a calibrated gaze target. Uses the movement device when ON,
    /// else the click-only device (opened on demand). Never clicks without a
    /// fresh finite target.
    fn click_with(
        &mut self,
        button: Button,
        target: Option<(f64, f64)>,
        open: impl FnOnce() -> io::Result<D>,
    ) -> Result<[i32; 2], String> {
        let target = target.ok_or("no fresh calibrated gaze to click at (calibrated, eyes tracked?)")?;
        // Never clamp an off-screen gaze onto the screen edge and click there.
        if !(0.0..=1.0).contains(&target.0) || !(0.0..=1.0).contains(&target.1) {
            return Err("gaze is off screen; nothing clicked".into());
        }
        let point = absolute_position(target).ok_or("gaze target is not finite")?;
        let device = match (self.device.as_mut(), self.click_device.is_some()) {
            (Some(device), _) => device,
            (None, true) => self.click_device.as_mut().expect("present"),
            (None, false) => {
                self.click_device = Some(open().map_err(|e| enable_error(&e).replace("Mouse movement remains OFF", "Click unavailable"))?);
                self.click_device.as_mut().expect("just opened")
            }
        };
        device.click(point, button).map_err(|e| format!("click write failed: {e}"))?;
        self.clicks += 1;
        self.dwell.selected(target);
        Ok(point)
    }

    fn prepare_click_device_with(&mut self, open: impl FnOnce() -> io::Result<D>) {
        if self.device.is_none() && self.click_device.is_none() {
            self.click_device = open().ok();
        }
    }
}

impl Controller<DesktopPointer> {
    /// MOUSE CLICK LEFT|RIGHT at `target` (the latest fresh calibrated gaze).
    pub(crate) fn click(&mut self, action: &str, target: Option<(f64, f64)>) -> Value {
        let button = match action.to_ascii_uppercase().as_str() {
            "LEFT" => Button::Left,
            "RIGHT" => Button::Right,
            _ => return json!({"ok": false, "error": "MOUSE CLICK LEFT|RIGHT"}),
        };
        if target.is_some() && self.device.is_none() && self.click_device.is_none() {
            // A brand-new uinput device drops events until the compositor has
            // registered it; normally the gaze ring opened it ahead of time.
            self.prepare_click_device();
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        match self.click_with(button, target, DesktopPointer::create) {
            Ok(point) => json!({"ok": true, "clicked": format!("{button:?}"), "target": target, "device_point": point}),
            Err(error) => json!({"ok": false, "error": error}),
        }
    }

    /// Open the click-only device ahead of the first look-and-click.
    pub(crate) fn prepare_click_device(&mut self) {
        self.prepare_click_device_with(DesktopPointer::create);
    }
}

impl Controller<DesktopPointer> {
    /// Supervised sessions explicitly opt in. Standalone launches remain OFF.
    /// Opening the scoped device does not bypass fresh-source/target checks.
    pub(crate) fn startup() -> Result<Self, String> {
        let value = match std::env::var("BUTTERCUP_MOUSE_OUTPUT_ON_START") {
            Ok(value) => value,
            Err(std::env::VarError::NotPresent) => "0".into(),
            Err(_) => return Err("invalid BUTTERCUP_MOUSE_OUTPUT_ON_START".into()),
        };
        let dwell_value=std::env::var("BUTTERCUP_DWELL_MS").ok();
        let dwell=dwell::Dwell::configured(dwell_value.as_deref())?;
        let mut controller=Self::startup_with(&value, Instant::now(), DesktopPointer::create)?;
        controller.dwell=dwell;
        Ok(controller)
    }

    pub(crate) fn command(&mut self, action: &str) -> Value {
        let enabled = match action.to_ascii_uppercase().as_str() {
            "STATUS" => return json!({"ok": true, "mouse_output": self.snapshot()}),
            "ON" => true,
            "OFF" => false,
            "TOGGLE" => self.device.is_none(),
            _ => return json!({"ok": false, "error": "MOUSE OUTPUT ON|OFF|TOGGLE|STATUS"}),
        };
        let result = self.set_enabled_with(enabled, Instant::now(), DesktopPointer::create);
        if let Err(error) = &result {
            eprintln!("{error}");
        }
        json!({"ok": result.is_ok(), "error": result.err(), "mouse_output": self.snapshot()})
    }
}

fn enable_error(error: &io::Error) -> String {
    if error.kind() == io::ErrorKind::PermissionDenied
        && std::env::var("BUTTERCUP_POINTER_BACKEND").as_deref() != Ok("wayland") {
        "Mouse movement remains OFF: no write permission to /dev/uinput. Grant your user write access before enabling; Buttercup will not change permissions or use sudo.".into()
    } else {
        format!("Mouse movement remains OFF: cannot create selected pointer: {error}")
    }
}

fn absolute_position(target: (f64, f64)) -> Option<[i32; 2]> {
    (target.0.is_finite() && target.1.is_finite()).then(|| {
        [
            (target.0.clamp(0.0, 1.0) * AXIS_MAX as f64).round() as i32,
            (target.1.clamp(0.0, 1.0) * AXIS_MAX as f64).round() as i32,
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Fake {
        points: Arc<Mutex<Vec<[i32; 2]>>>,
        clicks: Arc<Mutex<Vec<([i32; 2], Button)>>>,
        fail: bool,
        fail_click: bool,
    }
    impl Pointer for Fake {
        fn click(&mut self, point: [i32; 2], button: Button) -> io::Result<()> {
            if self.fail_click {return Err(io::ErrorKind::BrokenPipe.into());}
            self.clicks.lock().unwrap().push((point, button));
            Ok(())
        }

        fn position(&mut self, point: [i32; 2]) -> io::Result<()> {
            if self.fail {
                return Err(io::Error::from(io::ErrorKind::PermissionDenied));
            }
            self.points.lock().unwrap().push(point);
            Ok(())
        }
    }
    fn sample(timestamp: u64, age: Duration, target: (f64, f64)) -> Result<Sample, &'static str> {
        Ok(Sample {
            source: Source {
                eye: 0,
                authority: 1,
                sign_epoch: 1,
                timestamp_ns: timestamp,
            },
            age,
            target,
        })
    }

    #[test]
    fn supervised_startup_requires_fresh_gaze_and_propagates_device_failure() {
        let now = Instant::now();
        let mut c = Controller::<Fake>::startup_with("1", now, || Ok(Fake::default())).unwrap();
        let generation = c.enabled_generation().unwrap();
        assert!(c.fresh_target().is_none());
        c.update(generation, now, sample(1, Duration::from_millis(10), (0.5,0.5)));
        assert!(c.device.as_ref().unwrap().points.lock().unwrap().is_empty());
        assert!(Controller::<Fake>::startup_with("1", now, || Err(io::ErrorKind::PermissionDenied.into())).is_err());
        assert!(Controller::<Fake>::startup_with("bad", now, || panic!("invalid setting must not open")).is_err());
        let off = Controller::<Fake>::startup_with("0", now, || panic!("OFF must not open")).unwrap();
        assert!(off.enabled_generation().is_none());
    }

    #[test]
    fn explicit_selection_cancels_pending_dwell_until_gaze_moves_away() {
        let now=Instant::now();
        let mut c=Controller::<Fake>::startup_with("1",now,||Ok(Fake::default())).unwrap();
        c.dwell=dwell::Dwell::configured(Some("400")).unwrap();
        let generation=c.enabled_generation().unwrap();
        c.update(generation,now,sample(0,Duration::ZERO,(0.5,0.5)));
        c.click_with(Button::Left,Some((0.5,0.5)),||panic!("reuse scoped device")).unwrap();
        for n in 1..20 {
            c.update(generation,now+Duration::from_millis(n*100),sample(n,Duration::ZERO,(0.5,0.5)));
        }
        assert_eq!(c.snapshot()["emitted_clicks"],1);
    }

    #[test]
    fn dwell_uses_scoped_device_and_click_failure_disables_output() {
        for failed in [false,true] {
            let now=Instant::now();
            let mut c=Controller::<Fake>::startup_with("1",now,||Ok(Fake{fail_click:failed,..Fake::default()})).unwrap();
            c.dwell=dwell::Dwell::configured(Some("400")).unwrap();
            let generation=c.enabled_generation().unwrap();
            for n in 0..4 {
                assert!(c.update(generation,now+Duration::from_millis(n*100),sample(n,Duration::ZERO,(0.5,0.5))).is_none());
            }
            let result=c.update(generation,now+Duration::from_millis(400),sample(4,Duration::ZERO,(0.5,0.5)));
            assert_eq!(result.is_some(),failed);
            assert_eq!(c.snapshot()["enabled"],!failed);
            assert_eq!(c.snapshot()["emitted_clicks"],if failed {0} else {1});
            if !failed {
                c.disable();
                c.update(generation,now+Duration::from_secs(1),sample(5,Duration::ZERO,(0.5,0.5)));
                assert_eq!(c.snapshot()["emitted_clicks"],1);
            }
        }
    }

    #[test]
    fn defaults_off_and_off_never_opens_device() {
        let mut c = Controller::<Fake>::default();
        assert_eq!(c.snapshot()["enabled"], false);
        c.set_enabled_with(false, Instant::now(), || panic!("must not open"))
            .unwrap();
    }

    #[test]
    fn permission_denial_warns_and_leaves_output_off() {
        let mut c = Controller::<Fake>::default();
        let e = c
            .set_enabled_with(true, Instant::now(), || {
                Err(io::Error::from(io::ErrorKind::PermissionDenied))
            })
            .unwrap_err();
        assert!(e.contains("no write permission to /dev/uinput"));
        assert_eq!(c.snapshot()["enabled"], false);
        assert_eq!(c.snapshot()["error"], e);
        assert!(c.label().starts_with("MOUSE OFF"));
    }

    #[test]
    fn missing_device_warns_and_can_be_retried() {
        let mut c = Controller::<Fake>::default();
        let now = Instant::now();
        assert!(c
            .set_enabled_with(true, now, || Err(io::Error::from(io::ErrorKind::NotFound)))
            .is_err());
        c.set_enabled_with(true, now, || Ok(Fake::default()))
            .unwrap();
        assert_eq!(c.snapshot()["enabled"], true);
        assert!(c.snapshot()["error"].is_null());
        c.set_enabled_with(true, now, || panic!("ON is idempotent"))
            .unwrap();
    }

    #[test]
    fn absolute_plotter_jumps_without_easing_and_never_replays_old_sources() {
        let mut c = Controller::<Fake>::default();
        let now = Instant::now();
        let fake = Fake::default();
        let points = fake.points.clone();
        c.set_enabled_with(true, now, || Ok(fake)).unwrap();
        let generation = c.enabled_generation().unwrap();
        c.update(generation, now, sample(10, Duration::ZERO, (0.0, 0.0)));
        c.update(generation, now, sample(11, Duration::ZERO, (1.0, 1.0)));
        c.update(generation, now, sample(11, Duration::ZERO, (0.5, 0.5)));
        c.update(generation, now, sample(9, Duration::ZERO, (0.5, 0.5)));
        assert_eq!(*points.lock().unwrap(), [[0, 0], [AXIS_MAX, AXIS_MAX]]);
    }

    #[test]
    fn missing_stale_pre_enable_and_invalid_samples_do_not_move() {
        let mut c = Controller::<Fake>::default();
        let now = Instant::now();
        c.set_enabled_with(true, now, || Ok(Fake::default()))
            .unwrap();
        let generation = c.enabled_generation().unwrap();
        c.update(generation, now, Err("paused: no signed gaze"));
        c.update(
            generation,
            now,
            sample(1, Duration::from_millis(1), (0.5, 0.5)),
        );
        c.update(
            generation,
            now + Duration::from_secs(2),
            sample(2, Duration::from_secs(1), (0.5, 0.5)),
        );
        c.update(generation, now, sample(3, Duration::ZERO, (f64::NAN, 0.5)));
        assert_eq!(c.emitted, 0);
        c.update(generation, now, sample(4, Duration::ZERO, (0.5, 0.5)));
        assert_eq!(c.emitted, 1);
    }

    #[test]
    fn global_gaze_switch_pause_keeps_device_on_and_resumes_absolute_output() {
        let now = Instant::now();
        let mut c = Controller::<Fake>::default();
        let fake = Fake::default();
        let points = fake.points.clone();
        c.set_enabled_with(true, now, || Ok(fake)).unwrap();
        let generation = c.enabled_generation().unwrap();
        c.update(generation, now, sample(10, Duration::ZERO, (0.0, 0.0)));
        c.invalidate_global_settings();
        assert_eq!(c.enabled_generation(), Some(generation));
        assert!(c.snapshot()["last_unclamped_target"].is_null());
        assert_eq!(*points.lock().unwrap(), [[0, 0]]);
        let mut next = sample(11, Duration::ZERO, (1.0, 1.0)).unwrap();
        next.source.authority += 1;
        c.update(generation, now, Ok(next));
        // The new detector's first admissible point is not eased toward the
        // previous detector's point, and no re-enable/uinput reopen is needed.
        assert_eq!(*points.lock().unwrap(), [[0, 0], [AXIS_MAX, AXIS_MAX]]);
        c.update(generation, now, Ok(next));
        assert_eq!(points.lock().unwrap().len(), 2);
    }

    #[test]
    fn off_and_off_on_invalidate_in_flight_work() {
        let mut c = Controller::<Fake>::default();
        let now = Instant::now();
        c.set_enabled_with(true, now, || Ok(Fake::default()))
            .unwrap();
        let generation = c.enabled_generation().unwrap();
        c.set_enabled_with(false, now, || panic!("off")).unwrap();
        c.update(generation, now, sample(1, Duration::ZERO, (0.5, 0.5)));
        c.set_enabled_with(true, now, || Ok(Fake::default()))
            .unwrap();
        c.update(generation, now, sample(2, Duration::ZERO, (0.5, 0.5)));
        assert_eq!(c.emitted, 0);
    }

    #[test]
    fn click_needs_a_fresh_target_and_reuses_one_click_device() {
        let mut c = Controller::<Fake>::default();
        let clicks = Arc::new(Mutex::new(Vec::new()));
        let opens = std::cell::Cell::new(0);
        let open = || {
            opens.set(opens.get() + 1);
            Ok(Fake { clicks: Arc::clone(&clicks), ..Fake::default() })
        };
        assert!(c.click_with(Button::Left, None, open).is_err());
        assert_eq!(opens.get(), 0, "no device opened without a gaze target");
        assert!(c.click_with(Button::Left, Some((f64::NAN, 0.5)), open).is_err());
        assert!(c.click_with(Button::Left, Some((-0.9, -0.6)), open).is_err(), "off-screen gaze is never clamped");
        let point = c.click_with(Button::Left, Some((0.5, 0.25)), open).unwrap();
        c.click_with(Button::Right, Some((1.0, 0.0)), open).unwrap();
        assert_eq!(opens.get(), 1);
        assert_eq!(*clicks.lock().unwrap(), vec![(point, Button::Left), ([AXIS_MAX, 0], Button::Right)]);
        assert_eq!(c.snapshot()["enabled"], false, "clicking never enables pointer movement");
        assert!(c.fresh_target().is_none());
    }

    #[test]
    fn write_error_disables_device_and_is_visible() {
        let mut c = Controller::<Fake>::default();
        let now = Instant::now();
        c.set_enabled_with(true, now, || {
            Ok(Fake {
                fail: true,
                ..Fake::default()
            })
        })
        .unwrap();
        let error = c
            .update(c.generation, now, sample(1, Duration::ZERO, (0.5, 0.5)))
            .unwrap();
        assert!(error.contains("write failed"));
        assert_eq!(c.snapshot()["enabled"], false);
    }

    #[test]
    fn clamping_is_at_device_boundary_not_in_prediction() {
        assert_eq!(absolute_position((-10.0, 10.0)), Some([0, AXIS_MAX]));
        assert_eq!(absolute_position((0.5, 0.5)), Some([32768, 32768]));
        assert_eq!(absolute_position((f64::INFINITY, 0.0)), None);
    }
}
