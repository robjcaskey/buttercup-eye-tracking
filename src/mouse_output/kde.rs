//! Explicit KDE accessibility integration. KWin must authorize the executable's
//! desktop entry for its private fake-input interface. No permission bypass,
//! reconnect, seat-wide fallback, or automatic desktop-file installation.
use super::{Button, Pointer, AXIS_MAX};
use std::{collections::BTreeMap, io, os::fd::AsRawFd, time::Duration};
use wayland_client::{delegate_noop, globals::{registry_queue_init, GlobalListContents},
    protocol::{wl_output, wl_registry}, Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols::xdg::xdg_output::zv1::client::{
    zxdg_output_manager_v1::ZxdgOutputManagerV1, zxdg_output_v1::{self, ZxdgOutputV1}};
use wayland_protocols_plasma::fake_input::client::org_kde_kwin_fake_input::OrgKdeKwinFakeInput;

#[derive(Clone, Default, Debug, PartialEq, Eq)]
struct Output { position: Option<[i32; 2]>, size: Option<[i32; 2]> }
#[derive(Default)]
struct State { outputs: BTreeMap<u32, Output>, initialized: bool, changed: bool }
impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(state: &mut Self, _: &wl_registry::WlRegistry, event: wl_registry::Event,
        _: &GlobalListContents, _: &Connection, _: &QueueHandle<Self>) {
        if !state.initialized { return; }
        match event {
            wl_registry::Event::Global { interface, .. } if interface == "wl_output" => state.changed = true,
            wl_registry::Event::GlobalRemove { name } if state.outputs.contains_key(&name) => state.changed = true,
            _ => (),
        }
    }
}
impl Dispatch<wl_output::WlOutput, u32> for State {
    fn event(_: &mut Self, _: &wl_output::WlOutput, _: wl_output::Event,
        _: &u32, _: &Connection, _: &QueueHandle<Self>) {}
}
impl Dispatch<ZxdgOutputV1, u32> for State {
    fn event(state: &mut Self, _: &ZxdgOutputV1, event: zxdg_output_v1::Event,
        id: &u32, _: &Connection, _: &QueueHandle<Self>) {
        let output = state.outputs.entry(*id).or_default();
        let before = output.clone();
        match event {
            zxdg_output_v1::Event::LogicalPosition { x, y } => output.position = Some([x,y]),
            zxdg_output_v1::Event::LogicalSize { width, height } => output.size = Some([width,height]),
            _ => (),
        }
        if state.initialized && *output != before { state.changed = true; }
    }
}
delegate_noop!(State: ignore OrgKdeKwinFakeInput);
delegate_noop!(State: ignore ZxdgOutputManagerV1);

fn error(e: impl std::fmt::Display) -> io::Error { io::Error::other(format!("KDE pointer: {e}")) }

// Coordinates are compositor logical pixels, not physical monitor pixels.
fn mapped_point(outputs: &BTreeMap<u32, Output>, point: [i32;2]) -> io::Result<[f64;2]> {
    if outputs.is_empty() || point.iter().any(|p| !(0..=AXIS_MAX).contains(p)) {
        return Err(error("missing outputs or invalid pointer coordinate"));
    }
    let mut rects = Vec::new();
    for output in outputs.values() {
        let [x,y] = output.position.ok_or_else(|| error("output position unavailable"))?;
        let [w,h] = output.size.ok_or_else(|| error("output size unavailable"))?;
        if w <= 0 || h <= 0 { return Err(error("invalid output size")); }
        let rect = [i64::from(x),i64::from(y),i64::from(x)+i64::from(w),i64::from(y)+i64::from(h)];
        // Wayland fixed has 24 signed integer bits; avoid silent conversion wrap.
        if rect.iter().any(|v| !(-8_388_608..8_388_608).contains(v)) {
            return Err(error("output outside Wayland fixed coordinate range"));
        }
        rects.push(rect);
    }
    let left = rects.iter().map(|r|r[0]).min().unwrap();
    let top = rects.iter().map(|r|r[1]).min().unwrap();
    let right = rects.iter().map(|r|r[2]).max().unwrap();
    let bottom = rects.iter().map(|r|r[3]).max().unwrap();
    let x = left as f64 + point[0] as f64 / AXIS_MAX as f64 * (right-left-1) as f64;
    let y = top as f64 + point[1] as f64 / AXIS_MAX as f64 * (bottom-top-1) as f64;
    if !rects.iter().any(|r|x >= r[0] as f64 && x < r[2] as f64 && y >= r[1] as f64 && y < r[3] as f64) {
        return Err(error("target is in a gap between outputs"));
    }
    Ok([x,y])
}

pub(crate) struct KdePointer {
    connection: Connection,
    queue: EventQueue<State>,
    state: State,
    pointer: OrgKdeKwinFakeInput,
    manager: ZxdgOutputManagerV1,
    outputs: Vec<(wl_output::WlOutput,ZxdgOutputV1)>,
}
impl KdePointer {
    // Connection is already checked against the supervisor's compositor identity.
    pub(crate) fn create(connection: Connection) -> io::Result<Self> {
        let (globals, mut queue) = registry_queue_init::<State>(&connection).map_err(error)?;
        let handle = queue.handle();
        let pointer: OrgKdeKwinFakeInput = globals.bind(&handle,5..=5,()).map_err(error)?;
        let manager: ZxdgOutputManagerV1 = globals.bind(&handle,3..=3,()).map_err(error)?;
        let mut state = State::default();
        let mut outputs = Vec::new();
        for global in globals.contents().clone_list().into_iter().filter(|g|g.interface == "wl_output") {
            if global.version < 2 { return Err(error("wl_output version is too old")); }
            let output: wl_output::WlOutput = globals.registry().bind(global.name,global.version.min(4),&handle,global.name);
            let logical = manager.get_xdg_output(&output,&handle,global.name);
            state.outputs.insert(global.name,Output::default());
            outputs.push((output,logical));
        }
        pointer.authenticate("Buttercup eye tracking".into(),"User-enabled compositor-scoped gaze pointer".into());
        queue.roundtrip(&mut state).map_err(error)?;
        // Validate every output, without requiring the center to occupy a display.
        for (id,output) in &state.outputs {
            mapped_point(&BTreeMap::from([(*id,output.clone())]),[0,0])?;
        }
        if outputs.is_empty() { return Err(error("no compositor outputs")); }
        state.initialized = true;
        Ok(Self { connection, queue, state, pointer, manager, outputs })
    }
    fn motion(&mut self, point: [i32;2]) -> io::Result<()> {
        self.queue.dispatch_pending(&mut self.state).map_err(error)?;
        if let Some(guard) = self.queue.prepare_read() {
            let mut fd = libc::pollfd { fd: guard.connection_fd().as_raw_fd(), events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid pollfd; zero timeout never waits on the compositor.
            let ready = unsafe { libc::poll(&mut fd,1,0) };
            if ready < 0 { return Err(io::Error::last_os_error()); }
            if ready > 0 { guard.read().map_err(error)?; }
        }
        self.queue.dispatch_pending(&mut self.state).map_err(error)?;
        if self.state.changed { return Err(error("output layout changed; pointer must be re-enabled")); }
        let [x,y] = mapped_point(&self.state.outputs,point)?;
        self.pointer.pointer_motion_absolute(x,y);
        Ok(())
    }
}
impl Pointer for KdePointer {
    fn backend(&self) -> &'static str { "wayland-kde-pointer" }
    fn position(&mut self, point: [i32;2]) -> io::Result<()> {
        self.motion(point)?;
        self.connection.flush().map_err(error)
    }
    fn click(&mut self, point: [i32;2], button: Button) -> io::Result<()> {
        self.motion(point)?;
        let code = match button { Button::Left => 0x110, Button::Right => 0x111 };
        self.pointer.button(code,1);
        self.connection.flush().map_err(error)?;
        // Qt's native OSK needs a dispatched press before release. The target is
        // fresh at the press; the bounded hold emits no further movement.
        std::thread::sleep(Duration::from_millis(80));
        self.pointer.button(code,0);
        self.connection.flush().map_err(error)
    }
}
impl Drop for KdePointer {
    fn drop(&mut self) {
        self.pointer.destroy();
        for (output,logical) in &self.outputs {
            logical.destroy();
            if wayland_client::Proxy::version(output) >= 3 { output.release(); }
        }
        self.manager.destroy();
        let _ = self.connection.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn output(x:i32,y:i32,w:i32,h:i32) -> Output { Output { position:Some([x,y]),size:Some([w,h]) } }
    #[test]
    fn logical_output_extent_and_negative_origin() {
        let outputs = BTreeMap::from([(1,output(-1280,0,1280,800)),(2,output(0,0,1920,1080))]);
        assert_eq!(mapped_point(&outputs,[0,0]).unwrap(),[-1280.0,0.0]);
        assert_eq!(mapped_point(&outputs,[AXIS_MAX,AXIS_MAX]).unwrap(),[1919.0,1079.0]);
        assert!(mapped_point(&outputs,[0,AXIS_MAX]).is_err());
    }
    #[test]
    fn refuses_incomplete_invalid_and_overflowing_layouts() {
        for item in [Output::default(),output(0,0,0,800),output(i32::MAX,0,1280,800)] {
            assert!(mapped_point(&BTreeMap::from([(1,item)]),[0,0]).is_err());
        }
        assert!(mapped_point(&BTreeMap::new(),[0,0]).is_err());
        assert!(mapped_point(&BTreeMap::from([(1,output(0,0,1280,800))]),[-1,0]).is_err());
    }
}
