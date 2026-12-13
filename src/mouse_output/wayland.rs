//! Pointer lifetime is bound to one compositor connection. Never reconnect or
//! fall back to a seat-wide device when that compositor disappears.
use super::{Button, Pointer, AXIS_MAX};
use std::{io, time::Instant, os::fd::AsRawFd};
use wayland_client::{
    delegate_noop, globals::{registry_queue_init, GlobalListContents},
    protocol::{wl_pointer, wl_registry}, Connection, Dispatch, QueueHandle,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1,
    zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
};

struct State;
impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(_: &mut Self, _: &wl_registry::WlRegistry, _: wl_registry::Event,
             _: &GlobalListContents, _: &Connection, _: &QueueHandle<Self>) {}
}
delegate_noop!(State: ignore ZwlrVirtualPointerManagerV1);
delegate_noop!(State: ignore ZwlrVirtualPointerV1);

pub(crate) struct WlrPointer {
    connection: Connection,
    manager: ZwlrVirtualPointerManagerV1,
    pointer: ZwlrVirtualPointerV1,
    start: Instant,
}

pub(crate) enum WaylandPointer {
    Wlr(WlrPointer),
    Kde(super::kde::KdePointer),
    Gnome(super::gnome::GnomePointer),
}
impl Pointer for WaylandPointer {
    fn backend(&self) -> &'static str {
        match self { Self::Wlr(p) => p.backend(), Self::Kde(p) => p.backend(), Self::Gnome(p) => p.backend() }
    }
    fn position(&mut self, point: [i32; 2]) -> io::Result<()> {
        match self { Self::Wlr(p) => p.position(point), Self::Kde(p) => p.position(point), Self::Gnome(p) => p.position(point) }
    }
    fn click(&mut self, point: [i32; 2], button: Button) -> io::Result<()> {
        match self { Self::Wlr(p) => p.click(point, button), Self::Kde(p) => p.click(point, button), Self::Gnome(p) => p.click(point, button) }
    }
}

fn error(e: impl std::fmt::Display) -> io::Error {
    io::Error::other(format!("compositor pointer: {e}"))
}

impl WaylandPointer {
    pub(crate) fn create() -> io::Result<Self> {
        let connection = Connection::connect_to_env().map_err(error)?;
        if let Some(expected) = std::env::var_os("BUTTERCUP_COMPOSITOR_ID") {
            let backend = connection.backend();
            let mut peer: libc::ucred = unsafe { std::mem::zeroed() };
            let mut size = std::mem::size_of_val(&peer) as libc::socklen_t;
            // SAFETY: valid connection fd and correctly sized writable ucred.
            if unsafe { libc::getsockopt(backend.poll_fd().as_raw_fd(), libc::SOL_SOCKET,
                libc::SO_PEERCRED, (&mut peer as *mut libc::ucred).cast(), &mut size) } != 0 {
                return Err(io::Error::last_os_error());
            }
            let info = std::fs::read_to_string(format!("/proc/{}/stat", peer.pid))?;
            let start = info.rsplit_once(") ").and_then(|(_, fields)| fields.split_whitespace().nth(19))
                .ok_or_else(|| error("compositor process identity unavailable"))?;
            let actual = format!("{}:{start}", peer.pid);
            if expected != std::ffi::OsStr::new(&actual) {
                return Err(error("compositor process changed; refusing pointer connection"));
            }
        }
        let (globals, mut queue) = registry_queue_init::<State>(&connection).map_err(error)?;
        if !globals.contents().with_list(|list| list.iter().any(|g| g.interface == "zwlr_virtual_pointer_manager_v1")) {
            if globals.contents().with_list(|list|list.iter().any(|g|g.interface=="org_kde_kwin_fake_input")) {
                return super::kde::KdePointer::create(connection).map(Self::Kde);
            }
            return super::gnome::GnomePointer::create(connection).map(Self::Gnome);
        }
        let manager: ZwlrVirtualPointerManagerV1 = globals
            .bind(&queue.handle(), 1..=2, ()).map_err(error)?;
        let pointer = manager.create_virtual_pointer(None, &queue.handle(), ());
        // Ensure registration before the first click. No udev settling delay.
        queue.roundtrip(&mut State).map_err(error)?;
        Ok(Self::Wlr(WlrPointer { connection, manager, pointer, start: Instant::now() }))
    }

}

impl WlrPointer {
    fn motion(&self, point: [i32; 2]) -> io::Result<()> {
        if point.iter().any(|p| !(0..=AXIS_MAX).contains(p)) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid pointer coordinate"));
        }
        self.pointer.motion_absolute(self.start.elapsed().as_millis() as u32,
            point[0] as u32, point[1] as u32, AXIS_MAX as u32, AXIS_MAX as u32);
        Ok(())
    }
}

impl Pointer for WlrPointer {
    fn backend(&self) -> &'static str { "wayland-virtual-pointer" }
    fn position(&mut self, point: [i32; 2]) -> io::Result<()> {
        self.motion(point)?;
        self.pointer.frame();
        self.connection.flush().map_err(error)
    }
    fn click(&mut self, point: [i32; 2], button: Button) -> io::Result<()> {
        self.motion(point)?;
        let time = self.start.elapsed().as_millis() as u32;
        let code = match button { Button::Left => 0x110, Button::Right => 0x111 };
        self.pointer.button(time, code, wl_pointer::ButtonState::Pressed);
        self.pointer.frame();
        self.pointer.button(time, code, wl_pointer::ButtonState::Released);
        self.pointer.frame();
        self.connection.flush().map_err(error)
    }
}

impl Drop for WlrPointer {
    fn drop(&mut self) {
        self.pointer.destroy();
        self.manager.destroy();
        let _ = self.connection.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, Write};
    #[test]
    #[ignore = "injects pointer input; run only in the disposable QEMU compositor"]
    fn guest_pointer_click() {
        assert_eq!(std::fs::read_to_string("/etc/hostname").unwrap().trim(), "throne-login-lab");
        let mut pointer = crate::mouse_output::DesktopPointer::create().unwrap();
        assert_eq!(pointer.backend(), std::env::var("BUTTERCUP_TEST_EXPECTED_POINTER").unwrap_or_else(|_| "wayland-virtual-pointer".into()));
        println!("POINTER READY");
        io::stdout().flush().unwrap();
        for line in io::stdin().lock().lines() {
            let line = line.unwrap();
            let words: Vec<_> = line.split_whitespace().collect();
            match words.as_slice() {
                ["CLICK"] | ["CLICK", _, _] => {
                    let point = if words.len() == 3 {
                        [words[1].parse().unwrap(), words[2].parse().unwrap()]
                    } else { [AXIS_MAX / 2, AXIS_MAX / 2] };
                    let result = pointer.click(point, Button::Left);
                    println!("POINTER CLICK {}", if result.is_ok() { "OK" } else { "ERROR" });
                }
                ["MOVE", x, y] => {
                    let result=pointer.position([x.parse().unwrap(),y.parse().unwrap()]);
                    println!("POINTER MOVE {}",if result.is_ok(){"OK"}else{"ERROR"});
                }
                ["EXIT"] => break,
                _ => panic!("unknown fixture command"),
            }
            io::stdout().flush().unwrap();
        }
    }
}
