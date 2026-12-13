//! Opt-in GNOME Shell local accessibility transport. No portal/uinput fallback.
use super::{Button, Pointer, AXIS_MAX};
use std::{io::{self, Read, Write}, os::{fd::AsRawFd, unix::net::UnixStream}, path::PathBuf, time::Duration};
use wayland_client::Connection;

pub(crate) struct GnomePointer {
    _compositor: Connection,
    stream: UnixStream,
    failed: bool,
}
fn credentials(fd:std::os::fd::RawFd)->io::Result<libc::ucred> {
    let mut peer:libc::ucred=unsafe{std::mem::zeroed()};
    let mut size=std::mem::size_of_val(&peer) as libc::socklen_t;
    // SAFETY: caller retains a live socket; correctly sized writable ucred.
    if unsafe{libc::getsockopt(fd,libc::SOL_SOCKET,libc::SO_PEERCRED,(&mut peer as *mut libc::ucred).cast(),&mut size)}!=0 {
        return Err(io::Error::last_os_error());
    }
    Ok(peer)
}
fn refused(message:&str)->io::Error {io::Error::new(io::ErrorKind::PermissionDenied,message)}
fn role(value:&str)->io::Result<u32> {
    match value {"user"=>Ok(1),"lock"=>Ok(2),"greeter"=>Ok(3),_=>Err(refused("invalid BUTTERCUP_SESSION_ROLE"))}
}
impl GnomePointer {
    pub(crate) fn create(connection:Connection)->io::Result<Self> {
        let peer=credentials(connection.backend().poll_fd().as_raw_fd())?;
        if peer.uid!=unsafe{libc::geteuid()} {return Err(refused("GNOME compositor must belong to this user"));}
        let runtime=std::env::var_os("XDG_RUNTIME_DIR").ok_or_else(||refused("missing XDG_RUNTIME_DIR"))?;
        let path=PathBuf::from(runtime).join("throne-pointer").join(format!("{}.sock",peer.pid));
        let stream=UnixStream::connect(path)?;
        let server=credentials(stream.as_raw_fd())?;
        if server.pid!=peer.pid || server.uid!=peer.uid {return Err(refused("GNOME pointer server is not the retained compositor"));}
        stream.set_read_timeout(Some(Duration::from_secs(1)))?;
        stream.set_write_timeout(Some(Duration::from_secs(1)))?;
        let role=role(&std::env::var("BUTTERCUP_SESSION_ROLE").unwrap_or_else(|_|"user".into()))?;
        let mut pointer=Self{_compositor:connection,stream,failed:false};
        pointer.request([0,role,1,0])?;
        Ok(pointer)
    }
    fn request(&mut self,request:[u32;4])->io::Result<()> {
        if self.failed {return Err(refused("GNOME pointer connection was revoked; explicit recreation required"));}
        let result=(|| {
            let mut bytes=[0u8;16];
            for (chunk,value) in bytes.chunks_exact_mut(4).zip(request) {chunk.copy_from_slice(&value.to_le_bytes());}
            self.stream.write_all(&bytes)?;
            let mut reply=[0u8;4];self.stream.read_exact(&mut reply)?;
            if reply!=[0;4] {return Err(refused("GNOME pointer rejected packet"));}
            Ok(())
        })();
        if result.is_err() {self.failed=true;let _=self.stream.shutdown(std::net::Shutdown::Both);}
        result
    }
    fn send(&mut self,op:u32,point:[i32;2],button:u32)->io::Result<()> {
        if point.iter().any(|p|!(0..=AXIS_MAX).contains(p)) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,"invalid GNOME pointer coordinate"));
        }
        self.request([op,point[0] as u32,point[1] as u32,button])
    }
}
impl Pointer for GnomePointer {
    fn backend(&self)->&'static str {"wayland-gnome-pointer"}
    fn position(&mut self,point:[i32;2])->io::Result<()> {self.send(1,point,0)}
    fn click(&mut self,point:[i32;2],button:Button)->io::Result<()> {
        self.send(2,point,match button{Button::Left=>0x110,Button::Right=>0x111})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn session_roles_are_explicit_and_unknown_roles_are_denied() {
        assert_eq!(role("user").unwrap(),1);assert_eq!(role("lock").unwrap(),2);assert_eq!(role("greeter").unwrap(),3);
        for value in ["", "root", "unlock", "USER"] {assert!(role(value).is_err());}
    }
}
