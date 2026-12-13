//! Remote priority/control lease inside the mandatory camera gateway.
//! Coordination sockets carry no capture or actuator commands. Hardware sockets
//! remain inaccessible until both local cooperation and this lease are ready.
use super::{err,open_coordination};
use serde_json::Value;
use std::{io::{self,BufRead,BufReader,Read,Write},net::{Shutdown,SocketAddr,TcpStream},sync::{Arc,Condvar,Mutex},thread,time::{Duration,Instant}};
#[derive(Clone)]
struct Credential {session:u64,epoch:u64,key:String}
#[derive(Default)]
struct State {credential:Option<Credential>,ready:bool,committed:bool,failed:Option<String>}
pub(super) struct Remote {
    stream:Mutex<TcpStream>,state:Arc<(Mutex<State>,Condvar)>,reader:Option<thread::JoinHandle<()>>,
}
impl Remote {
    pub fn queue(endpoint:SocketAddr,timeout:Duration)->io::Result<Self> {
        let mut stream=open_coordination(endpoint,timeout)?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        stream.write_all(b"SESSION 1\nREQUEST 100\n")?;
        let input=stream.try_clone()?;let state=Arc::new((Mutex::new(State::default()),Condvar::new()));let shared=Arc::clone(&state);
        let reader=thread::Builder::new().name("podbay-control-session".into()).spawn(move|| {
            let result=(||->io::Result<()> {
                let mut input=BufReader::new(input);let mut line=Vec::new();
                loop {
                    let bytes=match input.fill_buf(){Ok(bytes)=>bytes,Err(e) if matches!(e.kind(),io::ErrorKind::TimedOut|io::ErrorKind::WouldBlock)=>continue,Err(e)=>return Err(e)};
                    if bytes.is_empty(){return Err(err("Podbay coordination session disconnected"));}
                    let n=bytes.iter().position(|b|*b==b'\n').map_or(bytes.len(),|i|i+1);line.extend_from_slice(&bytes[..n]);input.consume(n);
                    if line.len()>16384{return Err(err("oversized Podbay session event"));}
                    if line.last()!=Some(&b'\n'){continue;}
                    let event:Value=serde_json::from_slice(&line)?;line.clear();
                    if event["schema"]!="podbay.event.v1"{return Err(err("unsupported Podbay session protocol"));}
                    let(mut current,notify)=(shared.0.lock().unwrap(),&shared.1);
                    match event["event"].as_str(){
                        Some("lease_granted")=>{
                            let session=event["session"].as_u64().filter(|v|*v>0).ok_or_else(||err("invalid session id"))?;
                            let epoch=event["epoch"].as_u64().filter(|v|*v>0).ok_or_else(||err("invalid lease epoch"))?;
                            let key=event["credential"].as_str().filter(|s|s.len()==32 && s.bytes().all(|b|b.is_ascii_hexdigit())).ok_or_else(||err("invalid lease credential"))?.into();
                            if current.credential.is_some(){return Err(err("unsolicited replacement lease"));}
                            current.credential=Some(Credential{session,epoch,key});current.ready=false;
                        },
                        Some("lease_revoked")=>{
                            current.credential=None;current.ready=false;
                            // While still queued for the local lock, no sensor
                            // command or capture is authorized. A higher-priority
                            // requester may preempt this tentative grant; wait
                            // for a fresh credential before local acquisition.
                            // Once activation begins, revocation remains fatal.
                            if current.committed {current.failed=Some("Podbay camera revoked control lease".into());}
                        },
                        Some("mode")=>{current.ready=current.committed && current.credential.is_some() && event["effective"]=="smart-roi" && event["applied"]=="smart-roi" && event["generation"].as_u64().is_some() && event["generation"]==event["applied_generation"] && event["fault"]==false;},
                        Some("error")=>return Err(err("Podbay camera rejected session request")),
                        _=>{},
                    }
                    notify.notify_all();
                }
            })();
            let mut current=shared.0.lock().unwrap();current.ready=false;current.failed=Some(result.unwrap_err().to_string());shared.1.notify_all();
        })?;
        Ok(Self{stream:Mutex::new(stream),state,reader:Some(reader)})
    }
    pub fn granted(&self)->io::Result<bool>{let s=self.state.0.lock().unwrap();if let Some(e)=&s.failed{return Err(err(e.clone()));}Ok(s.credential.is_some())}
    pub fn activate(&self,timeout:Duration)->io::Result<()> {
        let deadline=Instant::now()+timeout;
        let mut current=self.state.0.lock().unwrap();
        while current.credential.is_none(){
            if let Some(e)=&current.failed{return Err(err(e.clone()));}
            let left=deadline.saturating_duration_since(Instant::now());if left.is_zero(){return Err(err("timed out waiting for Podbay priority lease"));}
            current=self.state.1.wait_timeout(current,left).unwrap().0;
        }
        current.committed=true;current.ready=false;
        drop(current);self.stream.lock().unwrap().write_all(b"MODE smart-roi\n")?;
        let mut current=self.state.0.lock().unwrap();
        while !current.ready {
            if let Some(e)=&current.failed{return Err(err(e.clone()));}
            let left=deadline.saturating_duration_since(Instant::now());if left.is_zero(){return Err(err("timed out waiting for applied Podbay sensor mode"));}
            current=self.state.1.wait_timeout(current,left).unwrap().0;
        }Ok(())
    }
    pub fn check(&self)->io::Result<()> {
        let current=self.state.0.lock().unwrap();
        if let Some(e)=&current.failed{return Err(err(e.clone()));}
        if !current.committed || current.credential.is_none() || !current.ready{return Err(err("Podbay control lease is not ready"));}Ok(())
    }
    pub fn bind(&self,stream:&mut TcpStream,timeout:Duration)->io::Result<()> {
        self.check()?;
        let credential=self.state.0.lock().unwrap().credential.clone().ok_or_else(||err("Podbay control lease missing"))?;
        stream.set_read_timeout(Some(timeout))?;stream.set_write_timeout(Some(timeout))?;
        writeln!(stream,"LEASE {} {} {}",credential.session,credential.epoch,credential.key)?;
        let mut reply=Vec::new();loop{let mut b=[0u8];stream.read_exact(&mut b)?;reply.push(b[0]);if reply.len()>512{return Err(io::Error::new(io::ErrorKind::PermissionDenied,"invalid Podbay lease response"));}if b[0]==b'\n'{break;}}
        if reply!=b"OK LEASE\n"{return Err(io::Error::new(io::ErrorKind::PermissionDenied,"Podbay rejected capture/control lease"));}
        self.check()?;stream.set_read_timeout(None)?;stream.set_write_timeout(None)?;Ok(())
    }
}
impl Drop for Remote {
    fn drop(&mut self){
        if let Ok(stream)=self.stream.get_mut(){let _=stream.write_all(b"RELEASE\n");let _=stream.shutdown(Shutdown::Both);}
        if let Some(reader)=self.reader.take(){let _=reader.join();}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{net::TcpListener,sync::mpsc};
    #[test]
    fn queued_lease_can_be_preempted_before_any_camera_access() {
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();
        let address=listener.local_addr().unwrap();
        let(tx,rx)=mpsc::channel();
        let server=thread::spawn(move|| {
            let(mut peer,_)=listener.accept().unwrap();
            peer.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let mut reader=BufReader::new(peer.try_clone().unwrap());
            let mut line=String::new();
            for expected in ["SESSION 1\n","REQUEST 100\n"] {
                line.clear();reader.read_line(&mut line).unwrap();assert_eq!(line,expected);
            }
            tx.send(peer.try_clone().unwrap()).unwrap();
            // No capture/control command is sent for the first tentative grant.
            line.clear();reader.read_line(&mut line).unwrap();assert_eq!(line,"MODE smart-roi\n");
            peer.write_all(b"{\"schema\":\"podbay.event.v1\",\"event\":\"mode\",\"effective\":\"smart-roi\",\"applied\":\"smart-roi\",\"generation\":2,\"applied_generation\":2,\"fault\":false}\n").unwrap();
            line.clear();reader.read_line(&mut line).unwrap();assert_eq!(line,"RELEASE\n");
        });
        let remote=Remote::queue(address,Duration::from_secs(2)).unwrap();
        let mut peer=rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let wait=|wanted| {
            let deadline=Instant::now()+Duration::from_secs(2);
            while remote.granted().unwrap()!=wanted {
                assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(1));
            }
        };
        writeln!(peer,"{}",serde_json::json!({"schema":"podbay.event.v1","event":"lease_granted","session":1,"epoch":1,"credential":"ab".repeat(16)})).unwrap();
        wait(true);
        assert!(remote.check().is_err()); // tentative grant is not access
        peer.write_all(b"{\"schema\":\"podbay.event.v1\",\"event\":\"lease_revoked\",\"session\":1,\"epoch\":1}\n").unwrap();
        wait(false);
        writeln!(peer,"{}",serde_json::json!({"schema":"podbay.event.v1","event":"lease_granted","session":1,"epoch":2,"credential":"cd".repeat(16)})).unwrap();
        wait(true);
        remote.activate(Duration::from_secs(2)).unwrap();remote.check().unwrap();
        drop(remote);server.join().unwrap();
    }
    #[test]
    fn authenticated_capture_and_control_are_fenced_by_revocation() {
        let listener=TcpListener::bind("127.0.0.1:0").unwrap();let address=listener.local_addr().unwrap();
        let(revoke_tx,revoke_rx)=mpsc::channel();
        let server=thread::spawn(move|| {
            let(mut session,_)=listener.accept().unwrap();session.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let mut reader=BufReader::new(session.try_clone().unwrap());let mut line=String::new();
            reader.read_line(&mut line).unwrap();assert_eq!(line,"SESSION 1\n");line.clear();reader.read_line(&mut line).unwrap();assert_eq!(line,"REQUEST 100\n");
            writeln!(session,"{}",serde_json::json!({"schema":"podbay.event.v1","event":"lease_granted","session":4,"epoch":9,"credential":"ab".repeat(16)})).unwrap();
            line.clear();reader.read_line(&mut line).unwrap();assert_eq!(line,"MODE smart-roi\n");
            session.write_all(b"{\"schema\":\"podbay.event.v1\",\"event\":\"mode\",\"effective\":\"smart-roi\",\"applied\":\"smart-roi\",\"generation\":2,\"applied_generation\":2,\"fault\":false}\n").unwrap();
            let(mut socket,_)=listener.accept().unwrap();let mut binding=BufReader::new(socket.try_clone().unwrap());line.clear();binding.read_line(&mut line).unwrap();assert_eq!(line,format!("LEASE 4 9 {}\n","ab".repeat(16)));socket.write_all(b"OK LEASE\n").unwrap();
            revoke_rx.recv_timeout(Duration::from_secs(3)).unwrap();
            session.write_all(b"{\"schema\":\"podbay.event.v1\",\"event\":\"lease_revoked\",\"session\":4,\"epoch\":9}\n").unwrap();
            line.clear();let _=reader.read_line(&mut line);
        });
        let remote=Remote::queue(address,Duration::from_secs(2)).unwrap();remote.activate(Duration::from_secs(2)).unwrap();remote.check().unwrap();
        let mut capture=TcpStream::connect(address).unwrap();remote.bind(&mut capture,Duration::from_secs(2)).unwrap();
        revoke_tx.send(()).unwrap();let end=Instant::now()+Duration::from_secs(2);
        while remote.check().is_ok(){assert!(Instant::now()<end);thread::sleep(Duration::from_millis(1));}
        assert!(remote.bind(&mut capture,Duration::from_secs(1)).is_err());drop(remote);server.join().unwrap();
    }
}
