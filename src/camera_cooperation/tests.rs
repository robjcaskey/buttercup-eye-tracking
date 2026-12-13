use super::*;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

#[test]
#[ignore = "QEMU-only supervised owner fixture; authenticated sockets, no eye inference"]
fn guest_supervised_camera_owner() {
    assert_eq!(fs::read_to_string("/etc/hostname").unwrap().trim(), "throne-login-lab");
    if env::var("BUTTERCUP_CALIBRATION_SCOPE").as_deref() == Ok("volatile") {
        let store = crate::calibration_store::Store::from_env(Path::new("unused-development-profile")).unwrap();
        assert!(!store.legacy());
        assert!(store.load().unwrap().is_none());
    }
    let capture = env::var("BUTTERCUP_CAMERA_ADDRESS").unwrap();
    let control = env::var("BUTTERCUP_VCM_ADDRESS").unwrap();
    start(&capture, &control).unwrap();
    let mut sockets = Vec::new();
    for endpoint in [&capture, &control] {
        let mut socket = connect_timeout(&endpoint.parse().unwrap(), Duration::from_secs(2)).unwrap();
        socket.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        socket.write_all(b"PING\n").unwrap();
        let mut response = [0;8];
        socket.read_exact(&mut response).unwrap();
        assert_eq!(&response, b"OK PONG\n");
        sockets.push(socket);
    }
    use crate::mouse_output::Controller;
    let pointer_commands = env::var_os("BUTTERCUP_TEST_POINTER_COMMANDS").map(PathBuf::from);
    let mut pointer = pointer_commands.as_ref().map(|_| {
        let pointer = Controller::startup().unwrap();
        assert!(pointer.enabled_generation().is_some(), "supervisor must request pointer ON");
        assert_eq!(pointer.snapshot()["device"], env::var("BUTTERCUP_TEST_EXPECTED_POINTER")
            .unwrap_or_else(|_| "wayland-virtual-pointer".into()));
        assert!(pointer.fresh_target().is_none(), "startup must not reuse a stale target");
        pointer
    });
    fs::write(env::var("BUTTERCUP_TEST_READY").unwrap(), std::process::id().to_string()).unwrap();
    let mut dwell_sequence=0u64;
    let deadline = Instant::now() + Duration::from_secs(60);
    while !yield_requested() {
        assert!(Instant::now() < deadline, "test owner exceeded lifetime");
        if let (Some(path), Some(pointer)) = (&pointer_commands, pointer.as_mut()) {
            match fs::read_to_string(path) {
                Ok(command) => {
                    fs::remove_file(path).unwrap();
                    let coordinates: Vec<i32> = command.split_whitespace().map(|n| n.parse().unwrap()).collect();
                    assert_eq!(coordinates.len(), 2);
                    // Deterministic targets replace eye inference only in this ignored fixture.
                    let target=(coordinates[0] as f64/65535.0,coordinates[1] as f64/65535.0);
                    if let Some(ms)=pointer.snapshot()["dwell_ms"].as_u64() {
                        use crate::mouse_output::{Sample,Source};
                        let generation=pointer.enabled_generation().unwrap();
                        let before=pointer.snapshot()["emitted_clicks"].as_u64().unwrap();
                        let mut update=|point| {
                            dwell_sequence+=1;
                            assert!(pointer.update(generation,Instant::now(),Ok(Sample {
                                source:Source{eye:0,authority:1,sign_epoch:1,timestamp_ns:dwell_sequence},
                                age:Duration::ZERO,target:point,
                            })).is_none());
                            pointer.snapshot()["emitted_clicks"].as_u64().unwrap()
                        };
                        // Repeated PIN digits require a real move-away/re-entry;
                        // holding a key must never auto-repeat it.
                        update((if target.0<0.5 {0.95} else {0.05},target.1));
                        let end=Instant::now()+Duration::from_millis(ms+100);
                        while Instant::now()<end {
                            if update(target)>before {break;}
                            thread::sleep(Duration::from_millis(20));
                        }
                        assert_eq!(pointer.snapshot()["emitted_clicks"].as_u64().unwrap(),before+1);
                    } else {
                        assert_eq!(pointer.click("LEFT",Some(target))["ok"],true);
                    }
                    fs::write(path.with_extension("ack"), std::process::id().to_string()).unwrap();
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {},
                Err(error) => panic!("pointer command: {error}"),
            }
        }
        thread::sleep(Duration::from_millis(20));
    }
    drop(pointer); // stop input before returning camera ownership
    drop(sockets); // same required ordering as joined live capture/control workers
    finish();
    std::process::exit(75);
}

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        // A copied test binary must also run in the disposable login VM,
        // where the build host's checkout and bulk-data mount do not exist.
        let base = std::env::var_os("BUTTERCUP_TEST_OUTPUT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("outputs"));
        let path = base.canonicalize().unwrap()
            .join(format!("upc-test-{}", unique().unwrap()));
        fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
        Self(path)
    }
    fn root(&self) -> PathBuf { self.0.join("runtime") }
    fn endpoints(&self) -> (SocketAddr, SocketAddr) {
        ("127.0.0.1:5001".parse().unwrap(), "127.0.0.1:5002".parse().unwrap())
    }
    fn setup(&self) -> Dir {
        for path in [self.root(), self.root().join("observations"), self.root().join("cameras"),
            self.root().join("cameras/test-camera"),
            self.root().join("cameras/test-camera/requests")] {
            fs::DirBuilder::new().mode(0o700).create(path).unwrap();
        }
        let root = Dir::open(&self.root()).unwrap();
        let mut version = root.open_file("version", libc::O_CREAT | libc::O_WRONLY).unwrap();
        version.write_all(b"1\n").unwrap();
        let dir = root.child("cameras").unwrap().child("test-camera").unwrap();
        dir.open_file("control.lock", libc::O_CREAT | libc::O_RDWR).unwrap();
        dir.publish("descriptor.json", &json!({
            "schema":"upc.camera.v1", "camera_id":"test-camera",
            "attachment_id":"attachment-test", "publisher_instance":"publisher-test",
            "present":true,"device_paths":[],"ttl_ms":15000,
            "transport":{"kind":"tcp","protocol":"podbay-raw-v1",
                "host":"127.0.0.1","port":5001,"control_port":5002}
        })).unwrap();
        dir
    }
    fn acquire(&self, wait: Duration) -> io::Result<Session> {
        let (capture, control) = self.endpoints();
        Session::acquire(self.root(), capture, control, wait)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) { fs::remove_dir_all(&self.0).unwrap(); }
}

#[test]
fn queued_request_prompts_yield_but_does_not_release_live_capture_lease() {
    let f = Fixture::new();
    let dir = f.setup();
    let session = f.acquire(Duration::ZERO).unwrap();
    assert!(!session.yield_requested().unwrap());
    let requests = dir.child("requests").unwrap();
    let mut request = json!({"schema":"upc.request.v1", "request_id":"login-request",
        "camera_id":"test-camera", "attachment_id":"wrong-attachment",
        "requester_instance":"login-worker", "pid":std::process::id(),
        "created_unix_ms":now_ms(), "ttl_ms":15000});
    requests.publish("login-request.json", &request).unwrap();
    assert!(!session.yield_requested().unwrap());
    request["attachment_id"] = json!("attachment-test");
    requests.publish("login-request.json", &request).unwrap();
    assert!(session.yield_requested().unwrap());
    let competitor = dir.open_file("control.lock", libc::O_RDWR).unwrap();
    assert_eq!(unsafe { libc::flock(competitor.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) }, -1);
    // Owner retains authority while its workers wind down.
    session.check(Some(f.endpoints().0)).unwrap();
    drop(session);
    assert_eq!(unsafe { libc::flock(competitor.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) }, 0);
    requests.remove("login-request.json").unwrap();
    drop(competitor);
    let resumed = f.acquire(Duration::ZERO).unwrap();
    assert!(!resumed.yield_requested().unwrap());
}

#[test]
fn absent_runtime_is_standalone_but_appearance_is_not_bypassed() {
    let f = Fixture::new();
    let session = f.acquire(Duration::ZERO).unwrap();
    assert!(session.lease.is_none());
    assert!(session.check(Some(f.endpoints().0)).is_ok());
    assert!(!f.root().exists());
    f.setup();
    assert!(session.check(None).is_err());
}

#[test]
fn valid_session_retains_lock_and_releases_without_replacing_inode() {
    let f = Fixture::new(); let dir = f.setup();
    let competitor = dir.open_file("control.lock", libc::O_RDWR).unwrap();
    let before = competitor.metadata().unwrap().ino();
    let session = f.acquire(Duration::ZERO).unwrap();
    assert!(session.lease.is_some());
    assert!(session.check(Some(f.endpoints().0)).is_ok());
    assert!(session.check(Some(f.endpoints().1)).is_ok());
    assert!(session.check(Some("127.0.0.1:5003".parse().unwrap())).is_err());
    assert_eq!(unsafe { libc::flock(competitor.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) }, -1);
    assert!(dir.child("requests").unwrap().entries().unwrap().is_empty());
    drop(session);
    assert_eq!(unsafe { libc::flock(competitor.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) }, 0);
    assert_eq!(dir.open_file("control.lock", libc::O_RDWR).unwrap().metadata().unwrap().ino(), before);
    let owner: Value = serde_json::from_slice(&dir.read("owner.json").unwrap().0).unwrap();
    assert_eq!(owner["state"], "released");
}

#[test]
fn held_lock_is_not_stolen_and_own_request_is_cleaned_on_timeout() {
    let f = Fixture::new(); let dir = f.setup();
    let held = dir.open_file("control.lock", libc::O_RDWR).unwrap();
    assert_eq!(unsafe { libc::flock(held.as_raw_fd(), libc::LOCK_EX) }, 0);
    assert!(f.acquire(Duration::from_millis(50)).is_err());
    assert!(dir.child("requests").unwrap().entries().unwrap().is_empty());
    assert!(dir.read("owner.json").is_err());
}

#[test]
fn invalid_runtime_and_descriptor_never_fall_back_to_standalone() {
    let f = Fixture::new(); let dir = f.setup();
    fs::set_permissions(f.root(), fs::Permissions::from_mode(0o755)).unwrap();
    assert!(f.acquire(Duration::ZERO).is_err());
    fs::set_permissions(f.root(), fs::Permissions::from_mode(0o700)).unwrap();
    let mut d: Value = serde_json::from_slice(&dir.read("descriptor.json").unwrap().0).unwrap();
    d["present"] = json!(false); dir.publish("descriptor.json", &d).unwrap();
    assert!(f.acquire(Duration::ZERO).is_err());
    d["present"] = json!(true); d["transport"]["control_port"] = json!(5003);
    dir.publish("descriptor.json", &d).unwrap();
    assert!(f.acquire(Duration::ZERO).is_err());
    d["transport"]["control_port"] = json!(5002); d["ttl_ms"] = json!(1);
    dir.publish("descriptor.json", &d).unwrap();
    thread::sleep(Duration::from_millis(5));
    assert!(f.acquire(Duration::ZERO).is_err());
}

#[test]
fn dangling_runtime_symlink_is_not_absence() {
    let f = Fixture::new();
    std::os::unix::fs::symlink(f.0.join("missing"), f.root()).unwrap();
    assert!(f.acquire(Duration::ZERO).is_err());
}

#[test]
fn changed_attachment_invalidates_retained_session() {
    let f = Fixture::new(); let dir = f.setup();
    let session = f.acquire(Duration::ZERO).unwrap();
    let mut d: Value = serde_json::from_slice(&dir.read("descriptor.json").unwrap().0).unwrap();
    d["attachment_id"] = json!("attachment-replaced");
    dir.publish("descriptor.json", &d).unwrap();
    assert!(session.check(None).is_err());
}

#[test]
fn waiting_request_is_renewed_without_changing_fifo_identity() {
    let f = Fixture::new(); let dir = f.setup();
    let held = dir.open_file("control.lock", libc::O_RDWR).unwrap();
    assert_eq!(unsafe { libc::flock(held.as_raw_fd(), libc::LOCK_EX) }, 0);
    thread::scope(|scope| {
        let waiter = scope.spawn(|| f.acquire(Duration::from_secs(8)));
        let requests = dir.child("requests").unwrap();
        let start = Instant::now();
        let name = loop {
            if let Some(name) = requests.entries().unwrap().into_iter().find(|n| n.ends_with(".json")) { break name; }
            assert!(start.elapsed() < Duration::from_secs(2));
            thread::sleep(Duration::from_millis(10));
        };
        let (original, meta) = requests.read(&name).unwrap();
        loop {
            let (current, updated) = requests.read(&name).unwrap();
            if updated.modified().unwrap() > meta.modified().unwrap() {
                assert_eq!(current, original); break;
            }
            assert!(start.elapsed() < Duration::from_secs(6), "request not renewed within ttl/3");
            thread::sleep(Duration::from_millis(20));
        }
        drop(held);
        let session = waiter.join().unwrap().unwrap();
        assert!(session.check(None).is_ok());
    });
}

#[test]
fn atomic_publication_replacement_reopens_instead_of_trusting_an_unlinked_snapshot() {
    let f=Fixture::new();let dir=f.setup();
    let mut opens=0;
    let (bytes,meta)=dir.read_snapshot("descriptor.json",|old| {
        opens+=1;
        if opens==1 {
            let mut next:Value=serde_json::from_slice(&dir.read("descriptor.json").unwrap().0).unwrap();
            next["publisher_instance"]=json!("publisher-refreshed");
            dir.publish("descriptor.json",&next).unwrap();
            assert_eq!(old.metadata().unwrap().nlink(),0);
            assert!(private(old,false).is_err(),"the former reader would reject this normal refresh");
        }
    }).unwrap();
    assert_eq!(opens,2);assert_eq!(meta.nlink(),1);
    assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["publisher_instance"],"publisher-refreshed");
}

#[test]
fn atomic_publication_retry_still_rejects_unsafe_or_missing_replacement_and_is_bounded() {
    for kind in ["unsafe","missing","churn"] {
        let f=Fixture::new();let dir=f.setup();let mut opens=0;
        let result=dir.read_snapshot("descriptor.json",|_| {
            opens+=1;
            if opens==1 || kind=="churn" {
                let next:Value=serde_json::from_slice(&dir.read("descriptor.json").unwrap().0).unwrap();
                dir.publish("descriptor.json",&next).unwrap();
                if kind=="unsafe" {fs::set_permissions(f.root().join("cameras/test-camera/descriptor.json"),fs::Permissions::from_mode(0o644)).unwrap();}
                if kind=="missing" {dir.remove("descriptor.json").unwrap();}
            }
        });
        assert!(result.is_err(),"{kind}");assert!(opens<=4);
        if kind=="churn" {assert_eq!(opens,4);}
    }
}

#[test]
fn presence_is_bound_to_lease_source_expiry_and_shutdown() {
    let f = Fixture::new(); f.setup();
    let session = f.acquire(Duration::ZERO).unwrap();
    let lease = session.lease.as_ref().unwrap();
    let name=format!("{}.json",lease.owner["owner_instance"].as_str().unwrap());
    let observations=lease.root.child("observations").unwrap();
    presence::publish(lease,false).unwrap();
    let read=|| -> Value {serde_json::from_slice(&observations.read(&name).unwrap().0).unwrap()};
    let initial=read(); assert_eq!(initial["signals"][0]["state"],"unknown");
    let now=Instant::now();
    {
        let mut p=lease.presence.lock().unwrap();
        p.seat_confirmed=true;
        p.eyes[0]=Some(now+Duration::from_millis(200));
        p.last_publish=None;
    }
    presence::publish(lease,false).unwrap();
    let live=read(); assert_eq!(live["signals"][1]["kind"],"seat_occupied");
    assert_eq!(live["signals"][1]["state"],"present");
    assert!(live["ttl_ms"].as_u64().unwrap()<=200);
    assert_eq!(live["camera_evidence"][0]["attachment_id"],"attachment-test");
    {
        let mut p=lease.presence.lock().unwrap();
        p.eyes[0]=Some(now-Duration::from_millis(1)); p.last_publish=None;
    }
    presence::publish(lease,false).unwrap();
    assert_eq!(read()["signals"][1]["state"],"unknown");
    drop(session);
    let final_value=read();
    assert_eq!(final_value["signals"][1]["state"],"unknown");
    assert!(final_value["sequence"].as_u64().unwrap()>live["sequence"].as_u64().unwrap());
}

#[test]
fn advertised_handover_requires_ack_before_taking_camera_control() {
    for acknowledge in [false, true] {
        let f = Fixture::new(); let dir = f.setup();
        let mut descriptor: Value = serde_json::from_slice(&dir.read("descriptor.json").unwrap().0).unwrap();
        descriptor["capabilities"] = json!(["video", "presence-handover-v1"]);
        dir.publish("descriptor.json", &descriptor).unwrap();
        if !acknowledge {
            assert!(f.acquire(Duration::ZERO).is_err());
            assert!(dir.read("owner.json").is_err());
            continue;
        }
        let root = f.root();
        let responder = thread::spawn(move || {
            let camera = Dir::open(&root).unwrap().child("cameras").unwrap().child("test-camera").unwrap();
            let requests = camera.child("requests").unwrap();
            let end = Instant::now() + Duration::from_secs(2);
            loop {
                for name in requests.entries().unwrap() {
                    if !name.ends_with(".json") { continue; }
                    let request: Value = serde_json::from_slice(&requests.read(&name).unwrap().0).unwrap();
                    assert_eq!(request["presence_offer"]["expected_handover_duration_ms"], 3000);
                    assert!(camera.read("owner.json").is_err(), "control claimed before handover registration");
                    camera.publish("handover.json", &json!({
                        "schema":"upc.handover.v1", "request_id":request["request_id"],
                        "requester_instance":request["requester_instance"],
                        "camera_id":"test-camera", "attachment_id":"attachment-test",
                        "started_unix_ms":request["created_unix_ms"], "expected_handover_duration_ms":3000
                    })).unwrap();
                    return;
                }
                assert!(Instant::now() < end);
                thread::sleep(Duration::from_millis(5));
            }
        });
        let session = f.acquire(Duration::from_secs(2)).unwrap();
        responder.join().unwrap();
        assert!(session.lease.is_some());
        drop(session);
    }
}

#[test]
fn camera_priority_is_queued_before_local_lock_is_available() {
    use std::io::{BufRead,BufReader};
    use std::net::TcpListener;
    let f=Fixture::new();let dir=f.setup();
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();let capture=listener.local_addr().unwrap();let control=capture;
    let mut descriptor:Value=serde_json::from_slice(&dir.read("descriptor.json").unwrap().0).unwrap();
    descriptor["transport"]["port"]=json!(capture.port());descriptor["transport"]["control_port"]=json!(control.port());dir.publish("descriptor.json",&descriptor).unwrap();
    let held=dir.open_file("control.lock",libc::O_RDWR).unwrap();assert_eq!(unsafe{libc::flock(held.as_raw_fd(),libc::LOCK_EX)},0);
    thread::scope(|scope| {
        let waiter=scope.spawn(||Session::acquire_with_remote(f.root(),capture,control,Duration::from_secs(3),true));
        let(mut camera,_)=listener.accept().unwrap();camera.set_read_timeout(Some(Duration::from_secs(2))).unwrap();let mut reader=BufReader::new(camera.try_clone().unwrap());
        let mut line=String::new();reader.read_line(&mut line).unwrap();assert_eq!(line,"SESSION 1\n");line.clear();reader.read_line(&mut line).unwrap();assert_eq!(line,"REQUEST 100\n");
        // Camera priority is already queued although the old owner's physical
        // host lock is still held and no new owner publication exists.
        assert!(dir.read("owner.json").is_err());
        writeln!(camera,"{}",json!({"schema":"podbay.event.v1","event":"lease_granted","session":1,"epoch":1,"credential":"cd".repeat(16)})).unwrap();
        drop(held);let session=waiter.join().unwrap().unwrap();assert!(session.remote.as_ref().unwrap().granted().unwrap());
        let actor=scope.spawn(move|| {
            line.clear();reader.read_line(&mut line).unwrap();assert_eq!(line,"MODE smart-roi\n");
            camera.write_all(b"{\"schema\":\"podbay.event.v1\",\"event\":\"mode\",\"effective\":\"smart-roi\",\"applied\":\"smart-roi\",\"generation\":1,\"applied_generation\":1,\"fault\":false}\n").unwrap();
            line.clear();reader.read_line(&mut line).unwrap();assert_eq!(line,"RELEASE\n");
        });
        session.remote.as_ref().unwrap().activate(Duration::from_secs(2)).unwrap();session.check(None).unwrap();drop(session);actor.join().unwrap();
    });
}
