//! Throne owns idle presence. Buttercup retains camera ownership only for tracking work.
use super::*;
#[derive(Default)]
pub(crate) struct Demand {
    pub focused: bool,
    pub visual_task: bool,
    pub idle: bool,
    pinned: bool,
    ignore_focus: bool,
}
fn requested(s: &SharedState) -> bool {
    s.tracking_demand.pinned || (!s.tracking_demand.ignore_focus && s.tracking_demand.focused)
        || s.tracking_demand.visual_task
        || s.mouse_output.enabled_generation().is_some()
        || s.gaze_focus.enabled_generation().is_some()
        || s.gaze_cursor.enabled_generation().is_some()
        || s.wleyes.enabled_generation().is_some()
        || s.checkerboard_active || s.screen_orientation_active || s.screen_fixation_active
        || s.timed_record_request.is_some() || s.hotkey_record_request.is_some()
        || s.raw_export_request.is_some() || s.focus_action.is_some()
        || s.exposure_action.is_some() || s.manual_roi_action.is_some()
        || s.control_lease.as_ref().is_some_and(|lease| lease.expires_at > Instant::now())
}
pub(crate) fn command(s: &mut SharedState, action: &str) -> serde_json::Value {
    match action.to_ascii_uppercase().as_str() {
        "LIVE" => { s.tracking_demand.pinned=true; s.tracking_demand.ignore_focus=false; }
        "AUTO" => { s.tracking_demand.pinned=false; s.tracking_demand.ignore_focus=false; }
        "PRESENCE" => { s.tracking_demand.pinned=false; s.tracking_demand.ignore_focus=true; }
        "STATUS" => (),
        _ => return serde_json::json!({"ok":false,"error":"TRACKING AUTO|LIVE|PRESENCE|STATUS"}),
    }
    serde_json::json!({"ok":true,"tracking":{"idle":s.tracking_demand.idle,
        "requested":requested(s),"pinned":s.tracking_demand.pinned,
        "focus_requests_tracking":!s.tracking_demand.ignore_focus,"idle_provider":"throne"}})
}
pub(crate) fn idle_due(shared: &Mutex<SharedState>, busy: bool, since: &mut Option<Instant>) -> bool {
    if busy || shared.lock().map_or(true,|s|requested(&s)) { *since=None; return false; }
    since.get_or_insert_with(Instant::now).elapsed() >= Duration::from_secs(2)
}
pub(crate) fn supervise(config: Config, shared: Arc<Mutex<SharedState>>, stop: Arc<AtomicBool>) -> Result<(),String> {
    let result=(|| {
        loop {
            // receive drops/joins camera and analysis workers before it returns.
            receive(config.clone(),Arc::clone(&shared),Arc::clone(&stop))?;
            camera_cooperation::finish();
            sam31_outer::release_idle_cache();
            {
                let mut s=shared.lock().map_err(|_|"viewer lock poisoned")?;
                s.tracking_demand.idle=true;
                s.eyes=[None,None]; s.eye_identity_present=[false;2];
                s.reacquire_status=Some("IDLE - CAMERA RETURNED TO THRONE".into());
                s.mouse_output.invalidate_global_settings();
            }
            eprintln!("THRONE HANDOFF: camera workers stopped; idle presence delegated");
            while !stop.load(Ordering::Relaxed) && !shared.lock().map_or(false,|s|requested(&s)) {
                thread::sleep(Duration::from_millis(250));
            }
            if stop.load(Ordering::Relaxed) { return Ok(()); }
            camera_cooperation::start(&config.camera,&config.vcm)?;
            apply_eye_config(&config)?;
            let mut s=shared.lock().map_err(|_|"viewer lock poisoned")?;
            s.tracking_demand.idle=false;
            s.reacquire_request=Some("resume after Throne presence; fresh eye acquisition".into());
            s.reacquire_status=Some("RESUMING TRACKING FROM THRONE".into());
        }
    })();
    if result.is_err() { stop.store(true,Ordering::Relaxed); }
    result
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn demand_policy_preserves_explicit_work_and_returns_idle_to_throne() {
        let mut s=SharedState::default();
        assert!(!requested(&s));
        s.tracking_demand.focused=true; assert!(requested(&s));
        command(&mut s,"PRESENCE"); assert!(!requested(&s));
        s.checkerboard_active=true; assert!(requested(&s));
        s.checkerboard_active=false;
        command(&mut s,"LIVE"); s.tracking_demand.focused=false; assert!(requested(&s));
        command(&mut s,"AUTO"); assert!(!requested(&s));
        let shared=Mutex::new(s);let mut since=Some(Instant::now()-Duration::from_secs(3));
        assert!(idle_due(&shared,false,&mut since));
        assert!(!idle_due(&shared,true,&mut since));assert!(since.is_none());
    }
    #[test]
    fn control_socket_exposes_tracking_policy() {
        let shared=Arc::new(Mutex::new(SharedState::default()));
        let reply=handle_control_command("TRACKING PRESENCE", &shared);
        let value:serde_json::Value=serde_json::from_str(&reply).unwrap();
        assert_eq!(value["ok"],true);
        assert_eq!(value["tracking"]["idle_provider"],"throne");
        assert_eq!(value["tracking"]["focus_requests_tracking"],false);
    }
    #[test]
    fn idle_analysis_workers_stop_and_join() {
        for _ in 0..3 {
            drop(TemporalCannyGeometryWorker::start(0).unwrap());
            drop(DrivingSegmentationWorker::start(0, DrivingSegmentationTracker::default()).unwrap());
        }
    }
}
