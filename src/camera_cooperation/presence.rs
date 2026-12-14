//! UPC presence is source-bounded evidence, independent of gaze or UI liveness.
use super::*;
const GAP: Duration = Duration::from_millis(250);
const TTL_MS: u64 = 1000;
/// How long one fresh, strong limbus measurement keeps the seat "present".
/// At 0.5 s (the source-age limit) a dim room gave present in 4 of 20 samples
/// and the screen turned off with Rob in front of it (2026-12-13). UNSOURCED.
const PRESENCE_HOLD: Duration = Duration::from_millis(2000);
pub(super) struct Publisher {
    scope: String,
    pub(super) seat_confirmed: bool,
    pub(super) eyes: [Option<Instant>; 2],
    sequence: u64,
    pub(super) last_publish: Option<Instant>,
}
impl Publisher {
    pub(super) fn configured() -> Self {
        Self { scope: env::var("UPC_SCOPE").unwrap_or_else(|_| "seat:primary".into()),
            seat_confirmed: env::var("BUTTERCUP_OPERATOR_POSITION_CONFIRMED").is_ok_and(|v| v == "1" || v == "true"),
            eyes: [None; 2], sequence: 0, last_publish: None }
    }
    pub(super) fn offer(&self) -> Value {
        json!({"scope":self.scope,"signals": self.kinds(),"max_publish_gap_ms":1000,"warmup_ms":3000,"expected_handover_duration_ms":3000})
    }
    fn kinds(&self) -> Vec<&'static str> {
        let mut kinds = vec!["org.buttercup.eye_observed"];
        if self.seat_confirmed { kinds.push("seat_occupied"); }
        kinds
    }
    fn observe(&mut self, eye: usize, direct: bool, age: Option<Duration>, now: Instant) {
        if eye >= 2 { return; }
        // Repeated source delivery carries its original age and cannot renew it.
        // Only a fresh direct measurement (younger than MAX_SOURCE_AGE) counts;
        // it holds presence for PRESENCE_HOLD from its source time. A frame
        // without a strong measurement neither renews nor erases the hold.
        if !direct { return; }
        let fresh = age.filter(|age| *age < crate::mouse_output::MAX_SOURCE_AGE);
        let Some(age) = fresh else {
            if age.is_none() { self.eyes[eye] = None; }
            return;
        };
        let end = PRESENCE_HOLD.checked_sub(age).and_then(|remaining| now.checked_add(remaining));
        self.eyes[eye] = match (self.eyes[eye], end) {
            (Some(old), Some(new)) => Some(old.max(new)),
            (_, new) => new,
        };
    }
    fn payload(&mut self, lease: &Lease, now: Instant, ending: bool) -> Value {
        let remaining = if ending { None } else {
            self.eyes.iter().flatten().filter_map(|end| end.checked_duration_since(now))
                .filter(|d| d.as_millis() > 0).max()
        };
        let state = if remaining.is_some() { "present" } else { "unknown" };
        // A heartbeat may never extend a positive observation past source expiry.
        let ttl = remaining.map_or(TTL_MS, |r| (r.as_millis() as u64).min(TTL_MS));
        self.sequence += 1;
        json!({"schema":"upc.presence.v1","producer_instance":lease.owner["owner_instance"],
            "sequence":self.sequence,"scope":self.scope,"camera_evidence":[{
                "camera_id":lease.descriptor["camera_id"],"attachment_id":lease.descriptor["attachment_id"]}],
            "published_unix_ms":now_ms(),"ttl_ms":ttl,
            "signals":self.kinds().into_iter().map(|kind|json!({"kind":kind,"state":state})).collect::<Vec<_>>()})
    }
}
pub(crate) fn observe_eye(eye: usize, direct: bool, receipt: Option<crate::recording_trace::SourceReceipt>) {
    let session = SESSION.lock().unwrap_or_else(|_| fatal("camera session mutex poisoned")).clone();
    let Some(session) = session else { return; }; // Offline analysis publishes nothing.
    let Some(lease) = &session.lease else { return; };
    let mut p = lease.presence.lock().unwrap_or_else(|_| fatal("presence mutex poisoned"));
    let now = Instant::now();
    p.observe(eye, direct, receipt.and_then(|r| r.age_at(now)), now);
    drop(p);
    // Detection is driven by incoming source frames, never the ownership watchdog.
    if let Err(e) = publish(lease, false) { eprintln!("UPC presence publication unavailable: {e}"); }
}
pub(super) fn publish(lease: &Lease, ending: bool) -> io::Result<()> {
    let mut p = lease.presence.lock().map_err(|_|err("presence mutex poisoned"))?;
    let now = Instant::now();
    if !ending && p.last_publish.is_some_and(|last|now.duration_since(last)<GAP) { return Ok(()); }
    p.last_publish = Some(now);
    let payload = p.payload(lease, now, ending);
    lease.root.child("observations")?.publish(
        &format!("{}.json", text(&lease.owner,"owner_instance")?), &payload)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn evidence_is_not_renewed_by_repetition_and_misses_never_mean_absence() {
        let mut p=Publisher::configured(); let now=Instant::now();
        p.observe(0,true,Some(Duration::ZERO),now);
        let end=p.eyes[0].unwrap();
        p.observe(0,true,Some(Duration::from_millis(100)),now+Duration::from_millis(100));
        assert_eq!(p.eyes[0],Some(end));
        p.observe(0,true,None,now); assert!(p.eyes[0].is_none());
        p.observe(0,true,Some(crate::mouse_output::MAX_SOURCE_AGE+Duration::from_millis(1)),now);
        assert!(p.eyes[0].is_none(), "a stale measurement starts no hold");
        p.observe(0,true,Some(Duration::ZERO),now);
        let held=p.eyes[0].unwrap();
        assert_eq!(held, now+PRESENCE_HOLD);
        p.observe(0,false,Some(Duration::ZERO),now+Duration::from_millis(300));
        assert_eq!(p.eyes[0],Some(held), "a miss neither renews nor erases the hold");
    }
}
