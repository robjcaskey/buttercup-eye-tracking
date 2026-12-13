//! Opt-in dwell selection. Only admitted, distinct fresh gaze observations count.
use super::{Duration, Instant, Source};

#[derive(Default)]
pub(super) struct Dwell {
    pub delay: Option<Duration>,
    pending: Option<((f64,f64), Instant, Instant, Source)>,
    latched: Option<(f64,f64)>,
}
fn distance(a:(f64,f64),b:(f64,f64))->f64 { (a.0-b.0).hypot(a.1-b.1) }
impl Dwell {
    pub fn configured(value: Option<&str>) -> Result<Self,String> {
        let delay=match value {
            None | Some("0") => None,
            Some(value) => {
                let ms=value.parse::<u64>().map_err(|_|"BUTTERCUP_DWELL_MS must be 0 or 400..3000")?;
                if !(400..=3000).contains(&ms) {return Err("BUTTERCUP_DWELL_MS must be 0 or 400..3000".into());}
                Some(Duration::from_millis(ms))
            }
        };
        Ok(Self { delay, ..Self::default() })
    }
    /// A dropout cancels progress but cannot re-click an already selected key.
    pub fn interrupt(&mut self) { self.pending=None; }
    pub fn selected(&mut self, target:(f64,f64)) {self.pending=None;self.latched=Some(target);}
    pub fn reset(&mut self) { self.interrupt(); self.latched=None; }
    pub fn observe(&mut self, now:Instant, source:Source, age:Duration, target:(f64,f64))->bool {
        let Some(delay)=self.delay else {return false;};
        if age>Duration::from_millis(150) || !(0.0..=1.0).contains(&target.0) || !(0.0..=1.0).contains(&target.1) {
            self.interrupt();return false;
        }
        if let Some(last)=self.latched {
            if distance(last,target)<=0.035 {return false;}
            self.latched=None;
        }
        if let Some((anchor,start,last,previous))=self.pending {
            let same=previous.eye==source.eye && previous.authority==source.authority && previous.sign_epoch==source.sign_epoch;
            if same && source.timestamp_ns<=previous.timestamp_ns {return false;}
            if same && now.saturating_duration_since(last)<=Duration::from_millis(250) && distance(anchor,target)<=0.015 {
                self.pending=Some((anchor,start,now,source));
                if now.saturating_duration_since(start)>=delay {
                    self.selected(target);return true;
                }
                return false;
            }
        }
        self.pending=Some((target,now,now,source));false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source(n:u64)->Source {Source{eye:0,authority:1,sign_epoch:1,timestamp_ns:n}}
    #[test]
    fn single_click_requires_continuous_fresh_gaze_and_movement_to_rearm() {
        let mut d=Dwell::configured(Some("400")).unwrap();let t=Instant::now();
        for n in 0..4 {assert!(!d.observe(t+Duration::from_millis(n*100),source(n),Duration::ZERO,(0.5,0.5)));}
        assert!(d.observe(t+Duration::from_millis(400),source(4),Duration::ZERO,(0.5,0.5)));
        d.interrupt();
        assert!(!d.observe(t+Duration::from_secs(2),source(20),Duration::ZERO,(0.5,0.5)));
        for n in 21..25 {assert!(!d.observe(t+Duration::from_millis(n*100),source(n),Duration::ZERO,(0.7,0.5)));}
        assert!(d.observe(t+Duration::from_millis(2500),source(25),Duration::ZERO,(0.7,0.5)));
    }
    #[test]
    fn duplicates_dropouts_source_changes_and_stale_samples_cannot_finish_a_dwell() {
        let t=Instant::now();
        for fault in 0..6 {
            let mut d=Dwell::configured(Some("400")).unwrap();
            assert!(!d.observe(t,source(1),Duration::ZERO,(0.5,0.5)));
            assert!(!d.observe(t+Duration::from_millis(200),source(2),Duration::ZERO,(0.5,0.5)));
            let mut next=source(3);let mut age=Duration::ZERO;let mut target=(0.5,0.5);
            match fault {0=>next=source(2),1=>next.authority=2,2=>next.sign_epoch=2,3=>age=Duration::from_millis(151),4=>target=(1.1,0.5),_=>d.interrupt()}
            assert!(!d.observe(t+Duration::from_millis(400),next,age,target));
        }
        let mut d=Dwell::configured(Some("400")).unwrap();
        d.observe(t,source(1),Duration::ZERO,(0.5,0.5));
        assert!(!d.observe(t+Duration::from_secs(1),source(2),Duration::ZERO,(0.5,0.5)));
        for bad in ["1","399","3001","-1","nan",""] {assert!(Dwell::configured(Some(bad)).is_err());}
        assert!(Dwell::configured(None).unwrap().delay.is_none());
    }
}
