//! buttercup-roi-follow: the pieces of Buttercup's region follower that a simulated host shares with the live viewer.
//! - the projected-pivot band / eye-crop scheduler (`src/pivot_region_scheduler.rs`, the same file the viewer compiles as a module);
//! - the pluggable eye acquirer (`acquirer`): what finds the eyes when lock is lost or an evicted eye is readmitted.
#[path = "../../../src/pivot_region_scheduler.rs"]
mod pivot_region_scheduler;
pub use pivot_region_scheduler::*;
pub mod acquirer;
