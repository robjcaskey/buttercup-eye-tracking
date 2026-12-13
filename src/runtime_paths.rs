//! Private scratch files for supervised viewer instances; standalone defaults stay compatible.
use std::{env, fs, path::{Path, PathBuf}, sync::OnceLock};
use std::os::unix::fs::MetadataExt;

static ROOT: OnceLock<Option<PathBuf>> = OnceLock::new();

fn validate(root: &Path) -> Result<(), String> {
    let metadata = fs::symlink_metadata(root).map_err(|e| format!("viewer runtime: {e}"))?;
    if !root.is_absolute() || !metadata.is_dir() || metadata.uid() != unsafe { libc::geteuid() }
        || metadata.mode() & 0o777 != 0o700 {
        return Err("viewer runtime must be an absolute owned 0700 directory, not a symlink".into());
    }
    if fs::read_dir(root).map_err(|e|e.to_string())?.next().is_some() {
        return Err("viewer runtime must be fresh and empty".into());
    }
    Ok(())
}

pub(crate) fn initialize() -> Result<(), String> {
    let root = env::var_os("BUTTERCUP_RUNTIME_DIR").map(PathBuf::from);
    if env::var_os("BUTTERCUP_CALIBRATION_SCOPE").is_some() && root.is_none() {
        return Err("supervised viewer requires BUTTERCUP_RUNTIME_DIR".into());
    }
    if let Some(root) = &root { validate(root)?; }
    ROOT.set(root).map_err(|_| "viewer runtime initialized twice".to_string())
}

fn under(root: Option<&Path>, legacy: &str) -> PathBuf {
    let path = Path::new(legacy);
    assert_eq!(path.parent(), Some(Path::new("/tmp")), "only flat legacy scratch paths may be remapped");
    match root {
        Some(root) => root.join(path.file_name().expect("scratch filename")),
        None => path.into(),
    }
}

pub(crate) fn resolve(legacy: &str) -> PathBuf {
    under(ROOT.get().and_then(|r|r.as_deref()), legacy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt, symlink};
    #[test]
    fn scoped_paths_never_read_another_runtime_or_legacy_cache() {
        let name="/tmp/buttercup-latest-eye-rois.json";
        assert_eq!(under(None,name),PathBuf::from(name));
        assert_eq!(under(Some(Path::new("/private/a")),name),PathBuf::from("/private/a/buttercup-latest-eye-rois.json"));
        assert_ne!(under(Some(Path::new("/private/a")),name),under(Some(Path::new("/private/b")),name));
    }
    #[test]
    fn rejects_shared_symlink_and_reused_directories() {
        let root=env::temp_dir().join(format!("buttercup-runtime-test-{}",std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
        assert!(validate(&root).is_ok());
        fs::set_permissions(&root,fs::Permissions::from_mode(0o755)).unwrap();
        assert!(validate(&root).is_err());
        fs::set_permissions(&root,fs::Permissions::from_mode(0o700)).unwrap();
        let link=root.with_extension("symlink");symlink(&root,&link).unwrap();
        assert!(validate(&link).is_err());fs::remove_file(link).unwrap();
        fs::write(root.join("old-person-cache"),b"stale").unwrap();
        assert!(validate(&root).is_err());fs::remove_dir_all(root).unwrap();
    }
}
