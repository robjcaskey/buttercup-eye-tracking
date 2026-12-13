//! Runtime calibration context, not an authentication credential. Supervised
//! sessions must never fall back to a development working-directory profile.
use serde_json::{json, Value};
use std::{fs, io::{Read, Write}, os::unix::fs::{MetadataExt, OpenOptionsExt}, path::{Path, PathBuf}};

pub(crate) enum Store {
    Legacy(PathBuf),
    Scoped { path: PathBuf, scope: String },
    Volatile,
}

impl Store {
    pub(crate) fn from_env(legacy: &Path) -> Result<Self, String> {
        let scope = std::env::var("BUTTERCUP_CALIBRATION_SCOPE").map(Some)
            .or_else(|e| match e { std::env::VarError::NotPresent => Ok(None), _ => Err(e.to_string()) })?;
        let path = std::env::var_os("BUTTERCUP_CALIBRATION_PATH").map(PathBuf::from);
        Self::configured(legacy, scope.as_deref(), path)
    }

    fn configured(legacy: &Path, scope: Option<&str>, path: Option<PathBuf>) -> Result<Self, String> {
        match (scope, path) {
            (None, None) => Ok(Self::Legacy(legacy.into())),
            (Some("volatile"), None) => Ok(Self::Volatile),
            (Some(scope), Some(path)) if scope != "volatile" && !scope.is_empty() && scope.len() <= 200
                && scope.bytes().all(|b| b.is_ascii_alphanumeric() || b"_:.-".contains(&b)) => {
                if !path.is_absolute() || path.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
                    return Err("calibration path must be absolute without parent traversal".into());
                }
                private_parent(&path)?;
                Ok(Self::Scoped { path, scope: scope.into() })
            }
            _ => Err("set a calibration scope and private absolute path together, or scope=volatile without a path".into()),
        }
    }

    pub(crate) fn persists(&self) -> bool { !matches!(self, Self::Volatile) }

    pub(crate) fn legacy(&self) -> bool { matches!(self, Self::Legacy(_)) }

    pub(crate) fn document(&self, value: &Value) -> Value {
        let mut value = value.clone();
        if let Self::Scoped { scope, .. } = self {
            value["runtime_scope"] = json!({"schema":"buttercup-calibration-scope-v1", "context":scope,
                "uid": unsafe { libc::geteuid() }});
        }
        value
    }

    pub(crate) fn load(&self) -> Result<Option<Value>, String> {
        let path = match self { Self::Volatile => return Ok(None), Self::Legacy(p) => p, Self::Scoped {path,..} => path };
        if !self.legacy() { private_parent(path)?; }
        let file = match fs::OpenOptions::new().read(true).custom_flags(if self.legacy() { 0 } else { libc::O_NOFOLLOW }).open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.to_string()),
        };
        let metadata = file.metadata().map_err(|e| e.to_string())?;
        if !metadata.is_file() || metadata.len() > 65536 { return Err("invalid calibration file size/type".into()); }
        if !self.legacy() && (metadata.uid() != unsafe {libc::geteuid()} || metadata.mode() & 0o077 != 0) {
            return Err("scoped calibration must be private and owned by the viewer user".into());
        }
        let mut bytes = Vec::new();
        file.take(65537).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        if bytes.len() > 65536 { return Err("calibration file exceeds bound".into()); }
        let value: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if let Self::Scoped {scope,..} = self {
            let expected = json!({"schema":"buttercup-calibration-scope-v1", "context":scope,
                "uid": unsafe {libc::geteuid()}});
            if value["runtime_scope"] != expected { return Err("calibration belongs to another context or lacks a scope".into()); }
        }
        Ok(Some(value))
    }

    pub(crate) fn save(&self, value: &Value) -> Result<(), String> {
        match self {
            Self::Volatile => Ok(()),
            Self::Legacy(path) => crate::monitor_location::write_json_atomic(path, value),
            Self::Scoped {path,..} => {
                private_parent(path)?;
                let parent = path.parent().unwrap();
                let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e|e.to_string())?.as_nanos();
                let temp = parent.join(format!(".calibration-{}-{stamp}", std::process::id()));
                let result = (|| {
                    let mut file = fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&temp).map_err(|e|e.to_string())?;
                    file.write_all(&serde_json::to_vec(&self.document(value)).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
                    file.sync_all().map_err(|e|e.to_string())?;
                    fs::rename(&temp,path).map_err(|e|e.to_string())
                })();
                if result.is_err() { let _ = fs::remove_file(temp); }
                result
            }
        }
    }
}

fn private_parent(path: &Path) -> Result<(), String> {
    let metadata = fs::symlink_metadata(path.parent().ok_or("calibration path has no parent")?).map_err(|e|e.to_string())?;
    if !metadata.is_dir() || metadata.uid() != unsafe {libc::geteuid()} || metadata.mode() & 0o777 != 0o700 {
        return Err("calibration parent must be an owned private directory (0700)".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    #[test]
    fn copied_profile_cannot_cross_scope_or_fall_back_to_unscoped_data() {
        let root = std::env::temp_dir().join(format!("calibration-store-{}-{}",std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
        let path = root.join("fit.json");
        let a = Store::configured(Path::new("unused"),Some("uid:1002:session:a"),Some(path.clone())).unwrap();
        let b = Store::configured(Path::new("unused"),Some("uid:1003:session:b"),Some(path.clone())).unwrap();
        assert!(a.load().unwrap().is_none());
        a.save(&json!({"schema":"fixture","fit":[1,2,3]})).unwrap();
        assert_eq!(a.load().unwrap().unwrap()["fit"],json!([1,2,3]));
        assert!(b.load().is_err());
        fs::write(&path,b"{\"fit\":[1,2,3]}").unwrap();
        assert!(a.load().is_err());
        fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(root.join("missing"),&path).unwrap();
        assert!(a.load().is_err());
        fs::write(root.join("missing"),b"{\"fit\":[2]}").unwrap();
        assert!(Store::Legacy(path.clone()).load().unwrap().is_some(), "standalone legacy symlink compatibility");
        fs::remove_file(root.join("missing")).unwrap();
        fs::remove_file(&path).unwrap();
        a.save(&json!({"fit":[1]})).unwrap();
        fs::set_permissions(&path,fs::Permissions::from_mode(0o644)).unwrap();
        assert!(a.load().is_err());
        let volatile = Store::configured(&path,Some("volatile"),None).unwrap();
        assert!(volatile.load().unwrap().is_none());
        volatile.save(&json!({"fit":[9]})).unwrap();
        assert_ne!(serde_json::from_slice::<Value>(&fs::read(&path).unwrap()).unwrap()["fit"],json!([9]));
        assert!(Store::configured(&path,None,Some(path.clone())).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
