//! Training-only crops from verified oversized native RAW and shared pose labels.
//! Crop before RAW phase-field preparation; never crop or interpolate a mosaic
//! as ordinary RGB. All derivatives retain their parent's session/split identity.
use super::raw;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, fs::File, io::{Read, Seek, SeekFrom}, sync::Arc};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub version: String,
    pub window_width: usize,
    pub window_height: usize,
    pub mask_file: String,
    pub mask_sha256: String,
    pub mask_width: usize,
    pub mask_height: usize,
    /// fx, fy, cx, cy in parent RAW pixel-center coordinates. Synthetic camera
    /// calibration only; never silently substituted for the real lens calibration.
    #[serde(default)]
    pub camera_intrinsics: Option<[f64;4]>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Rect { pub x: usize, pub y: usize, pub width: usize, pub height: usize }

pub struct Parent {
    pub samples: Vec<u16>, pub width: usize, pub height: usize,
    pub sensor_x: u32, pub sensor_y: u32, pub spec: Spec,
    pub masks: Arc<[u8]>,
}
pub type MaskCache = HashMap<(String, String), Arc<[u8]>>;
fn hash(b: &[u8]) -> String { format!("{:x}", Sha256::digest(b)) }
fn number(v: &Value, key: &str) -> Result<usize, String> {
    v[key].as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| format!("invalid {key}"))
}
impl Parent {
    pub fn validate(&self) -> Result<(), String> {
        let s = &self.spec;
        if s.version != "native-raw-window-v1" || self.width < 8 || self.height < 8
            || self.width.checked_mul(self.height) != Some(self.samples.len())
            || self.samples.len() > 16_000_000 || self.samples.iter().any(|v| *v > 1023)
            || s.window_width < 8 || s.window_height < 8
            || s.window_width > self.width || s.window_height > self.height
            || self.sensor_x.checked_add(self.width as u32).is_none()
            || self.sensor_y.checked_add(self.height as u32).is_none()
            || s.mask_width == 0 || s.mask_height == 0
            || s.camera_intrinsics.is_some_and(|k| !k.iter().all(|v|v.is_finite()) || k[0]<=0. || k[1]<=0.)
            || s.mask_width.checked_mul(s.mask_height).and_then(|v| v.checked_mul(6)) != Some(self.masks.len())
            || self.masks.len() > 96_000_000 || self.masks.iter().any(|v| *v > 1) {
            return Err("invalid oversized RAW/crop/label contract".into());
        }
        Ok(())
    }
    pub fn load(input: &Value, cache: &mut MaskCache) -> Result<Option<Self>, String> {
        if input["training_crop"].is_null() { return Ok(None); }
        let spec: Spec = serde_json::from_value(input["training_crop"].clone()).map_err(|e| e.to_string())?;
        let f = &input["frame"];
        if f["pixel_format"] != "RAW10_LE40_1X1" { return Err("crop needs native Quad Bayer RAW10".into()); }
        let width=number(f,"width")?; let height=number(f,"height")?;
        let length=number(input,"raw_length")?;
        if length > 32_000_000 { return Err("oversized RAW exceeds limit".into()); }
        let mut file=File::open(input["raw_file"].as_str().ok_or("missing RAW path")?).map_err(|e| e.to_string())?;
        file.seek(SeekFrom::Start(input["raw_offset"].as_u64().ok_or("missing RAW offset")?)).map_err(|e| e.to_string())?;
        let mut bytes=vec![0;length]; file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        if input["raw_sha256"] != hash(&bytes) { return Err("oversized RAW hash mismatch".into()); }
        let samples=crate::raw10::try_unpack_raw10(&bytes,width,height,number(f,"stride")?)?;
        let key=(spec.mask_file.clone(),spec.mask_sha256.clone());
        let masks=if let Some(m)=cache.get(&key) { m.clone() } else {
            if fs::metadata(&spec.mask_file).map_err(|e| e.to_string())?.len()>96_000_000 { return Err("oversized masks exceed limit".into()); }
            let bytes=fs::read(&spec.mask_file).map_err(|e| e.to_string())?;
            if hash(&bytes)!=spec.mask_sha256 { return Err("oversized mask hash mismatch".into()); }
            let m: Arc<[u8]>=bytes.into(); cache.insert(key,m.clone()); m
        };
        let parent=Self { samples,width,height,sensor_x:u32::try_from(number(f,"sensor_x")?).map_err(|e|e.to_string())?,
            sensor_y:u32::try_from(number(f,"sensor_y")?).map_err(|e|e.to_string())?,spec,masks };
        parent.validate()?; Ok(Some(parent))
    }
    pub fn rect(&self, random: Option<[u64;2]>) -> Rect {
        let dx=self.width-self.spec.window_width; let dy=self.height-self.spec.window_height;
        let (x,y)=random.map(|r|((r[0]%(dx as u64+1)) as usize,(r[1]%(dy as u64+1)) as usize)).unwrap_or((dx/2,dy/2));
        Rect{x,y,width:self.spec.window_width,height:self.spec.window_height}
    }
    fn check_rect(&self, r: Rect) -> Result<(), String> {
        if r.width!=self.spec.window_width || r.height!=self.spec.window_height
            || r.x.checked_add(r.width).is_none_or(|v|v>self.width)
            || r.y.checked_add(r.height).is_none_or(|v|v>self.height) {
            return Err("crop extends beyond parent or has wrong window size".into());
        } Ok(())
    }
    pub fn fields(&self, r: Rect) -> Result<Vec<f32>, String> {
        self.check_rect(r)?;
        let pixels:Vec<u16>=(r.y..r.y+r.height).flat_map(|y|self.samples[y*self.width+r.x..y*self.width+r.x+r.width].iter().copied()).collect();
        raw::prepare(raw::Source{samples:&pixels,width:r.width,height:r.height,
            sensor_x:self.sensor_x+r.x as u32,sensor_y:self.sensor_y+r.y as u32,pixel_format:"RAW10_LE40_1X1"})
    }
    pub fn intrinsics(&self, r: Rect, output: [usize;2]) -> Result<Option<[f64;4]>, String> {
        self.check_rect(r)?;
        if output.contains(&0) {return Err("invalid intrinsic output size".into());}
        Ok(self.spec.camera_intrinsics.map(|[fx,fy,cx,cy]| {
            let sx=output[0] as f64/r.width as f64;let sy=output[1] as f64/r.height as f64;
            // Pixel centers follow the same align_corners=false convention as RAW.
            [fx*sx,fy*sy,(cx-r.x as f64+0.5)*sx-0.5,(cy-r.y as f64+0.5)*sy-0.5]
        }))
    }
    pub fn labels(&self, r: Rect, ow: usize, oh: usize) -> Result<Vec<u8>, String> {
        self.check_rect(r)?;
        if ow==0 || oh==0 || ow.checked_mul(oh).is_none_or(|v|v>4_000_000) { return Err("invalid crop label output size".into()); }
        let mw=self.spec.mask_width; let mh=self.spec.mask_height;
        let sx=mw as f64/self.width as f64; let sy=mh as f64/self.height as f64;
        let mut out=vec![0;6*ow*oh];
        for c in 0..6 {
            let mask=&self.masks[c*mw*mh..(c+1)*mw*mh];
            if !mask.iter().any(|v|*v!=0) {continue;}
            for y in 0..oh { for x in 0..ow {
                let x0=(r.x as f64+x as f64*r.width as f64/ow as f64)*sx;
                let x1=(r.x as f64+(x+1) as f64*r.width as f64/ow as f64)*sx;
                let y0=(r.y as f64+y as f64*r.height as f64/oh as f64)*sy;
                let y1=(r.y as f64+(y+1) as f64*r.height as f64/oh as f64)*sy;
                let mut area=0.;
                for yy in y0.floor() as usize..(y1.ceil() as usize).min(mh) {
                    for xx in x0.floor() as usize..(x1.ceil() as usize).min(mw) {
                        area+=mask[yy*mw+xx] as f64*(x1.min((xx+1)as f64)-x0.max(xx as f64))*(y1.min((yy+1)as f64)-y0.max(yy as f64));
                    }
                }
                out[c*ow*oh+y*ow+x]=u8::from(area>=0.5*(x1-x0)*(y1-y0));
            }}
        } Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parent() -> Parent {
        let (width,height)=(28,24);
        let mut masks=vec![0;6*width*height];
        for y in 0..height {for x in 0..width {masks[y*width+x]=u8::from(x>=10 && y>=7);}}
        Parent{samples:(0..width*height).map(|i|(400+4*((i/width+3)%4)+(i%width+1)%4)as u16).collect(),width,height,sensor_x:1,sensor_y:3,
            spec:Spec{version:"native-raw-window-v1".into(),window_width:16,window_height:12,mask_file:"unused".into(),mask_sha256:"unused".into(),mask_width:width,mask_height:height,camera_intrinsics:Some([500.,510.,-300.,700.])},masks:masks.into()}
    }
    #[test] fn odd_offsets_preserve_every_sensor_phase() {
        let p=parent();p.validate().unwrap();
        for y in 0..4 {for x in 0..4 {
            let f=p.fields(Rect{x,y,width:16,height:12}).unwrap();
            for c in 0..16 {assert!(f[c*raw::WIDTH*raw::HEIGHT..(c+1)*raw::WIDTH*raw::HEIGHT].iter().all(|v|(*v-(400+c)as f32/1023.).abs()<1e-7));}
        }}
    }
    #[test] fn image_coordinates_and_mask_crop_agree() {
        let p=parent();let r=Rect{x:9,y:5,width:16,height:12};let m=p.labels(r,16,12).unwrap();
        for y in 0..12 {for x in 0..16 {assert_eq!(m[y*16+x],u8::from(x+9>=10 && y+5>=7));}}
        assert!(m[16*12..].iter().all(|v|*v==0));
    }
    #[test] fn center_is_deterministic_and_random_windows_reach_both_edges() {
        let p=parent(); assert_eq!(p.rect(None),Rect{x:6,y:6,width:16,height:12});
        assert_eq!(p.rect(Some([0,0])).x,0);assert_eq!(p.rect(Some([12,12])).x,12);
        assert!(p.fields(Rect{x:13,y:0,width:16,height:12}).is_err());
    }
    #[test] fn off_center_camera_ray_is_unchanged_by_crop_and_resize() {
        let p=parent();let r=Rect{x:9,y:5,width:16,height:12};
        let k=p.intrinsics(r,[32,36]).unwrap().unwrap();
        let [fx,fy,cx,cy]=p.spec.camera_intrinsics.unwrap();
        let point=[15.,12.];let output=[(point[0]-r.x as f64+0.5)*2.-0.5,(point[1]-r.y as f64+0.5)*3.-0.5];
        assert!(((output[0]-k[2])/k[0]-(point[0]-cx)/fx).abs()<1e-12);
        assert!(((output[1]-k[3])/k[1]-(point[1]-cy)/fy).abs()<1e-12);
    }
}
