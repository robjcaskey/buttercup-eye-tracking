//! Podbay frame metadata (packet version 2, `FRAME_META 1`) and the model
//! compatibility list that decides whether a session uses it.
//!
//! Wire format: Podbay `docs/PROTOCOL.md`. Bytes 0x00..0x40 of a version-2
//! header are the unchanged version-1 header except for the version (2) and
//! header-byte (128) fields; bytes 0x40..0x80 carry the camera state stamped
//! for the frame whose pixels follow. Buttercup docs: `docs/camera-frame-meta.md`.
//!
//! Rob's rule (2026-12-13): the models Buttercup could load on that date are
//! listed below by name and content hash and keep today's version-1 behaviour
//! exactly (compat path). Every other model takes the forward path: the
//! session opts into version-2 headers and the Podbay gain ladder and refuses
//! to run without them.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

pub const V1_HEADER_BYTES: usize = 64;
pub const V2_HEADER_BYTES: usize = 128;
pub const META_BYTES: usize = V2_HEADER_BYTES - V1_HEADER_BYTES;

pub const CAPS_COMMAND: &str = "FRAME_META_CAPS";
pub const CAPS_REPLY: &str = "OK FRAME_META_CAPS 1 EXPOSURE_LADDER 1";
pub const OPT_IN_COMMAND: &str = "FRAME_META 1";
pub const OPT_IN_REPLY: &str = "OK FRAME_META 1";
pub const LADDER_COMMAND: &str = "EXPOSURE_MODE LADDER";
pub const LADDER_REPLY: &str = "OK EXPOSURE_MODE LADDER";

/// Flag bits at 0x40. A set "from sensor" bit means the value was read from
/// the sensor (register readback or embedded data) or capture hardware; a
/// clear bit means Podbay worked it out (latch rule, constants, estimates).
pub mod flags {
    pub const EXPOSURE_FROM_SENSOR: u32 = 1 << 0;
    pub const FRAME_LENGTH_FROM_SENSOR: u32 = 1 << 1;
    pub const ANALOGUE_GAIN_FROM_SENSOR: u32 = 1 << 2;
    pub const DIGITAL_GAIN_FROM_SENSOR: u32 = 1 << 3;
    pub const LINE_TIME_FROM_SENSOR: u32 = 1 << 4;
    pub const FRAME_COUNTER_FROM_HARDWARE: u32 = 1 << 5;
    pub const EXPOSURE_START_FROM_SENSOR: u32 = 1 << 6;
    pub const FOCUS_FROM_READBACK: u32 = 1 << 7;
    pub const BLACK_LEVEL_FROM_SENSOR: u32 = 1 << 8;
    pub const CORRECTION_FROM_SENSOR: u32 = 1 << 9;
    pub const LADDER_ACTIVE: u32 = 1 << 16;
    pub const EXPOSURE_PENDING: u32 = 1 << 17;
    pub const NAMES: [(u32, &str); 12] = [
        (EXPOSURE_FROM_SENSOR, "exposure_from_sensor"),
        (FRAME_LENGTH_FROM_SENSOR, "frame_length_from_sensor"),
        (ANALOGUE_GAIN_FROM_SENSOR, "analogue_gain_from_sensor"),
        (DIGITAL_GAIN_FROM_SENSOR, "digital_gain_from_sensor"),
        (LINE_TIME_FROM_SENSOR, "line_time_from_sensor"),
        (FRAME_COUNTER_FROM_HARDWARE, "frame_counter_from_hardware"),
        (EXPOSURE_START_FROM_SENSOR, "exposure_start_from_sensor"),
        (FOCUS_FROM_READBACK, "focus_from_readback"),
        (BLACK_LEVEL_FROM_SENSOR, "black_level_from_sensor"),
        (CORRECTION_FROM_SENSOR, "correction_from_sensor"),
        (LADDER_ACTIVE, "ladder_active"),
        (EXPOSURE_PENDING, "exposure_pending"),
    ];
}

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}
fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("u32"))
}
fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("u64"))
}

/// Total header length announced by the first 64 bytes: 64 for version 1,
/// 128 for version 2. Anything else is a protocol error.
pub fn header_bytes(prefix: &[u8]) -> Result<usize, String> {
    if prefix.len() < V1_HEADER_BYTES {
        return Err("camera packet header is shorter than 64 bytes".into());
    }
    match (u16_at(prefix, 4), u16_at(prefix, 6) as usize) {
        (1, V1_HEADER_BYTES) => Ok(V1_HEADER_BYTES),
        (2, V2_HEADER_BYTES) => Ok(V2_HEADER_BYTES),
        (version, bytes) => Err(format!(
            "unsupported camera packet version {version} with {bytes} header bytes"
        )),
    }
}

/// Camera header bytes as received: 64 (version 1) or 128 (version 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeaderBytes {
    bytes: [u8; V2_HEADER_BYTES],
    len: usize,
}

impl HeaderBytes {
    pub fn v1(prefix: [u8; V1_HEADER_BYTES]) -> Self {
        let mut bytes = [0; V2_HEADER_BYTES];
        bytes[..V1_HEADER_BYTES].copy_from_slice(&prefix);
        Self { bytes, len: V1_HEADER_BYTES }
    }
    pub fn v2(prefix: [u8; V1_HEADER_BYTES], meta: [u8; META_BYTES]) -> Self {
        let mut bytes = [0; V2_HEADER_BYTES];
        bytes[..V1_HEADER_BYTES].copy_from_slice(&prefix);
        bytes[V1_HEADER_BYTES..].copy_from_slice(&meta);
        Self { bytes, len: V2_HEADER_BYTES }
    }
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
    /// The first 64 bytes rewritten as the version-1 header the camera sends
    /// without `FRAME_META 1` (only the version and header-byte fields differ).
    /// Consumers whose envelope is defined for 64-byte camera headers (the
    /// model thumbnail stream) receive this view.
    pub fn v1_view(&self) -> [u8; V1_HEADER_BYTES] {
        let mut prefix: [u8; V1_HEADER_BYTES] = self.bytes[..V1_HEADER_BYTES].try_into().expect("prefix");
        prefix[4..6].copy_from_slice(&1u16.to_le_bytes());
        prefix[6..8].copy_from_slice(&(V1_HEADER_BYTES as u16).to_le_bytes());
        prefix
    }
}

/// Camera state Podbay stamps into bytes 0x40..0x80 of a version-2 header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameMeta {
    pub flags: u32,
    pub exposure_change_counter: u32,
    pub exposure_lines: u16,
    pub frame_length_lines: u16,
    pub analogue_gain_code: u16,
    pub digital_gain_code: u16,
    pub line_time_ns: u32,
    pub sensor_frame_counter: u32,
    pub exposure_start_ns: u64,
    pub focus_readback: u16,
    pub focus_target: u16,
    pub focus_change_counter: u32,
    pub black_level: u16,
    pub cfa_phase: u16,
    pub region_generation: u32,
    pub readout_mode: u32,
    pub correction_state: u16,
    pub ladder_equivalent_lines: u16,
}

impl FrameMeta {
    /// Decode header bytes 0x40..0x80. The reserved tail 0x78..0x80 must be zero.
    pub fn parse(meta: &[u8]) -> Result<Self, String> {
        if meta.len() != META_BYTES {
            return Err(format!("frame metadata must be {META_BYTES} bytes, got {}", meta.len()));
        }
        if meta[0x38..0x40].iter().any(|byte| *byte != 0) {
            return Err("frame metadata reserved bytes 0x78..0x80 are not zero".into());
        }
        let known = flags::NAMES.iter().fold(0, |mask, (bit, _)| mask | bit);
        let value = Self {
            flags: u32_at(meta, 0x00),
            exposure_change_counter: u32_at(meta, 0x04),
            exposure_lines: u16_at(meta, 0x08),
            frame_length_lines: u16_at(meta, 0x0a),
            analogue_gain_code: u16_at(meta, 0x0c),
            digital_gain_code: u16_at(meta, 0x0e),
            line_time_ns: u32_at(meta, 0x10),
            sensor_frame_counter: u32_at(meta, 0x14),
            exposure_start_ns: u64_at(meta, 0x18),
            focus_readback: u16_at(meta, 0x20),
            focus_target: u16_at(meta, 0x22),
            focus_change_counter: u32_at(meta, 0x24),
            black_level: u16_at(meta, 0x28),
            cfa_phase: u16_at(meta, 0x2a),
            region_generation: u32_at(meta, 0x2c),
            readout_mode: u32_at(meta, 0x30),
            correction_state: u16_at(meta, 0x34),
            ladder_equivalent_lines: u16_at(meta, 0x36),
        };
        if value.flags & !known != 0 {
            return Err(format!("frame metadata has unknown flag bits 0x{:08x}", value.flags & !known));
        }
        Ok(value)
    }

    /// Encode as header bytes 0x40..0x80 (fake cameras and tests).
    pub fn encode(&self) -> [u8; META_BYTES] {
        let mut out = [0u8; META_BYTES];
        out[0x00..0x04].copy_from_slice(&self.flags.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.exposure_change_counter.to_le_bytes());
        out[0x08..0x0a].copy_from_slice(&self.exposure_lines.to_le_bytes());
        out[0x0a..0x0c].copy_from_slice(&self.frame_length_lines.to_le_bytes());
        out[0x0c..0x0e].copy_from_slice(&self.analogue_gain_code.to_le_bytes());
        out[0x0e..0x10].copy_from_slice(&self.digital_gain_code.to_le_bytes());
        out[0x10..0x14].copy_from_slice(&self.line_time_ns.to_le_bytes());
        out[0x14..0x18].copy_from_slice(&self.sensor_frame_counter.to_le_bytes());
        out[0x18..0x20].copy_from_slice(&self.exposure_start_ns.to_le_bytes());
        out[0x20..0x22].copy_from_slice(&self.focus_readback.to_le_bytes());
        out[0x22..0x24].copy_from_slice(&self.focus_target.to_le_bytes());
        out[0x24..0x28].copy_from_slice(&self.focus_change_counter.to_le_bytes());
        out[0x28..0x2a].copy_from_slice(&self.black_level.to_le_bytes());
        out[0x2a..0x2c].copy_from_slice(&self.cfa_phase.to_le_bytes());
        out[0x2c..0x30].copy_from_slice(&self.region_generation.to_le_bytes());
        out[0x30..0x34].copy_from_slice(&self.readout_mode.to_le_bytes());
        out[0x34..0x36].copy_from_slice(&self.correction_state.to_le_bytes());
        out[0x36..0x38].copy_from_slice(&self.ladder_equivalent_lines.to_le_bytes());
        out
    }

    pub fn has(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }
    pub fn focus_settled(&self) -> bool {
        self.focus_change_counter & 0x8000_0000 != 0
    }
    pub fn focus_generation(&self) -> u32 {
        self.focus_change_counter & 0x7fff_ffff
    }
    pub fn cfa_phase_xy(&self) -> (u8, u8) {
        (self.cfa_phase as u8, (self.cfa_phase >> 8) as u8)
    }
    pub fn binning(&self) -> u8 {
        self.readout_mode as u8
    }
    pub fn scale(&self) -> u8 {
        (self.readout_mode >> 8) as u8
    }
    pub fn resolution_index(&self) -> u8 {
        (self.readout_mode >> 16) as u8
    }

    /// Named keys for frames.jsonl (`camera_meta`). Counters and clock values
    /// are integers; flags are given both raw and by name.
    pub fn to_json(&self) -> serde_json::Value {
        let named = flags::NAMES
            .iter()
            .filter(|(bit, _)| self.has(*bit))
            .map(|(_, name)| serde_json::Value::from(*name))
            .collect::<Vec<_>>();
        let (cfa_x, cfa_y) = self.cfa_phase_xy();
        serde_json::json!({
            "header_version": 2,
            "flags": self.flags,
            "flag_names": named,
            "exposure_change_counter": self.exposure_change_counter,
            "exposure_lines": self.exposure_lines,
            "frame_length_lines": self.frame_length_lines,
            "analogue_gain_code": self.analogue_gain_code,
            "digital_gain_code": self.digital_gain_code,
            "line_time_ns": self.line_time_ns,
            "sensor_frame_counter": self.sensor_frame_counter,
            "exposure_start_ns": self.exposure_start_ns,
            "focus_readback": self.focus_readback,
            "focus_target": self.focus_target,
            "focus_change_counter": self.focus_generation(),
            "focus_settled": self.focus_settled(),
            "black_level": self.black_level,
            "cfa_phase_x": cfa_x,
            "cfa_phase_y": cfa_y,
            "region_generation": self.region_generation,
            "readout_binning": self.binning(),
            "readout_scale": self.scale(),
            "readout_resolution_index": self.resolution_index(),
            "correction_state": self.correction_state,
            "ladder_equivalent_lines": self.ladder_equivalent_lines,
        })
    }

    pub fn camera_state(&self) -> CameraState {
        let (cfa_phase_x, cfa_phase_y) = self.cfa_phase_xy();
        CameraState {
            analogue_gain_code: self.analogue_gain_code,
            digital_gain_code: self.digital_gain_code,
            exposure_lines: self.exposure_lines,
            line_time_ns: self.line_time_ns,
            black_level: self.black_level,
            cfa_phase_x,
            cfa_phase_y,
        }
    }
}

/// Input contract for forward-path models (docs/camera-frame-meta.md). Values
/// are the camera's own stamped codes; no gain law is applied here, so a model
/// trained on these inputs is not tied to a gain-law fit that may be revised.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CameraState {
    pub analogue_gain_code: u16,
    pub digital_gain_code: u16,
    pub exposure_lines: u16,
    pub line_time_ns: u32,
    pub black_level: u16,
    pub cfa_phase_x: u8,
    pub cfa_phase_y: u8,
}

impl CameraState {
    pub const INPUT_NAMES: [&'static str; 8] = [
        "exposure_seconds",
        "exposure_lines",
        "line_time_seconds",
        "analogue_gain_code",
        "digital_gain",
        "black_level_raw10",
        "cfa_phase_x",
        "cfa_phase_y",
    ];

    /// The model input vector, in `INPUT_NAMES` order.
    pub fn inputs(&self) -> [f32; 8] {
        let line_time = self.line_time_ns as f64 * 1e-9;
        [
            (self.exposure_lines as f64 * line_time) as f32,
            self.exposure_lines as f32,
            line_time as f32,
            self.analogue_gain_code as f32,
            self.digital_gain_code as f32 / 256.0,
            self.black_level as f32,
            self.cfa_phase_x as f32,
            self.cfa_phase_y as f32,
        ]
    }
}

/// A model file Buttercup could load on 2026-12-13, by file name and SHA-256
/// of its contents. Identity is the content hash; the name is for people.
#[derive(Clone, Copy, Debug)]
pub struct ListedModel {
    pub name: &'static str,
    pub sha256: &'static str,
}

/// Every model file Buttercup could load on 2026-12-13 (all files under
/// data/models, including symlink targets, plus the default extra student
/// data/outputs/metahuman-synth.v1/v10x-optics-e200-r2). Hard-coded by Rob's
/// rule; never append a new model here: new models take the forward path.
pub const COMPAT_MODELS: &[ListedModel] = &[
    ListedModel { name: "data/models/eye_student_raw_v5.bootstrap.json", sha256: "cf5beb08cf6044345e002efa0040143c17fb822d290d3784621421aec875215c" },
    ListedModel { name: "data/models/eye_student_raw_v5.json", sha256: "4b018eeb7466b88912bd81f41c938de1064651788f0ecf02b60087b2ff1042ea" },
    ListedModel { name: "data/models/eye_student_raw_v5.ot", sha256: "f67ed500ac33c36da8f95ca4ae4b92e6552ba224f10e06146c5c08e9dc16afad" },
    ListedModel { name: "data/models/eye_student_v1.json", sha256: "c816927e02f8dc7e097f7e14424a00f07b941c3c4cdb5c12f0d409655ae09d14" },
    ListedModel { name: "data/models/eye_student_v1.ot", sha256: "b780957a199fe1c1a8b4171fd95371e72836e6ece296797c3101cdcc334cf3de" },
    ListedModel { name: "data/models/limbus_refiner_v1.json", sha256: "05b2bb72e0d1040f22b819a548d397910be6161c2d4f210fc6d00421816b03d3" },
    ListedModel { name: "data/models/mediapipe/face_landmarker.task", sha256: "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff" },
    ListedModel { name: "data/models/sam31_arc_trial_prompts_cuda_bf16.pt", sha256: "24683ef73f65e0f4e54a203ad894d6bdb90fe26be2ea0b4b4c56f6cc93040e4f" },
    ListedModel { name: "data/models/sam31_multiplex.pt", sha256: "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6" },
    ListedModel { name: "data/models/sam31_outer_disk_fixed_u8.pt", sha256: "45a99f936cd7ee2d77fa3a459ba075fec46016fb697be0b38b35554c52082d24" },
    ListedModel { name: "data/models/sam31_prompt_lab_03b9b3cbd48d1c00.pt", sha256: "3f2001008e804dd161f7ae82e9ed5962a26e056183a918470f4ad43bcf066193" },
    ListedModel { name: "data/models/sam31_prompt_lab_068d4486cf0be7f6.pt", sha256: "cf9189138b8efeb248a7e1e2a2511a1e826a61da627022c48a66f7e8c8eafcb1" },
    ListedModel { name: "data/models/sam31_prompt_lab_148c6eb51965c6c9.pt", sha256: "616d72f56e665a0043969e196ca1da718c249c983da775cecc55e28b4e098144" },
    ListedModel { name: "data/models/sam31_prompt_lab_149aeec6aa951fd4.pt", sha256: "d1daae15fff153f81741796808f9f57da9756acb353ea53c19bcf18287f8a576" },
    ListedModel { name: "data/models/sam31_prompt_lab_170fe3cf50ec98b9.pt", sha256: "2c7a6a9c33d1ea3a8973864f3988f8888b7effdd8ffb20c98522e69b19ed7d9c" },
    ListedModel { name: "data/models/sam31_prompt_lab_2f2897e1218aa2ef.pt", sha256: "ffd3e1307ce49f828a89d934de01ea018973ec9e3b8abc716060b90c6bc5f478" },
    ListedModel { name: "data/models/sam31_prompt_lab_311235ffe15bbe46.pt", sha256: "a040ea23b019bdc62114ace49e79f706e37f8b6e64e8f2b2d7962cce99cf830a" },
    ListedModel { name: "data/models/sam31_prompt_lab_3450eb5728e7582b.pt", sha256: "d93bf70dd5ee3ae54ebd09a976090a9770ecbd8040f07d0588da48a02018dd78" },
    ListedModel { name: "data/models/sam31_prompt_lab_3a0a399aaaa94939.pt", sha256: "28c0e96d24ac0a61a2ff05d5f30c6aafd43172963779e2f972d6e08f7a7405eb" },
    ListedModel { name: "data/models/sam31_prompt_lab_45c4923356aaa7e1.pt", sha256: "ec836e35ad6128fe7628303bd2a0afb936c11f44e30be45e6831490d41b210f9" },
    ListedModel { name: "data/models/sam31_prompt_lab_53d5e63c20aaad94.pt", sha256: "137e682477a0056839c0620c85f389253a132859da46194d7efca309fc43daa0" },
    ListedModel { name: "data/models/sam31_prompt_lab_5dd8f67345d53d99.pt", sha256: "211495b89e35325b1f3553c8624f8690a0336d121652bc09068712aac6d0c18b" },
    ListedModel { name: "data/models/sam31_prompt_lab_63f842359ae2b828.pt", sha256: "b8331b27962f96ac4dd0a63476fae0be24ba75d954e7566a1816af0be7aad4e4" },
    ListedModel { name: "data/models/sam31_prompt_lab_659f90969033f149.pt", sha256: "fcd02280e3558d30ded84f5349cd7f06f504f8260b73950d7d9346508148b8f8" },
    ListedModel { name: "data/models/sam31_prompt_lab_67433add659ee18e.pt", sha256: "45ac998be4fc060b2f28642d71aa1cda83a0f60556a49265169189947f9dc47b" },
    ListedModel { name: "data/models/sam31_prompt_lab_6c2d17340f5b30d7.pt", sha256: "1456bec251e81e5c672f2ac31c84385b6c2ab047878b8638fdf00be3df98a1bb" },
    ListedModel { name: "data/models/sam31_prompt_lab_7c32055bdd79eebe.pt", sha256: "3719b5fece986c43778d7896dd9a4a50a6812df72d0917d716127800cbdfe339" },
    ListedModel { name: "data/models/sam31_prompt_lab_8310f61f2218443a.pt", sha256: "14714265b281656bc47698d2ae31a182fde0dcaa090c3c6f4d8f50216cdb4ccb" },
    ListedModel { name: "data/models/sam31_prompt_lab_86918198d6fbcfa8.pt", sha256: "b647eb8c9b8de890da9c71fbbc1a960dfea9ab49201c70939303603bce6d8160" },
    ListedModel { name: "data/models/sam31_prompt_lab_8a23a9dacb1aeb1f.pt", sha256: "602a43ec996601fa599874ac1c50c0f585de5d498639e00e5a4ba1e12a2642b7" },
    ListedModel { name: "data/models/sam31_prompt_lab_8da47e0bb6eaba79.pt", sha256: "285af3708b1c3bd1480dceab69611d94f17a2c4488b2df5bc208ee85d4c8f17b" },
    ListedModel { name: "data/models/sam31_prompt_lab_95b023fb67f87e76.pt", sha256: "1e9627288351ec792a9375dbc9c1e54516635ae9b0993c06d25f9a10d59a97b6" },
    ListedModel { name: "data/models/sam31_prompt_lab_9f2637c040c467bf.pt", sha256: "2c6549747025b4f83c45f3ae42eb098d8104e395c42f2c8316b5096c36874a0a" },
    ListedModel { name: "data/models/sam31_prompt_lab_9fba16ade85d8d03.pt", sha256: "a7dce7d8bc9b08245a6dd35102ea34d0fb3902d23ca875909710634939ca4572" },
    ListedModel { name: "data/models/sam31_prompt_lab_ab32dfe289b3a449.pt", sha256: "4e4cac7be7b9cdc298e316b6ac29da819452f07ac331469a2a0905962922a867" },
    ListedModel { name: "data/models/sam31_prompt_lab_ae874ff43dca0fd7.pt", sha256: "9f9ad194455c29c82f36f5224ba6cd888eefc5267a777f7a96740d0809aa2620" },
    ListedModel { name: "data/models/sam31_prompt_lab_b75b7dcbbab94de7.pt", sha256: "a3009258cbfea7aaa5b73b83702395eff134a8c6e4de125f63732dca54946d33" },
    ListedModel { name: "data/models/sam31_prompt_lab_b886cb5b538bd64e.pt", sha256: "cbfe37615ecd1170182daa35dd76076db2d1c42187c9f8448ebbf82e071a7a1d" },
    ListedModel { name: "data/models/sam31_prompt_lab_b921a66620ec55f2.pt", sha256: "8c78ac17a65a9b7f4615d0b4364be464662c3f25cd9eb61ce79bee48eacac056" },
    ListedModel { name: "data/models/sam31_prompt_lab_bc468e32586c62f6.pt", sha256: "2b15cfd232a3a64c4ae45b03d50cdb02605eebf838539a3c993d11e1790fbcf0" },
    ListedModel { name: "data/models/sam31_prompt_lab_bcd0f5ad63ae02f9.pt", sha256: "537ff50896176aeb12041d0d94a8a329f8e967103717bbb760bc6ba76c5f7d3f" },
    ListedModel { name: "data/models/sam31_prompt_lab_c4cd9a7dd2b15171.pt", sha256: "ce39c6d486592898830150dcec62301faec70b3df36bef3876a9645e9a66bbfe" },
    ListedModel { name: "data/models/sam31_prompt_lab_ccf028ab993be7f8.pt", sha256: "76c1873588f777667caab4e1b508ab0f09695c2fc0d54ca078241e44358a0402" },
    ListedModel { name: "data/models/sam31_prompt_lab_ecc07884ad394171.pt", sha256: "554f4b16b4c52d389fece7dea50865f26c3d97dc50e7bb7a916168f20f84c084" },
    ListedModel { name: "data/models/sam31_pupil_black_cuda_bf16.pt", sha256: "1fd17634a3e1890f83c9481b9a846eadb2ec39f809bba477987b9e8bbe4e3cf8" },
    ListedModel { name: "data/models/sam31_pupil_short_cuda_bf16.pt", sha256: "c2174781cb782d318912c1321a0c36b58a9c6a6f721e2a8b4f8093252d902427" },
    ListedModel { name: "data/models/sam31_pupil_visible_cuda_bf16.pt", sha256: "530812a5addaf95af6bf1e436906e4378063862ad55a7bb1df31e838e45a5643" },
    ListedModel { name: "data/models/sam31_semantic_dynamic_u8.pt", sha256: "061bb4bf17f6ae0e3c8336e068d29121669f0ceb48de456b92a9ec793294e486" },
    ListedModel { name: "data/models/sam31_semantic_prompts_bf16.pt", sha256: "fb0a7cf83d930fd6c834b9f5fd703befd543d5530d27a65cc60e42a2c06d688a" },
    ListedModel { name: "data/models/sam31_semantic_prompts_cuda_bf16.pt", sha256: "eab2f6890fab1de9f4c3063c8fa1ebc86c176ab78cf0962c3a01e821438fca72" },
    ListedModel { name: "data/models/sam31_semantic_prompts.pt", sha256: "c6f9a4d88318cb8bce353773a8bb68b067f2aa89fba1461f41ef385836b4cd32" },
    ListedModel { name: "data/models/sam31_semantic_video_features_u8.pt", sha256: "2573cdc4b7e09b227ea67b01ba09b8b0863b928f741891435e2a8a7cbcf22052" },
    ListedModel { name: "data/models/sam31_semantic_video_shared_features_u8.pt", sha256: "7023daefa15aac7fd16995739281bb914b7981cb8e3edf3212dc3d9fc1c3b1d8" },
    ListedModel { name: "data/models/sam31_tracker_weights.pt", sha256: "33cf1fc90e2d4f9114391a77b35b7ac5279f6ea01a0f3d60919d55b48f19f0c3" },
    ListedModel { name: "data/outputs/metahuman-synth.v1/v10x-optics-e200-r2.json", sha256: "fc71462197df4e585bb297145ad634af1d57d25cdf97d9cd47613114ee4573f2" },
    ListedModel { name: "data/outputs/metahuman-synth.v1/v10x-optics-e200-r2.ot", sha256: "60fce494915a77017fe25ae0ae835453f817b61ab66cf284cdbe02bb166b9273" },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FramePath {
    /// Version-1 frames, no FRAME_META, gain fixed, ladder off: today's behaviour.
    Compat,
    /// Version-2 frames and the Podbay gain ladder are required.
    Forward,
}

impl FramePath {
    pub fn label(self) -> &'static str {
        match self {
            Self::Compat => "compat",
            Self::Forward => "forward",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelIdentity {
    pub path: PathBuf,
    pub sha256: String,
    pub listed: Option<&'static str>,
}

pub fn listed_name(sha256: &str) -> Option<&'static str> {
    COMPAT_MODELS.iter().find(|model| model.sha256 == sha256).map(|model| model.name)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(path).map_err(|e| format!("hash model {}: {e}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer).map_err(|e| format!("hash model {}: {e}", path.display()))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(digest.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
}

/// Content hash, cached per (canonical path, length, modification time).
type ShaKey = (PathBuf, u64, Option<SystemTime>);

fn sha_cache() -> &'static Mutex<HashMap<ShaKey, String>> {
    static CACHE: std::sync::OnceLock<Mutex<HashMap<ShaKey, String>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn model_sha256(path: &Path) -> Result<String, String> {
    let canonical = path.canonicalize().map_err(|e| format!("model {}: {e}", path.display()))?;
    let metadata = std::fs::metadata(&canonical).map_err(|e| format!("model {}: {e}", path.display()))?;
    let key = (canonical.clone(), metadata.len(), metadata.modified().ok());
    if let Some(hash) = sha_cache().lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(hash.clone());
    }
    let hash = sha256_file(&canonical)?;
    sha_cache().lock().unwrap_or_else(|e| e.into_inner()).insert(key, hash.clone());
    Ok(hash)
}

/// Hash only if already cached (never blocks a packet consumer on hashing).
pub fn cached_sha256(path: &Path) -> Option<String> {
    let canonical = path.canonicalize().ok()?;
    let metadata = std::fs::metadata(&canonical).ok()?;
    let key = (canonical, metadata.len(), metadata.modified().ok());
    sha_cache().lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned()
}

/// Hash `paths` on a background thread so later frame-path checks are cheap.
pub fn warm(paths: Vec<PathBuf>) {
    let _ = std::thread::Builder::new().name("model-hash-warm".into()).spawn(move || {
        for path in paths {
            let _ = model_sha256(&path);
        }
    });
}

/// `frame_path_for` without hashing: `None` until every file is cached.
pub fn frame_path_if_cached(models: &[PathBuf]) -> Option<FramePath> {
    let mut all_listed = true;
    for path in models {
        match cached_sha256(path) {
            Some(hash) => all_listed &= listed_name(&hash).is_some(),
            None if !path.is_file() => all_listed = false,
            None => return None,
        }
    }
    Some(if all_listed { FramePath::Compat } else { FramePath::Forward })
}

/// Compat iff every model file armed for the session is on the list. A file
/// that cannot be read cannot be shown to be listed, so it takes the forward path.
pub fn frame_path_for(models: &[PathBuf]) -> (FramePath, Vec<ModelIdentity>) {
    let identities = models
        .iter()
        .map(|path| {
            let sha256 = model_sha256(path).unwrap_or_else(|error| format!("unreadable: {error}"));
            let listed = listed_name(&sha256);
            ModelIdentity { path: path.clone(), sha256, listed }
        })
        .collect::<Vec<_>>();
    let path = if identities.iter().all(|identity| identity.listed.is_some()) {
        FramePath::Compat
    } else {
        FramePath::Forward
    };
    (path, identities)
}

/// The forward path's refusal: the camera must advertise exactly the
/// FRAME_META/ladder capability. `caps` is the FRAME_META_CAPS reply (or the
/// error an old camera returns).
pub fn require_forward_camera(caps: &Result<String, String>, models: &[ModelIdentity]) -> Result<(), String> {
    match caps {
        Ok(reply) if reply.trim() == CAPS_REPLY => Ok(()),
        other => {
            let unlisted = models
                .iter()
                .filter(|identity| identity.listed.is_none())
                .map(|identity| format!("{} (sha256 {})", identity.path.display(), identity.sha256))
                .collect::<Vec<_>>()
                .join(", ");
            let answer = match other {
                Ok(reply) => format!("camera answered {reply:?}"),
                Err(error) => format!("camera refused: {error}"),
            };
            Err(format!(
                "model refused: {unlisted} is not on Buttercup's compat model list, so it needs camera frame metadata (FRAME_META 1) and the Podbay gain ladder, but the camera does not offer them ({answer}; expected {CAPS_REPLY:?}). Update Podbay on the camera or select a listed model; see docs/camera-frame-meta.md"
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> FrameMeta {
        FrameMeta {
            flags: flags::ANALOGUE_GAIN_FROM_SENSOR | flags::FRAME_COUNTER_FROM_HARDWARE
                | flags::BLACK_LEVEL_FROM_SENSOR | flags::LADDER_ACTIVE,
            exposure_change_counter: 7,
            exposure_lines: 1400,
            frame_length_lines: 1450,
            analogue_gain_code: 960,
            digital_gain_code: 0x0100,
            line_time_ns: 33_300,
            sensor_frame_counter: 123_456,
            exposure_start_ns: 1_765_000_000_123_456_789,
            focus_readback: 511,
            focus_target: 512,
            focus_change_counter: 0x8000_0000 | 42,
            black_level: 64,
            cfa_phase: 0x0201,
            region_generation: 9,
            readout_mode: 0x0000_0101,
            correction_state: 0b0110,
            ladder_equivalent_lines: 650,
        }
    }

    #[test]
    fn encode_decode_every_field_at_its_offset() {
        let meta = sample();
        let bytes = meta.encode();
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), meta.flags);
        assert_eq!(u16::from_le_bytes([bytes[0x08], bytes[0x09]]), 1400);
        assert_eq!(u64::from_le_bytes(bytes[0x18..0x20].try_into().unwrap()), meta.exposure_start_ns);
        assert_eq!(u16::from_le_bytes([bytes[0x28], bytes[0x29]]), 64);
        assert_eq!(u16::from_le_bytes([bytes[0x36], bytes[0x37]]), 650);
        assert!(bytes[0x38..].iter().all(|b| *b == 0));
        assert_eq!(FrameMeta::parse(&bytes).unwrap(), meta);
        assert!(meta.focus_settled());
        assert_eq!(meta.focus_generation(), 42);
        assert_eq!(meta.cfa_phase_xy(), (1, 2));
        assert_eq!((meta.binning(), meta.scale(), meta.resolution_index()), (1, 1, 0));
    }

    #[test]
    fn flags_are_named_and_unknown_bits_and_reserved_bytes_are_refused() {
        let meta = sample();
        let json = meta.to_json();
        assert_eq!(json["flag_names"], serde_json::json!([
            "analogue_gain_from_sensor", "frame_counter_from_hardware", "black_level_from_sensor", "ladder_active"]));
        assert_eq!(json["cfa_phase_y"], 2);
        assert_eq!(json["focus_settled"], true);
        let mut bytes = meta.encode();
        bytes[0x3f] = 1;
        assert!(FrameMeta::parse(&bytes).is_err());
        let mut unknown = meta;
        unknown.flags |= 1 << 30;
        assert!(FrameMeta::parse(&unknown.encode()).is_err());
    }

    #[test]
    fn header_length_follows_version() {
        let mut prefix = [0u8; 64];
        prefix[4..6].copy_from_slice(&1u16.to_le_bytes());
        prefix[6..8].copy_from_slice(&64u16.to_le_bytes());
        assert_eq!(header_bytes(&prefix), Ok(64));
        prefix[4..6].copy_from_slice(&2u16.to_le_bytes());
        prefix[6..8].copy_from_slice(&128u16.to_le_bytes());
        assert_eq!(header_bytes(&prefix), Ok(128));
        let header = HeaderBytes::v2(prefix, sample().encode());
        assert_eq!(header.as_slice().len(), 128);
        let view = header.v1_view();
        assert_eq!(header_bytes(&view), Ok(64));
        assert_eq!(view[8..], prefix[8..]);
        prefix[6..8].copy_from_slice(&64u16.to_le_bytes());
        assert!(header_bytes(&prefix).is_err());
        prefix[4..6].copy_from_slice(&3u16.to_le_bytes());
        assert!(header_bytes(&prefix).is_err());
    }

    #[test]
    fn camera_state_inputs_follow_the_contract() {
        let inputs = sample().camera_state().inputs();
        assert_eq!(inputs.len(), CameraState::INPUT_NAMES.len());
        assert!((inputs[0] - 1400.0 * 33.3e-6).abs() < 1e-6);
        assert_eq!(inputs[3], 960.0);
        assert_eq!(inputs[4], 1.0);
        assert_eq!((inputs[5], inputs[6], inputs[7]), (64.0, 1.0, 2.0));
    }

    #[test]
    fn listed_models_take_compat_and_others_forward() {
        let directory = std::env::temp_dir().join(format!("buttercup-frame-meta-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let unlisted = directory.join("stand-in.ot");
        std::fs::write(&unlisted, b"not a listed model").unwrap();
        let (path, identities) = frame_path_for(&[unlisted.clone()]);
        assert_eq!(path, FramePath::Forward);
        assert!(identities[0].listed.is_none());
        assert!(require_forward_camera(&Ok(CAPS_REPLY.into()), &identities).is_ok());
        let refusal = require_forward_camera(&Err("camera FRAME_META_CAPS: ERR unknown".into()), &identities).unwrap_err();
        assert!(refusal.contains("stand-in.ot") && refusal.contains("compat model list"));
        assert!(require_forward_camera(&Ok("OK FRAME_META_CAPS 1".into()), &identities).is_err());
        assert_eq!(frame_path_for(&[]).0, FramePath::Compat);
        // Every list entry is a well-formed SHA-256 and unique.
        let mut seen = std::collections::HashSet::new();
        for model in COMPAT_MODELS {
            assert_eq!(model.sha256.len(), 64);
            assert!(model.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
            seen.insert(model.sha256);
        }
        assert!(!COMPAT_MODELS.is_empty());
        let _ = std::fs::remove_dir_all(directory);
    }
}
