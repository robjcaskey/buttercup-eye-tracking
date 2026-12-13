# Camera frame metadata, the compat model list, and the forward path

Podbay can stamp each frame with the camera state that produced it (packet
version 2, opt-in `FRAME_META 1`). The wire format is defined in Podbay's
`docs/PROTOCOL.md`; this page describes how Buttercup uses it. Code:
`src/camera_frame_meta.rs` (decoding, compat list, model input contract) and the
fine-stream worker in `src/main.rs`.

## Which sessions use it: Rob's rule (2026-12-13)

"Hard code in a list of old model names or versions that get the compat path,
and require it for all others, aka go forward."

- `COMPAT_MODELS` in `src/camera_frame_meta.rs` lists every model file
  Buttercup could load on 2026-12-13, by file name and SHA-256 of its contents:
  every file under `data/models` (symlink targets included) and the default
  extra student `data/outputs/metahuman-synth.v1/v10x-optics-e200-r2`. Identity
  is the content hash; renaming a listed file does not unlist it, and editing it
  does. New models are never appended to this list.
- At every fine-stream connection Buttercup hashes the learned-weight files
  armed for the current selection: the MediaPipe face landmarker, the SAM31
  graph and tracker weights (SAM mode or SAM rough centre), the active Eye
  Student weights and manifest (Eye Student mode), and the limbus refiner when
  its experimental mode is on. Prompt bundles are encoded text prompts the
  in-viewer editor regenerates, not models, and are not counted.
- **Compat path** (all armed files listed): exactly today's behaviour. The data
  connection carries only the stream command, frames are version 1, the gain
  is not touched, and the ladder stays off.
- **Forward path** (any armed file unlisted): before the stream opens Buttercup
  requires `FRAME_META_CAPS` to answer exactly
  `OK FRAME_META_CAPS 1 EXPOSURE_LADDER 1`, sends `EXPOSURE_MODE LADDER` on the
  control port (the ladder is lease-scoped on the camera, so this is repeated on
  every stream connection), and sends `FRAME_META 1` on the data connection
  before `STREAM_EYES`/`STREAM_REGIONS`. If the camera lacks any of these the
  viewer stops with a `FATAL_FRAME_PATH:` error naming the unlisted file and its
  hash. There is no fallback to version-1 frames.
- A G/model/refiner change mid-stream that moves the armed set to the other
  path reconnects the fine stream (hashes of every selectable model are computed
  in the background at worker start, so the packet consumer never waits on
  hashing). The startup log prints `camera frame path compat|forward:` with each
  armed file and its listed name or `UNLISTED`.
- An opted-in stream must deliver version-2 image/region packets and a compat
  stream version-1 packets; a mismatch is a fatal stream error. Telemetry
  (`OTM1`) stays version 1 either way. Global/coarse captures never opt in.

The automatic-exposure loop is unchanged on both paths. On the forward path the
camera interprets `EXPOSURE SET/STEP` as equivalent lines at the reference gain
and splits them into real lines and gain; its replies keep the
`OK EXPOSURE <lines> FRAME_LENGTH <lines> ...` prefix Buttercup already parses.

## Forward-path model input contract

Forward-path models receive the stamped camera state of the exact source frame
(`sam31_outer::RawFrame::camera_state`, `CameraState::inputs()`), as eight
values in this order:

| Index | Name | Value |
| --- | --- | --- |
| 0 | `exposure_seconds` | real exposure lines × line time |
| 1 | `exposure_lines` | real exposure lines in effect (header 0x48) |
| 2 | `line_time_seconds` | header 0x50 / 1e9 |
| 3 | `analogue_gain_code` | real analogue gain code (0x4C), no gain law applied |
| 4 | `digital_gain` | digital gain code / 256 (0x4E; 1.0 = unity) |
| 5 | `black_level_raw10` | sensor data pedestal in RAW10 codes (0x68) |
| 6 | `cfa_phase_x` | sensor_x mod 4 of the crop (0x6A low byte) |
| 7 | `cfa_phase_y` | sensor_y mod 4 of the crop (0x6A high byte) |

The gain code is passed raw so a model does not depend on a gain-law fit that
may be revised; Podbay's `docs/PROTOCOL.md` GAIN section records the measured
law. An unlisted Eye Student refuses a source without camera state
(`Model::camera_inputs`). Today's student architectures take no camera input;
the trainer of the first forward model defines how its network consumes the
vector and declares it in the model manifest.

## frames.jsonl

Version-1 rows are byte-identical to before. A version-2 frame row gains one
key, `camera_meta`, holding every header field by name:
`header_version`, `flags`, `flag_names`, `exposure_change_counter`,
`exposure_lines`, `frame_length_lines`, `analogue_gain_code`,
`digital_gain_code`, `line_time_ns`, `sensor_frame_counter`,
`exposure_start_ns`, `focus_readback`, `focus_target`,
`focus_change_counter` (low 31 bits), `focus_settled` (bit 31),
`black_level`, `cfa_phase_x`, `cfa_phase_y`, `region_generation`,
`readout_binning`, `readout_scale`, `readout_resolution_index`,
`correction_state`, `ladder_equivalent_lines`. `flag_names` lists the set bits:
`*_from_sensor` / `frame_counter_from_hardware` / `focus_from_readback` mean the
value was read from the sensor, capture hardware or VCM; a missing name means
Podbay worked the value out. `ladder_active` and `exposure_pending` are status
bits.

The model thumbnail stream (`thumbnails.oic1`) keeps its 64-byte camera-header
envelope; context thumbnails from an opted-in stream carry the version-1 view
of their header (version 1, 64 bytes, other bytes unchanged).

## Automatic-exposure log

Each automatic exposure step logs the source key of the RAW packet it metered:
`RAW auto exposure p90=<p90> meter_sequence=<sequence> meter_timestamp_ns=<ns>: <camera reply>`,
and, while recording, an `exposure_step` scene event in the bundle's viewer
event journal with `step_lines`, `meter_p90_raw10`, `meter_sequence`,
`meter_timestamp_ns` and the camera `reply`. With frame metadata the step can be
matched to the first frame whose `exposure_change_counter` changes.
