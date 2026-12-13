# Camera startup and recovery

Buttercup consumes an external Podbay TCP service. Its usual endpoints are
`192.168.88.10:5001` for RAW and `192.168.88.10:5002` for control. A host reboot
stops the viewer and can lose host interface configuration. A camera power
cycle also removes Podbay's temporary network, SSH and RAW service. Restoring
SSH alone does not restore the RAW service.

## Read the failure stage first

| Diagnostic | What it establishes | Next step |
| --- | --- | --- |
| `CAMERA OWNERSHIP STARTUP REFUSED` | UPC could not authorize a session; no camera TCP fallback is allowed. | Restore the UPC publisher and a fresh matching camera descriptor, or let the current owner finish. Use the printed runtime path and underlying error. |
| `FATAL ASSERTION: UPC camera ownership invariant violated` | Initialization or live ownership is invalid; the entire process aborts. | Restore the publisher/attachment and restart the viewer with a new session. Never delete the runtime, replace its lock, or bypass ownership to reconnect. |
| `CAMERA TCP UNAVAILABLE` with connection refused | The selected endpoint refused the connection; its service may not be listening. | Check the Podbay RAW/control service and the configured ports. If camera power was lost, restore the RAM-only service after network/SSH bootstrap. |
| `CAMERA TCP UNAVAILABLE` with timeout or unreachable network | The endpoint could not be reached; this does not prove which startup stage failed. | Check power/cable, the camera network interface, its host address, route and filtering. Restore the missing stages below. |
| TCP works but protocol/setup fails | A listening socket alone does not prove a compatible RAW service. | Read the original setup/protocol error and Podbay service log; verify the supported service version before relaunching. |

Connection diagnostics include the endpoint, error kind, OS error and configured
timeout. Identical failures are reported at most once per endpoint every 30
seconds; a changed error is reported immediately. The original I/O error remains
unchanged. Ownership assertions run before and after each connection attempt,
including unsuccessful attempts. Diagnostics execute no recovery commands.

## Restore the external service after a power cycle

Start with host network inspection:

```sh
ip -brief address
ip route get 192.168.88.10
```

For the usual direct USB network, the host address is `192.168.88.20/24` on the
camera interface. A route through ordinary Wi-Fi/Ethernet is a reason to inspect
that configuration; it is not proof of camera health. If an override selects a
different camera address, inspect that address instead.

If the interface exists but ARP fails and its RX packet count stays at zero,
inspect the host USB network driver as well as the address. On this workstation
after the September 14 reboot, `cdc_subset` had claimed only the camera's data
interface, leaving its RNDIS control interface unbound. Bootstrap completed the
USB switch but timed out waiting for HTTP, despite the correct host IP and route.
The camera descriptors and the installed `rndis_host` module alias both matched
class/subclass/protocol `02/02/ff`.

The successful host-side repair released only that camera's data interface from
`cdc_subset` and bound its control interface to the already installed
`rndis_host`; RNDIS then claimed both interfaces. The network name and MAC changed,
so bootstrap was rerun to configure the newly created interface. ARP, HTTP and
strict SSH then succeeded. This is a host driver-binding repair, not another
camera power cycle or firmware deployment. Confirm the actual USB identity,
interface descriptors and current binding before applying that repair; bus,
interface and network names vary between connections. No host-driver control
code or persistent driver blacklist is part of Buttercup.

Read-only checks, using the current camera interface name:

```sh
ip -s link show dev CAMERA_INTERFACE
ip neigh show 192.168.88.10
readlink -f /sys/class/net/CAMERA_INTERFACE/device/driver
lsusb -t
```

Read the **separate Podbay repository's README.md** and run its documented tools
from that checkout. They own camera initialization; Buttercup never imports or
executes them and does not require that source checkout at runtime.

```sh
python3 tools/pw203_bootstrap_ssh.py --dry-run
python3 tools/pw203_bootstrap_ssh.py --accept-camera-bootstrap
```

This restores USB networking and temporary key-only SSH. It requires an unowned,
healthy camera and pins the temporary SSH host key in
`/tmp/podbay-pw203-known-hosts`. If the host rebooted while camera SSH survived but
that trust file did not, use a camera power cycle and bootstrap again; do not
disable SSH host-key verification.

If bootstrap reports a short firmware response (for example, one byte instead
of 60), Podbay's `docs/SENSOR_PROVIDER.md` prescribes physical USB power removal
before another attempt. Stop there; repeated handshakes or a software `usbreset`
are not the documented recovery.

Once bootstrap succeeds, prepare or validate Podbay's external kernel tree and
deploy its service using the README's guarded workflow:

```sh
podbay_kernel_build="$(tools/prepare_infinity6c_kernel.sh)"
python3 tools/deploy.py --key ~/.ssh/id_ed25519 deploy \
  --kernel-build "$podbay_kernel_build" --accept-camera-changes
```

The supported deployment is RAM-only. Leave persistent boot-hook installation
out of recovery. The tools validate device identity and use external build
storage; no firmware or generated camera artifacts belong in Buttercup.

If UPC is installed, restore its publisher/descriptor for the current attachment
before starting Buttercup. An existing stale or unavailable UPC runtime refuses
startup. An absent runtime permits the existing standalone path, whose watchdog
still aborts if UPC appears later.

Restart the viewer after the service is ready. `--camera-cooperation-check`
checks ownership only; it does not connect to the camera or certify frames.
Confirm fresh eye images before pressing **M** for calibration. A restored saved
calibration is not evidence that a new nine-point run has passed.

## Unified Podbay session leases

Current Buttercup requires the camera's SESSION 1 extension on the standard data
port. During startup it discovers UPC, publishes the three-second handover offer,
waits for acknowledgment, and queues camera priority 100 before acquiring the
host lock. That coordination socket cannot capture or control hardware. After
both leases are held, it explicitly requests smart-roi and waits for matching
applied generation. Every capture/control connection through the mandatory
camera gateway sends the current session/epoch/credential first. Revocation or
session loss is a process-fatal ownership failure, including for open streams.
Workers join before shutdown publishes unknown and releases remote/local leases.
There is no fallback to an old or unavailable camera session protocol.

While still waiting for the local UPC lock, a tentative remote grant may be
preempted by a higher-priority requester. No sensor commands or data sockets are
authorized in that state. Buttercup waits for a fresh grant and credential.
Once mode activation begins, revocation remains fatal; it never resumes an
already-authorized capture stream after ownership loss. This distinction avoids
losing tracking permanently when recognition's remote request is delayed behind
its local lease acquisition.

## Voluntary local handover

The live viewer checks for fresh UPC requests for its current camera attachment,
including while idle. A queued requester stops pointer output and tracking,
exits the event loop, and joins capture/control workers before releasing either
camera lease. The process returns status 75 after a successful voluntary
handover; ordinary user shutdown returns 0. Invalid ownership still aborts the
process and is never interpreted as a voluntary yield.

The viewer does not restart itself. Throne has an experimental QEMU-tested
session supervisor; full camera/greeter integration is still pending. It must distinguish
status 75 from user shutdown, retain the user's tracking preference, and verify
that the originating session still owns the destination before restarting.
Blind automatic restart is not safe across login/user switches. The current
uinput backend is seat-wide and does not yet provide that input isolation.

For the QEMU Sway/KDE integration, select `BUTTERCUP_POINTER_BACKEND=wayland`.
This uses wlr virtual-pointer when advertised, otherwise KDE's explicitly
authorized private fake-input protocol, and binds each pointer
to its original Wayland connection. Connection loss disables output; it never
reconnects or falls back to uinput. OFF destroys that connection. The compositor
must expose the protocol; this is not yet a GNOME input backend. The default
remains `uinput` for existing desktop installations, so the new isolation is
only present when explicitly selected. Absolute coordinates currently span the
compositor's output layout; the guest test uses one output per compositor.
When the supervisor supplies `BUTTERCUP_COMPOSITOR_ID=PID:STARTTIME`, each new
pointer verifies the connected socket peer against that process identity before
registering a device. This prevents a restart race from migrating pointer output
to a replacement compositor using the old socket name.

KDE requires an executable-matching desktop entry declaring
`X-KDE-Wayland-Interfaces=org_kde_kwin_fake_input` (without a trailing semicolon).
The viewer does not install this declaration or disable KWin permission checks.
This is a private KDE integration protocol, not a stable cross-desktop API.
KDE coordinates use xdg-output logical positions and sizes, including negative
origins. Targets in display-layout gaps are rejected. A layout change makes the
connection refuse further output until explicitly recreated; restoring the old
layout does not clear that refusal. Native Plasma Keyboard needs its `AnyInput`
visibility setting to work with a gaze pointer rather than touch input.

QEMU checks cover the real Rust KDE backend entering accepted/rejected PINs on
the existing lock keyboard, permission refusal, compositor identity mismatch,
and refusal/recovery around display scale changes. These use deterministic
targets; they do not establish live gaze, camera handover on KDE, or inactive-VT
isolation. The desktop supervisor must still stop its tracker on lock/inactivity.

## Supervised pointer startup

`BUTTERCUP_MOUSE_OUTPUT_ON_START=1` requests pointer output during viewer
startup through the normal mouse controller. Missing/`0` retains the standalone
OFF default; other values fail startup. Device failures also fail startup.
This option neither provides a gaze target nor reuses one from a prior process: a
fresh, valid source is still required before movement. The session supervisor
pairs it with `BUTTERCUP_POINTER_BACKEND=wayland`, a pinned compositor identity,
and a private `BUTTERCUP_CONTROL_SOCKET`. It must stop the viewer when the
session becomes locked/inactive. No host service is installed by this change.

The ignored QEMU ownership fixture now invokes this same controller startup
path and verifies that the compositor pointer is enabled but has no initial
target. Its test coordinates remain deterministic, not real eye inference.

## Scoped calibration storage

Standalone launches retain the development calibration path. A supervisor may
set `BUTTERCUP_CALIBRATION_SCOPE` plus `BUTTERCUP_CALIBRATION_PATH` to select a
private, absolute profile path. Its parent must be owned by the viewer user and
have mode 0700. Scoped files are written mode 0600 and include the scope and
owning UID; another scope, an unscoped file, symlink or public file is rejected.
This metadata is a calibration context, not proof of authentication.

Scope `volatile` must have no path. It neither reads nor writes a startup
profile, and is used for the greeter until trusted subject/profile selection
exists. A manually accepted fit still works in memory; a restart discards it.
Scoped/volatile launches do not load or save the development monitor-pose
file; a loaded scoped fit supplies its own plane. Offline explicit-file
exports retain their existing format and archive behavior.
