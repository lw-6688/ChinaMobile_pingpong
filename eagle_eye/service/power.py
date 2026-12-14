"""A local socket lifetime leases a verified MAXN profile on the Orin NX 16GB."""
from pathlib import Path
import os
import signal
import socket
import subprocess
import time
import traceback

ROOT = Path("/run/eagle-power")
SOCK = ROOT / "lease"
CLOCKS = ROOT / "clocks"
CPU_PRESETS = {b"1": 1804800, b"2": 1651200, b"3": 1497600}


def run(*args):
    return subprocess.run(args, check=True, timeout=25, stdout=subprocess.PIPE,
                          text=True, stdin=subprocess.DEVNULL).stdout


def current_mode():
    return str(int(run("/usr/sbin/nvpmodel", "-q").strip().splitlines()[-1]))


def verify_maxn(sysfs=Path("/sys")):
    # Check the requested limits, not instantaneous clocks. Firmware can
    # still throttle the SoC independently of these settings.
    if current_mode() != "0":
        raise RuntimeError("nvpmodel did not enter MAXN")
    gpu = sysfs / "class/devfreq/17000000.ga10b"
    target = max(map(int, (gpu / "available_frequencies").read_text().split()))
    if target < 918000000 or int((gpu / "min_freq").read_text()) < target:
        raise RuntimeError("GPU maximum clock not locked")
    for policy in ("policy0", "policy4"):
        cpu = sysfs / "devices/system/cpu/cpufreq" / policy
        target = int((cpu / "cpuinfo_max_freq").read_text())
        if int((cpu / "scaling_min_freq").read_text()) != target:
            raise RuntimeError("CPU maximum clock not locked: " + policy)


def wait_cpu(node, khz):
    # cpufreq applies policy updates asynchronously on the Jetson kernel.
    deadline = time.monotonic() + 2
    while True:
        actual = int(node.read_text())
        if actual == khz:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{node}: requested {khz}, read {actual}")
        time.sleep(.02)


def set_cpu_limit(khz, sysfs=Path("/sys")):
    if khz not in CPU_PRESETS.values():
        raise ValueError("Unsupported CPU preset")
    for policy in ("policy0", "policy4"):
        cpu = sysfs / "devices/system/cpu/cpufreq" / policy
        if str(khz) not in (cpu / "scaling_available_frequencies").read_text().split():
            raise RuntimeError("Unavailable CPU frequency")
        for field in ("scaling_min_freq", "scaling_max_freq"):
            node = cpu / field
            node.write_text(str(khz) + "\n")
            wait_cpu(node, khz)


def lease(conn, cpu_limit=0):
    mode = current_mode()
    irq = before = None
    stored = False
    try:
        run("/usr/sbin/nvpmodel", "-m", "0")
        CLOCKS.unlink(missing_ok=True)
        run("/usr/bin/jetson_clocks", "--store", CLOCKS)
        stored = True
        run("/usr/bin/jetson_clocks")
        verify_maxn()
        if cpu_limit:
            set_cpu_limit(cpu_limit)
        for line in Path("/proc/interrupts").read_text().splitlines():
            if line.rstrip().endswith("xhci-hcd:usb1"):
                irq = Path("/proc/irq") / str(int(line.split(":")[0])) / "smp_affinity_list"
                before = irq.read_text().strip()
                irq.write_text("2")
                break
        conn.sendall(b"LIMIT" if cpu_limit else b"MAXN1")
        conn.settimeout(1)
        rail = next(Path("/sys/bus/i2c/drivers").glob("ina3221*/1-0040/hwmon/*"), None)
        deadline = time.monotonic() + 185 * 60
        while time.monotonic() < deadline:
            try:
                conn.recv(1)
                break
            except socket.timeout:
                if rail:
                    try:
                        mv = int((rail / "in1_input").read_text())
                        ma = int((rail / "curr1_input").read_text())
                        (ROOT / "watts").write_text(str(round(mv * ma / 1e6, 1)))
                    except (ValueError, OSError):
                        (ROOT / "watts").unlink(missing_ok=True)
    finally:
        try:
            if before is not None:
                irq.write_text(before)
        finally:
            try:
                if stored:
                    run("/usr/bin/jetson_clocks", "--restore", CLOCKS)
            finally:
                run("/usr/sbin/nvpmodel", "-m", mode)
                (ROOT / "watts").unlink(missing_ok=True)
                if current_mode() != mode:
                    raise RuntimeError("Failed to restore power mode " + mode)


def terminate(*_):
    raise SystemExit


if __name__ == "__main__":
    import grp

    signal.signal(signal.SIGTERM, terminate)
    SOCK.unlink(missing_ok=True)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(SOCK))
        os.chown(SOCK, 0, grp.getgrnam("nvidia").gr_gid)
        SOCK.chmod(0o660)
        listener.listen(1)
        while True:
            with listener.accept()[0] as conn:
                try:
                    # Legacy clients wait for the MAXN greeting without sending a byte.
                    conn.settimeout(0.4)
                    try:
                        preset = conn.recv(1)
                    except socket.timeout:
                        preset = b"0"
                    if preset == b"0":
                        lease(conn)
                    elif preset in CPU_PRESETS:
                        lease(conn, CPU_PRESETS[preset])
                except Exception as exc:
                    print(f"Profile error: {exc}", flush=True)
                    traceback.print_exc()
