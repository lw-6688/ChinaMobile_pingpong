"""MAXN admission and cleanup without changing the host's power settings."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "service"))

import power
import sessions
from server import load_config

class PowerTests(unittest.TestCase):
    def test_async_cpu_policy_and_timeout(self):
        from unittest.mock import Mock
        node = Mock()
        node.read_text.side_effect = ["1984000", "1804800"]
        power.wait_cpu(node, 1804800)
        node.read_text.side_effect = None
        node.read_text.return_value = "1984000"
        with patch.object(power.time, "monotonic", side_effect=[0, 2.1]):
            with self.assertRaises(RuntimeError):
                power.wait_cpu(node, 1804800)

    def test_cpu_presets_apply_to_both_clusters_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "devices/system/cpu/cpufreq" / p for p in ("policy0", "policy4")]
            for folder in paths:
                folder.mkdir(parents=True)
                (folder / "scaling_available_frequencies").write_text("1497600 1804800 1984000")
            with self.assertRaises(ValueError):
                power.set_cpu_limit(42, root)
            with self.assertRaises(RuntimeError):
                power.set_cpu_limit(1651200, root)
            power.set_cpu_limit(1804800, root)
            for folder in paths:
                for field in ("scaling_min_freq", "scaling_max_freq"):
                    self.assertEqual(int((folder / field).read_text()), 1804800)

    def test_missing_helper_never_starts_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = load_config()
            cfg["session_root"] = directory
            feed = sessions.EventFeed()
            manager = sessions.SessionManager(cfg, feed)
            self.addCleanup(feed.close)
            self.addCleanup(manager.close)
            with patch.object(sessions, "POWER_SOCKET", Path(directory) / "missing"), \
                    patch("sessions.subprocess.Popen") as popen:
                ok, message = manager.start(1)
                self.assertFalse(ok)
                self.assertIn("eagle-power", message)
                self.assertIsNone(manager.ends_at)
                self.assertIsNone(manager.token)
                self.assertEqual(manager.state, "idle")
                popen.assert_not_called()

    def test_maxn_requires_both_cpu_clusters_and_gpu(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(power, "current_mode", return_value="0") as mode:
            sysfs = Path(directory)
            gpu = sysfs / "class/devfreq/17000000.ga10b"
            gpu.mkdir(parents=True)
            (gpu / "available_frequencies").write_text("306000000 408000000 918000000")
            (gpu / "min_freq").write_text("918000000")
            for policy in ("policy0", "policy4"):
                cpu = sysfs / "devices/system/cpu/cpufreq" / policy
                cpu.mkdir(parents=True)
                (cpu / "cpuinfo_max_freq").write_text("1984000")
                (cpu / "scaling_min_freq").write_text("1984000")
            power.verify_maxn(sysfs)
            (cpu / "scaling_min_freq").write_text("729600")
            with self.assertRaisesRegex(RuntimeError, "CPU"):
                power.verify_maxn(sysfs)
            (gpu / "min_freq").write_text("408000000")
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                power.verify_maxn(sysfs)
            mode.return_value = "3"
            with self.assertRaisesRegex(RuntimeError, "MAXN"):
                power.verify_maxn(sysfs)

    def test_failed_verification_restores_previous_profile(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(power, "ROOT", Path(directory)), \
                patch.object(power, "CLOCKS", Path(directory) / "clocks"), \
                patch.object(power, "current_mode", return_value="3"), \
                patch.object(power, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "MAXN"):
                power.lease(None)
            commands = [call.args for call in run.call_args_list]
            self.assertEqual(commands[0], ("/usr/sbin/nvpmodel", "-m", "0"))
            self.assertEqual(commands[-2][1], "--restore")
            self.assertEqual(commands[-1], ("/usr/sbin/nvpmodel", "-m", "3"))
