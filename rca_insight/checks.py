"""Offline checks. Kubernetes commands are replaced by test doubles."""

import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace
import live, app
from live import cluster, SERVICES, DELAYS, app_logs


class Test(unittest.TestCase):
    def setUp(self):
        mem = patch("memory.spare", return_value=4096)
        mem.start()
        self.addCleanup(mem.stop)
        self.pods = {
            s
            + "-a-b": dict(
                uid=s, containers=[s], node="local", namespace="otel-demo", restarts=0
            )
            for s in (
                *SERVICES,
                "kafka",
                "load-generator",
                "valkey-cart",
                "astronomy-db",
                "jaeger",
            )
        }
        self.st = SimpleNamespace(roster=app_logs.roster(self.pods))
        self.session = live.Session()
        self.session.owner = "sandbox"

    def test_controls(self):
        with patch.object(live.monitor, "pods", return_value=self.pods), patch.object(
            live, "command", return_value='{"items":[]}'
        ), patch.object(cluster, "create") as create, patch.object(
            cluster, "injected", return_value=True
        ), patch.object(
            cluster, "remove"
        ) as remove:
            for s in SERVICES:
                for v in (*DELAYS, "partition"):
                    self.session.on(s, v, self.st)
                    doc = create.call_args.args[0]
                    spec = doc["spec"]
                    self.assertEqual(doc["metadata"]["namespace"], "otel-demo")
                    self.assertEqual(
                        spec["selector"]["pods"], {"otel-demo": [s + "-a-b"]}
                    )
                    peers = spec["target"]["selector"]["pods"]["otel-demo"]
                    self.assertNotIn(s + "-a-b", peers)
                    self.assertNotIn("jaeger-a-b", peers)
                    self.assertIn("rca-load", peers)
                    self.assertEqual(spec["duration"], "600s")
                    if v == "partition":
                        self.assertEqual(
                            (spec["direction"], spec["action"]), ("both", "partition")
                        )
                    else:
                        self.assertEqual(
                            (spec["direction"], spec["delay"]["latency"]), ("to", v)
                        )
                    self.session.off()
                    remove.assert_called_with(cluster.CHAOS, cluster.NAME, "sandbox")
            self.assertEqual(create.call_count, 72)
            self.assertEqual(remove.call_count, 72)

    def test_owned(self):
        with patch.object(
            cluster,
            "get",
            return_value={"metadata": {"annotations": {cluster.TAG: "different"}}},
        ), patch.object(cluster, "command") as cmd:
            with self.assertRaises(RuntimeError):
                self.session.off()
            cmd.assert_not_called()

    def test_failed_apply(self):
        with patch.object(live.monitor, "pods", return_value=self.pods), patch.object(
            live, "command", return_value='{"items":[]}'
        ), patch.object(cluster, "apply", side_effect=RuntimeError()), patch.object(
            cluster, "remove"
        ) as remove:
            with self.assertRaises(RuntimeError):
                self.session.on("cart", "50ms", self.st)
            remove.assert_called_once()

    def test_forbidden(self):
        with patch.object(live.monitor, "pods") as pods:
            for s, v in [("jaeger", "50ms"), ("cart", "1ms")]:
                with self.assertRaises(ValueError):
                    self.session.on(s, v, self.st)
            pods.assert_not_called()

    def test_busy(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            Path, "home", return_value=Path(tmp)
        ), patch.object(live.runtime, "boot") as boot:
            with live.runtime.lock(), patch.object(live.traceback, "print_exc"):
                self.session.work()
            boot.assert_not_called()
            self.assertEqual(self.session.out.get()[0], "error")

    def test_ui(self):
        ui = app.UI.__new__(app.UI)
        ui.mode = Mock()
        ui.rows = {k: (Mock(), Mock()) for k in app.NAMES}
        ui.before = {}
        ui.target = "cart"
        ui.data = {}
        for profile in ["red", "extended"]:
            ui.mode.get.return_value = profile
            for i, key in enumerate(app.NAMES):
                tag = key + ("/" + profile if i < 6 else "/events" if i == 6 else "")
                ui.data[tag] = [
                    dict(rank=k + 1, score=18 - k, top_weight=int(k == 0), service=s)
                    for k, s in enumerate(SERVICES)
                ]
            ui.refresh()
            for box, pos in ui.rows.values():
                self.assertEqual(len(box.configure.call_args.kwargs["values"]), 18)
                box.set.assert_called_with("frontend")
                self.assertEqual(pos.config.call_args.kwargs["text"], "— → 3")


if __name__ == "__main__":
    unittest.main()
