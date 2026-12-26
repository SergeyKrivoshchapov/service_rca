from tempfile import TemporaryDirectory
from pathlib import Path
import unittest, json
from unittest.mock import patch
import run, stream, memory


class Memory(unittest.TestCase):
    def test_limit(self):
        self.assertEqual(memory.mib("1Gi"), 1024)
        self.assertEqual(memory.recommend("checkout", 32, 30, True), 256)
        self.assertEqual(memory.recommend("shipping", 20, 10, False), 96)
        self.assertIsNone(memory.recommend("ad", 768, 330, False))
        self.assertEqual(memory.recommend("cart", 160, 135, False), 224)
        self.assertIsNone(memory.recommend("agent", None, 140, False))

    def test_history(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            stream.init(folder)
            stream.write(
                folder,
                "pods",
                1,
                2,
                [dict(resources={"cart-123-123": dict(memory_current=120 * memory.M)})],
            )
            self.assertEqual(memory.peaks([folder / "data.sqlite"]), {"cart": 120})

    def test_detect(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            a = dict(uid="id", ip="ip", restarts=3)
            b = dict(a, restarts=4, last=["OOMKilled"])
            with self.assertRaises(stream.AppOOM):
                stream.detect_restart("cart-a-b", a, b, p, None)
            self.assertEqual(len(list(p.glob("restart*"))), 1)
            for name, new in [
                ("jaeger-a-b", b),
                ("cart-a-b", dict(b, uid="new")),
                ("cart-a-b", dict(b, last=["Error"])),
            ]:
                try:
                    stream.detect_restart(name, a, new, p, None)
                except RuntimeError as err:
                    self.assertNotIsInstance(err, stream.AppOOM)
                else:
                    self.fail("missed restart")

    def test_retry_oom(self):
        with (
            patch.object(run.sys, "argv", ["run.py", "collect"]),
            patch.object(
                run, "run", side_effect=[stream.AppOOM("app"), stream.AppOOM("app")]
            ) as fn,
            patch.object(run.time, "sleep"),
            patch.object(run.signal, "signal"),
            patch.object(run.sys, "stdout"),
            patch.object(run.runtime, "lock"),
            patch.object(memory, "spare", return_value=4200),
            patch.object(run.monitor, "guard"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Повторный"):
                run.main()
            self.assertEqual(fn.call_count, 2)

    def test_change(self):
        before = dict(limits=dict(memory="32Mi", cpu="200m"))
        after = dict(
            limits=dict(memory="256Mi", cpu="200m"), requests=dict(memory="32Mi")
        )
        item = dict(
            uid="x",
            container="checkout",
            old="32Mi",
            new="256Mi",
            before=before,
            after=after,
        )
        for undo, current, goal in [(False, before, after), (True, after, before)]:
            obj = dict(
                metadata=dict(uid="x"),
                spec=dict(
                    template=dict(
                        spec=dict(containers=[dict(name="checkout", resources=current)])
                    )
                ),
            )
            with patch.object(
                memory, "command", side_effect=[json.dumps(obj), b""]
            ) as cmd:
                memory.change("checkout", item, undo, True)
                args = cmd.call_args.args
                self.assertIn("--dry-run=server", args)
                patch_data = json.loads(args[args.index("-p") + 1])
                self.assertEqual(patch_data[-1]["value"], goal)
                self.assertEqual(patch_data[-2]["value"], current)

    def test_whole_plan(self):
        names = list(memory.SERVICES)
        ds = {}
        pods = {}
        live = {}
        for s in names:
            limit = "32Mi" if s == "checkout" else "256Mi"
            c = {"name": s, "resources": {"limits": {"memory": limit}}}
            ds[s] = dict(
                metadata=dict(uid="id" + s),
                spec=dict(template=dict(spec=dict(containers=[c]))),
            )
            name = s + "-abc-def"
            pods[name] = dict(
                last=["OOMKilled"] if s == "checkout" else [],
                resource_profile={s: {"requests": {"memory": limit}}},
            )
            live[name] = {"memory_current": memory.M * 20}
        with (
            patch.object(memory, "roster", return_value=ds),
            patch.object(memory.monitor, "pods", return_value=pods),
            patch.object(memory.runtime, "ready"),
            patch.object(memory.monitor, "resources", return_value=live),
            patch.object(memory.cgroups, "Counters"),
            patch.object(memory.time, "sleep"),
            patch.object(memory, "peaks", return_value={}),
            patch.object(memory, "spare", return_value=4000),
            patch("builtins.print"),
        ):
            plan = memory.observe("uid")
            self.assertEqual(len(plan["items"]), 18)
            changed = [k for k, v in plan["items"].items() if v["old"] != v["new"]]
            self.assertEqual(changed, ["checkout"])
            self.assertEqual(
                plan["items"]["checkout"]["after"]["requests"]["memory"], "32Mi"
            )
            with (
                patch.object(memory, "spare", return_value=1700),
                patch.object(memory, "command") as cmd,
            ):
                with self.assertRaises(RuntimeError):
                    memory.apply(plan)
                cmd.assert_not_called()
