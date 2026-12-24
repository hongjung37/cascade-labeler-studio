from __future__ import annotations

import csv
import http.client
import json
import re
import threading
import unittest

from cascade_studio import review
from cascade_studio.config import PACKAGE_DIR
from cascade_studio.errors import StudioError
from cascade_studio.evaluate import (
    benchmark,
    calibrate_from_gold,
    calibration,
    draw_gold_sample,
    evaluate,
    fit_calibrator,
    macro_f1,
    risk_coverage,
    score,
    wilson,
)  # fmt: skip
from cascade_studio.exporters import _cell, export_csv, export_huggingface, export_jsonl
from cascade_studio.report import eval_fragment
from cascade_studio.synth import load_truth_as_gold
from cascade_studio.web.server import Studio, make_server
from tests.cascade_helpers import StudioCase, SyntheticCase, save_photo, tree_hashes


class MetricTests(unittest.TestCase):
    truth = list("aaaabbbccd")
    pred = list("aaabbbacce")

    def test_macro_f1_matches_sklearn_definition(self) -> None:
        by_hand = (2 * 3 / (4 + 4) + 2 * 2 / (3 + 3) + 2 * 2 / (2 + 2) + 0 + 0) / 5
        self.assertAlmostEqual(macro_f1(self.truth, self.pred), by_hand)
        try:
            from sklearn.metrics import confusion_matrix, f1_score
        except ImportError:
            return
        self.assertAlmostEqual(macro_f1(self.truth, self.pred),
                               f1_score(self.truth, self.pred, average="macro", zero_division=0))  # fmt: skip
        m = score(self.truth, self.pred, list("abcde"))
        self.assertEqual(m.confusion, confusion_matrix(self.truth, self.pred, labels=m.labels).tolist())

    def test_ece_known_value(self) -> None:
        result = calibration([0.95] * 10 + [0.55] * 10, [True] * 8 + [False] * 2 + [True] * 5 + [False] * 5)
        self.assertAlmostEqual(result["ece"], 0.5 * 0.15 + 0.5 * 0.05)
        self.assertEqual(calibration([1.0, 0.0], [True, False])["ece"], 0.0)

    def test_calibrator_reduces_overconfidence(self) -> None:
        conf, hit = [0.95] * 100 + [0.7] * 100, [True] * 75 + [False] * 25 + [True] * 50 + [False] * 50
        a, b = fit_calibrator(conf, hit)
        import math

        fixed = [1 / (1 + math.exp(-(a * math.log(c / (1 - c)) + b))) for c in conf]
        self.assertLess(calibration(fixed, hit)["ece"], calibration(conf, hit)["ece"] / 3)

    def test_intervals_and_coverage(self) -> None:
        low, high = wilson(10, 10)
        self.assertLess(low, 0.75)
        self.assertEqual(round(high, 6), 1.0)
        curve = risk_coverage([0.9, 0.9, 0.5], [True, False, False])
        self.assertEqual([round(p["coverage"], 2) for p in curve], [0.67, 1.0])
        with self.assertRaises(StudioError):
            score([], [], [])


class StudioFlowTests(SyntheticCase):
    def setUp(self) -> None:
        super().setUp()
        self.engine = self.label_all()

    def first(self, mode="review"):
        items = review.queue(self.store, mode)
        self.assertTrue(items, mode)
        return items

    def test_queue_is_sorted_and_only_representatives(self) -> None:
        items = self.first()
        scores = [i["decision"]["priority"] for i in items]
        self.assertEqual(scores, sorted(scores, reverse=True))
        reps = {r[0] for r in self.store.rows("SELECT id FROM photos WHERE is_rep=1")}
        self.assertTrue({i["id"] for i in items} <= reps)

    def test_confirm_then_undo_restores_whole_cluster(self) -> None:
        photo = self.store.one("""SELECT p.id, count(*) n FROM photos p JOIN photos m ON m.cluster_id=p.id
                                  WHERE p.is_rep=1 GROUP BY p.id ORDER BY n DESC LIMIT 1""")
        before = [tuple(r) for r in self.store.rows("SELECT * FROM decisions ORDER BY photo_id")]
        review.confirm(self.store, self.taxonomy, photo["id"], "음식", "음식", "A")
        self.assertEqual(self.store.scalar("SELECT count(*) FROM decisions WHERE source LIKE 'human%'"), photo["n"])
        self.engine.resolve()
        self.assertEqual(self.store.scalar("SELECT folder FROM decisions WHERE photo_id=?", (photo["id"],)), "음식",
                         "모델 결과를 다시 계산해도 사람의 결정은 남아야 한다")  # fmt: skip
        self.assertEqual(review.undo_last(self.store)["photo_id"], photo["id"])
        after = [tuple(r) for r in self.store.rows("SELECT * FROM decisions ORDER BY photo_id")]
        self.assertEqual([r[:12] for r in after], [r[:12] for r in before])
        self.assertIsNone(review.undo_last(self.store))

    def test_invalid_choice_is_rejected(self) -> None:
        item = self.first()[0]
        for bad in (("자동차", "음식", "A"), ("음식", "피규어/실내", "A"), ("음식", "음식", "S"), ("음식", None, "A")):
            with self.assertRaises(StudioError):
                review.confirm(self.store, self.taxonomy, item["id"], *bad)

    def test_gold_mode_hides_model_opinion_and_keeps_decisions(self) -> None:
        draw_gold_sample(self.store, 10)
        item = self.first("gold")[0]
        self.assertEqual((item["decision"], item["opinions"]), (None, []))
        before = self.store.one("SELECT * FROM decisions WHERE photo_id=?", (item["id"],))
        review.confirm(self.store, self.taxonomy, item["id"], "음식", "음식", "B", mode="gold")
        after = self.store.one("SELECT * FROM decisions WHERE photo_id=?", (item["id"],))
        self.assertEqual(tuple(before), tuple(after))
        self.assertEqual(review.counts(self.store)["gold_done"], 1)
        review.undo_last(self.store)
        self.assertEqual(review.counts(self.store)["gold_done"], 0)

    def test_evaluation_ignores_human_answers(self) -> None:
        load_truth_as_gold(self.store, self.ws, 30)
        before = evaluate(self.store, self.config, self.taxonomy)
        for item in self.first():
            review.confirm(self.store, self.taxonomy, item["id"], "기타", "미분류", "C")
        after = evaluate(self.store, self.config, self.taxonomy)
        self.assertEqual(before["macro_f1"], after["macro_f1"])
        self.assertTrue(before["is_mock"])
        self.assertIn("목 모델", eval_fragment(before))

    def test_benchmark_compares_three_policies(self) -> None:
        load_truth_as_gold(self.store, self.ws, 30)
        result = benchmark(self.engine)
        self.assertEqual([p["key"] for p in result["policies"]], ["s1a", "cascade", "flagship"])
        cost = {p["key"]: p["cost_per_photo"] for p in result["policies"]}
        self.assertLess(cost["s1a"], cost["cascade"])
        with self.assertRaises(StudioError):
            calibrate_from_gold(self.store, self.config, minimum=500)

    def test_exports(self) -> None:
        with export_csv(self.store, self.ws).open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        lines = export_jsonl(self.store, self.ws).read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), len(lines))
        self.assertEqual(rows[0]["path"], json.loads(lines[0])["path"])
        self.assertEqual(_cell("=HYPERLINK(1)"), "'=HYPERLINK(1)")

        out = export_huggingface(self.store, self.ws, self.taxonomy)
        seen: dict[str, str] = {}
        for split in ("train", "test"):
            meta = out / split / "metadata.jsonl"
            if not meta.exists():
                continue
            for line in meta.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.assertTrue((out / split / row["file_name"]).is_file())
                self.assertNotIn("path", row)
                sha = row["file_name"][:20]
                cluster = self.store.scalar("SELECT cluster_id FROM photos WHERE sha256 LIKE ?", (sha + "%",))
                self.assertEqual(seen.setdefault(cluster, split), split, "같은 묶음이 두 분할에 갈렸다")


class WebTests(SyntheticCase):
    def setUp(self) -> None:
        super().setUp()
        self.engine = self.label_all()
        self.start(allow=False)

    def start(self, *, allow: bool) -> None:
        self.studio = Studio(self.ws, self.store, self.config, self.taxonomy, self.engine, allow_execute=allow)
        self.server = make_server(self.studio, 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def call(self, method: str, path: str, body=None, *, host: str | None = None, token: str | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=20)
        headers = {"X-Studio-Token": self.studio.token if token is None else token}
        if host:
            headers["Host"] = host
        conn.request(method, path, json.dumps(body) if body is not None else None, headers)
        response = conn.getresponse()
        data = response.read()
        conn.close()
        is_json = "json" in (response.getheader("Content-Type") or "")
        return response.status, json.loads(data) if is_json else data

    def test_pages_and_images(self) -> None:
        for path in ("/", "/studio.css", "/studio.js", "/api/state", "/api/queue", "/api/plan", "/api/simulate?photos=10"):
            self.assertEqual(self.call("GET", path)[0], 200, path)
        photo = self.store.scalar("SELECT id FROM photos WHERE status='ok'")
        self.assertEqual(self.call("GET", f"/thumb/{photo}?s=s")[1][:2], b"\xff\xd8")
        self.assertEqual(self.call("GET", f"/original/{photo}")[0], 200)
        for path in ("/thumb/999999", "/thumb/../../x", "/api/simulate?photos=0", "/api/simulate?stage1=nope", "/api/eval"):
            status, data = self.call("GET", path)
            self.assertEqual(status, 400, path)
            self.assertTrue(data["error"])
        self.assertEqual(self.call("GET", "/../store.py")[0], 404)

    def test_foreign_host_and_missing_token_are_refused(self) -> None:
        self.assertEqual(self.call("GET", "/api/state", host="evil.example")[0], 403)
        self.assertEqual(self.call("POST", "/api/undo", {}, token="wrong")[0], 403)
        self.assertEqual(self.call("POST", "/api/undo", {}, token="")[0], 403)

    def test_review_over_http(self) -> None:
        item = self.call("GET", "/api/queue")[1]["items"][0]
        left = self.studio.state()["counts"]["review"]
        body = {"photo_id": item["id"], "category": "음식", "folder": "음식", "grade": "B", "mode": "review"}
        status, data = self.call("POST", "/api/review", body)
        self.assertEqual((status, data["counts"]["review"]), (200, left - 1))
        self.assertEqual(self.call("POST", "/api/undo", {})[1]["counts"]["review"], left)
        self.assertEqual(self.call("POST", "/api/review", body | {"grade": "X"})[0], 400)
        self.assertEqual(self.call("POST", "/api/review", {"photo_id": "1 OR 1"})[0], 400)

    def test_execution_is_off_by_default(self) -> None:
        before = tree_hashes(self.root)
        digest = self.call("GET", "/api/plan")[1]["digest"]
        self.assertEqual(self.call("POST", "/api/execute", {"approval": digest})[0], 400)
        self.assertEqual(self.call("POST", "/api/rollback", {"manifest": "x"})[0], 400)
        self.assertEqual(tree_hashes(self.root), before)

    def test_execute_and_rollback_when_allowed(self) -> None:
        self.start(allow=True)
        before = tree_hashes(self.root)
        self.assertEqual(self.call("POST", "/api/execute", {"approval": "nope"})[0], 400)
        digest = self.call("GET", "/api/plan")[1]["digest"]
        status, report = self.call("POST", "/api/execute", {"approval": digest})
        self.assertEqual((status, report["failed"]), (200, []))
        self.assertNotEqual(tree_hashes(self.root), before)
        self.call("POST", "/api/rollback", {"manifest": report["manifest"]})
        self.assertEqual(tree_hashes(self.root), before)

    def test_options_accept_only_known_values(self) -> None:
        self.assertEqual(self.call("POST", "/api/options", {"budget_usd": 9999})[0], 200)
        self.assertEqual(self.studio.config.budget_usd, 5.0)
        self.assertEqual(self.call("POST", "/api/options", {"date_subfolder": "../x"})[0], 400)


class FrontendTests(unittest.TestCase):
    def test_ids_used_by_script_exist(self) -> None:
        static = PACKAGE_DIR / "web" / "static"
        html, js = ((static / n).read_text(encoding="utf-8") for n in ("index.html", "studio.js"))
        ids = set(re.findall(r'\bid="([^"]+)"', html))
        used = set(re.findall(r'\$\("([^"]+)"\)', js))
        self.assertEqual(used - ids, set())
        self.assertNotRegex(html + js, r"https?://(?!127)")


class EmptyLibraryTests(StudioCase):
    def test_messages_before_labelling(self) -> None:
        save_photo(self.root / "a.jpg")
        self.scan()
        with self.assertRaises(StudioError):
            evaluate(self.store, self.config, self.taxonomy)
        with self.assertRaises(StudioError):
            export_huggingface(self.store, self.ws, self.taxonomy)
        self.assertEqual(review.queue(self.store), [])


if __name__ == "__main__":
    unittest.main()
