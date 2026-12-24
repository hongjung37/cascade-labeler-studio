from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cascade_studio.adapters import LabelRequest, codec_for
from cascade_studio.adapters.live import LiveTransport, read_jsonl
from cascade_studio.adapters.mock import MockTransport
from cascade_studio.cascade import decide, escalation_reasons
from cascade_studio.config import StageModel, StudioConfig
from cascade_studio.cost import SimInput, image_tokens, simulate, token_cost, unit_price
from cascade_studio.errors import BudgetExceeded, ParseError, StudioError
from cascade_studio.schema import Label, Taxonomy, check_folder_path, label_json_schema, load_taxonomy, parse_label
from tests.cascade_helpers import StudioCase, SyntheticCase, save_photo

TAX = load_taxonomy()
GOOD = {"category": "피규어", "subjects": ["피규어"], "grade": "A", "folder": "피규어/실내", "confidence": 0.9, "reason": "좋음"}


def label(category="피규어", folder="피규어/실내", grade="A", confidence=0.9) -> Label:
    return Label(category, folder, grade, (), confidence, "")


class ParserTests(unittest.TestCase):
    def test_accepts_noise_without_guessing(self) -> None:
        for text in (json.dumps(GOOD), "```json\n" + json.dumps(GOOD) + "\n```", "결과: " + json.dumps(GOOD)):
            self.assertEqual(parse_label(text, TAX).folder, "피규어/실내")
        self.assertAlmostEqual(parse_label(json.dumps(GOOD | {"confidence": 87}), TAX).confidence, 0.87)
        fixed = parse_label(json.dumps(GOOD | {"folder": "음식"}), TAX)
        self.assertEqual((fixed.folder, fixed.warnings), ("피규어/실내", ("folder_mismatch",)))

    def test_rejects_bad_answers(self) -> None:
        bad = [json.dumps(GOOD)[:40], "[]", "{}", json.dumps(GOOD | {"category": "자동차"}),
               json.dumps(GOOD | {"confidence": "높음"}), json.dumps(GOOD | {"confidence": True}),
               json.dumps(GOOD | {"grade": "S"})]  # fmt: skip
        for text in bad:
            with self.assertRaises(ParseError, msg=text):
                parse_label(text, TAX)

    def test_unsafe_folder_names(self) -> None:
        for path in ("../밖", "a//b", "/절대", "CON", "a/끝.", "a:b", " 공백", "a\\b"):
            with self.assertRaises(ValueError, msg=path):
                check_folder_path(path)
        data = TAX.model_dump()
        data["folders"][0]["path"] = "../../etc"
        with self.assertRaises(ValueError):
            Taxonomy.model_validate(data)


class CodecTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.image = Path(folder.name) / "비밀 이름.jpg"
        save_photo(self.image)
        self.request = LabelRequest("s1a-1-abc-0", self.image, {"sharpness": "sharp"})

    def test_openai_request_shape(self) -> None:
        line = codec_for("openai").encode(self.request, StageModel(model="gpt-6-luna"), "sys", label_json_schema(TAX))
        self.assertEqual((line["method"], line["url"], line["custom_id"]), ("POST", "/v1/responses", "s1a-1-abc-0"))
        self.assertTrue(line["body"]["text"]["format"]["strict"])
        self.assertFalse(line["body"]["store"])
        self.assertNotIn("비밀", json.dumps(line, ensure_ascii=False))

    def test_gemini_request_shape(self) -> None:
        stage = StageModel(model="gemini-3.5-flash-lite", effort="minimal", resolution="medium")
        line = codec_for("gemini").encode(self.request, stage, "sys", label_json_schema(TAX))
        config = line["request"]["generationConfig"]
        self.assertEqual(config["mediaResolution"], "MEDIA_RESOLUTION_MEDIUM")
        self.assertEqual(config["thinkingConfig"], {"thinkingLevel": "MINIMAL"})
        self.assertEqual(set(line), {"key", "request"})

    def test_strict_schema_requires_every_field(self) -> None:
        schema = label_json_schema(TAX)
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        self.assertIs(schema["additionalProperties"], False)

    def test_openai_decode_failures_keep_tokens(self) -> None:
        codec = codec_for("openai")

        def line(**body):
            return {"custom_id": "x", "error": None, "response": {"status_code": 200, "body": {
                "status": "completed", "usage": {"input_tokens": 10, "output_tokens": 5}, "output": []} | body}}  # fmt: skip

        cut = codec.decode(line(status="incomplete", incomplete_details={"reason": "max_output_tokens"}))
        self.assertIn("max_output_tokens", cut.error)
        self.assertEqual((cut.input_tokens, cut.output_tokens), (10, 5))
        refused = codec.decode(line(output=[{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]))
        self.assertIn("거절", refused.error)
        self.assertIsNotNone(codec.decode(line()).error)
        expired = codec.decode({"custom_id": "x", "response": None, "error": {"code": "batch_expired", "message": ""}})
        self.assertIn("batch_expired", expired.error)

    def test_gemini_decode_counts_thinking_tokens(self) -> None:
        answer = codec_for("gemini").decode({"key": "k", "response": {
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "생각", "thought": True}, {"text": "{}"}]}}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2, "thoughtsTokenCount": 30}}})  # fmt: skip
        self.assertEqual((answer.text, answer.output_tokens), ("{}", 32))
        blocked = codec_for("gemini").decode({"key": "k", "response": {"promptFeedback": {"blockReason": "SAFETY"}}})
        self.assertIn("SAFETY", blocked.error)

    def test_missing_provider(self) -> None:
        with self.assertRaises(StudioError):
            codec_for("anthropic")


class CostTests(unittest.TestCase):
    def test_documented_image_token_examples(self) -> None:
        self.assertEqual(image_tokens("gpt-6.3-astra", 1024, 1024), 1229)
        self.assertEqual(image_tokens("claude-opus-5-6", 1000, 1000), 1296)
        self.assertEqual(image_tokens("claude-opus-5-6", 1920, 1080), 2691)
        self.assertEqual(image_tokens("claude-opus-5-6", 3840, 2160), 4784)
        self.assertEqual(image_tokens("gemini-3.8-flash", 99, 99, "medium"), 560)
        self.assertAlmostEqual(token_cost("claude-opus-5-6", 1296, 0, batch=False) * 1000, 5.184)

    def test_scheduled_price_change(self) -> None:
        from datetime import date

        self.assertEqual(unit_price("gemini-3.8-flash", batch=True, on=date(2026, 12, 31)), (0.375, 1.875))
        self.assertEqual(unit_price("gemini-3.8-flash", batch=True, on=date(2027, 1, 1)), (0.75, 3.75))

    def test_batch_is_half_everywhere(self) -> None:
        from cascade_studio.cost import price_book

        for name, info in price_book()["models"].items():
            for row in info["prices"]:
                self.assertAlmostEqual(row["batch_input"] * 2, row["input"], msg=name)
                self.assertAlmostEqual(row["batch_output"] * 2, row["output"], msg=name)

    def test_simulation_adds_up_and_validates(self) -> None:
        config = StudioConfig()
        result = simulate(SimInput(photos=1000, dedupe_rate=0.2, escalation_rate=0.5, on="2026-12-24"), config, TAX)
        self.assertEqual([s["requests"] for s in result["stages"]], [800, 800, 400])
        self.assertAlmostEqual(result["total"], sum(s["cost"] for s in result["stages"]))
        worst = simulate(SimInput(dedupe_rate=0, escalation_rate=1.0), config, TAX)
        self.assertLess(worst["baselines"][0]["saving"], 0, "모두 재심사하면 Cascade가 더 비싸다고 말해야 한다")
        for bad in (SimInput(photos=0), SimInput(dedupe_rate=1.2), SimInput(on="내일")):
            with self.assertRaises(StudioError):
                simulate(bad, config, TAX)


class DecisionTests(unittest.TestCase):
    config = StudioConfig()

    def test_agreement_is_automatic(self) -> None:
        d = decide(label(), label(confidence=0.8), None, self.config)
        self.assertEqual((d.needs_review, d.source, d.confidence), (False, "auto_s1", 0.8))

    def test_reasons_to_escalate(self) -> None:
        self.assertIn("카테고리 불일치", escalation_reasons(label(), label("음식", "음식"), self.config))
        self.assertIn("폴더 불일치", escalation_reasons(label(), label(folder="피규어/야외"), self.config))
        self.assertIn("낮은 신뢰도", escalation_reasons(label(confidence=0.5), label(), self.config))
        self.assertIn("A컷·C컷 의견 충돌", escalation_reasons(label(), label(grade="C"), self.config))
        self.assertEqual(escalation_reasons(None, None, self.config), ["1차 응답 실패"])

    def test_stage2_settles_or_hands_over(self) -> None:
        first, second = label(), label("코스프레", "코스프레/행사")
        self.assertFalse(decide(first, second, label(), self.config).needs_review)
        self.assertTrue(decide(first, second, label("인물", "인물/일상"), self.config).needs_review)
        self.assertTrue(decide(first, second, label(confidence=0.4), self.config).needs_review)
        self.assertTrue(decide(first, second, None, self.config).needs_review)
        self.assertTrue(decide(None, None, None, self.config).needs_review)

    def test_blurry_photo_cannot_be_an_a_cut(self) -> None:
        self.assertEqual(decide(label(), label(), None, self.config, blur="blurred").grade, "C")
        self.assertEqual(decide(label(), label(), None, self.config, blur="soft").grade, "B")
        self.assertEqual(decide(label(grade="C"), label(grade="C"), None, self.config, blur="soft").grade, "C")

    def test_two_against_one_is_shown_to_the_reviewer(self) -> None:
        d = decide(label(), label(folder="피규어/야외", confidence=0.7), label("풍경", "여행·풍경"), self.config)
        self.assertEqual((d.category, d.needs_review), ("풍경", True))
        self.assertIn("1차 의견 둘은 피규어", d.reasons)

    def test_disagreement_ranks_above_mild_doubt(self) -> None:
        clash = decide(label(), label("음식", "음식"), label("동물", "동물"), self.config)
        doubt = decide(label(confidence=0.7), label(confidence=0.7), None, self.config)
        self.assertGreater(clash.priority, doubt.priority)


class PipelineTests(SyntheticCase):
    def test_end_to_end_with_faults_leaves_nothing_behind(self) -> None:
        engine = self.label_all(fault_rate=0.25)
        ok = self.store.scalar("SELECT count(*) FROM photos WHERE status='ok'")
        self.assertEqual(self.store.scalar("SELECT count(*) FROM decisions"), ok)
        gave_up = self.store.rows("""SELECT d.needs_review FROM decisions d JOIN photos p ON p.id=d.photo_id
            WHERE p.is_rep=1 AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.photo_id=p.id)""")
        self.assertTrue(all(r["needs_review"] for r in gave_up))
        self.assertAlmostEqual(engine.spent(), sum(r[0] for r in self.store.rows("SELECT cost_usd FROM spend")))

    def test_second_run_sends_nothing(self) -> None:
        engine = self.label_all()
        jobs = self.store.scalar("SELECT count(*) FROM jobs")
        engine.run()
        self.assertEqual(self.store.scalar("SELECT count(*) FROM jobs"), jobs)

    def test_only_escalated_representatives_reach_stage2(self) -> None:
        engine = self.label_all()
        sent = {r[0] for r in self.store.rows("SELECT photo_id FROM labels WHERE stage='s2'")}
        self.assertEqual(sent, set(engine.escalation_ids()))
        reps = {r[0] for r in self.store.rows("SELECT id FROM photos WHERE is_rep=1 AND status='ok'")}
        self.assertTrue(sent < reps)

    def test_escalation_cap_sends_the_rest_to_people(self) -> None:
        self.config.max_escalation = 0.05
        self.label_all()
        left = self.store.scalar("SELECT count(*) FROM decisions WHERE reasons LIKE '%재심사를 받지 못함%'")
        self.assertGreater(left, 0)

    def test_budget_stops_before_sending(self) -> None:
        self.config.budget_usd = 0.0001
        with self.assertRaises(BudgetExceeded):
            self.label_all()
        self.assertEqual(self.store.scalar("SELECT count(*) FROM jobs"), 0)

    def test_batches_split_by_size(self) -> None:
        from cascade_studio.adapters.codecs import _CODECS, OpenAICodec

        class Tiny(OpenAICodec):
            max_file_bytes = 400_000

        original = _CODECS["openai"]
        _CODECS["openai"] = Tiny()
        self.addCleanup(_CODECS.__setitem__, "openai", original)
        self.label_all()
        files = list(self.ws.batches.glob("s1a_*.jsonl"))
        requests = [f for f in files if not f.name.endswith(".out.jsonl")]
        self.assertGreater(len(requests), 1)
        self.assertTrue(all(f.stat().st_size <= 400_000 for f in requests))


class PaidLabelTests(StudioCase):
    """이미 산 라벨을 잃어 다시 과금되는 일이 없는지."""

    def setUp(self) -> None:
        super().setUp()
        self.noon = datetime(2025, 5, 1, 12)
        for n in range(4):
            save_photo(self.root / f"{n}.jpg", seed=n + 3, taken=self.noon + timedelta(hours=n))
        self.scan()

    def test_moving_photos_in_explorer_keeps_labels(self) -> None:
        engine = self.engine()
        engine.run()
        (self.root / "x").mkdir()
        for n in range(4):
            (self.root / f"{n}.jpg").rename(self.root / "x" / f"새이름{n}.jpg")
        self.assertEqual(self.scan().relocated, 4)
        self.assertEqual(engine.pending_ids("s1a"), [])
        self.assertEqual(self.store.scalar("SELECT count(*) FROM decisions"), 4)

    def test_new_sharper_burst_shot_does_not_trigger_relabel(self) -> None:
        save_photo(self.root / "0.jpg", seed=3, defect="soft", taken=self.noon)
        self.scan()
        engine = self.engine()
        engine.run()
        save_photo(self.root / "0b.jpg", seed=3, jitter=2, taken=self.noon + timedelta(seconds=1))
        self.scan()
        self.assertEqual(self.photo("0b.jpg")["cluster_id"], self.photo("0.jpg")["id"])
        self.assertEqual(engine.pending_ids("s1a"), [])

    def test_unreadable_moment_does_not_trigger_relabel(self) -> None:
        """대표 사진을 잠깐 못 읽었다고 묶음의 다른 컷을 다시 사면 안 된다."""
        for shot in (1, 2):
            save_photo(self.root / f"0_{shot}.jpg", seed=3, jitter=shot, taken=self.noon + timedelta(seconds=shot))
        self.scan()
        engine = self.engine()
        engine.run()
        before = [tuple(r) for r in self.store.rows("SELECT id, cluster_id, is_rep, status FROM photos ORDER BY id")]
        rep = self.store.one("SELECT rel_path FROM photos WHERE is_rep=1 AND rel_path LIKE '0%'")["rel_path"]
        real_stat, real_open = Path.stat, Path.open

        def blocked(real):
            def call(path, *args, **kwargs):
                if path.name == rep:
                    raise PermissionError(13, "접근 거부")
                return real(path, *args, **kwargs)
            return call

        with mock.patch.object(Path, "stat", blocked(real_stat)), mock.patch.object(Path, "open", blocked(real_open)):
            self.assertEqual(self.scan().failed, 1)
        engine.resolve()
        after = [tuple(r) for r in self.store.rows("SELECT id, cluster_id, is_rep, status FROM photos ORDER BY id")]
        self.assertEqual(after, before)
        self.assertEqual(engine.pending_ids("s1a"), [])
        self.assertEqual(self.store.scalar("SELECT count(*) FROM decisions"), 6)

    def test_interrupted_scan_blocks_sending(self) -> None:
        self.store.set_meta("scan_state", "running")
        with self.assertRaises(StudioError):
            self.engine().prepare("s1a")

    def test_consent_shows_every_stage(self) -> None:
        outlook = self.engine().outlook()
        self.assertEqual([(s, n) for s, _, n, _ in outlook], [("s1a", 4), ("s1b", 4), ("s2", 2)])
        self.assertTrue(all(cost > 0 for *_, cost in outlook))

    def test_pending_lookup_uses_an_index(self) -> None:
        """2만 장에서 멈추던 원인. 요청 목록을 통째로 훑으면 안 된다."""
        plan = self.store.rows("EXPLAIN QUERY PLAN SELECT 1 FROM job_items WHERE photo_id = 1")
        self.assertIn("idx_job_items_photo", plan[0]["detail"])


class DeliveryTests(StudioCase):
    """전송이 불확실할 때 두 번 과금되지 않는지."""

    def setUp(self) -> None:
        super().setUp()
        for seed in range(3):
            save_photo(self.root / f"{seed}.jpg", seed=seed + 20)
        self.scan()

    def test_ambiguous_submit_is_not_resent(self) -> None:
        class Broken(MockTransport):
            calls = 0

            def submit(self, *args):
                Broken.calls += 1
                raise TimeoutError("응답 없음")

        engine = self.engine(Broken(self.ws.truth_file))
        with self.assertRaises(StudioError):
            engine.advance()
        self.assertEqual(self.store.scalar("SELECT status FROM jobs"), "unknown")
        self.assertEqual(engine.pending_ids("s1a"), [])
        cost = self.store.scalar("SELECT est_cost FROM jobs")
        self.assertGreater(cost, 0)
        for status in ("unknown", "submitting"):  # 이미 과금됐을 수 있으니 예산에서 빼 둔다
            engine._set_job(1, status, None)
            self.assertEqual(engine.committed(), cost, status)
        engine.settle_job(1, retry=False)
        self.assertEqual(engine.committed(), 0)
        self.assertEqual(len(engine.pending_ids("s1a")), 3)

    def test_ingest_is_idempotent_and_ignores_strangers(self) -> None:
        engine = self.engine()
        (job_id,) = engine.prepare("s1a")
        engine.submit(job_id)
        engine.collect()
        output = next(self.ws.batches.glob("*.out.jsonl"))
        spent = engine.spent()
        with output.open("a", encoding="utf-8") as fh:
            fh.write('{"custom_id":"s1a-999-zzz-0","response":{"status_code":200,"body":{}}}\nnot json\n')
        engine.ingest(job_id, output)
        self.assertEqual(engine.spent(), spent)
        self.assertEqual(self.store.scalar("SELECT count(*) FROM labels"), 3)

    def test_label_for_replaced_photo_is_dropped(self) -> None:
        engine = self.engine()
        (job_id,) = engine.prepare("s1a")
        engine.submit(job_id)
        save_photo(self.root / "0.jpg", "음식", 77)
        self.scan()
        engine.collect()
        self.assertEqual(self.store.scalar("SELECT count(*) FROM labels"), 2)
        self.assertEqual(self.store.scalar("SELECT count(*) FROM job_items WHERE state='stale'"), 1)

    def test_live_transport_against_fake_sdks(self) -> None:
        source = self.ws.batches / "in.jsonl"
        source.write_text("{}\n", encoding="utf-8")
        calls = []
        files = {"out": '{"custom_id":"a"}\n', "err": '{"custom_id":"b"}\n'}
        batch = SimpleNamespace(id="b1", status="expired", output_file_id="out", error_file_id="err")
        openai = SimpleNamespace(
            files=SimpleNamespace(create=lambda file, purpose: calls.append(purpose) or SimpleNamespace(id="f1"),
                                  content=lambda i: SimpleNamespace(text=files[i])),
            batches=SimpleNamespace(create=lambda **kw: calls.append(kw) or batch, retrieve=lambda i: batch))  # fmt: skip
        job = SimpleNamespace(name="batches/9", state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
                              dest=SimpleNamespace(file_name="files/o"))  # fmt: skip
        gemini = SimpleNamespace(
            files=SimpleNamespace(upload=lambda file, config: SimpleNamespace(name="files/i"),
                                  download=lambda file: b'{"key":"k"}\n'),
            batches=SimpleNamespace(create=lambda **kw: calls.append(kw) or job, get=lambda name: job))  # fmt: skip
        live = LiveTransport({"openai": openai, "gemini": gemini})
        self.assertEqual(live.submit(source, "openai", "gpt-6-luna"), "b1")
        self.assertEqual(calls[1]["endpoint"], "/v1/responses")
        self.assertEqual(live.poll("b1", "openai")[0], "done", "만료돼도 끝난 요청은 과금되므로 받아야 한다")
        live.fetch("b1", "openai", self.tmp / "o.jsonl")
        self.assertEqual([r["custom_id"] for r in read_jsonl(self.tmp / "o.jsonl")[0]], ["a", "b"])
        self.assertEqual(live.submit(source, "gemini", "gemini-3.5-flash-lite"), "batches/9")
        live.fetch("batches/9", "gemini", self.tmp / "g.jsonl")
        self.assertEqual(read_jsonl(self.tmp / "g.jsonl"), ([{"key": "k"}], 0))


if __name__ == "__main__":
    unittest.main()
