"""Ядро: недоверенное состояние, вход функции, шлюз с падающей LLM, рубильник, судья, сборка фраз, общность кода."""
import base64
import json
import os
import re
import shutil
import tempfile
import time
import unittest

from bitskitten.nollm import Bot, Gateway, Session
from bitskitten.nollm.handler import handler
from bitskitten.nollm.judge import train
from bitskitten.nollm.nlg import Renderer

ROOT = os.path.join(os.path.dirname(__file__), "..")
from bitskitten.nollm import examples_dir
CONF = examples_dir()


def support():
    return Bot.from_yaml(os.path.join(CONF, "support.yaml"))


class State(unittest.TestCase):
    def test_garbage_state_is_new_dialog(self):
        bot = support()
        for bad in ["{", "[]", 42, {"sk": "x", "focus": "nope", "n": -5, "ev": "x"}, {"sk": {"forms": {"form": "zzz"}}},
                    "[" * 200_000, {"sk": {"catalog": {"conds": [[1, 2]] * 10_000}}}, {"ev": [[1, 2, 3, 4]] * 50_000}]:
            s = bot.turn("как вернуть товар", bad, True)
            self.assertIn("14 дней", s.text)
            self.assertLessEqual(len(s.memory["ev"]), bot.max_events)

    def test_long_text_cut_before_processing(self):
        bot = support()
        t0 = time.time()
        s = bot.turn("как вернуть товар " * 80_000, None, True)
        self.assertLess(time.time() - t0, 1.0)
        self.assertIsInstance(s.text, str)

    def test_state_roundtrip_json(self):
        bot = support()
        s = bot.turn("хочу оставить обращение", None, True)
        mem = json.loads(json.dumps(s.memory, ensure_ascii=False))
        s2 = bot.turn("брак", mem, True)
        self.assertIn("Номер заказа", s2.text)

    def test_irritation_then_handoff(self):
        bot = Bot.from_yaml(os.path.join(CONF, "info.yaml"))
        r1 = bot.turn("абракадабра кракозябра", None)
        r2 = bot.turn("абракадабра кракозябра", r1.memory)
        self.assertIn("Позвать сотрудника", r2.text)
        r3 = bot.turn("да", r2.memory)
        self.assertEqual(r3.action, "handoff")

    def test_same_card_new_question_is_not_repeat(self):
        bot = support()
        r1 = bot.turn("сколько стоит доставка", None, True)
        r2 = bot.turn("как быстро доставите", r1.memory, True)
        self.assertIn("1–2 дня", r2.text)


class Handler(unittest.TestCase):
    def setUp(self):
        os.environ["BITSKITTEN_NOLLM_CONF"] = os.path.join(CONF, "support.yaml")

    def test_direct_and_http_and_base64(self):
        r = handler({"text": "как вернуть товар", "llm_up": True})
        self.assertIn("14 дней", r["text"])
        body = json.dumps({"text": "как оплатить", "state": r["state"], "llm_up": True}, ensure_ascii=False)
        h = handler({"body": body, "httpMethod": "POST"})
        self.assertEqual(h["statusCode"], 200)
        self.assertIn("СБП", json.loads(h["body"])["text"])
        b = handler({"body": base64.b64encode(body.encode()).decode(), "isBase64Encoded": True})
        self.assertEqual(b["statusCode"], 200)

    def test_bad_bodies_are_400_not_crash(self):
        for body in ["[" * 60_000, "x" * 200_000, "[1,2]", "{\"text\": 5}", "{"]:
            h = handler({"body": body, "httpMethod": "POST"})
            self.assertEqual(h["statusCode"], 400, body[:20])
        self.assertEqual(handler({"state": {}})["statusCode"], 400)


class GatewayTest(unittest.TestCase):
    def test_cascade_llm_answers_unknown(self):
        bot = support()
        bot.llm["mode"] = "auto"
        gw = Gateway(bot, lambda t, m: "ответ LLM")
        self.assertEqual(gw("как вернуть товар").action, "answer")  # своё — сами
        s = gw("какая погода на марсе")
        self.assertEqual((s.action, s.text), ("llm_answer", "ответ LLM"))

    def test_cascade_llm_fails_then_emergency_then_circuit(self):
        bot = support()
        calls = []

        def broken(t, m):
            calls.append(t)
            raise RuntimeError("503")
        gw = Gateway(bot, broken)
        s = gw("какая погода на марсе")
        self.assertNotEqual(s.action, "llm")
        self.assertIn("emergency:unknown", s.signals)
        gw("что лучше выбрать")
        gw("сравнить два товара")
        n = len(calls)
        self.assertEqual(n, 3)               # failures: 3 → размыкатель открыт
        self.assertFalse(bot.llm_status())
        s = gw("какая погода на венере")
        self.assertEqual(len(calls), n)      # LLM больше не зовём, пока не истёк cooldown
        self.assertIn("llm_down", s.signals)
        bot.health.open_until = 0
        self.assertTrue(bot.llm_status())

    def test_timeout_is_failure(self):
        bot = support()
        gw = Gateway(bot, lambda t, m: time.sleep(0.5) or "поздно", timeout=0.05)
        s = gw("какая погода на марсе")
        self.assertNotEqual(s.action, "llm_answer")

    def test_llm_first(self):
        bot = Bot.from_yaml(os.path.join(CONF, "sales.yaml"))
        gw = Gateway(bot, lambda t, m: "LLM на связи")
        self.assertEqual(gw("нужен ноутбук для игр").action, "llm_answer")
        gw2 = Gateway(Bot.from_yaml(os.path.join(CONF, "sales.yaml")), lambda t, m: "")
        s = gw2("нужен ноутбук для игр")
        self.assertIn("упрощённом режиме", s.text)
        self.assertEqual(s.action, "offer")


class Switch(unittest.TestCase):
    def test_switch_file_and_modes(self):
        d = tempfile.mkdtemp()
        try:
            shutil.copy(os.path.join(CONF, "support.yaml"), d)
            bot = Bot.from_yaml(os.path.join(d, "support.yaml"))
            self.assertTrue(bot.llm_status())
            open(os.path.join(d, "llm_down.flag"), "w").close()
            self.assertFalse(bot.llm_status())
            self.assertEqual(bot.turn("что посоветуете", None).action, "close")
            self.assertTrue(bot.llm_status(True))  # явный флаг вызывающего сильнее файла
        finally:
            shutil.rmtree(d)

    def test_disabled_skill_and_skill_policy(self):
        conf = {"skills": [{"id": "faq", "type": "faq", "on_llm_down": {"action": "close", "text": "закрыто"},
                            "cards": [{"id": "a", "q": "Часы работы", "a": "с 9 до 18"}]}]}
        bot = Bot(conf)
        self.assertEqual(bot.turn("часы работы", None, True).text, "с 9 до 18")
        self.assertIn("закрыто", bot.turn("часы работы", None, False).text)
        conf["skills"][0]["disabled"] = True
        self.assertEqual(Bot(conf).turn("часы работы", None, True).action, "llm")

    def test_bad_form_reference_fails_on_load(self):
        with self.assertRaises(ValueError):
            Bot({"emergency": {"unknown": {"action": "form", "form": "nope"}}, "skills": []})


class Judge(unittest.TestCase):
    def test_train_and_use(self):
        bot = support()
        rows = [{"turns": ["хочу оставить обращение", "а сколько идёт доставка?"], "gold": "faq"},
                {"turns": ["хочу оставить обращение", "брак", "нет", "курьер не приехал"], "gold": "forms"},
                {"turns": ["как вернуть товар"], "gold": "faq"},
                {"turns": ["привет"], "gold": "small"}]
        model = train(bot, rows, epochs=50)
        self.assertGreater(model["n_candidates"], 4)
        d = tempfile.mkdtemp()
        try:
            path = os.path.join(d, "w.json")
            with open(path, "w") as fh:
                json.dump(model, fh)
            conf = dict(bot.conf, judge={"weights": path})
            b2 = Bot(conf, base_dir=d)
            self.assertIsNotNone(b2.trained)
            self.assertIn("14 дней", b2.turn("как вернуть товар", None, True).text)
        finally:
            shutil.rmtree(d)


class Render(unittest.TestCase):
    def test_agreement_and_persona(self):
        r = Renderer({"x": "{n#Подходит|Подходят} {n|вариант|варианта|вариантов}, {g:нашёл|нашла}, {p:тебе|вам}"},
                     {"gender": "m", "formal": False})
        self.assertEqual(r.say("x", n=1), "Подходит 1 вариант, нашёл, тебе")
        self.assertEqual(r.say("x", n=3), "Подходят 3 варианта, нашёл, тебе")
        self.assertEqual(r.say("x", n=11), "Подходят 11 вариантов, нашёл, тебе")


class Generic(unittest.TestCase):
    def test_core_has_no_domain_words(self):
        bad = re.compile(r"клиник|врач|пациент|анализ крови|ваканс|ноутбук|отпуск|доставк|психолог|тариф")
        for dp, _, files in os.walk(os.path.join(ROOT, "nollm")):
            for f in files:
                if f.endswith(".py"):
                    with open(os.path.join(dp, f), encoding="utf-8") as fh:
                        hits = bad.findall(fh.read())
                    self.assertEqual(hits, [], f)

    def test_session_is_qa_compatible(self):
        s = Session(support(), llm_up=True)("как вернуть товар")
        for attr in ("text", "state", "slots", "signals"):
            self.assertTrue(hasattr(s, attr))


if __name__ == "__main__":
    unittest.main()
