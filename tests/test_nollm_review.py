"""Находки ревью 26.11: вопрос посреди шага name, стоп-полоса на кусках и в шлюзе, повтор при живой LLM,
кривое значение условия каталога."""
import os
import unittest

from bitskitten.nollm import Bot, Gateway
from bitskitten.nollm.handler import handler

from bitskitten.nollm import examples_dir
CONF = examples_dir()


def bot(name):
    return Bot.from_yaml(os.path.join(CONF, name + ".yaml"))


class Review(unittest.TestCase):
    def test_question_interrupts_name_step(self):
        b = bot("support")
        r1 = b.turn("какая погода на марсе", None, False)
        r2 = b.turn("как вернуть товар?", r1.memory, False)
        self.assertIn("14 дней", r2.text)
        self.assertIn("Как к вам обращаться", r2.text)  # вернулся к форме
        r3 = b.turn("Иван", r2.memory, False)
        self.assertIn("телефон", r3.text)

    def test_crisis_not_segmented(self):
        b = bot("psychologist")
        for up in (True, False):
            s = b.turn("не хочу жить. сколько стоит консультация?", None, up)
            self.assertIn("112", s.text)
            self.assertNotIn("3 000", s.text)

    def test_crisis_before_llm_first(self):
        calls = []
        gw = Gateway(bot("psychologist"), lambda t, m: calls.append(t) or "LLM")
        s = gw("не хочу жить")
        self.assertIn("112", s.text)
        self.assertEqual(calls, [])
        self.assertEqual(gw("мне грустно").action, "llm_answer")

    def test_repeat_with_live_llm_goes_to_llm(self):
        b = bot("support")
        r1 = b.turn("какая погода на марсе", None, True)
        r2 = b.turn("какая погода на марсе", r1.memory, True)
        self.assertEqual(r2.action, "llm")

    def test_crafted_catalog_state(self):
        b = bot("sales")
        for bad in (["brand", "in", 5, False], ["price", "le", "abc", False], ["brand", "eq", {"x": 1}, False],
                    ["use", "in", [[1]], False]):
            s = b.turn("ноутбук для игр", {"focus": "catalog", "sk": {"catalog": {"conds": [bad]}}}, False)
            self.assertIsInstance(s.text, str)

    def test_handler_never_raises(self):
        os.environ["BITSKITTEN_NOLLM_CONF"] = os.path.join(CONF, "sales.yaml")
        r = handler({"text": "ноутбук", "state": {"focus": "catalog", "sk": {"catalog": {"conds": [["brand", "in", 5, False]]}}}})
        self.assertIn("text", r)

    def test_handler_all_configs(self):
        for name in ("support", "sales", "info", "hr", "psychologist"):
            os.environ["BITSKITTEN_NOLLM_CONF"] = os.path.join(CONF, name + ".yaml")
            r = handler({"body": '{"text": "привет, сколько стоит?", "llm_up": false}'})
            self.assertEqual(r["statusCode"], 200, name)
