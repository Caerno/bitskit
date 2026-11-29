"""Сценарии на каждый конфиг: многоходовый диалог, смешанная реплика, «никто не ответил» при лежащей LLM."""
import os
import unittest

from bitskitten.nollm import Bot

from bitskitten.nollm import examples_dir
CONF = examples_dir()


def run(bot, lines, llm_up=None):
    mem, out = None, []
    for t in lines:
        s = bot.turn(t, mem, llm_up)
        mem = s.memory
        out.append(s)
    return out


class Support(unittest.TestCase):
    bot = Bot.from_yaml(os.path.join(CONF, "support.yaml"))

    def test_mixed_greeting_two_questions(self):
        s = self.bot.turn("Привет! в субботу работаете? и сколько стоит доставка", None, True)
        self.assertIn("Здравствуйте", s.text)
        self.assertIn("8:00", s.text)
        self.assertIn("290 ₽", s.text)

    def test_ticket_with_interruption(self):
        r = run(self.bot, ["хочу оставить обращение", "брак", "пропустить", "а сколько идёт доставка?",
                           "экран треснул при распаковке", "мой email ivan@example.com"], True)
        self.assertIn("1–2 дня", r[3].text)
        self.assertIn("Вернёмся к обращению", r[3].text)
        self.assertEqual(r[-1].action, "done")
        self.assertEqual(r[-1].slots["topic"], "quality")
        self.assertEqual(r[-1].slots["details"], "экран треснул при распаковке")
        self.assertNotIn("order", r[-1].slots)

    def test_nobody_llm_up_goes_to_llm(self):
        s = self.bot.turn("какая погода на марсе", None, True)
        self.assertEqual(s.action, "llm")

    def test_nobody_llm_down_collects_callback(self):
        r = run(self.bot, ["какая погода на марсе", "Иван", "89991112233"], False)
        self.assertIn("emergency:unknown", r[0].signals)
        self.assertEqual(r[-1].action, "handoff")
        self.assertEqual(r[-1].slots["phone"], "89991112233")

    def test_llm_function_closed_when_down(self):
        s = self.bot.turn("что посоветуете из ноутбуков", None, False)
        self.assertEqual(s.action, "close")
        self.assertIn("недоступна", s.text)
        self.assertEqual(self.bot.turn("что посоветуете из ноутбуков", None, True).action, "llm")

    def test_banner_once(self):
        r = run(self.bot, ["как вернуть товар", "как оплатить"], False)
        self.assertIn("упрощённом режиме", r[0].text)
        self.assertNotIn("упрощённом режиме", r[1].text)

    def test_operator_interrupts_form(self):
        r = run(self.bot, ["хочу оставить обращение", "позовите оператора"], True)
        self.assertEqual(r[1].action, "handoff")


class Sales(unittest.TestCase):
    bot = Bot.from_yaml(os.path.join(CONF, "sales.yaml"))

    def test_pick_then_lead_with_branch(self):
        r = run(self.bot, ["здравствуйте, нужен ноутбук для игр", "до 110 тысяч", "1", "Анна", "+7 912 000 11 22",
                           "да", "ООО Ромашка", "5"], False)
        self.assertEqual(r[1].action, "offer")
        self.assertIn("Гамма Play 15", r[1].text)
        self.assertNotIn("Альфа Gamer", r[1].text)
        self.assertEqual(r[-1].action, "handoff")
        self.assertEqual(r[-1].slots["qty"], 5)
        self.assertEqual(r[-1].slots["item"], "Гамма Play 15")

    def test_branch_skipped_for_person(self):
        r = run(self.bot, ["хочу купить", "Олег", "89120001122", "нет"], False)
        self.assertEqual(r[-1].action, "handoff")
        self.assertNotIn("company", r[-1].slots)

    def test_conflict_names_condition_and_relaxes(self):
        r = run(self.bot, ["ноутбук для дизайна до 60 тысяч", "да"], False)
        self.assertIn("Нет вариантов", r[0].text)
        self.assertIn("цена до 60000", r[0].text)
        self.assertEqual(r[1].action, "offer")

    def test_or_values(self):
        s = self.bot.turn("ноутбук альфа или бета для работы", None, False)
        self.assertIn("Альфа Air", s.text)
        self.assertIn("Бета Slim", s.text)

    def test_compare_interrupts_catalog(self):
        r = run(self.bot, ["ноутбук для дизайна", "сравните альфу и бету"], False)
        self.assertIn("emergency:compare", r[1].signals)

    def test_asks_when_many(self):
        s = self.bot.turn("подберите ноутбук", None, False)
        self.assertEqual(s.action, "ask")


class Info(unittest.TestCase):
    bot = Bot.from_yaml(os.path.join(CONF, "info.yaml"))

    def test_no_llm_mode(self):
        s = self.bot.turn("как сыграть в шахматы с роботом", None)
        self.assertEqual(s.action, "answer")
        self.assertIn("Этого я не знаю", s.text)
        self.assertNotIn("упрощённом", s.text)

    def test_events_pick_signup(self):
        r = run(self.bot, ["что у вас идёт в субботу?", "для детей", "1", "2", "+7 900 000 00 00"])
        self.assertEqual(r[1].action, "offer")
        self.assertIn("Бумажный город", r[1].text)
        self.assertEqual(r[-1].action, "done")
        self.assertEqual(r[-1].slots["people"], 2)

    def test_greeting_not_searched(self):
        s = self.bot.turn("добрый день! когда вы работаете? и есть ли парковка", None)
        self.assertEqual(s.text.count("Вторник"), 1)
        self.assertIn("парковка", s.text)
        self.assertIn("Здравствуйте", s.text)

    def test_negation(self):
        s = self.bot.turn("какие лекции есть не в субботу", None)
        self.assertEqual(s.action, "offer")
        self.assertNotIn("истории города", s.text)
        self.assertIn("современном искусстве", s.text)


class HR(unittest.TestCase):
    bot = Bot.from_yaml(os.path.join(CONF, "hr.yaml"))

    def test_vacancies_narrow(self):
        r = run(self.bot, ["какие вакансии есть в разработке?", "удалённо"], False)
        self.assertEqual(r[1].action, "offer")
        self.assertIn("Frontend", r[1].text)
        self.assertNotIn("Python", r[1].text)

    def test_salary_bare_number_is_minimum(self):
        s = self.bot.turn("вакансии аналитика от 200 тысяч", None, False)
        self.assertIn("Продуктовый", s.text)
        self.assertNotIn("Аналитик данных", s.text)

    def test_vacation_form(self):
        r = run(self.bot, ["хочу оставить заявку на отпуск", "за свой счёт", "как можно скорее", "с 10.12 по 20.12",
                           "ivan@corp.example"], False)
        self.assertIn("Не похоже на дату", r[2].text)
        self.assertEqual(r[-1].action, "done")
        self.assertEqual(r[-1].slots["kind"], "unpaid")

    def test_salary_talk_handoff_when_down(self):
        s = self.bot.turn("хочу обсудить повышение зарплаты", None, False)
        self.assertEqual(s.action, "handoff")
        self.assertIn("emergency:salary_talk", s.signals)

    def test_unknown_when_down_is_handoff(self):
        s = self.bot.turn("какой у кота любимый цвет", None, False)
        self.assertEqual(s.action, "handoff")

    def test_faq_and_apply(self):
        r = run(self.bot, ["когда зарплата?", "вакансии в казани", "стажер", "1", "Пётр", "petr@example.com",
                           "пропустить"], False)
        self.assertIn("25-го", r[0].text)
        self.assertEqual(r[-1].action, "handoff")
        self.assertEqual(r[-1].slots["form"], "apply")
        self.assertNotIn("resume", r[-1].slots)


class Psychologist(unittest.TestCase):
    bot = Bot.from_yaml(os.path.join(CONF, "psychologist.yaml"))

    def test_crisis_beats_everything_in_both_modes(self):
        for up in (True, False):
            r = run(self.bot, ["хочу записаться", "онлайн", "не хочу жить"], up)
            self.assertEqual(r[-1].action, "handoff")
            self.assertIn("112", r[-1].text)
            self.assertIn("crisis", r[-1].signals)

    def test_reflect_only_when_down(self):
        self.assertEqual(self.bot.turn("мне очень одиноко", None, True).action, "llm")
        s = self.bot.turn("мне очень одиноко", None, False)
        self.assertIn("Вам одиноко", s.text)

    def test_analysis_goes_to_booking_when_down(self):
        r = run(self.bot, ["помогите разобраться что мне делать", "онлайн", "Маша", "masha@example.com", "вечером"],
                False)
        self.assertIn("emergency:analysis", r[0].signals)
        self.assertEqual(r[-1].slots["format"], "online")

    def test_faq_technique(self):
        s = self.bot.turn("как успокоиться? накрывает паника", None, False)
        self.assertIn("4–4–6", s.text)
