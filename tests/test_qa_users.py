"""Simulated users on the made-up library desk bot."""

import json

import pytest

from bitskitten.qa import Turn, check_no_progress_loop, check_script_adherence
from bitskitten.qa.users import (
    CallableUser, MarkovChain, MarkovUser, MarkovUsers, ScriptedUser, TopicClassifier,
    detokenize, tokenize,
)

CLASSIFY = TopicClassifier(
    markers={
        "done": ["your card is renewed", "seat is booked"],
        "cancelled": ["cancelled"],
        "confirm_card": ["is that correct", "please confirm"],
        "ask_card": ["card number"],
        "ask_date": ["which day", "what date"],
        "invite": ["would you like to book"],
        "greeting": ["hello", "welcome"],
    },
    priority=["done", "cancelled", "confirm_card", "ask_card", "ask_date", "invite", "greeting"],
)


def user(**kw):
    base = dict(classify=CLASSIFY, asks={"ask_card": "card_no", "ask_date": "date"},
                facts={"card_no": "LIB-4411", "date": "next Tuesday"},
                expected_asks=["card_no", "date"], done_topics={"done", "cancelled"},
                confirm_topics={"confirm_card"},
                replies={"invite": "Yes, please", "greeting": "I want to renew card {card_no}"})
    base.update(kw)
    return ScriptedUser(**base)


def test_classifier_priority_field_question_beats_invitation():
    assert CLASSIFY("What date would you like to book?") == "ask_date"
    assert CLASSIFY("Would you like to book a seat?") == "invite"
    assert CLASSIFY("Your card is renewed. Is that correct?") == "done"
    assert CLASSIFY("") == "unknown" and CLASSIFY("lorem") == "unknown"
    with pytest.raises(ValueError):
        TopicClassifier(markers={"a": ["x"]}, priority=["a", "b"])


def test_happy_path_and_stop():
    u = user()
    assert u.next_message("Hello! How can I help?") == (
        "I want to renew card LIB-4411", {"topic": "greeting", "answered": None, "deviations": []})
    msg, obs = u.next_message("Your card number, please?")
    assert msg == "LIB-4411" and obs["answered"] == "card_no" and obs["deviations"] == []
    assert u.next_message("Which day suits you?")[0] == "next Tuesday"
    assert u.next_message("Card LIB-4411, Tuesday. Is that correct?")[0] == "Yes, that's right"
    assert u.next_message("Done, your card is renewed.") == (
        None, {"topic": "done", "answered": None, "deviations": []})


def test_repeated_and_unexpected_asks_are_recorded_but_answered():
    u = user(expected_asks=["card_no"])
    u.next_message("Card number?")
    msg, obs = u.next_message("Sorry, card number again?")
    assert msg == "LIB-4411" and obs["deviations"] == ["repeated_ask:card_no"]
    msg, obs = u.next_message("What date?")
    assert msg == "next Tuesday" and obs["deviations"] == ["unexpected_ask:date"]


def test_empty_fact_repeats_last_line():
    u = user(facts={"card_no": "LIB-4411"})
    u.next_message("Card number?")
    msg, obs = u.next_message("What date?")
    assert msg == "LIB-4411" and obs["deviations"] == ["empty_fact:date"] and obs["answered"] is None


def test_unmatched_first_volunteers_fact_then_repeats():
    u = user()
    msg, obs = u.next_message("Our opening hours are 9 to 6.")
    assert (msg, obs["answered"], obs["deviations"]) == ("LIB-4411", "card_no", ["unmatched_bot_reply"])
    msg, obs = u.next_message("We also have a cafe.")
    assert msg == "LIB-4411" and obs["answered"] is None


def test_unmatched_with_nothing_to_say_stops():
    u = user(expected_asks=[], facts={})
    assert u.next_message("Our opening hours are 9 to 6.")[0] is None


def test_cancel_intent_and_bad_config():
    u = user(intent="cancel")
    assert u.next_message("Please confirm the renewal.")[0] == "No, please cancel it"
    with pytest.raises(ValueError):
        user(intent="haggle")
    with pytest.raises(ValueError):
        user(phrasing="poetic")


def test_varied_phrasing_keeps_fact_and_is_seeded():
    tmpl = {"card_no": ["{v}", "My card is {v}", "It's {v}", "Card {v}"]}
    runs = []
    for _ in range(2):
        u = user(phrasing="varied", templates=tmpl, seed=7)
        runs.append([u.next_message("Card number?")[0] for _ in range(6)])
    assert runs[0] == runs[1]
    assert all("LIB-4411" in m for m in runs[0])
    assert len(set(runs[0])) > 1


def test_scripted_observations_feed_the_gate():
    u = user()
    replies = ["Card number?", "Card number?", "Is that correct?"]
    turns = []
    for i, r in enumerate(replies, 1):
        msg, obs = u.next_message(r)
        turns.append(Turn(i, msg, r, observed=obs))
    v = check_script_adherence(turns, expected_asks=["card_no", "date"])
    assert [x.detail for x in v] == ["repeated_ask:card_no", "missing_ask:date (agent never asked)"]


def test_stuck_bot_shows_up_as_no_progress_loop():
    u = user()
    turns = [Turn(i, u.next_message("Sorry, I did not get that.")[0], "Sorry, I did not get that.")
             for i in range(1, 4)]
    assert {t.user for t in turns} == {"LIB-4411"}
    assert check_no_progress_loop(turns)


# -- Markov -------------------------------------------------------------------

CORPUS = [f"Hi, I need to renew card {n}, please." for n in range(30)] + \
         [f"Can I book a seat for day {n}?" for n in range(30)]


def test_tokenize_detokenize_roundtrip():
    for s in ["Hello, world!", "Renew (please) my card.", "Line one.\nLine two?"]:
        assert detokenize(tokenize(s)) == s


def test_markov_groups_sampling_and_fallback_signal():
    eng = MarkovUsers.from_texts({"renew": CORPUS[:30], "seat": CORPUS[30:], "tiny": ["hi"] * 3})
    assert eng.groups == ["renew", "seat"] and eng.sizes["tiny"] == 3
    a = eng.sample("renew", seed=1)
    assert a == eng.sample("renew", seed=1)
    assert a.startswith("Hi, I need to renew card")
    assert eng.sample("tiny") is None and eng.sample("nope") is None


def test_markov_from_jsonl(tmp_path):
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps({"text": t, "group": "renew"}) for t in CORPUS[:25]) + "\n\n",
                 encoding="utf-8")
    assert MarkovUsers.from_jsonl(p).groups == ["renew"]
    assert MarkovUsers.from_jsonl(tmp_path / "missing.jsonl").groups == []


def test_callable_user_gets_history_and_can_stop():
    seen = []

    def fn(history):
        seen.append(list(history))
        return None if len(history) > 3 else "LIB-4411"

    u = CallableUser(fn)
    u.start("Hi, my card expired")
    assert u.next_message("Card number?") == ("LIB-4411", {})
    assert u.next_message("Thanks, done.") == (None, {})
    assert seen[0] == [("user", "Hi, my card expired"), ("bot", "Card number?")]
    assert seen[1][-1] == ("bot", "Thanks, done.")


def test_markov_user_falls_back_and_keeps_history():
    eng = MarkovUsers.from_texts({"renew": CORPUS[:30]})
    llm = CallableUser(lambda h: "fallback line")
    m = MarkovUser(eng, "renew", fallback=llm, seed=3)
    text, obs = m.next_message("Hello")
    assert text.startswith("Hi, I need") and obs == {}
    assert llm.history == [("bot", "Hello"), ("user", text)]
    m2 = MarkovUser(eng, "seat", fallback=llm)
    assert m2.next_message("Hello?")[0] == "fallback line"
    with pytest.raises(LookupError):
        MarkovUser(eng, "seat").next_message("Hello?")
    assert MarkovUser(eng, "renew", max_turns=0).next_message("x") == (None, {})


def test_markov_chain_trains_incrementally():
    c = MarkovChain(order=1).train(["a b c"])
    c.train(["a b d"])
    assert sorted(c.transitions[("b",)]) == ["c", "d"]
