"""Нормализация русского текста без LLM: токены, основы, фразы-триггеры, числа, телефон и почта.
Только stdlib; PyStemmer — если стоит (лучше основы), иначе грубое отсечение окончаний."""
import re
import unicodedata

TOKEN_RE = re.compile(r"[a-zа-я0-9]+(?:-[a-zа-я0-9]+)*")
LAT2CYR = str.maketrans("aceopxykmhtb", "асеорхукмнтв")  # латинские двойники в кириллическом слове

STOP = set("""на в во с со к ко по о об от до за из у и или а но ли же бы что как какой какие какая каких где когда
мне меня мой моя вы вас ваш вам у есть можно нужно нужен нужна надо хочу хотел хотела подскажите скажите пожалуйста
это этот эта то так там тут уже ещё еще ну вот я мы он она они его её их ли бы же для при про чем чём""".split())
QUESTION_START = re.compile(r"^\s*(как|какой|какая|какие|каких|сколько|где|когда|почему|зачем|что|чем|можно ли|"
                            r"есть ли|а есть|а можно|а как|а сколько|а где|а когда|ли)\b")


def basic(text):
    """NFKC, нижний регистр, ё → е, эмодзи → пробел, латинские двойники в кириллическом слове → кириллица."""
    t = unicodedata.normalize("NFKC", text or "").lower().replace("ё", "е")
    t = "".join(" " if unicodedata.category(c) in ("So", "Cs", "Co", "Cn") else c for c in t)
    t = re.sub(r"[a-zа-я]+", lambda m: m.group(0).translate(LAT2CYR)
               if re.search("[а-я]", m.group(0)) and re.search("[a-z]", m.group(0)) else m.group(0), t)
    return re.sub(r"\s+", " ", t).strip()


def words(text):
    """Слова (дефисные дают и целое, и части)."""
    out = []
    for t in TOKEN_RE.findall(basic(text)):
        out.append(t)
        if "-" in t:
            out.extend(p for p in t.split("-") if p)
    return out


_SUFFIXES = sorted("""ами ями ого его ому ему ыми ими ах ях ам ям ов ев ей ой ий ый ая яя ое ее ые ие ую юю ом ем ую
ешь ете ишь ите ает яет ют ут ат ят ит ет ть ться тся ла ло ли л а я о е ы и у ю ь""".split(), key=len, reverse=True)


class Stem:
    """Основа слова: PyStemmer (Snowball), без него — отсечение самого длинного окончания (хуже, но без зависимостей)."""

    def __init__(self):
        try:
            import Stemmer
            self._s = Stemmer.Stemmer("russian").stemWord
        except ImportError:  # pragma: no cover - зависит от окружения
            self._s = self._crude
        self.cache = {}

    @staticmethod
    def _crude(w):
        for s in _SUFFIXES:
            if len(w) - len(s) >= 3 and w.endswith(s):
                return w[:-len(s)]
        return w

    def word(self, w):
        r = self.cache.get(w)
        if r is None:
            r = self._s(w) if re.match("[а-я]", w) and not w.isdigit() else w
            if len(self.cache) < 100_000:
                self.cache[w] = r
        return r

    def __call__(self, ws):
        return [self.word(w) for w in ws]


STEM = Stem()


def stems(text, drop_stop=True):
    return STEM([w for w in words(text) if not (drop_stop and w in STOP)])


def phrase_stems(p):
    return tuple(STEM(words(p)))


def find_phrase(st, phrase):
    """Позиция фразы (кортеж основ) в списке основ реплики или -1."""
    n = len(phrase)
    if not n:
        return -1
    for i in range(len(st) - n + 1):
        if tuple(st[i:i + n]) == phrase:
            return i
    return -1


def is_question(text):
    t = basic(text)
    return "?" in t or bool(QUESTION_START.match(t))


def segments(text):
    """Реплика по предложениям и вопросам: «привет! в субботу работаете? и сколько стоит день» → 3 куска."""
    parts = re.split(r"(?<=[?!.;])\s+|\s*\n\s*|\s+(?:а ещё|а еще|и ещё|и еще|и также|а также)\s+", (text or "").strip())
    out = []
    for p in parts:
        p = re.sub(r"^(и|а|ещё|еще)\s+", "", p.strip(), flags=re.I)
        if TOKEN_RE.search(basic(p)):
            out.append(p)
    return out or [text]


# --- извлечение значений -------------------------------------------------------------------------------------------

PHONE_RE = re.compile(r"(?<![\d])(\+?\d[\d\s()\-]{8,16}\d)(?![\d])")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
MULT = {"тыс": 1_000, "тысяч": 1_000, "тысячи": 1_000, "тысяча": 1_000, "т": 1_000, "к": 1_000, "k": 1_000,
        "млн": 1_000_000, "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000, "м": 1_000_000}
NUM_RE = re.compile(r"(?<![\w.,])(\d{1,3}(?:[  ]\d{3})+|\d+(?:[.,]\d+)?)\s*"
                    r"(тысяч[аи]?|тыс|млн|миллион(?:а|ов)?|[ткkм])?(?![а-яa-z])")
LE = r"(до|не дороже|не больше|не более|максимум|в пределах|меньше|дешевле|ниже|не выше|по)"
GE = r"(от|не меньше|не менее|минимум|больше|дороже|выше|свыше|более|не ниже|с)"


def numbers(text):
    """Числа с границей: [(значение, 'le'|'ge'|'eq', позиция)]. «до 80 тысяч» → (80000, 'le')."""
    t = basic(text)
    out = []
    for m in NUM_RE.finditer(t):
        raw = m.group(1).replace(" ", "").replace(" ", "").replace(",", ".")
        try:
            v = float(raw)
        except ValueError:
            continue
        mult = m.group(2)
        if mult:
            v *= MULT.get(mult, 1)
        pre = t[max(0, m.start() - 16):m.start()]
        bound = "le" if re.search(LE + r"\s*$", pre) else "ge" if re.search(GE + r"\s*$", pre) else "eq"
        out.append((int(v) if v == int(v) else v, bound, m.start()))
    return out


def phone(text):
    m = PHONE_RE.search(text or "")
    if not m:
        return None
    digits = re.sub(r"\D", "", m.group(1))
    return ("+" if m.group(1).startswith("+") else "") + digits if 10 <= len(digits) <= 15 else None


def email(text):
    m = EMAIL_RE.search(text or "")
    return m.group(0).lower() if m else None


PREP = {"в", "во", "на", "с", "со", "из", "у", "к", "по", "для", "за", "от", "до"}
NEG_STEMS = {"не", "кром", "кроме", "без", "нет"}


def neg_at(st, i):
    """Отрицание перед фразой в списке основ (предлог между ними пропускается): «не в москве», «кроме удалёнки»."""
    j = i - 1
    if j >= 0 and st[j] in PREP:
        j -= 1
    return j >= 0 and st[j] in NEG_STEMS


ORD = {"1": 1, "перв": 1, "один": 1, "2": 2, "втор": 2, "два": 2, "3": 3, "трет": 3, "три": 3, "4": 4, "четверт": 4,
       "5": 5, "пят": 5, "последн": -1}
ORD_PREFIX = {"перв", "втор", "трет", "четверт", "последн"}
YES = {"да", "ага", "угу", "давай", "давайте", "хорош", "ок", "окей", "конечн", "соглас", "верн", "yes", "уб", "убер",
       "убра", "можн"}
NO = {"нет", "не", "неа", "не надо", "no", "отказ", "не хоч"}


def ordinal(text):
    """Номер из короткой реплики «второй», «2», «давайте третий» — иначе None."""
    st = STEM(words(text))
    if len(st) > 3:
        return None
    for w in st:
        for k, v in ORD.items():
            if w == k or (k in ORD_PREFIX and w.startswith(k)):
                return v
    return None


def yes_no(text):
    """'yes' | 'no' | None по началу короткой реплики."""
    ws = words(text)
    if not ws or len(ws) > 6:
        return None
    st = STEM(ws)
    if ws[0] in ("нет", "неа", "no") or " ".join(ws[:2]) in ("не надо", "не нужно", "не хочу", "не стоит"):
        return "no"
    if st[0] in YES or ws[0] in YES:
        return "yes"
    return None
