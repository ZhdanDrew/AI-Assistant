import re
import unicodedata
from dataclasses import dataclass

LANGS = ("en", "ru", "uk")
NAMES = {
    "en": "English",
    "ru": "Russian",
    "uk": "Ukrainian",
    "en+ru": "English and Russian",
    "en+uk": "English and Ukrainian",
}


def norm(text):
    return " ".join(
        re.findall(
            r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
        )
    )


def is_question_tag(text):
    """A short confirmation attached to a preceding statement in spoken dialogue."""
    return bool(
        re.fullmatch(
            r"(?:right|correct|is that right|"
            r"(?:am|is|are|was|were|do|does|did|can|could|will|would|has|have|should)(?:n t| not)? "
            r"(?:i|it|they|we|you|he|she)|"
            r"(?:(?:\w+ )?не так(?: ли)?|так ведь|так|да|правда|правильно|вірно|авжеж))",
            norm(text),
        )
    )


def language(text):
    t = norm(text)
    if not re.search("[а-яіїєґ]", t):
        return "en"
    if re.search(
        r"[іїєґ]|\b(як|що|чому|таке|це|чи|поясни|наведи|розкажи|другий|будь ласка|опиши українською)\b",
        t,
    ):
        return "uk"
    return "ru"


TARGET = {
    "en": r"(?:(?:in|into|to) english|(?:на )?английск(?:ий|ом)|по английски|англійською|на англійську)",
    "ru": r"(?:(?:in|into|to) russian|на русском|на русский|по русски|російською|на російську)",
    "uk": r"(?:(?:in|into|to) ukrainian|на украинском|на украинский|по украински|українською|на українську)",
}
TRANSLATE = r"\b(?:translate|translation|how (?:do|would) (?:you|we) say|переведи|переведите|переклади|перекладіть|как переводится|як перекладається|как (?:это )?будет|як буде|як англійською|як сказати|как сказать)\b"
ASK = r"\b(?:what|why|how|which|where|when|who|whose|can|could|would|should|does|do|is|are|explain|describe|define|compare|correct|expand|spell|pronounce|translate|list|name|give|tell|make|complete|use|rewrite|choose|construct|identify|provide|расскаж\w*|объясн\w*|что|чем|зачем|почему|как|кто|где|когда|како\w*|каки\w*|расшифр\w*|назов\w*|перевед\w*|опиши\w*|сравни\w*|приведи|исправ\w*|состав\w*|наведи|яки\w*|яка|яке|які|що|чому|як|де|коли|хто|поясн\w*|розкаж\w*|розшифруй|переклад\w*|порівняй|назви|виправ|склади)\b"
FOLLOW = r"^(?:why|and why|why so|can you explain that|what about .+|give me an example|what is the difference|а почему|а чому|а втор.+|а други.+|поясни подробнее|поясни докладніше|наведи приклад|объясни это.*|поясни це.*)$"
DEFINITION = r"^(?:(?:please |расскажи |розкажи )?(?:what (?:is|are)|define|explain the term|tell me about|что такое|що таке|дай определение|дай визначення|объясни термин|поясни термін|расскажи о|розкажи про) )"
ARTICLE = r"^(?:a|an|the|слово|слова|термин|термін|phrase|the phrase|the word) "


@dataclass(frozen=True)
class Intent:
    kind: str
    language: str
    target: str
    subject: str
    question: bool


def parse(text, settings, previous_target=None):
    t = norm(text)
    # Recognizers may omit punctuation after spoken commands and discourse markers.
    command = re.sub(r"^(?:(?:okay|ok|now|so|так|итак|добре|отже) )+", "", t)
    lang = language(t)
    explicit = next(
        (code for code, pat in TARGET.items() if re.search(r"\b" + pat + r"\b", t)),
        None,
    )
    grammar = bool(
        re.search(
            r"\b(?:множественное число|прошедшее время|форма множини|минулий час|past tense|plural of)\b",
            t,
        )
    )
    translating = (
        bool(re.search(TRANSLATE, t)) and not grammar
    ) or settings.mode == "translation"
    body = t
    if translating:
        body = re.sub(r"\b(?:please|пожалуйста|будь ласка)\b", "", body).strip()
        body = re.sub(TRANSLATE, "", body, count=1).strip()
    for pattern in TARGET.values():
        body = re.sub(r"\b" + pattern + r"\b", "", body)
    body = re.sub(
        r"^(?:буде|будет|the word|the phrase|слово|фразу) ", "", " ".join(body.split())
    )
    body = re.sub(ARTICLE, "", re.sub(DEFINITION, "", body))
    follow = bool(re.match(FOLLOW, t))
    kind = (
        "translation"
        if translating
        else "followup"
        if follow
        else "definition"
        if re.match(DEFINITION, t)
        else "question"
    )
    inferred = lang if re.search("[a-z]", body) and lang != "en" else "en"
    if lang == "en" and language(body) == "en":
        inferred = (
            previous_target
            if previous_target in ("ru", "uk")
            else settings.ui
            if settings.ui in ("ru", "uk")
            else "ru"
        )
    direction = (
        settings.direction.split(">")[-1]
        if translating and ">" in settings.direction
        else None
    )
    chosen = settings.answer_language if settings.answer_language != "auto" else None
    target = (
        explicit
        or direction
        or (
            inferred
            if translating
            else chosen or (previous_target if follow and previous_target else "en")
        )
    )
    return Intent(
        kind,
        lang,
        target,
        body,
        bool(
            "?" in text
            or re.search(
                r"\b(?:не так ли|чи не так|isn t it|doesn t it|does it|is it|aren t they|right)$",
                t,
            )
            or re.match(ASK, command)
            or re.match(
                r"^(?:summarize|summarise|calculate|solve|derive|evaluate|prove|distinguish|discuss|outline|перечисл\w*|вычисл\w*|реши\w*|классифицируй|обчисл\w*|розв.яж\w*|переліч\w*|узагальн\w*|підсумуй|доведи)\b",
                command,
            )
            or translating
            or follow
            or re.match(r"^(?:please|пожалуйста|будь ласка) ", t)
            or re.search(
                r"\b(?:tell me|скажите|скажіть|wonder|хотел бы узнать|хочу дізнатися)\b",
                t,
            )
        ),
    )
