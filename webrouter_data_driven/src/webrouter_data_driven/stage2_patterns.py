"""The regular expressions the search-or-research model (:mod:`.stage2`) and the browse rule read, copied from
the code they were trained with.

Never edit one: the model's weights are keyed by what these match, so a changed pattern moves a request's
features with no error. Those also read by the tool table live in :mod:`.patterns` and are imported from there.
"""

from __future__ import annotations

import re

from webrouter_data_driven.patterns import KW_RESEARCH

_I = re.IGNORECASE

URL_RE = re.compile(r"https?://\S+|www\.\S+|\b[\w-]+\.(com|org|net|io|gov|edu|co|ai|de|fr|uk)\b", _I)
BARE_URL_RE = re.compile(r"^\s*(https?://|www\.)\S+\s*$", _I)
PAGE_REF_RE = re.compile(
    r"\b(this|the|that|current)\s+(web\s?)?(page|site|website|webpage|article|listing|table|post)\b"
    r"|\bon\s+(the\s+)?page\b|\bfrom\s+(the\s+)?(page|site|website)\b|\blisted\s+on\b",
    _I,
)
SITE_REF_RE = re.compile(
    r"\b(home\s?page|section|tab|menu|website|site|portal|app)\b"
    r"|\b(on|in|at|from|via)\s+[a-z0-9-]+\.(com|org|net|io|gov|fm|co)\b"
    r"|\b(on|in|at)\s+(amazon|ebay|target|walmart|gamestop|ikea|yelp|tripadvisor|booking|expedia|"
    r"airbnb|youtube|reddit|github|linkedin|twitter|instagram|facebook|spotify|imdb|wikipedia)\b",
    _I,
)
COMMERCE_RE = re.compile(
    r"\b(cheapest|price[sd]?|under\s+\$|\$\d|cart|buy|purchase|order|in\s+stock|availability|"
    r"available|ticket|flight|hotel|rental|reservation|deal|discount|coupon|shipping|store)\b",
    _I,
)
FRESH_RE = re.compile(
    r"\b(latest|current(ly)?|today|tonight|now|right\s+now|this\s+(week|month|year)|recent(ly)?|"
    r"upcoming|newest|live|real[-\s]?time)\b",
    _I,
)
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
YEAR_RANGE_RE = re.compile(
    r"\b(19|20)\d{2}\s*(-|–|to|through|until|and)\s*(19|20)?\d{2}\b|\bbetween\s+(19|20)\d{2}|\bfrom\s+(19|20)\d{2}",  # noqa: RUF001
    _I,
)
YEARS_RE = re.compile(r"\b(?:19|20)\d{2}\b")
COLLECTION_RE = re.compile(
    r"\b(companies|businesses|firms|startups|agencies|brands|stores|shops|suppliers|vendors|"
    r"manufacturers|distributors|restaurants|hotels|clinics|schools|universities|people|profiles|"
    r"leads|contacts|candidates|developers|engineers|managers|executives|founders|investors|jobs|"
    r"listings|properties|products|apps|competitors|influencers|creators|events|organi[sz]ations)\b",
    _I,
)
REPORT_RE = re.compile(
    r"\b(report|analy[sz]e|analysis|essay|overview|review\s+of|literature|in[-\s]depth|"
    r"comprehensive|detailed|explain|discuss|compare|comparison|pros\s+and\s+cons|implications?|"
    r"trends?|factors|impact|advancements|strategies)\b",
    _I,
)
FIELDS_RE = re.compile(
    r"\(([^()]*,[^()]*)\)|\b(with|including)\s+(its|their|the)\b|\b(name|title|price|url|date|link)s?\s*(,|and)\s+\w+",
    _I,
)
TABLE_RE = re.compile(r"\b(table|spreadsheet|csv|json|columns?|rows?|chronological)\b", _I)
EXPLAIN_RE = re.compile(
    r"^\W*(why\b|how\s+(do|does|did|can|could|might|should|is|are|has|have)\b(?!\s+(many|much|long|old|far))"
    r"|what\s+(are|were)\s+the\s+(main\s+|key\s+|potential\s+)?(factors|effects|impacts?|implications|"
    r"challenges|benefits|risks|differences|roles?|mechanisms|advantages|trends|strategies|causes|reasons)\b"
    r"|what\s+(factors|role|impact|effect|mechanisms?|strategies)\b|to\s+what\s+extent\b"
    r"|in\s+what\s+ways\b)",
    _I,
)
KEYWORDS = {
    "search": r"who\s+(is|was|won|wrote|invented|founded)|what\s+(is|was)\s+the|when\s+(did|was|is|were)|"
    r"where\s+(is|was|are)|how\s+(many|much|old|tall|long|far)|what\s+year|which\s+(year|country|city)|"
    r"name\s+of|capital\s+of|population\s+of|born|founded|release\s+date|definition|meaning\s+of",
    "extract": r"extract|scrape|pull|parse|fetch|grab|from\s+(this|the)\s+(page|url|site|website|link)|"
    r"on\s+this\s+page|page\s+contents?|raw\s+(text|html)|html|markdown|json|fields?|"
    r"all\s+(the\s+)?(links|images|prices|titles|names|emails|entries|rows)",
    "research": KW_RESEARCH,
    "browse": r"click|log\s?in|sign\s?(in|up)|add\s+.{0,20}to\s+(the\s+|my\s+)?(cart|bag|basket|wishlist)|"
    r"check\s?out|fill\s+(in|out)|submit|navigate|go\s+to|book\s+a|reserve|filter|sort\s+by|select|"
    r"open\s+the|home\s?page|section|menu|cheapest|near\s+(me|\w+)|within\s+\d+\s+miles|"
    r"availab(le|ility)|in\s+stock",
}
KEYWORD_RE = {vertical: re.compile(rf"\b({pattern})\b", _I) for vertical, pattern in KEYWORDS.items()}
CLAUSE_RE = re.compile(
    r"[.?!;:\n]+|,\s*|\b(?:pls|plz|please|can\s+you|could\s+you|would\s+you|i\s+need\s+you\s+to|"
    r"i\s+want\s+you\s+to|i'?d\s+like\s+you\s+to|help\s+me|need\s+to|want\s+to|trying\s+to)\b",
    _I,
)
CONVERSATIONAL_RE = re.compile(r"^\W*(i|i'm|i've|i'd|im|we|we're|we've|my|our|me|hey|hi|hello|so|ok|okay)\b", _I)
STEPS_RE = re.compile(
    r"\b(then|after\s+that|afterwards|next|once\s+(you|it|that)|first|finally|step\s*\d|"
    r"and\s+(then\s+)?(click|open|go|select|add|enter|fill|submit|choose))\b",
    _I,
)
SENTENCE_SPLIT_RE = re.compile(r"[.?!]+\s")
TOPICS: list[tuple[str, str]] = [
    (
        "finance",
        r"stock|share\s+price|market\s+cap|revenue|earnings|profit|ipo|dividend|valuation|"
        r"invest\w*|fund(ing|raise|ed)?|nasdaq|nyse|s&p|ticker|quarterly|fiscal|10-k|10-q|sec\s+filing|"
        r"crypto|bitcoin|ethereum|interest\s+rate|inflation|gdp|bank|loan|mortgage|\$\s?\d",
    ),
    (
        "academic",
        r"paper|study|studies|journal|research(ers)?\b|arxiv|doi|citation|peer[-\s]review|thesis|"
        r"university|professor|phd|clinical\s+trial|meta[-\s]analysis|theorem|hypothesis|"
        r"protein|gene|molecul|species|physics|chemistry|biology",
    ),
    (
        "tech",
        r"software|api|sdk|github|python|javascript|java\b|code|library|framework|version\s+\d|"
        r"release\s+notes|documentation|docs\b|ai\b|llm|model|gpu|cpu|chip|app\b|android|ios\b|"
        r"linux|cloud|aws|database|open[-\s]source",
    ),
    (
        "shopping",
        r"price|cheapest|buy|deal|discount|coupon|in\s+stock|product|review(s)?\b|rating|"
        r"amazon|ebay|walmart|best\s+\w+\s+(for|under)|under\s+\$|shipping|cart|sku|brand",
    ),
    (
        "travel_local",
        r"hotel|flight|airline|airport|restaurant|near\s+me|near\s+\w+|directions|"
        r"opening\s+hours|museum|city\s+of|visit|tour|booking|reservation|weather",
    ),
    (
        "news_events",
        r"news|announce|election|president|minister|government|war|attack|crisis|"
        r"lawsuit|court|ruling|policy|regulation|law\b|bill\b|senate|congress|parliament",
    ),
    (
        "sports_ent",
        r"game|match|season|league|team|player|score|championship|olympic|world\s+cup|nba|nfl|"
        r"premier\s+league|movie|film|album|song|singer|actor|actress|series|episode|tv\s+show|"
        r"box\s+office|award|oscar|grammy|book|novel|author",
    ),
    (
        "people_org",
        r"\bceo\b|founder|who\s+(is|was)|biography|born|net\s+worth|company|headquarter|employees|"
        r"organi[sz]ation|startup|competitors?",
    ),
]
TOPIC_RE = [(name, re.compile(rf"\b({pattern})", _I)) for name, pattern in TOPICS]
NUMBER_RE = re.compile(
    r"\bhow\s+(many|much|long|old|tall|far|big|large|high)\b|\bwhat\s+(is|was|were|are)\s+the\s+"
    r"(number|amount|price|cost|percentage|rate|size|population|revenue|total|value|height|length)\b|"
    r"\b(number|count|percentage|amount)\s+of\b",
    _I,
)
DATE_RE = re.compile(r"\bwhen\b|\bwhat\s+(year|date|day|month)\b|\bwhich\s+(year|date|month)\b|\bdate\s+of\b", _I)
ENTITY_RE = re.compile(r"^\W*(who|whom|whose|which|where)\b|\bwhat\s+(is|was)\s+the\s+name\b|\bname\s+(of|the)\b", _I)
LIST_RE = re.compile(
    r"\b(list|all\s+(the\s+)?\w+s|every|each|top\s+\d+|\d+\s+(best|top|largest|biggest)|"
    r"compile|enumerate|table\s+of)\b",
    _I,
)
YESNO_RE = re.compile(r"^\W*(is|are|was|were|do|does|did|can|could|has|have|had|will|should)\b", _I)
ANSWER_EXPLAIN_RE = re.compile(
    r"\b(why|how\s+(do|does|did|can|could|to)|explain|analy[sz]e|compare|pros\s+and\s+cons|"
    r"impact|implications?|overview|summari[sz]e|report|discuss|evaluate)\b",
    _I,
)
CONSTRAINT_RE = re.compile(
    r"\b(between|before|after|since|during|until|from\s+\d|in\s+(19|20)\d{2}|"
    r"more\s+than|less\s+than|at\s+least|at\s+most|over\s+\$?\d|under\s+\$?\d|above|below|"
    r"excluding|except|without|only|must|within|per\b|located\s+in|based\s+in|headquartered\s+in)\b",
    _I,
)
SOURCE_REQ_RE = re.compile(
    r"\b(according\s+to|site:|from\s+(the\s+)?(official|wikipedia|sec|government|company)|"
    r"official\s+(site|website|source|page|data)|cite|citations?|sources?|primary\s+source|"
    r"on\s+(wikipedia|reddit|linkedin|github|amazon|imdb|youtube|twitter|x\.com))\b",
    _I,
)
DOMAIN_RE = re.compile(r"\b[\w-]+\.(com|org|gov|edu|io|net|co|ai)\b", _I)
RECENT_RE = re.compile(
    r"\b(today|tonight|yesterday|this\s+(week|month|year|quarter)|latest|current(ly)?|right\s+now|"
    r"as\s+of|recent(ly)?|newest|upcoming|20(25|26))\b",
    _I,
)
CAP_RE = re.compile(r"(?<![.?!]\s)(?<!^)\b[A-Z][\w&'-]+")
NUM_RE = re.compile(r"\b\d[\d,.]*\b")
FIELD_LIST_RE = re.compile(
    r"[:\-–—]\s*([^.?!]{3,})|\b(?:with|giving|including|showing|stating|and its|and their)\s+([^.?!]{3,})",  # noqa: RUF001
    _I,
)
FIELD_SPLIT_RE = re.compile(r",|\band\b|;")
DATE_RANGE_RE = re.compile(
    r"\bbetween\b.{1,60}\band\b|\bsince\s+(?:\d{4}|january|february|march|april|may|june|july|august|september|october|november|december)"
    r"|\bfrom\b.{1,40}\b(?:through|to|until)\b.{1,30}\d{4}|\bthrough\b\s+\S*\d|\bover the (?:past|last)\b",
    _I,
)
TABLE_ASK_RE = re.compile(r"\b(table|spreadsheet|csv|markdown|matrix|columns?)\b", _I)
EACH_EVERY_RE = re.compile(r"\b(each|every|per|for all|all the|all of the|complete list|full list|exhaustive)\b", _I)
HOP_RE = re.compile(r"\b(then|and then|after that|followed by|also|in addition|as well as|compare|versus|vs\.?)\b", _I)
SINGLE_FACT_RE = re.compile(
    r"^(?:as of [^,]+,\s*)?(what|who|which|when|where|how many|how much|in what|on what)\b"
    r"(?!.*\b(each|every|all|list)\b)",
    _I,
)
SENTENCE_END_RE = re.compile(r"(?<=[.?!])\s+")
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
"""A term of the model's TF-IDF: scikit-learn's default token pattern."""

OVR_URL_RE = re.compile(r"https?://[^/\s?#]+(?P<path>/[^\s?#]*)?(?P<query>\?\S*)?", _I)
OVR_FILE_RE = re.compile(r"\.(pdf|docx?|xlsx?|csv|pptx?|txt|json|xml|zip)$|/download|filename=", _I)
OVR_LEAF_EXT_RE = re.compile(r"\.(s?html?|php|aspx?|jsp|cfm)$", _I)
OVR_SEPARATORS_RE = re.compile(r"[-_]")
OVR_LONG_NUMBER_RE = re.compile(r"\d{4,}")
OVR_NAV_RE = re.compile(
    r"\b(find|locate|look\s+up|look\s+for|search\s+(for|the|its)|track\s+down|navigate|browse|dig\s+up|pull\s+up)\b", _I
)
OVR_SITE_CUE_RE = re.compile(
    r"https?://|www\.|\b[\w-]+\.(com|org|net|io|gov|edu|co|ai|social|uk|de|fr)\b"
    r"|\b(site|website|portal|homepage|home page|page)\b",
    _I,
)
OVR_USE_SITE_RE = re.compile(
    r"\buse\s+(the|its|their)\s+(site'?s?\s+)?(search|filter|filters|menu|navigation|search\s+bar)\b"
    r"|\bsearch\s+(the|its)\s+(site|website|catalog|database|archive)\b|\bclick\s+through\b",
    _I,
)
