"""Tests for Hindi, English, and Hinglish search and intent detection."""

from pathlib import Path

from app.article_service import ArticleService
from app.search_engine import ArticleSearchEngine, detect_intent, detect_language, romanize_devanagari


def _load_articles():
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_articles.json"
    return ArticleService._load_sample_articles(sample_path)


def test_romanize_devanagari():
    assert "bihar" in romanize_devanagari("बिहार")
    assert "modi" in romanize_devanagari("मोदी")
    assert "sansad" in romanize_devanagari("संसद")


def test_language_detection():
    assert detect_language("बिहार में नई ट्रेन") == "hi"
    assert detect_language("Bihar mein nayi train kaun si aayi?") == "hinglish"
    assert detect_language("mujhe paso ka news chahiye") == "hinglish"
    assert detect_language("Who won Bigg Boss 20?") == "en"
    assert detect_language("hello", override="hi") == "hi"


def test_intent_detection():
    assert detect_intent("नमस्ते")[0] == "greeting"
    assert detect_intent("hello")[0] == "greeting"
    assert detect_intent("today news")[0] == "latest"
    assert detect_intent("latest news")[0] == "latest"
    assert detect_intent("aaj ki khabar")[0] == "latest"
    assert detect_intent("aaj ka taja khabar kiya he")[0] == "latest"
    assert detect_intent("mujhe paso ka news chahiye")[0] == "latest"
    assert detect_intent("mujhe 12 dec ka news chahiye")[0] == "latest"
    assert detect_intent("hello today news")[0] == "latest"
    assert detect_intent("breaking news dikhao")[0] == "breaking"
    assert detect_intent("what is the brenking news")[0] == "breaking"
    assert detect_intent("brenking news of surat")[0] == "search"
    assert detect_intent("live update")[0] == "live"
    assert detect_intent("live news of surat")[0] == "search"
    assert detect_intent("politics news") == ("category", "politics")
    assert detect_intent("khel") == ("category", "sports")
    assert detect_intent("खेल") == ("category", "sports")
    assert detect_intent("sports news") == ("category", "sports")
    assert detect_intent("education news") == ("category", "education")
    assert detect_intent("UP crime news") == ("search", "crime-kanun")
    assert detect_intent("लाइफस्टाइल की खबरें दिखाओ", category_filter="life-style") == ("category", "life-style")
    assert detect_intent("lifestyle news") == ("category", "life-style")
    assert detect_intent("Bihar train news")[0] == "search"


def test_multilingual_search_accuracy():
    articles = _load_articles()
    engine = ArticleSearchEngine()

    # English query -> Bihar Amrit Bharat train article (6057)
    res_en = engine.search(articles, "new railway train for Bihar and Gujarat")
    assert res_en and res_en[0][0].id == 6057

    # Hinglish query -> Bigg Boss 20 winner article (6055)
    res_hinglish = engine.search(articles, "Bigg Boss 20 kaun jeeta prize money")
    assert res_hinglish and res_hinglish[0][0].id == 6055

    # Hindi query -> Stock market article (6053)
    res_hi = engine.search(articles, "सेंसेक्स और निफ्टी शेयर बाजार")
    assert res_hi and res_hi[0][0].id == 6053

    # English query -> Calcutta High Court divorce article (6050)
    res_court = engine.search(articles, "Calcutta High Court wife stay matrimonial home divorce")
    assert res_court and res_court[0][0].id == 6050

    # English plural/synonym query -> Court verdict/ruling article (6050)
    res_ruling = engine.search(articles, "courts ruling")
    assert res_ruling and res_ruling[0][0].id == 6050

    # Hinglish query -> 92 crore cyber fraud BCCI article (6051)
    res_cyber = engine.search(articles, "Pune bank cyber fraud BCCI")
    assert res_cyber and res_cyber[0][0].id == 6051

    # Unrelated price/prize queries must NOT false-positive match Bigg Boss prize money
    assert engine.search(articles, "Today gold prize") == []
    assert engine.search(articles, "Today gold price") == []

    # Short ASCII tokens like 'so' / 'ai' must NOT substring-match 'some' or Hindi 'hai'
    some_art = ArticleSearchEngine()
    from app.article_service import normalize_article
    dummy = normalize_article(
        {
            "id": 4847,
            "title": "some minor change",
            "description": "<p>ईरान बहरीन में हमला कर चुका है।</p>",
            "full_url": "https://rsamachar.com/life-style/news/4847",
            "category": {"name": "लाइफस्टाइल", "slug": "life-style"},
        }
    )
    assert some_art.search([dummy], "So why is Ai chabot") == []

    # 'UP' query should match Hindi Uttar Pradesh / UP news
    up_art = normalize_article(
        {
            "id": 4709,
            "title": "यूपी में मौसम का बदला मिजाज, लखनऊ में बारिश के आसार",
            "description": "<p>उत्तर प्रदेश के कई जिलों में बारिश हो सकती है।</p>",
            "full_url": "https://rsamachar.com/national/news/4709",
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )
    res_up = some_art.search([up_art], "mujhe UP ka news chahiye")
    assert res_up and res_up[0][0].id == 4709

    # 'brenking news of surat' should search Surat (6057/6056) and NOT return non-Surat articles
    res_surat = engine.search(articles, "brenking news of surat")
    assert res_surat and res_surat[0][0].id == 6056

    # State + category ('UP crime news') and 'education news' should match relevant Hindi articles
    crime_up_art = normalize_article(
        {
            "id": 9101,
            "title": "कानपुर में पुलिस ने दो आरोपियों को किया गिरफ्तार",
            "description": "<p>यूपी पुलिस की कार्रवाई जारी है।</p>",
            "full_url": "https://rsamachar.com/crime-kanun/news/9101",
            "category": {"name": "क्राइम-कानून", "slug": "crime-kanun"},
        }
    )
    res_up_crime = some_art.search([crime_up_art], "UP crime news")
    assert res_up_crime and res_up_crime[0][0].id == 9101

    edu_art = normalize_article(
        {
            "id": 9102,
            "title": "बोर्ड परीक्षा और स्कूल छात्रों के लिए नया अपडेट",
            "description": "<p>शिक्षा विभाग ने नया कार्यक्रम जारी किया।</p>",
            "full_url": "https://rsamachar.com/national/news/9102",
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )
    res_edu = some_art.search([edu_art], "education news")
    assert res_edu and res_edu[0][0].id == 9102

    # Cricket query 'ind vs SL t20 odisah match' must NOT false-match IndiGo / Air India flight news
    indigo_art = normalize_article(
        {
            "id": 9103,
            "title": "श्रीनगर एयरपोर्ट पर रात की उड़ानों पर रोक, IndiGo और Air India Express की कई फ्लाइट्स रद्द",
            "description": "<p>जम्मू-कश्मीर में भारी बर्फबारी के कारण IndiGo और Air India Express की उड़ानें रद्द।</p>",
            "full_url": "https://rsamachar.com/business/news/9103",
            "category": {"name": "बिजनेस", "slug": "business"},
        }
    )
    assert some_art.search([indigo_art], "ind vs SL t20 odisah match") == []
