"""HTTP fixture for the production Yandex adapter. Ranking does not see labels or case IDs."""
import base64
from collections import Counter
from html import escape
import json
import math
import re
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import httpx

from fact_agent.yandex import SEARCH_URL


def terms(text):
    return [w[:5] for w in re.findall(r"[а-яёa-z0-9]+", text.casefold())
            if len(w) >= 3 or w.isdecimal()]


class FixtureSearch:
    def __init__(self, docs):
        self.docs = list(docs.values())
        self.by_url = {doc["url"]: doc for doc in self.docs}
        self.words = [Counter(terms(" ".join([d["title"], *d["sentences"]]))) for d in self.docs]
        df = Counter(term for words in self.words for term in words)
        self.idf = {term: math.log(1 + len(docs)/n) for term, n in df.items()}

    def ranked(self, query):
        domain = re.search(r"\bsite:([^\s/]+)", query)
        keywords = set(terms(re.sub(r"\bsite:\S+", "", query)))
        scores = []
        for doc, words in zip(self.docs, self.words):
            host = urlsplit(doc["url"]).hostname
            if domain and host.removeprefix("www.") != domain[1].removeprefix("www."):
                continue
            score = sum(self.idf[w] * min(words[w], 2) for w in sorted(keywords & words.keys()))
            if score:
                scores.append((score, doc["url"], doc))
        return [doc for _, _, doc in sorted(scores, key=lambda x: (-x[0],x[1]))[:5]]

    def __call__(self, request):
        if str(request.url) == SEARCH_URL:
            query = json.loads(request.content)["query"]["queryText"]
            root = ET.Element("yandexsearch")
            response = ET.SubElement(root, "response")
            for doc in self.ranked(query):
                node = ET.SubElement(response, "doc")
                ET.SubElement(node, "url").text = doc["url"]
                ET.SubElement(node, "title").text = doc["title"]
                passages = ET.SubElement(node, "passages")
                best = max(doc["sentences"], key=lambda s: len(set(terms(s)) & set(terms(query))))
                ET.SubElement(passages, "passage").text = best
            return httpx.Response(200, json={"rawData":base64.b64encode(ET.tostring(root, encoding="utf-8")).decode()})
        doc = self.by_url[str(request.url)]
        content = "".join(f"<p>{escape(line)}</p>" for line in doc["sentences"])
        return httpx.Response(200, html=f'<html><meta charset="utf-8"><article><h1>{escape(doc["title"])}</h1>{content}</article></html>')
