"""Locate a search passage in source text and retain 300 Qwen tokens on each side."""
from functools import lru_cache
import re

from bs4 import BeautifulSoup
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Tokenizer


TOKENIZER_ID = "Qwen/Qwen3.8-27B"
TOKENIZER_REVISION = "366a23fd246985933964e9d21ac63eb3a93190ab"
CONTEXT_TOKENS = 300


@lru_cache(maxsize=1)
def tokenizer():
    args = dict(repo_id=TOKENIZER_ID, filename="tokenizer.json", revision=TOKENIZER_REVISION)
    try:
        path = hf_hub_download(**args, local_files_only=True)
    except LocalEntryNotFoundError:
        path = hf_hub_download(**args)
    return Tokenizer.from_file(path)


def token_count(text):
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


def normalized(text):
    """Normalize typography for matching, retaining original character coordinates."""
    out, positions = [], []
    table = str.maketrans({'ё': 'е', 'Ё': 'е', '«': '"', '»': '"', '“': '"', '”': '"',
                          '–': '-', '\u2014': '-', '−': '-'})
    for i, char in enumerate(text):
        if char in '\u00ad\u200b\ufeff':
            continue
        for value in char.translate(table).casefold():
            value = ' ' if value.isspace() else value
            if value == ' ' and (not out or out[-1] == ' '):
                continue
            out.append(value)
            positions.append(i)
    if out and out[-1] == ' ':
        out.pop(); positions.pop()
    return ''.join(out), positions


def terms(text):
    return {word[:5] for word in re.findall(r'[^\W_]+', text.casefold())
            if len(word) >= 3 or word.isdecimal()}


def find_anchor(text, passages, queries=()):
    normalized_text, positions = normalized(text)
    keywords = terms(' '.join(queries))
    matches = []
    for passage in dict.fromkeys(passages):
        # A snippet can concatenate distant fragments; never glue them into source evidence.
        parts = re.split(r'(?:\.{3}|…)', passage)
        variants = [(passage, True)] + [(part, False) for part in parts]
        variants += [(sentence, False) for part in parts
                     for sentence in re.split(r'(?<=[.!?])\s+', part)]
        checked = set()
        for value, whole in variants:
            needle, _ = normalized(value)
            if needle in checked or len(needle) < 20 or len(needle.split()) < 3:
                continue
            checked.add(needle)
            at = normalized_text.find(needle)
            if at < 0:
                continue
            start, end = positions[at], positions[at + len(needle) - 1] + 1
            overlap = keywords & terms(needle)
            score = sum(2 if word.isdecimal() else 1 for word in overlap)
            method = 'snippet_exact' if whole and text[start:end] == passage else (
                'snippet_normalized' if whole else 'snippet_fragment')
            matches.append(((score, len(needle), whole), start, end, passage, method))
    if not matches:
        return None
    _, start, end, passage, method = max(matches, key=lambda match: match[0])
    return start, end, passage, method


def parse_html(blob, passages=(), queries=()):
    soup = BeautifulSoup(blob, 'html.parser')
    for tag in list(soup.select('script, style, nav, footer, aside, noscript, form, svg, [hidden], [aria-hidden="true"]')):
        if tag.parent is not None:
            tag.decompose()
    # Preserve inline words/numbers and titles inside article headers. Separate blocks/cells.
    for tag in soup.find_all(['p', 'div', 'section', 'article', 'main', 'header', 'h1', 'h2', 'h3', 'li', 'tr', 'br']):
        tag.insert_before('\n'); tag.insert_after('\n')
    for tag in soup.find_all(['td', 'th']):
        tag.insert_after('\t')
    scopes, used = [], set()
    for selector in ('[itemprop="articleBody"]', '.article__body', '.article__boxes', 'article', 'main', 'body'):
        for node in soup.select(selector):
            if id(node) in used:
                continue
            used.add(id(node))
            lines = [re.sub(r'[^\S\n]+', ' ', line).strip() for line in node.get_text().splitlines()]
            text = '\n'.join(line for line in lines if line)
            if text:
                scopes.append((text, selector))
    if not scopes:
        return soup.get_text(' ', strip=True), 'document'
    # Prefer the narrowest semantic container that actually contains a search passage.
    for text, selector in scopes:
        if find_anchor(text, passages, queries):
            return text, selector
    return scopes[0]


def context_window(text, start, end):
    encoder = tokenizer()
    left = encoder.encode(text[:start], add_special_tokens=False).offsets
    right = encoder.encode(text[end:], add_special_tokens=False).offsets
    begin = left[-CONTEXT_TOKENS][0] if len(left) > CONTEXT_TOKENS else 0
    finish = end + right[CONTEXT_TOKENS - 1][1] if len(right) > CONTEXT_TOKENS else len(text)
    # Byte-level tokens can share a Unicode character. Keep valid characters and the budget.
    while begin < start and token_count(text[begin:start]) > CONTEXT_TOKENS:
        begin += 1
    while finish > end and token_count(text[end:finish]) > CONTEXT_TOKENS:
        finish -= 1
    return begin, finish


def select_excerpt(text, passages=(), queries=()):
    anchor = find_anchor(text, passages, queries)
    if anchor:
        start, end, passage, method = anchor
    else:
        keywords = terms(' '.join(queries))
        scores = [(len(keywords & terms(text[i:i + 500])), i) for i in range(0, len(text), 250)]
        best = max(scores, key=lambda pair: pair[0])[1] if scores else 0
        start = end = min(best + 250, len(text)) if keywords and any(score for score, _ in scores) else 0
        passage, method = None, 'query_fallback' if passages else 'no_snippet_fallback'
    begin, finish = context_window(text, start, end)
    excerpt = text[begin:finish]
    info = dict(method=method, snippet_matched=bool(anchor), search_passage=passage,
                anchor_span=[start, end] if anchor else None,
                excerpt_span=[begin, finish],
                tokens_before=token_count(text[begin:start]), tokens_anchor=token_count(text[start:end]),
                tokens_after=token_count(text[end:finish]), tokens_total=token_count(excerpt),
                tokenizer=TOKENIZER_ID, tokenizer_revision=TOKENIZER_REVISION)
    return excerpt, begin, info
