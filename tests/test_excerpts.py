import base64
import unittest

import httpx

from fact_agent.excerpts import find_anchor, parse_html, select_excerpt, token_count
from fact_agent.settings import DEFAULT_WEB_HOSTS
from fact_agent.yandex import SEARCH_URL, Yandex, search_hits


def response_xml(docs):
    return {'rawData': base64.b64encode(f'<yandexsearch><response>{docs}</response></yandexsearch>'.encode()).decode()}


class ExcerptTests(unittest.TestCase):
    def test_passages_keep_highlighted_words_and_separate_fragments(self):
        hits = search_hits(response_xml('<doc><url>https://cbr.ru/a</url><title>Решение <hlword>банка</hlword></title>'
            '<passages><passage>Банк <hlword>сохранил</hlword> ставку.</passage><passage>Иные сведения.</passage></passages></doc>'))
        self.assertEqual(hits[0].passages, ('Банк сохранил ставку.', 'Иные сведения.'))
        self.assertEqual(hits[0].title, 'Решение банка')

    def test_300_tokens_each_side_and_original_coordinates(self):
        anchor = 'Банк России сохранил ключевую ставку на уровне 14%.'
        text = 'Предыдущий абзац с числами 123. ' * 500 + anchor + ' Следующий абзац. ' * 500
        excerpt, offset, info = select_excerpt(text, [anchor], ['ключевая ставка 14%'])
        self.assertEqual(info['method'], 'snippet_exact')
        self.assertIn(anchor, excerpt)
        self.assertEqual(text[offset:offset+len(excerpt)], excerpt)
        self.assertEqual(info['tokens_before'], 300)
        self.assertEqual(info['tokens_after'], 300)
        self.assertEqual(info['tokens_total'], token_count(excerpt))

    def test_normalization_keeps_source_typography_and_numbers(self):
        text = 'Банк\u00a0России сохранил ставку на уровне 14% \u2014 без изменений.'
        snippet = 'Банк России сохранил ставку на уровне 14% - без изменений.'
        excerpt, _, info = select_excerpt(text, [snippet])
        self.assertEqual(info['method'], 'snippet_normalized')
        self.assertEqual(excerpt, text)
        self.assertIsNone(find_anchor(text, [snippet.replace('14%', '15%')]))

    def test_non_contiguous_snippet_selects_real_piece_not_glued_text(self):
        first = 'Председатель банка выступил с заявлением.'
        last = 'Ключевая ставка сохранена на уровне 14%.'
        text = first + ' Промежуточный текст. ' * 900 + last
        excerpt, _, info = select_excerpt(text, [first+' … '+last], ['ключевая ставка 14%'])
        self.assertEqual(info['method'], 'snippet_fragment')
        self.assertIn(last, excerpt)
        self.assertNotIn(first, excerpt)

    def test_missing_snippet_is_explicit_fallback_not_evidence(self):
        text = 'На странице только сведения о погоде. ' * 100
        excerpt, _, info = select_excerpt(text, ['Банк России снизил ставку до 1%.'], ['погода'])
        self.assertFalse(info['snippet_matched'])
        self.assertEqual(info['method'], 'query_fallback')
        self.assertNotIn('ставку', excerpt)
        self.assertLessEqual(info['tokens_before'],300)
        self.assertLessEqual(info['tokens_after'],300)

    def test_parser_keeps_article_header_and_inline_number_but_removes_menu(self):
        html = '<html><meta charset=utf-8><body><nav>Меню: ставка 0%</nav><main><article><header><h1>Решение банка</h1></header><p>Ключевая ставка <b>14</b>,00%.</p><table><tr><th>Дата</th><th>Ставка</th></tr><tr><td>23.10.2026</td><td>14%</td></tr></table></article></main></body></html>'
        text, scope = parse_html(html.encode())
        self.assertEqual(scope, 'article')
        self.assertIn('Решение банка',text)
        self.assertIn('14,00%',text)
        self.assertIn('Дата Ставка\n23.10.2026 14%',text)
        self.assertNotIn('Меню',text)
        self.assertEqual(len(set(DEFAULT_WEB_HOSTS)),10)

    def test_parser_skips_teaser_article_and_finds_the_actual_story(self):
        passage = 'Совет директоров сохранил ключевую ставку на уровне 14%.'
        markup = f'<html><meta charset=utf-8><body><article>Подпишитесь на новости.</article><article><header>Решение</header><p>{passage}</p></article></body></html>'
        text, scope = parse_html(markup.encode(), [passage])
        self.assertEqual(scope, 'article')
        self.assertIn(passage, text)
        self.assertIn('Решение', text)
        self.assertNotIn('Подпишитесь', text)


class SnippetIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_snippets_survive_cache_and_duplicate_url_merge(self):
        url='https://cbr.ru/a'
        statement='Банк России сохранил ключевую ставку на уровне 14%.'
        def server(request):
            if request.method=='POST':
                doc=f'<doc><url>{url}</url><passages><passage>{statement}</passage></passages></doc>'
                return httpx.Response(200,json=response_xml(doc+doc))
            return httpx.Response(200,text=f'<html><meta charset=utf-8><article>{"Начало. "*3000}{statement}{" Конец."*1000}</article></html>',headers={'Content-Type':'text/html'})
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            web=Yandex(http,'key',None,{'cbr.ru'})
            for i in range(2):
                result=await web.search(['ставка 14%'],4,set())
                self.assertEqual(len(result.candidates),1)
                candidate=result.candidates[0]
                self.assertIn(statement,candidate.text)
                self.assertTrue(candidate.excerpt_info['snippet_matched'])
                self.assertEqual(result.steps[0]['cache'],'miss' if i==0 else 'hit')
                self.assertTrue(result.steps[-1]['excerpt']['snippet_matched'])
