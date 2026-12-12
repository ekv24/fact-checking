"""Черновик разметки: LLM выделяет тезисы из сырой новости, человек или сильная модель ставит метки."""
from fact_agent.contracts import Extraction
from fact_agent.llm import StageError

from .sheet import draft_rows

INSTRUCTION = (
    "Ты помогаешь размечать датасет для проверки фактов. Выдели из новости проверяемые тезисы "
    "и отдельно мнения и непроверяемые высказывания. quote копируй из текста дословно, одним "
    "непрерывным фрагментом. text сделай самодостаточным: добавь субъект и период, если они "
    "понятны из новости. kind=fact только для утверждения, которое можно подтвердить или "
    "опровергнуть по открытым источникам. Не больше шести тезисов, начиная с самых важных.")


async def draft_news(llm, news):
    """Возвращает строки таблицы; тезисы с недословной цитатой отбрасываются."""
    try:
        extraction = await llm.ask(Extraction, INSTRUCTION,
                                   {"input_text": news["text"], "published_at": news.get("published_at")})
    except StageError as exc:
        return [], str(exc)
    claims = [c.model_dump() for c in extraction.claims if c.quote in news["text"]]
    return draft_rows(news, claims), None
