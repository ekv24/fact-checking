import os


DEFAULT_WEB_HOSTS = (
    "cbr.ru", "www.cbr.ru", "rosstat.gov.ru", "government.ru", "tass.ru",
    "ria.ru", "interfax.ru", "www.rbc.ru", "www.kommersant.ru", "www.vedomosti.ru",
)
MAX_ROUNDS = 3


def registry(key, default=""):
    values = (v.strip().lower() for v in os.getenv(key, default).split(","))
    return list(dict.fromkeys(v for v in values if v))
