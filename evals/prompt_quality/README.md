# Сравнение промптов Qwen3.8

Разметка, состав dev/holdout, критерий выбора и ограничения описаны в [протоколе](../../reports/prompt-eval/protocol.md). `baseline.json` сохраняет исходные инструкции из кода. `sgr1.json` содержит добавления к исходным инструкциям для каждого этапа. Общий системный суффикс и JSON Schema строит `NeuralDeep.ask`.

Для воспроизведения поднимите локальный OpenAI-совместимый сервер llama.cpp b13023 с файлом `Qwen3.8-27B-UD-Q3_K_XL.gguf` из ревизии `4af51b3542f775b0a8e4b310bfb3f17e01c306c9` репозитория `unsloth/Qwen3.8-27B-GGUF`. Сервер эксперимента использует loopback, порт 18197, псевдоним модели `qwen3.8-eval`, один слот и режим `--reasoning off`. Режим старта и параметры конкретного прогона см. в отчёте. Запускать команды из корня проекта в его Python-окружении.

```powershell
python -m evals.prompt_quality.run baseline dev
python -m evals.prompt_quality.run sgr1 dev
python -m evals.prompt_quality.run sgr2 dev
python -m evals.prompt_quality.select_version
python -m evals.prompt_quality.summarize
```

Для контрольного сравнения укажите `holdout` вместо `dev`. `python -m evals.prompt_quality.isolated VERSION` проверяет EvidenceBatch на фиксированных входах. `python -m evals.prompt_quality.archive_check VERSION` использует сохранённые в рабочей копии HTML и журнал прежней выдачи. `python -m evals.prompt_quality.report SELECTED_VERSION` собирает HTML, машиночитаемые метрики и архив результатов. Сырые ответы и входы каждого успешного или незавершённого задания лежат в `.scratch/data-eval/prompt-lab/runs/`. Повторный запуск пропускает готовые файлы той же версии. После изменения инструкций используйте новый идентификатор эксперимента.

Фикстура поисковой выдачи ранжирует документы только по тексту запроса и содержанию корпуса и передаёт их через настоящий Yandex-адаптер. Для синтетических публикаций используется домен `bulletin.test`. Смысл финального вердикта проверяется по эталонной карточке и деталям доказательства. Результаты для локальной квантизации относятся к выбранному backend и версии корпуса.

Версия sgr2 — эксперимент с изменением только EvidenceBatch. Для прямого сравнения на живом поиске служит отдельная команда `python -m evals.prompt_quality.live_search sgr1 --live`. Она читает готовые запросы из H01 и H02 двух версий и резервирует максимум четыре обращения к Yandex Search API на каталог эксперимента. Основной стенд работает без ключей API. Для проверки включённых в агент инструкций команда `python -m evals.prompt_quality.verify_prompts` воспроизводит ответы из журналов и сравнивает каждый фактический запрос и итоговую карточку.

Параметры локального сервера: `llama-server -m <путь-к-GGUF> --host 127.0.0.1 --port 18197 --alias qwen3.8-eval --reasoning off --parallel 1 -c 12288 --device Vulkan0 -ngl auto --no-webui --jinja`. SHA-256 весов: `7b20f0679da6f5c6ec7971e241630f44fe1e123e5c99bfea90c433268b355723`. [Ревизия GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9).
