# Аудит проекта `Testing` (LLM Prompt Studio)

Дата: 2026-12-11  
Актуальный проанализированный код: `Testing` @ `f8b54dd`  
Основная папка `comfyui_llm_prompt_studio` — старый срез v1.1.0, используется только как точка отката и в этом аудите не изменялась.

## 1. Методика и результаты проверки

- Прочитаны все Python-модули `Testing/`, JS-файлы `web/js/`, документация `README.md`, `readme_ru.md`, `CHANGELOG.md`, `changelog_ru.md`, `docs/QA_CHECKLIST.md`.
- Проверены входы/выходы ComfyUI-нод, контракты COMBO, ветки профилей моделей, кэши, работа с путями, HTTP-уровень, обработка ошибок и соответствие документации коду.
- `pyflakes` по пакету: только неиспользуемые импорты/константы, без синтаксических ошибок.
- Тесты: `py -3.14 -m pytest tests -q --disable-warnings --import-mode=importlib` → **306 passed, 3 skipped** (пропуски — тесты, которым нужен реальный `torch`/`safetensors`; в окружении стоит headless-заглушка).
- В рамках аудита код не изменялся; добавлен только этот файл.

## 2. Краткое резюме

### Критично (P0)

1. **Smart Multi-Clip полностью игнорирует `*_l`-тексты.** В `nodes/multi_clip.py:56-59` вычисляется `l = text_l if text_l else g`, но токенизируется только `g`; `l` дальше не используется. Для SDXL/Illustrious/Pony оба энкодера получают текст `g`, а отдельные `positive1_l`/`negative1_l` (и пары 2) молча теряются.
2. **`release_before_sample()` выгружает модель с пустым API-ключом.** `vram.py:108-122` вызывает `release_after_llm(None, server_url, "", ...)`. Если в LM Studio включена авторизация, `/api/v1/models/unload` возвращает 401, LLM остаётся в VRAM, а затем сэмплер может получить OOM.
3. **Документация в `readme_ru.md` описана для старой архитектуры.** Она до сих пор утверждает, что единственный источник промптов — `presets_default.json` (`readme_ru.md:95-96,152,156,544-547`), что стилей ~50 (`:67,:592`), что `generate_face_prompts` включён по умолчанию (`:253`, в коде `False`), что ≥7B получают `baseline + structured` (`:218`, в коде профиль `structured`), что Flux/SD3 форсируют no-negative независимо от `prompt_mode` (`:242,:369`) и что ручные значения виджетов Smart Parameters переопределяют рекомендацию (`:513-514`). Это не отдельные опечатки, а системное расхождение.
4. **GitHub всё ещё отдаёт старый коммит с ключом.** Force-push убрал файл из веток, но `16d39c4` по-прежнему доступен через GitHub API. Ключ нужно считать скомпрометированным; для полного удаления нужен GitHub Support (sensitive data removal) либо пересоздание репозитория. Кодом это не исправляется.

### Высокий приоритет (P1)

1. `Scene Builder` не перехватывает сетевые ошибки в field-retry, хотя Writer это делает (`scene_builder.py:324-345` против `writer.py:455-463`); один таймаут обрывает ноду.
2. `SmartParameters` при `family=auto` без `detected_family`/`ckpt` отдаёт 6 шагов: JS шлёт `auto`, `recommend()` считает это неизвестным семейством (`_distilled_presets.py:225-236`), но UI показывает 6 шагов до выполнения; backend позднее пересчитывает, поэтому UI и выполнение расходятся.
3. Небезопасная сборка путей к весам в самих нодах: `_latent_upscaler._resolve_path` (`:479-484`) и `_resolve_yolo*` в `face_detailer.py:420-467` склеивают имя из workflow с каталогом без `basename`/проверки выхода. `/model_classes` уже защищён в `server_routes.py`, но прямые вызовы — нет.
4. `Smart Loader` заявляет в README, что provenance отображается виджетом, но `detected_family_info` — это выходной слот, а не виджет (`smart_loader.py:38-41,124-126`); JS пытается записать в несуществующий виджет (`web/js/..._bridge.js:436-442`). Пользователь видит только заголовок.
5. `Smart Save` записывает параметры **первого** найденного сэмплера в графе (`model_meta.py:258`); при Hires Fix/Face Detailer это может быть hires- или face-сэмплер, а не базовый. Метаданные в имени/EXIF могут не соответствовать базовой генерации.
6. `use_preset_system_prompt`, `nsfw`, `cv_scene_hint`, `generate_face_prompts` и другие boolean-виджеты не проходят через `coerce_bool_widget`; при старом/сдвинутом `widgets_values` строка `"false"` или `""` может включить/выключить функцию неверно (`writer.py:263,331,337,340`). Через `coerce_bool_widget` обрабатывается только `release_vram_after_run` (`writer.py:291`).
7. Кэш моделей и смена ключей сервера: `_server_loaded` и `_rejected_v1_keys` используют raw `server_url`, а кэш моделей — нормализованный; варианты с завершающим `/` приводят к лишней выгрузке/загрузке и разным записям (`lm_http.py:57,80,904,1070`).
8. `ensure_model_loaded` вызывает `remember_model()` **до** успешной загрузки (`lm_http.py:1058`); неудачная/ошибочная модель остаётся в combo как валидная для offline-загрузки.

## 3. Функциональные ошибки и логические несоответствия

### 3.1 Smart Multi-Clip: потеря второго текста (P0)

`nodes/multi_clip.py:56-59`:

```python
def _encode_pair(clip, text_g, text_l, ...):
    g = text_g or ""
    l = text_l if text_l else g  # *_l falls back to *_g
    tokens = clip.tokenize(g)
```

Далее `l` не передаётся ни в `clip.tokenize`, ни в `encode_from_tokens`; `tokens["l"]` получается из токенов текста `g` (при наличии обоих ключей) или зеркалируется. Итог:

- `positive1_l`, `negative1_l`, `positive2_l`, `negative2_l` не влияют на результат;
- для SDXL/Pony/Illustrious оба энкодера получают один и тот же текст;
- тест `tests/test_multi_clip.py` не ловит баг, потому что везде передаёт одинаковые `g` и `l`.

**Рекомендация:** токенизировать оба текста отдельно и собирать `tokens["g"]` из `tg["g"]`, `tokens["l"]` из `tl["l"]`; для single-encoder CLIP — зеркалировать `g`/`l` после проверки ключей. Добавить тест с разными `g`/`l` и проверкой, что в `encode_from_tokens` уходят разные токены. Заодно пропускать кодирование полностью пустых пар (оптимизация).

### 3.2 `release_before_sample` и API-ключ (P0)

`vram.py:108-122` передаёт пустой ключ:

```python
release_after_llm(None, server_url, "", "before-sample")
```

`release_after_llm` → `release_model` → `unload_all_loaded(server_url, "")`; при включённом API key LM Studio вернёт 401. `wait_until_unloaded` также вызывается с пустым ключом и не может подтвердить выгрузку. Это проявляется именно в сценарии «LLM + diffusion в одной VRAM»: модель остаётся загруженной, и сэмплер падает по памяти.

**Рекомендация:** при `ensure_model_loaded`/`release_after_llm` запоминать ключ для сервера в памяти процесса (не на диск) или передавать ключ в `release_before_sample` из ноды. Добавить тест с фейковым сервером, требующим `Authorization`.

### 3.3 `Scene Builder`: field-retry без обработки сети (P1)

В Writer retry обёрнут в `try/except` (`writer.py:455-463`) и при ошибке логирует предупреждение и продолжает. В Scene Builder тот же вызов (`scene_builder.py:339-344`) не обёрнут: любой `requests`/таймаут прерывает ноду, хотя README обещает устойчивость к кратковременным сбоям. **Рекомендация:** повторить обработку Writer (или вынести общий helper retry).

### 3.4 Smart Parameters: UI и backend расходятся

- JS `autoFillParams` не передаёт `architecture` в `/llm_prompt_studio/sampler_params` (`web/js/..._bridge.js:38-62`), хотя route его поддерживает. Для Pony/Flux/SD3 UI может показать не те значения, которые выполнит backend.
- При `family=auto`, пустом `detected_family` и пустом `ckpt` route получает `auto`, `recommend()` → `_family_key` считает неизвестным и принудительно ставит 6 шагов (`_distilled_presets.py:235-236`). Backend `apply_parameters` при пустом ckpt определяет `base` и даёт 30 шагов. UI показывает 6, выполнение — 30.
- `_distilled_presets.recommend` при неизвестном семействе **сначала** применяет architecture override, затем `if not is_known: steps_t = 6`; для Flux/SD3 это затирает корректные 24/40 шагов. Нужно оставлять 6 только когда неизвестны и семейство, и архитектура.
- UI-синхронизация после выполнения опирается на событие `executed` у не-output ноды; в части версий ComfyUI оно может не приходить, тогда виджеты остаются старыми. Backend теперь авторитетен, поэтому выполнение корректно, но интерфейс может вводить в заблуждение.
- `_sp_dirty` не сбрасывается при смене preset/family, поэтому JS может больше никогда не обновлять «грязные» виджеты, хотя backend их игнорирует.

**Рекомендация:** передавать `architecture` в route; при `auto`/пустом ckpt явно резолвить `base`; сбрасывать dirty-флаги при смене preset; синхронизировать UI из `apply()` и/или явно помечать виджеты как display-only.

### 3.5 Smart Save: метаданные могут быть от неверного сэмплера (P1)

`model_meta.collect_generation_meta` берёт первый узел, в классе которого есть `sampler` (`model_meta.py:256-260`). В графе с `KSampler Hires Fix` и `Face Detailer` есть несколько таких узлов; порядок DFS/LIFO не гарантирует базовый. В результате `seed/steps/cfg/sampler_name` в имени файла и EXIF могут описывать hires/face-проход.

**Рекомендация:** выбирать сэмплер по цепочке `image → VAE Decode → sampler` с учётом `hires_enabled`/`FaceDetailer`, либо явно передавать `sampler_meta` в Smart Save. Добавить тест с двумя сэмплерами.

### 3.6 Face Detailer: пропуск крупных лиц (P1/UX)

`face_detailer.py:619-623`: если короткая сторона лица уже `>= guide_size`, нода **полностью пропускает** лицо (`return None`). На типичном изображении 1024×1024 лицо часто уже больше 512 px, поэтому Face Detailer визуально «ничего не делает», хотя пользователь ожидает рефайн без апскейла. Tooltip это описывает, но поведение противоречит названию ноды.

**Рекомендация:** при `short >= guide_size` не пропускать, а рефайнить кроп с `upscale=1.0` (или добавить отдельный флаг «refine large faces»). Также `face_idx += 1` выполняется даже когда `out is None` (`face_detailer.py:792`), из-за чего seed последующих лиц сдвигается; лучше увеличивать индекс только для обработанных лиц. `drop_size` фильтр применяется после gender-классификации (`:780`), поэтому модель пола тратит время на лица, которые всё равно отбрасываются.

### 3.7 Безопасность путей к весам (P1)

`server_routes._safe_model_path` закрывает `/model_classes`, но ноды используют собственные резолверы:

- `nodes/_latent_upscaler.py:479-484` — `os.path.join(PROJECT_ROOT, "models", "upscale_models", model_name)` без `basename`/commonpath;
- `face_detailer.py:420-467` — `_resolve_yolo`, `_resolve_yolo_seg`, `_resolve_yolo_gender` аналогично.

Значение `model_name` приходит из workflow; специально сформированный workflow с `..\..\..\some.pt` может заставить загрузить произвольный файл (для YOLO/torch это особенно опасно). Угроза локальная, но workflow часто передаются между пользователями.

**Рекомендация:** вынести общий `safe_local_model_path(root, name, exts)` с проверкой `basename`, расширения и `commonpath`, использовать во всех трёх местах.

### 3.8 Stale/non-boolean widgets (P1)

Writer `cv_scene_hint` (bool default True) при `""` выключается, а `release_vram_after_run` восстанавливается через `coerce_bool_widget`. При этом `nsfw`, `use_preset_system_prompt`, `generate_face_prompts` проверяются через `bool(...)`, поэтому строка `"false"`/`"0"` будет истинной. Аналогично `hires_enabled` в KSampler и `save_metadata_to_exif` в Smart Save не коэрсятся.

**Рекомендация:** использовать единый `coerce_bool_widget` для всех boolean-виджетов (или нормализовать `widgets_values` в `configure`).

### 3.9 Smart Loader: provenance не отображается

`smart_loader.py:124-126` отдаёт `ui.family_info`/`ui.architecture_info`, а `bridge.js:436-442` ищет виджеты `detected_family_info`/`detected_architecture_info`, которых нет в `INPUT_TYPES` (это выходные слоты). В результате `family_info` и `architecture_info` — мёртвые UI-данные; пользователь видит только `title`.

**Рекомендация:** либо добавить скрытые/read-only текстовые виджеты, либо явно показывать provenance в tooltip/title; убрать нерабочий JS.

### 3.10 Прочие логические несоответствия

- `Writer` применяет `disabled_in_no_negative_mode` только к основному пресету, но не к стилям из `blend_styles` (`nodes/writer.py:531-540`). В no-negative режиме «запрещённый» blend всё равно добавляет положительные теги.
- `blend_styles` обрезается до первых 3 элементов **до** отбрасывания основного/невалидных id (`styles.py` / `writer.py`); при `primary,typo,style3,style4` реально применится меньше стилей.
- `styles.resolve_style` при наследовании объединяет `system_prompt`/`system_prompt_suffix`, но `system_prompt_no_negative` родителя остаётся без дочерних дополнений (`styles.py:293-330`). В текущем каталоге `extends` не используется, но механизм заявлен в README и работает не полностью.
- `SmartParameters` combo содержит `base`, `AYS SDXL`, `GITS`; это рассчитано на studio `KSampler`. Для core `KSampler` тип COMBO/значения не совпадают; README теперь это упоминает, но интерфейс всё ещё позволяет подключить output к обычному KSampler.
- `KSampler Hires Fix` позволяет выбрать `"base"` на **базовом** sampler/scheduler; код молча подменяет его на `dpmpp_2m/karras`, что может удивить. Проще убрать `base` из базовых полей или явно писать об этом.
- `KSampler Hires Fix`: при `hires_upscale_type="latent (model)"` и `hires_latent_upscale_model="none"` используется скрытый `hires_upscale_method`; пользователь не видит, каким методом его апскейлят. `hires_latent_upscale_factor` показывается для `latent (model)`, но игнорируется при выбранной модели (`nodes/ksampler_hiresfix.py:72-85`, `web/js/..._bridge.js:136-145`).
- `Writer`/`Scene Builder` `prompt_mode` comment/README: `standard` теперь всегда оставляет negative, но в коде остались комментарии «Flux/SD3 may force» и README-строки, утверждающие обратное.
- `Scene Builder` stage 1 использует `DEFAULT_DESCRIBE` без reasoning/finish-инструкции; при `reasoning=on` в custom-профиле модель может вернуть reasoning-трейс в `description` (в старом коде был отдельный hint).
- `Critic` вызывает `model_architecture`/`model_param_count` даже при `load_model_profile="custom"` (`critic.py:138-140`), хотя результат не используется; лишний `/api/v1/models` в некоторых конфигурациях.
- `Critic` при батче изображений анализирует только первый кадр (`imaging.image_to_base64`), это нигде явно не помечено в интерфейсе (только warning в лог).
- `Critic` отдаёт `ui.scene_hint`, но `bridge.js` его не читает; мёртвый UI-канал.
- `release_after_llm` выгружает **все** модели сервера, независимо от `keep-loaded` другого узла; это осознанное поведение, но конфликтует с per-node `release_vram_after_run`.
- `SmartParameters`/`Smart Loader`/`MultiClip`/`Library Loader` не объявляют `hidden: {"unique_id": "UNIQUE_ID"}`, хотя принимают `unique_id`; в debug-логах id = `None`.
- `get_cached_models` и `maybe_unload_old` — фактически мёртвый публичный API (используются только в тестах); `maybe_unload_old` при этом не передаёт `api_key`.

## 4. Совместимость и миграции

- **Стили.** В 1.2.3 метки были `Category > Name`; сейчас combo снова `>`, резолвер принимает `>`, `/`, имя и id. Это исправлено, но:
  - `styles.ensure_styles_dir` добавляет только отсутствующие файлы и отсутствующие ключи `system_prompts.json` (`styles.py:57-115`); новые пресеты, добавленные в **существующий** direction-файл, не появятся у пользователя до «Reset Styles»;
  - ensure вызывается только из Writer (`nodes/writer.py:261`); Critic/Scene-only пользователь не получит пользовательскую копию/мерж;
  - README обещает «never overwritten»; фактически новые ключи добавляются, но существующие правки не перезаписываются — формулировку стоит уточнить.
- **widgets_values.** `configure` в `web/js/..._bridge.js:304-336` маппит значения позиционно и корректирует только `model` и `release_vram_after_run`. Любое добавление/удаление виджета в Writer/Scene/Critic сдвигает значения у старых workflow. Нужна миграция по имени/версии схемы (или object-сериализация), иначе старые сохранения будут молча получать чужие значения.
- **Stale workflow.** Удалённый `workflow/LLM Studio.json` был старым; README/QA не должны на него ссылаться. Проверено: ссылок на файл в документации не осталось.
- **Python 3.12/3.14.** В окружении `python` указывает на 3.12 без pytest; тесты запускаются `py -3.14 -m pytest`. QA-чеклист и CI стоит проверить на обе версии.

## 5. Документация: конкретные расхождения

### 5.1 `README.md` (EN)

- `:49` — «The widget shows the checkpoint's own family…»; фактического виджета нет (см. 3.9).
- `:72` — «`prompt_mode` is the sole control for the negative prompt»; в `auto` архитектура тоже может включить no-negative (`writer.py:314-322`). Формулировку нужно уточнить.
- `:255` и `:393` — «Flux and SD3 also force the no-negative path regardless of `prompt_mode`»; после исправления `standard` всегда оставляет negative. Это противоречит также `:222` в том же README.
- `:275-276` — retry «any `scene_name`…»; код больше не считает `scene_name` критичным (`parsing.py`).
- `:457` — «Any value you type manually overrides the recommendation»; для не-`user` пресетов backend теперь всегда использует рекомендацию (`smart_parameters.py:69-101`).
- `:459` — UI autofill не передаёт `architecture`; route поддерживает, но JS — нет.
- `:839-841` — «missing required fields (`positive`, `negative`, `scene_name`, and face fields…)»; код проверяет только `positive`/`negative`.
- `:286` — описание `use_preset_system_prompt` стоит согласовать с новым поведением «без пресета всегда используется `system_prompt`».
- `:640-646` — список ключей `Styles/system_prompts.json` не включает `composer_no_negative` (добавлен), `engineering_rules`, `schema_version`.
- `:103` — «On first run the whole Styles/ folder is copied»; ensure вызывается только Writer-нодой, а не любым первым запуском.

### 5.2 `readme_ru.md`

Требует полноценной синхронизации, а не точечных правок:

- `:67,:592` — «~50 стилей» (фактически 210);
- `:95-96` — «промпты только в `presets_default.json`, `prompts.json` удалён»; фактически основной источник — `Styles/system_prompts.json`;
- `:152,:156` — `presets_default.json` как «единственный источник истины»; это legacy fallback;
- `:218` — «≥7B получают `baseline` + structured»; код возвращает профиль `structured`;
- `:242,:369` — Flux/SD3 «принудительно включают режим без негатива независимо от `prompt_mode`»;
- `:253` — `generate_face_prompts` «по умолчанию вкл.»; в коде default `False` (`writer.py:106`);
- `:273` — «переопределяет system prompt, когда виджет оставлен по умолчанию»; семантика изменена на явный `use_preset_system_prompt`;
- `:513-514` — «любое значение вручную переопределяет рекомендацию»; неверно для `balanced/speed/quality`;
- `:544,:547` — раздел «`presets_default.json`» как единственный файл;
- `:753,:755` — retry на `scene_name`/face; код больше так не делает.

### 5.3 `docs/QA_CHECKLIST.md`

- Заголовок «v1.1.0»; текущий пакет — 1.2.3 + Unreleased.
- Строка 23: «defaults reproduce the old OpenAI `/chat/completions` behavior» — по умолчанию используется native v1 path.
- Строка 40 требует наличия `test_lm_http_stream.py`; такого файла в `tests/` нет.
- Проверить, что команда `pytest tests/` проходит не только в корне репозитория, но и в worktree `Testing` (в этой среде понадобился `--import-mode=importlib`).

### 5.4 CHANGELOG

- Записи о parent-folder detection в старых версиях исторически верны, но в `Unreleased` рядом с новым пунктом «parent folder removed» выглядят противоречиво; стоит явно разделить историю и текущее поведение.
- `:21` говорит, что `prompt_mode` — «sole control»; архитектурный `force_no_negative` в `auto` всё ещё влияет.

## 6. Производительность и оптимизация

1. **Кэшировать latent upscaler.** `latent_upscale_with_model` (`_latent_upscaler.py:498+`) создаёт и загружает сеть при каждом вызове; для нескольких hires-проходов это дорого. Кэш по `(path, device)` с ограничением размера.
2. **Haar cascade/gender/YOLO.** `_detect_haar` и `_face_count` создают `CascadeClassifier`/модель на каждый вызов; YOLO уже кэшируется, Haar — нет. Gender-классификация выполняется до `drop_size`; переставить фильтр.
3. **MultiClip:** не кодировать пустые пары; кэшировать пустые токены/эмбеддинги; не делать `clip.tokenize("")` для каждой пары.
4. **Статус сервера:** один общий poller на `server_url` вместо `setInterval` на каждую ноду (сейчас 3 с × Writer/Critic/Scene; при 5 нодах — 5 запросов каждые 3 с).
5. **Model cache:** `cached_model_list` читает JSON с диска при каждом `INPUT_TYPES`; использовать `_model_cache` с mtime/TTL, а диск — только при miss. `remember_model` и `cache_models` могут терять обновления при параллельных вызовах — добавить lock.
6. **LLM reload thrash:** Writer → Critic → Writer в auto-loop с `release_vram_after_run=True` выгружает/загружает модель на каждой ноде. Добавить «keep loaded for workflow» или release в конце пайплайна; сейчас документация это не объясняет.
7. **Smart Save metadata:** не обходить весь граф на каждый файл; кэшировать результат на `prompt`/`start_id`.
8. **Critic:** не запрашивать architecture/param_count при `custom`; не отправлять полный base64, если `vision_check=False` (сейчас image всё равно уходит в запрос).
9. **Face Detailer:** батчевая классификация gender, лог по фактически обработанным лицам, не считать лицо, которое пропущено по размеру.

## 7. Идеи новых функций

- **Multi-Clip:** сделать отдельный режим «same text for both encoders» и явную валидацию, чтобы пользователь видел, что `*_l` действительно используется; показывать предупреждение для single-encoder CLIP.
- **Smart Loader:** реальный provenance widget, badge «metadata / filename / override», показ классов YOLO/gender прямо в ноде.
- **Smart Parameters:** отображать таблицу рекомендации и причину («Flux base → euler/simple, 24 steps»), кнопку «Apply recommendation», режим «manual» с явным переключением preset.
- **Writer:** поиск/фильтр по 210 стилям, multi-select для `blend_styles` вместо свободного текста, preview собранного system prompt, предупреждение о неизвестных стилях, отображение тегов negative/face.
- **Scene Builder:** стили/`prompt_format`/`nsfw`/face-промпты, как у Writer; несколько вариантов описания; кэш описания по image hash.
- **Critic:** оценка по осям (fidelity/anatomy/style/composition), предложенный negative, best-of-N с сохранением лучшего, поддержка батча (сейчас только первый кадр).
- **Library:** теги/поиск, дата, seed, model, `scene_name`, импорт/экспорт, переименование/удаление, слияние дубликатов; сейчас только positive/negative/face.
- **Model management:** профили серверов (URL/ключ без сохранения), «Test connection», capability badges (vision/reasoning), кнопка очистки кэша моделей, предупреждение о выгрузке чужих моделей.
- **Face Detailer:** «refine large faces without upscaling», отдельный проход только для кожи/глаз, фильтр по батчу, кэш gender/YOLO.
- **Надёжность:** schema-versioned `widgets_values`, миграция старых workflow, единый `coerce_bool_widget`, безопасные локальные пути.
- **Тесты:** добавить сценарии из P0/P1 (MultiClip l/g, release с API key, stale widgets, `/sampler_params?family=auto`, path traversal, Smart Save sampler choice, docs-consistency check для README/RU).

## 8. Пробелы в тестах

Текущий набор силён по парсингу/профилям/HTTP, но не покрывает:

- разные `g`/`l` в MultiClip (сейчас тесты передают одинаковые тексты);
- `release_before_sample` с API-ключом;
- field-retry Scene Builder при сетевой ошибке;
- `SmartParameters` route `family=auto`/unknown без ckpt;
- `Smart Save` с двумя сэмплерами (hires/face);
- path traversal в `_resolve_path`/`_resolve_yolo`;
- boolean-виджеты со строковыми значениями/сдвинутым `widgets_values`;
- `detected_family_info`/`scene_hint` UI (сейчас мёртвые каналы);
- согласованность README/RU/QA с кодом (можно сделать doc-lint на ключевые строки/дефолты).

## 9. Рекомендуемый порядок работ

1. MultiClip `*_l` (P0, функциональная потеря данных).
2. API key в `release_before_sample` (P0, OOM при защищённом LM Studio).
3. Синхронизация RU-документации и исправление противоречий EN (P0/P1, вводит пользователей в заблуждение).
4. SmartParameters `auto`/unknown и передача `architecture` в JS (P1).
5. `Scene Builder` retry и безопасные пути к моделям (P1).
6. Smart Save sampler selection + bool-коэрсия (P1).
7. Миграция `widgets_values`/Styles (P1/P2).
8. Остальные UI/UX, кэши и тесты (P2).

## 10. Примечание по `main`

`D:\Projects\comfyui_llm_prompt_studio` — старый срез (v1.1.0) и намеренно не обновлялся. Найденные выше пункты относятся к `Testing`/`origin/Testing`. Если `main` используется для отката, переносить исправления туда не следует; откат должен оставаться на старом коде и старых данных, иначе теряется смысл контрольной точки.

## 11. Реализация варианта 1: не включать LoRA Smart Loader в имя файла

Статус: **реализовано в этапе 1**. При согласовании выбран вариант «только имя файла»:
`collect_generation_meta_split()` возвращает отдельные `filename_loras` / `all_loras`, поэтому LoRA
Smart Loader не попадает в имя, но сохраняется в EXIF. Ниже оставлен исходный план варианта 1;
расхождение с ним только в судьбе EXIF (по плану он тоже терял LoRA).

### 11.1. Причина

`collect_generation_meta()` (`model_meta.py:233-263`) складывает в `loras` **любой** `lora_name` из upstream-графа. У `LLMPromptStudioSmartLoader` есть вход `lora_name` (`smart_loader.py:27`), поэтому его LoRA всегда попадает:

- в базовое имя файла (`smart_save.py:105-112`);
- в EXIF (`smart_save.py:83-103`, строка `LoRA: ...`).

Дополнительно это затрагивает случаи, когда LoRA в Smart Loader фактически не применена (`apply_lora="never"` или чекпоинт уже дистиллирован), а также `lora_name="[none]"` — сейчас `none` может превратиться в часть имени файла.

### 11.2. Точка изменения

Минимальная правка — в `model_meta.collect_generation_meta`: при сборе `lora_name` пропускать этот ключ только у ноды `LLMPromptStudioSmartLoader`. Ноду целиком пропускать нельзя: из неё всё ещё нужен `ckpt_name` для имени файла.

Предлагаемый фрагмент (внутри цикла `for key, val in inputs.items()`):

```python
elif key == "lora_name" and isinstance(val, str):
    # Smart Loader already selects/loads the LoRA for the checkpoint; it is not a
    # standalone LoRA stack and should not define the output filename.
    if cls == "llmpromptstudiosmartloader":
        continue
    loras.append(val)
```

`cls` в этой функции уже нормализуется как `str(node.get("class_type", "")).lower()` (`model_meta.py:247`), поэтому сравнение с `"llmpromptstudiosmartloader"` корректно.

### 11.3. Что меняется

- `ckpt_name` из Smart Loader по-прежнему попадает в `ckpt` и в имя файла.
- LoRA из отдельных `LoraLoader` / `LoraLoaderModelOnly` продолжает попадать в имя.
- LoRA из Smart Loader исключается из `loras`, а значит и из имени, и из EXIF (список общий). Если LoRA должна остаться в EXIF, это уже вариант 3: нужен отдельный `filename_loras` / `all_loras`.
- База имени меняется: файлы с одинаковым prefix+checkpoint, но разными Smart Loader LoRA, теперь используют одно пространство имён и общий счётчик. Перезаписи не будет благодаря `O_EXCL` в `_next_path`, но нумерация может выглядеть непривычно.
- Новые виджеты/изменения схемы workflow не требуются — это важно, потому что `widgets_values` позиционные.

### 11.4. Тесты, которые нужно добавить

1. В prompt-графе есть `LLMPromptStudioSmartLoader` с `lora_name="styleA"` и `ckpt_name="modelX"` → `collect_generation_meta` возвращает `ckpt="modelX"`, `loras` без `styleA`.
2. Отдельный `LoraLoader` с `lora_name="detail"` → `detail` остаётся в `loras`.
3. Smart Loader с `lora_name="[none]"` → `[none]` не попадает в имя.
4. `Smart Save` с таким графом: имя файла содержит checkpoint/prefix, но не `styleA`; EXIF по варианту 1 тоже без `styleA`.
5. Если позже понадобится сохранять LoRA в EXIF, добавить тест на раздельные списки (вариант 3).

### 11.5. Ограничения варианта

- Это глобальное поведение: все Smart Save перестанут писать LoRA Smart Loader в имя. Если нужна обратная совместимость, потребуется виджет `include_smart_loader_lora` (вариант 2), но он добавляет новый widget и риск сдвига `widgets_values`.
- Если в будущем Smart Loader научится применять несколько LoRA или отдельный стек, фильтр по классу всё равно исключит их все; тогда понадобится более точный признак (например, `metadata_exclude=True` в самой ноде).
- Если LoRA Smart Loader должна оставаться в EXIF, вариант 1 нужно расширить до варианта 3: `collect_generation_meta` возвращает два списка, Smart Save использует один для имени и другой для метаданных.

## 12. Статус после реализации (2026-12-11)

Реализовано в `Testing` восемью коммитами:
`b5b1be2` (P0), `11851c1` (P1), `ea70d00` (widget schema / Styles upgrade), `c1141c6` (docs),
`9ff3fd1` (performance), `a57904c` (audit status), `797179c` (strict schemas/fallback/critic),
`e16d13c` (std outputs/batch warning). Все коммиты отправлены в `origin/Testing`.

Закрыто:
- MultiClip `*_l`; Smart Loader LoRA вне имени Smart Save (EXIF сохраняет LoRA);
- API key для `release_before_sample`; Scene Builder retry;
- Smart Parameters `auto`/architecture/unknown-family + std-выходы для core `KSampler`;
- Smart Save primary sampler; boolean coercion и безопасные локальные пути;
- Face Detailer native-scale refinement, drop_size до gender;
- blend/no-negative, style inheritance, normalized server keys и `remember_model` после загрузки;
- schema-versioned миграция `widgets_values` с seed control и тестами;
- Styles merge новых файлов/пресетов/ключей при импорте;
- EN/RU README и QA checklist синхронизированы;
- общий `/status` cache, model-list memo, latent-upscaler net cache, empty-conditioning reuse;
- strict JSON-схемы с `additionalProperties: false` и всеми required-полями;
- OpenAI fallback отбрасывает `top_k`/`repeat_penalty`; Critic не опрашивает architecture при `custom`;
- describe-hint в Scene Builder; hidden `unique_id` у MultiClip/LibraryLoader/Smart Loader;
- Critic предупреждает о батче в заголовке/консоли.

Проверка: `py -3.14 -m pytest tests -q --disable-warnings --import-mode=importlib` →
**324 passed, 3 skipped** (тесты, требующие real torch/safetensors).

Осталось:
- полноценная поэлементная оценка батча в Critic (сейчас только предупреждение и первый кадр);
- старый GitHub-коммит с ключом всё ещё доступен по SHA; ключ нужно отозвать, а для полного purge —
  GitHub Support/пересоздание репозитория (force-push не удаляет объект из GitHub сразу).
