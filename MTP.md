# MTP / Multi-Token Prediction Notes

**Актуально на 2026-12-29.** Страница начиналась как план от 2026-05-17; старые этапы ниже сохранены для истории.
NextN MTP работает с Qwen3.8 и Qwen4 на Vulkan и ROCm; запуск Qwen4 Q4: `.\serve.ps1 q4 -Mtp` или `./serve.sh q4 --mtp`.
На двух картах (ROCm, агентские сессии 2026-12-28) MTP ускоряет запись Qwen4 Q4 примерно в 1.5 раза, Qwen3.8 — в 1.7, NemoChonk — в 1.25 ([README](README.md#results));
по умолчанию рядом с MTP включён драфтер `ngram-v2` (D169), `--spec-type ngram-mod` выбирает прежний.
Скрипты выключают MTP и пишут об этом там, где он не помещается или не окупается: Qwen4 Q6 на двух картах, одна карта с экспертами на диске. На одной карте с ROCm Qwen4 пишет с ним быстрее
([R198](docs/research/experiments/R198_expert_pool.md)), а Qwen3.8 с контекстом от 64K включает его сам ([R216](docs/research/experiments/R216_drafts_by_groups_in_the_server.md)). Нужен GGUF с NextN tensors; у NemoChonk голова MTP лежит в отдельном файле.
При температуре выше 0 черновик и полная модель выбирают токены с одними и теми же случайными числами ([R225](docs/research/experiments/R225_shared_draws.md)): длинные черновики Qwen3.8 на одной карте дают 29 т/с вместо 11, распределение ответа не меняется. Там же следующий черновик пишется, пока проверяется предыдущий ([R228](docs/research/experiments/R228_check_beside_the_next_draft.md)): 31 т/с за 62K токенов и 22 за 250K.
Результаты и условия: [README](README.md#results), [RESULTS](docs/RESULTS.md#current-tables), [D164](docs/research/experiments/D164_fp8_cleanup_mtp_one_card.md), [D165](docs/research/experiments/D165_decode_research_plan.md); D148 упоминается в [D152](docs/research/experiments/D152_upstream_sync_ple_mtp_hnorm.md).

## Что такое MTP

MTP, Multi-Token Prediction, это вариант speculative decoding, где модель имеет встроенные головы/модули для предсказания нескольких следующих токенов. В отличие от классического speculative decoding, отдельная маленькая draft-модель не обязательна: MTP-enabled GGUF может сам генерировать draft-токены, а основная модель затем проверяет и принимает удачные токены пачкой.

Практический смысл: при достаточном acceptance rate ускоряется генерация. В замерах на двух картах 2026-12-15 на синтетических промптах Qwen4 Q4 получил 110 → 129 t/s на 8K и 106 → 138 на 64K (1.17x и 1.30x), а Qwen3.8 — 34 → 57 и 30 → 62 (1.68x и 2.05x); скорость чтения промпта менялась незначительно. Результат зависит от модели и задачи.

## Статус в llama.cpp (исторический срез)

В исторических проверках форка использовался experimental text-only path для Qwen3.5/3.6/3.8 MTP-enabled GGUF (Qwen3.8 проверен 2026-08-14). Текущий статус Qwen3.8 и Qwen4 указан выше.

Upstream работа на момент исследования:

- PR: `https://github.com/ggml-org/llama.cpp/pull/22673`
- Название: `llama + spec: MTP Support`
- Автор: `am17an`
- Статус на GitHub при проверке: Draft
- Дата PR: 2026-05-04

PR заявляет поддержку MTP heads и тесты на Qwen3.6 27B / Qwen3.6 35B-A3B. В описании PR показан steady-state acceptance около 72-75% с 3 draft tokens и wall time лучше baseline примерно в 2x на опубликованном benchmark.

## Статус в этом форке (исторический срез)

Локально реализовано:

- `--spec-type mtp` и совместимый alias `--spec-type draft-mtp`;
- Qwen3.5/Qwen3.6 MTP graph для dense и MoE вариантов;
- MTP context type (`LLAMA_CONTEXT_TYPE_MTP`) для построения только MTP decoder graph;
- server integration с text-only MTP и `set_mtp: MTP draft head registered`;
- default MTP path теперь создаёт MTP context из уже загруженной target model, без повторной загрузки MTP head model buffer.

## Текущий пример команды

```powershell
.\serve.ps1 q4 -Mtp
```

## Старый GUI (исторический план, 2026-05)

В старом GUI предполагалось проверять режим через `Launch Server -> Extra Arguments`:

```text
--spec-type mtp --spec-draft-n-max 3
```

## Модели (исторический план, 2026-05)

MTP не включается на любой GGUF. Нужен GGUF, в котором сохранены MTP/NextN tensors и модельная архитектура поддерживает такой режим. На момент исследования чаще всего упоминаются Qwen3.6 MTP variants:

- Qwen3.6-27B MTP GGUF.
- Qwen3.6-35B-A3B MTP GGUF.

Для RX 9070 XT 16 GB начинать лучше с Q4/IQ4 quant, `-np 1`, `-c 32768`, `--cache-type-k q8_0 --cache-type-v q8_0`. Если VRAM тесно, снижать context и переходить на `q4_0` KV.

## Риски

- PR был draft при проверке, значит API/аргументы могут измениться.
- MTP может конфликтовать с multimodal/vision путём. В community notes встречались предупреждения, что vision + MTP может падать на конкретных сборках PR.
- Ускорение зависит от acceptance rate. Для некоторых задач и prompt-стилей прирост может быть меньше.
- Для ROCm/RDNA4 обязательно проверять не только старт сервера, но и длинную генерацию без memory faults.

## План внедрения в форк (исторический, 2026-05)

1. Не включать MTP UI как стабильный режим, пока upstream PR не будет либо смержен, либо локально протестирован.
2. Подтянуть MTP в отдельную ветку, не смешивая с GUI-документацией.
3. Собрать ROCm и CPU sanity build.
4. Проверить запуск без MTP.
5. Проверить запуск с MTP-enabled GGUF и `--spec-type mtp --spec-draft-n-max 3`.
6. Сравнить tokens/sec на одинаковом prompt с MTP и без MTP.
7. Только после успешного теста добавить GUI-переключатель:
   - `Speculative Type: none / draft / ngram / mtp`
   - `MTP draft tokens`
   - warning, если выбран multimodal/vision
   - warning, если сборка сервера не поддерживает MTP

Более подробная карта портирования и Qwen speed roadmap: [QWEN_SPEED_RESEARCH.md](QWEN_SPEED_RESEARCH.md).

## Источники

- GitHub PR `ggml-org/llama.cpp#22673`: `https://github.com/ggml-org/llama.cpp/pull/22673`
- Upstream speculative decoding docs: `https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md`
- NVIDIA Megatron MTP overview: `https://docs.nvidia.com/nemo/megatron-bridge/nightly/training/multi-token-prediction.html`
