# Local Docs Index

Эта папка в основном содержит upstream документацию `ggml-org/llama.cpp`. В этом форке она сохранена как технический справочник, но не является главным входом в проект.

Главные локальные документы разделены на короткие входные документы в корне и
специализированные материалы в `docs/local/`:

- `README.md` — обзор форка: результаты, сборка, запуск.
- `docs/HOW_IT_WORKS.md` — что форк меняет, что это даёт и чем выключается.
- `docs/RESULTS.md` — все замеры.
- `docs/build.md` — сборка Vulkan, ROCm и CPU.
- `docs/BACKENDS_AND_MODELS.md` — поддерживаемые бэкенды, модели и изображения.
- `docs/LESSONS.md` — факты о машине, ловушки измерений и кода.
- `DEFERRED.md` — что измерено и отложено.
- `AGENTS.md` — инструкции для AI-агентов.
- `UPSTREAM_SYNC.md` — как догонять upstream без импорта чужих docs/actions.
- `MTP.md` — заметки по Multi-Token Prediction.
- `QWEN_SPEED_RESEARCH.md` — план ускорений Qwen и внедрения MTP.
- `docs/research/README.md` — research hub для новых гипотез ускорения (после ngram/FlashAttention).
- `docs/local/BUILD_CHEATSHEET.md` — короткие команды сборки и минимальной
	проверки поддерживаемых бэкендов.

Исторические локальные заметки, которые больше не задают текущий контракт,
хранятся в `docs/local/archive/`. Их нельзя использовать вместо `AGENTS.md`,
активных research-notes или актуального кода.

При merge из upstream папка `docs/**` защищена через `.gitattributes` (`merge=ours`). Новые сведения из upstream docs переносить сюда вручную только если они реально нужны этому форку.
