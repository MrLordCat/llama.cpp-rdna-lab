# Results Log

## 2026-11-29 — D144, сравнение Vulkan L1–L3 до и после синхронизации

- 24 прогона на двух RX 9070 XT с Qwen3.8-27B UD Q4_K_M,
  f8 KV, Vulkan SDK 1.4.363.1 и сплитом 60/40. Обе сборки используют
  исправленную предконверсию KV. По два прогона на сборку в каждом режиме.
- Без MTP сквозная скорость выросла на 1,99% / 2,14% / 1,70% для L1–L3.
  С MTP n3 прирост составил 4,66% / 8,37% / 4,29%, а decode вырос
  до 34,56 / 38,29 / 33,86 ток/с.
  [Абсолютные скорости и условия](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#vulkan-l1-to-l3-before-and-after-synchronization).

## 2026-11-29 — D144, финальные сборки и Vulkan SDK 1.4.363.1

- На Qwen3.8-27B UD Q4_K_M с 30 609 токенами, 49 152 контекста, f8 KV
  и MTP n3 Vulkan получил +2,97% prefill, +22,84% decode и +8,03%
  сквозной скорости. Принятие MTP выросло с 147/320 до 170/255.
  ROCm 10.2 показал +0,31%, −2,22% и −0,37% соответственно при
  совпадении ответа и принятии 166/264. По два запуска на вариант
  и одна версия инструментария в каждой паре.
  [Итоговые замеры](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#final-comparison-with-matched-toolchains).
- Исправлен расчёт числа рабочих групп в Vulkan Flash Attention.
  Конверсия q8_0 и f8 теперь обрабатывает весь физический диапазон KV
  с сохранением шагов между токенами и головами. После исправления
  прошли 42/42 проверки формы с Q=75 и два новых f8-теста на каждой карте.
  [Причина и проверка](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#vulkan-flash-attention-kv-preconversion).
- Tiled concat включён по умолчанию на Navi 48 с драйвером AMD.
  С исправленным KV он дал +1,96% сквозной скорости на L0 и +2,11%
  на L2 при совпадении ответов и MTP. Chunked GDN доступен по флагу
  и показал −1,69% и −0,45% на тех же запросах. ROCm M-RoPE остался
  опциональным после четырёх прогонов с совпавшими vision-ответами.
  [Повторные замеры](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#individual-candidates-after-the-kv-fix).

## 2026-11-29 — D144, разбор Vulkan large-tile split-K

- На 98 304 контекста с порядком `Vulkan1,Vulkan0` деление
  `40,60` увеличило нагрузку на Vulkan0. При `60,40` веса и
  основной KV на Vulkan0 снизились с 13 283 до 9 022 МиБ, а
  четыре прогона L1/L3 завершились. Плитка 64×64 дала −0,79%
  сквозной скорости на L1 и −0,32% на L3 при совпадении ответов
  и MTP. Вариант остался в диагностической сборке.
  [Размещение и результаты](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#device-placement-at-98304-allocated-context).
- Сверка полных маршрутов двух архивных MTP-пар подтвердила все
  130 переключений в последнем 256-токенном батче. В основной части
  prefill и на том же запросе без MTP число K-партиций совпало.
  Диагностическая плитка 64×64 с одной K-партицией при
  `-dev Vulkan1,Vulkan0 -ts 45,55` дала +1,75% prefill и +1,27%
  сквозной скорости на L2 в серии off/on/on/off. MTP acceptance
  остался 172/249. Хеши ответов совпали на L0, L2 и в двух
  заданиях на извлечение фактов. Оба задания прошли во всех прогонах.
  [Замеры и сверка маршрутов](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#retiling-the-mtp-tail-with-a-single-k-partition).
- Удалена экспериментальная эвристика large-tile split-K. В
  повторе off/on/on/off на L2 флаг дал −0,28% prefill, −19,91%
  decode и −6,47% сквозной скорости. Принятие draft-токенов
  упало с 172/249 до 148/318. Оба прогона с флагом повторили
  ложный ответ об отсутствии контекста. Два других запроса
  на извлечение фактов из длинного текста прошли в обеих ветках.
  После удаления эвристики сборка с прежней переменной окружения
  повторила все четыре хеша ответов и MTP acceptance контроля.
  На каждой карте прошли 13/13 затронутых матмулов и 2/2 теста small-N.
  [Решение и замеры](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#large-tile-split-k-decision).
- При FP32-накоплении и переключении только FFN down относительное
  L2-расхождение последней строки выросло с 1,60e-6 после первого
  слоя до 18,35% после последнего. До первого FFN три проверенные
  строки attention residual совпали. Трасса воспроизвела исходные
  логиты первого токена и хеши ответов.
  [Трасса по слоям](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#how-the-ffn-difference-reaches-the-logits).
- На финальной Vulkan-сборке large-tile split-K переключил 130
  матмулов с N=255/256 на три K-партиции в 256-токенном хвосте
  prefill MTP. Первый жадный токен изменился с `The` на `Let`
  ещё до верификации черновика. Без MTP маршруты и все 64 выходных
  токена совпали на том же запросе. Все 13 затронутых сочетаний
  типов и размеров прошли отдельное сравнение с CPU на обеих картах
  при каждом значении флага.
- На финальном A/B время генерации выросло с 6,66 до 8,45 с. Число
  выданных токенов за вычетом принятых draft-токенов выросло с 86 до
  107. Время на единицу этого счётчика изменилось с 77,43 до 78,97 мс.
  Основная часть просадки совпадает с падением MTP acceptance.
- Tiled concat на финальном бинарнике дал +5,51% сквозной скорости
  на L0 и +2,25% на L2. Два прогона на каждое значение флага,
  ответы и MTP acceptance совпали внутри каждого уровня.
  [Замеры D144](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#tiled-concat-on-the-final-vulkan-build).
- Переключение 13 затронутых типов и размеров на FP32-накопление
  сохранило 130 изменённых маршрутов в хвосте MTP и расхождение
  первого токена `The` → `Let`. При выключенной переупорядочивающей
  оптимизации Vulkan-графа исходное A/B воспроизвелось с теми же
  вероятностями первого токена и хешами ответов.
  [Проверка точности и порядка графа](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#accumulator-precision-and-large-tile-split-k).
- Отключение слияния Vulkan-операций тоже сохранило расхождение.
  Трёх K-партиций только на 64 проекциях `ffn_down` хватило, чтобы
  первый токен сменился с `The` на `Let`. При переключении только
  66 проекций attention и MTP первым остался `The`, а хеш ответа
  изменился.
  [Сравнение групп проекций](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#split-k-by-projection-group).
- На первом `ffn_down` с реальными входами из хвоста MTP три
  K-партиции снизили NMSE относительно CPU FP64 в 13,1 раза
  при FP16-накоплении и в 8,7 раза при FP32. Входы совпали
  побайтно внутри каждой пары. Первый токен в обеих парах
  сменился с `The` на `Let`.
  [Сравнение с CPU](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#cpu-reference-for-the-first-ffn-down-projection).
- В дополнительных одиночных парах tiled concat ускорил prefill на
  +2,02% на L1 без MTP и на +1,62% на L3 с MTP n3. Сквозная
  скорость изменилась на −0,49% и +0,79% соответственно. Хеши
  ответов совпали в обеих парах.
  [Дополнительные замеры](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md#additional-context-and-speculation-settings).

## 2026-11-28 — D144, выборочная синхронизация ROCm и Vulkan

- На двух RX 9070 XT, Qwen3.8-27B-UD-Q4_K_M, 49K, f8 KV и MTP n3
  финальная Vulkan-сборка дала 1729.23 prefill, 38.12 decode и 10.4839
  сквозных ток/с. Сквозная скорость изменилась на −1.46% к раннему
  контролю D144 и на −0.19% к контролю перед переносом batch stride.
  У ROCm 10.2 финальные 1499.87 / 33.04 / 9.0922 ток/с дали +0.22%
  сквозной скорости к первому замеру внутри D144. Ноябрьские строки
  L2 до D144 сняты на серверах с выделенным контекстом 98K. Для оценки
  всей серии нужен парный контроль с выделением 49K.
- Vulkan large-tile split-K дал +1.97% сквозной скорости на ранней
  сборке. На финальной сборке он дважды вызвал ошибочный ответ об
  отсутствии контекста на запросе из 30 609 токенов. Первый L2-запрос
  после прогрева дал −7.23% сквозной скорости при включении флага.
  Флаг оставлен выключенным по умолчанию. Исправление зависимостей
  графа устранило чтение устаревшего значения на обеих картах.
- Vulkan tiled concat остаётся экспериментальным. На одном L2-запросе
  получены +1.94% prefill и +1.08% сквозной скорости с совпадающими
  ответами и MTP acceptance. Судьба остальных кандидатов и артефакты
  записаны в [отчёте D144](major-topology/D144_NOVEMBER_UPSTREAM_SYNC.md).

## 2026-10-12 - D143: output guard почти восстановил throughput, выигрыша ещё нет

- Native Windows, обе GPU, та же frozen 49K/33308+256 eager lane. Реализованы
  batch и requested-output guards с begin/finish протоколом. Numeric kernels
  не менялись; no-output batches могут оставаться queued до результата/state.
- Batch-policy controls 1623.256/1615.364, FP8 1577.2345 prompt tok/s:
  -2.59836% matched, сама forced-batch policy -8.01647% vs ordinary controls.
- Output-policy controls 1759.8586/1753.0096, FP8 1716.8839:
  **-2.25173%** vs mean 1756.4341; drift -0.38918%, control hashes равны.
  Сама output policy около -0.30%; 896 selected calls используют два checks.
  Обычные controls 1767.0741/1756.4239. Новый speed win не заявлен.
- Восемь PPL arm: controls 12.6064/12.6064, node/batch/output 12.5491;
  short screen пройден, широкая quality certification открыта. FP8 hash
  совпал с прежним FP8 вариантом и отличается от FP16.
- Finite output bytes равны на обеих GPU. Реальные Inf/NaN, poisoned reuse,
  requested-output failure, provisional no-output failure, state-first query
  и numeric failure после counter-cap fallback проверены. Decode возвращает
  -3 при отказе выдачи результата; automatic FP16 replay отсутствует.
- Сохранены exact measured DLLs; позднее error hardening проверено отдельно
  без повторного speed claim. CPU/default-OFF ROCm builds проходят.
  Десять model records сохранены отдельно от production lanes. Следующий gate:
  cold vs warmed полная модель с cache_n=0, затем bounded optimization.
  Полный остаток программы: `major-topology/D143_REMAINING_WORK.md`.

## 2026-10-09 - D143: Windows graph guard корректен, но отклонён по скорости

- WSL S001-S006 закрыты; D143 продолжен только на native Windows ROCm.
  Прежние бинарники сохранены, production option OFF. Graph guard оставляет
  numeric kernels неизменными и проверяет flags перед успехом графа.
  Ошибка возвращает FAILED и блокирует контекст до пересоздания.
- Пять untimed dual-device correctness процессов: node/graph FP8 outputs
  побайтно равны; Inf/NaN и второй граф на poisoned context отклонены.
  Full-output NRMSE к FP16 0.03069156699. Numeric guard не удалён.
- Четыре PPL arm: controls 12.6064/12.6064, node/graph 12.5491/12.5491.
  Screen пройден, 224 verified calls, graph checks 16, zero rejections.
- Восемь fresh model runs на прежней 49K/33308+256 eager lane. Initial
  node bracket принят: 933.3946 vs mean 1639.98475 tok/s (-43.08517%).
  Initial graph bracket не принят: drift -7.33279% и разные control hashes.
- Fresh graph repeat принят: controls 1618.6703/1649.3288, graph 832.5845
  prompt tok/s (**-49.04622%** vs mean 1633.99955); drift +1.89405%, hashes
  совпали. 896 verified FP8 calls, 64 graph checks, numeric rejection=0.
  Все FP8 generation hashes совпали с прежним FP8 вариантом.
- Решение: graph completion guard не ускоряет модель. Source ordering
  блокирует постановку следующего split/ubatch до завершения текущего графа;
  уменьшения checks недостаточно. Нового unperturbed GPU timeline нет.
  Следующий дизайн требует проверки на существующей llama batch/output
  completion и корректного failure до публикации state/logits.
- Loader failures сохранены отдельно; SDK DLLs/assets staged только в
  private overlay с SHA проверкой. Анализ выполнен стандартной библиотекой.
  Артефакты: `build_logs/d143-model-graph-guard/`.

## 2026-10-05 - D143: CPU/GPU барьер воспроизводит регрессию без FP8

- По просьбе пользователя исследована причина model-level потери. Выполнены
  11 дополнительных запросов на обеих GPU: четыре phase, четыре initial
  barrier-control и три stable repeat. Предыдущие бинарники сохранены.
- Phase trace: 56 samples, девять отрицательных event samples сохранены как
  invalid. Guard copy в pageable CPU memory уже ждёт упаковку; его время
  нельзя складывать с GPU pack как независимый overhead. Throughput этой
  серии не принят: control drift -11.5253% и разные control hashes.
- Первый sync-control bracket тоже не принят: drift +3.6498% выше заранее
  заданных 3%. Все raw records сохранены отдельно от production evidence.
- Стабильный repeat, та же 49K/33308+256 eager lane: FP16 controls
  1792.7215/1769.9057 prompt tok/s; FP16 с теми же 896 барьерами 1162.6387.
  FP8 calls=0, conversion/GEMM арифметика не менялась. Все три response hashes
  совпали; drift -1.27269%, admission пройден.
- Потеря **34.73139%** к control mean 1781.3136, дополнительные 9949.2965 ms
  prompt evaluation. ROCm1/ROCm0: 416/480 барьеров. Host waits включают полезную
  уже поставленную работу и перекрытие GPU, поэтому не суммируются как штраф.
- Главная причина: per-node CPU readback/stream completion нарушает
  асинхронную постановку работы. Standalone point не включал такой guard
  в каждую итерацию. Локальный выигрыш FP8 не компенсирует этот model overhead.
- Guard сохранён; build/runtime/trace/sync-control default OFF. Следующий
  дизайн должен проверять GPU flags на границе ubatch и корректно replay/
  восстанавливать state при ошибке; удаление проверки не является решением.
  Generation quality FP8 остаётся отдельной задачей. Итоги и fingerprints:
  `build_logs/d143-model-sync-control/diagnosis-summary.json` и D143.

## 2026-10-05 - D143: model-level FP8 отклонён по скорости, generation hashes изменились

- Пользователь сообщил, что GPU свободны. 41 frozen файл и model stat проверены;
  четыре PPL процесса и 12 benchmark процессов завершились с exit=0 на
  ROCm1,ROCm0. Все GPU операции последовательны; background availability
  сообщена пользователем, отдельного utilization trace нет.
- Frozen workload PPL, четыре ctx2048 chunks: controls 12.6064/12.6064,
  single FFN 12.6532 (+0.37124%), FFN gate/up 12.5293 (-0.61159%). Оба
  кандидата прошли заданный <=1% screen; это не общая quality certification.
- Полная lane: Qwen3.8-27B-UD-Q4_K_M, ctx49152, b8192/ub1024, q8/q8,
  FA, spec=none, layer split 1,1, 33308 prompt +256 decode, no warmup/reuse.
  Одинаковый eager policy для candidate/соседних controls; отдельный normal
  bracket. Normal controls: 1779.3675/1764.8927 prompt tok/s,
  23.0388/22.8888 decode tok/s.
- Primary single FFN: 1745.0215 против среднего соседних 1772.85765 tok/s
  (**-1.57013%**). FFN gate/up: 1151.5185 против 1763.33975 (**-34.69673%**).
  Дрейф соответствующих controls -0.39379%/-0.68051%.
- Первые семь bench2 runs не сохраняли response hash. Отдельный пяти-run
  replay через существующий hash wrapper сохранил исходный request/EOS:
  single FFN 1747.2653 (**-1.46916%**); FFN gate/up 1152.1782 (**-34.66875%**).
  Оригинальные результаты сохранены, replay их не заменяет.
- Во всех трёх replay controls SHA256 совпал. Оба FP8 режима дают иной hash;
  exact generation parity не пройдена. Число accepted calls 32/896 в каждой
  серии, широкий режим покрывает 28 Q4_K матриц; numeric/capture fallback=0.
- Решение: текущий model hook отклонён для production acceleration, build
  option/runtime scope default OFF. Standalone 14.68-17.29% point выигрыш
  не перенёсся на модель. Phase breakdown интеграции не измерялся; не
  приписывать весь регресс одному kernel/guard без новых данных.
- Полная сводка: `build_logs/d143-model-prepare/model-execution-summary.json`.
  Все 12 runs добавлены в canonical history с отдельными diagnostic lanes,
  прежние 531 записи сохранены. D143 и resume checkpoint обновлены.

## 2026-10-05 - D143: model-level opt-in подготовлен, GPU проверки отложены

- Добавлен HIP-only build option `GGML_HIP_D143_FP8_Q4K`, default OFF.
  Runtime `=1` выбирает только `blk.3.ffn_gate.weight`, `=2` — подходящие
  Q4_K FFN gate/up веса. Ограничения: gfx1201, полная contiguous матрица
  17408x1024x5120, F32 вход/выход и неизменяемые модельные веса.
- Подготовка GPU scales и временная FP8 упаковка используют проверенную
  standalone арифметику. Metadata принадлежит backend context/device;
  guard синхронизирует поток до записи результата. Capture, неподходящая
  геометрия или числовая ошибка оставляют штатный путь.
- CPU server/cli/bench, основной ROCm server/bench с опцией OFF и отдельный
  opt-in server/bench/perplexity успешно собраны. Статическая PE проверка:
  hipBLASLt импортируется только экспериментальным `ggml-hip.dll`.
  GPU executable launches при подготовке: **0**; во время игры запусков нет.
- Подготовлены четыре PPL arm и семь performance arm с одинаковыми eager
  контролями и дополнительным normal-policy bracket. Допуск PPL: <=1%
  относительного ухудшения на frozen workload fixture; дрейф controls <=0.5%.
  Это ещё не проверка качества, не стандартный corpus score и не новый TPS.
- Артефакты: `build_logs/d143-model-prepare/`, отдельная сборка
  `build_logs/d143-model-probe/`. Условие продолжения и точный lane contract:
  `major-topology/D143_RESUME_PLAYBOOK.md`. Model quality и production win
  остаются открыты; прежде чем измерять, дождаться окончания игры.

## 2026-10-05 - D143: plain hipBLASLt FP8 и компактные GPU scales проходят point gate

- На обеих GPU доступны plain OCP E4M3 алгоритмы hipBLASLt, selected workspace=0.
  Transient row packing дал 1.3107 против 1.2423 ms FP16 и отклонён.
  Cached FP8 дал 0.8150 против текущего transient FP16 1.2348 ms;
  matched cached control — 0.8170 против 1.0825 ms, оба с победами 5/5.
  Кэширование весов не считается VRAM-neutral.
- Снят реальный finite F32 вход 5120x1024 выбранного blk.3 FFN через публичный
  callback, без runtime hook. Dual ROCm layer split использовал first 1024
  tokens frozen prompt; Q4 веса точно совпали с экспортом. Matched-cache
  real row-shard point: 0.8063 против 1.0069 ms. Full per-device cached pilot:
  1.3609 против 1.7575 ms, побед 5/5. Это разные геометрии/сессии.
- Transient successor заранее вычисляет только row scales и упаковывает Q4
  weights внутри каждого arm, используя baseline contiguous mapping и FP8x4.
  Исходные range guards остановили малый weight и большой activation gate
  на endpoint overshoot; нечисловых входов нет, timing от них не принимается.
  Exact-division probe не линкуется в Windows SDK и GPU не запускался.
  Отдельный successor считает/исправляет только один float ULP за 448 для
  обоих входов; большие превышения остаются fatal. Byte/scalar oracle пройден.
- CPU scales дали 14.8-16.2% меньше wall time в трёх full-shape сессиях,
  15/15 wins, но подготовка занимала около 1.87 s на полную матрицу.
  GPU-only metadata kernel устранил этот cold preparation bottleneck:
  1.8559/1.9076/1.8766 ms dual wall, 0.5327-0.5534 ms GPU event.
- Final geometry: две независимые полные 17408x1024x5120 матрицы, по одной
  на ROCm1 и ROCm0, одновременно. FP16 и FP8 конвертируют веса каждый вызов.
  Три fresh session FP16/FP8 dual wall медианы:
  2.1509/1.8351, 2.1851/1.8074, 2.1221/1.8057 ms.
  Снижение времени 14.68-17.29%, победы 15/15; metadata prep отдельно.
  Постоянны 68 KiB scales/GPU; 85 MiB FP8 weight workspace/GPU остаётся
  transient. Allocation/upload/selection/reference checks не входят в point.
- Полный real-output NRMSE 0.030691031349399177 — один FFN, first ubatch;
  generation/PPL и full-model prompt tok/s не подтверждены. Два отрицательных
  коротких activation event интервала session 1 сохранены; вывод скорости
  основан на CPU wall до завершения обеих GPU, total/host guards пройдены.
  Фоновая нагрузка отдельно не измерена, контроль соседний. Backend/default
  не менялся; candidate сохраняется для отдельного production/quality gate.
- Все пары, costs, ошибки, anomalies, provenance и raw-log SHA-256 записаны
  в execution-summary.json каталогов d143-fp8-lt-cache, d143-real-activation,
  d143-fp8-lt-full-shape, d143-fp8-lt-static-scale-endpoint и d143-fp8-lt-gpu-scales.
  Подробный дизайн/результаты: major-topology/D143_ROCM_FP8_GEMM_PREFILL.md.

## 2026-10-05 - D143: повтор на двух GPU также отклоняет register-v2

- По просьбе пользователя повтор выполнен одновременно на ROCm1 и ROCm0.
  Полный GEMM 17408x1024x5120 разделён по output rows: по 8704 строки.
  Один процесс координирует обе GPU; общий wall timer охватывает старт и
  завершение обеих частей. FP16/FP8 используют одинаковое разбиение.
- Dual correctness и point завершились с exit=0. Прошли пять малых случаев
  на каждой GPU, включая все 4 290 tail outputs. Объединённый synthetic NRMSE
  0.036007627150226255 совпал с v2; качество модели не проверялось.
- Пять чередующихся A/B пар: dual FP16 медиана 1.212700 ms,
  dual FP8 17.718300 ms. Кандидат в 14.6106 раза медленнее, побед 0/5.
  Per-device event медианы FP16/FP8: ROCm1 1.011680/16.399160 ms,
  ROCm0 1.007470/17.585840 ms; параллельные интервалы не суммируются.
  Отрицательных фаз и нарушений event/host guard в повторе нет.
- Register-v2 отклонён и в dual GPU режиме. Production model layer split
  отличается от этого row-sharded point; ускорение prompt tok/s не заявляется.
  Фоновая нагрузка не измерена; solo/dual разных сессий не используются для
  вывода о масштабировании. Runtime/default не менялся.
- Требование пользователя закреплено в `AGENTS.md`: все GPU бенчмарки
  используют обе GPU, включая standalone point timing.
  Артефакты: `build_logs/d143-fp8-dual-v2/`; исходное ядро v2 и 29 старых
  frozen файлов сохранены. Подробности: D143, Dual-GPU results.

## 2026-10-04 - D143: register-v2 GPU gate отклонён, GPU 1 пропущен

- По согласованному условному плану выполнены два последовательных запуска
  на GPU 0: пять малых correctness случаев и пять чередующихся A/B пар.
  Оба exit=0; packing/reference errors и saturations=0. Полностью проверены
  все 2 145 outputs формы 33x65x512. Point NRMSE=0.0360076272, как у v1;
  синтетическая проверка не подтверждает качество модели.
- На 17408x1024x5120 whole-point event медианы: FP16 1.892270 ms,
  FP8 register-v2 34.339314 ms, то есть кандидат в 18.147 раза медленнее.
  Host wall медианы 2.001100/34.444099 ms подтверждают регрессию.
  Побед 0/5; условие продолжения <=0.90 и >=4 побед не выполнено.
  GPU 1 check/point не запускались.
- В последней паре короткий activation event=-0.022120 ms: интервал
  помечен как некорректный и сохранён. Whole-point суммы и host/event guard
  согласованы; отрицательный интервал не используется для выводов о packing.
- VGPR 72 и LDS 12 KiB не обеспечили конкурентный GEMM. Register-v2 G2
  отклонён; standalone scout сохранён, runtime/default не менялся.
  Текущая фоновая GPU нагрузка не измерена; v1/v2 разных запусков не считаются
  контролируемым A/B. Новый dataflow/reuse анализ нужен до следующего прототипа.
- Артефакты: `build_logs/d143-fp8-register-v2/{g1-device0.log,g2-device0.log,
  execution-summary.json,approval.json}`. План, 19 v2 и 10 v1 frozen файлов
  сохранены. Подробности: `major-topology/D143_ROCM_FP8_GEMM_PREFILL.md`.

## 2026-10-04 - D143: register-v2 готов, GPU gate не запускался

- Новый standalone probe применяет K128 масштабы к регистровым partials;
  исходный v1 и его десять frozen файлов сохранены и проверены.
- CPU-only oracle прошёл 256 координат фрагмента, пять форм с CTA хвостами
  и 12 709 scaled outputs. Ошибочная строка масштаба и применение масштаба
  только последней группы обнаруживаются на всех outputs. GPU calls=0.
- Compile guard обнаружил фактический SDK RowOrthoInt вместо первоначального
  предположения RowOrthoVW; проверка исправлена на точный тип, не ослаблена.
  gfx1201 host/device сборка прошла: native FP8 WMMA, VGPR 102 -> 72,
  LDS 20 -> 12 KiB, scratch/spill=0. Это ресурсы, не измеренное ускорение.
- Добавлены полные scalar checks малых GPU форм, пятый all-wave/tail случай
  33x65x512 и host wall таймер для проверки event totals. Заморожены 19 файлов.
  Новый GPU binary не запускался; runtime/default не менялся.
- Подготовлен план: GPU 0 check + пять A/B; GPU 1 check/point только при
  >=10% whole-point выигрыше и четырёх победах из пяти пар на GPU 0.
  До нового GPU запуска требуется явное согласование пользователя.
  Артефакты: `build_logs/d143-fp8-register-v2/`; подробности: D143.

## 2026-10-04 - D143: G1 прошёл, первый grouped FP8 GEMM отклонён на G2

- После явного «пробуй» выполнены ровно четыре последовательных запуска:
  check/point на GPU 0, затем check/point на GPU 1; все завершились с кодом 0.
  Десять frozen fingerprints проверены; текущая фоновая GPU-нагрузка не измерена.
- На каждой GPU 4/4 малых случая и full point прошли sampled packing/scalar
  CPU references, все outputs конечны, saturation=0. На полном выходе
  реального Q4_K FFN с синтетическими активациями NRMSE FP8-vs-FP16=3,60076%.
  Это проверка реализации, а не качества модели.
- Пять чередующихся A/B пар на форме 17408x1024x5120, все пары сохранены:
  baseline total median 1,89301/1,89420 мс против FP8 60,68979/37,28088 мс
  на GPU 0/1, то есть 32,06x/19,68x медленнее. GEMM dominates regression.
  GPU 1 candidate range 36,936-66,404 мс; два activation intervals <1 мкс
  требуют отдельной проверки таймеров. Суммы этапов согласуются с total.
- Из кода: 40 K128 групп, 120 барьеров на CTA и 5,70 GB логических LDS
  store/reload partial outputs; это не аппаратные счётчики трафика.
  Первый kernel отклонён, isolated scout сохранён; runtime/default не менялся.
  G3/PPL/activation capture не запускались. Продолжение требует нового
  register-scaled/tiled дизайна и отдельного согласования GPU-фазы.
  Все артефакты: `build_logs/d143-fp8-probe/g1-g2-summary.json` и четыре лога.
  Подробности: `major-topology/D143_ROCM_FP8_GEMM_PREFILL.md`.

## 2026-10-04 - D143: FP8 point probe собран, G1/G2 не запускались

- Отдельный HIP probe и CPU exporter готовы; backend не менялся.
  В gfx1201 ISA подтверждена native FP8 WMMA. Для CTA 32x64/K128:
  20 KiB LDS, ноль scratch/spill; unroll-1 снизил VGPR с 118 до 102.
  Это ресурсный результат компиляции, не прирост скорости.
- Экспортирован Q4_K `blk.3.ffn_gate.weight` и синтетические FP16-rounded
  активации; оба SHA-256 и исходный регион GGUF проверены.
  CPU: 16 scalar outputs, 1,8341% NRMSE на восьми обычных синтетических
  outputs; качество модели и GPU correctness этим не подтверждаются.
- Сохранены compile recipe, resource report, десять fingerprints и план
  четырёх последовательных G1/G2 запусков. Ни один GPU executable не запускался.
  Новое согласование пользователя требуется перед correctness/point тестами.
  Подробности: `major-topology/D143_ROCM_FP8_GEMM_PREFILL.md`.

## 2026-10-03 - D143: CPU gate и согласованный профиль prompt evaluation

- Оформлены гипотеза, холодный 49K spec-none контракт, ресурсная модель,
  этапы correctness/point/wall/quality и критерии остановки.
- CPU scout прошёл 788 проверок; четыре строки реального Q4_K FFN с
  синтетическими активациями дали 2,7-4,5% NRMSE обычных колонок.
  Это проверка арифметики, не качества модели. Выявлено различие между
  repository E4M3 (240, иное округление) и native OCP E4M3 (448).
- Подготовлены frozen prompt, конфиги и fingerprint-манифест для трёх
  последовательных cold прогонов: контроль -> профиль -> контроль.
  CPU-скрипты: `d143_fp8_gemm_cpu_gate.py`, `d143_prefill_profile.py`.
  После явного разрешения выполнены все три G0b прогона; игру пользователь
  закрыл до первого запуска. На 33308 входных токенах контроли дали
  1776,0382 и 1768,2109 prompt tok/s (дрейф -0,44%), ответы совпали по SHA-256.
  В синхронной выборке узлов IQ4_XS занимает 22,21%, Q5_K 19,15%, Q4_K 16,01%;
  это диагностические доли, не доли времени обычного прогона.
  Выбрана Q4_K форма 17408x1024x5120: 2,059/2,161 мс с конвертацией.
  Условный двукратный выигрыш всего выбранного пути даёт лишь 3,01% по
  диагностической модели Амдала. Прирост FP8 пока не измерен, runtime не менялся.
  Разбор: `d143_profile_summary.py`; все серверы завершились штатно.
  Следующие GPU correctness/point/quality фазы требуют отдельного разрешения.
  Подробности и ограничения: D143.

## 2026-10-03 - D142: INT2 draft head ускоряет point, но wall-выигрыш не подтверждён

- Реальный Q6_K head: 55/55 scalar checks; на 64 MTP-векторах top-1 64/64,
  top-10 recall 640/640, Q6_K rerank без расхождений. INT2 + GPU top-64 +
  rerank: `0.9582` против `1.7133` мс (`1.788x`), дополнительные 341 МиБ весов.
- Начальная 49K A/B/A: INT2 `38.6011`, контроль `38.2234 / 38.0675` ток/с,
  `+1.19%` decode, `+0.34%` aggregate, одинаковые hash и `169/255` acceptance.
  В трёх повторных парах контроль упал `37.8604 -> 30.8970` ток/с; acceptance
  менялся, поэтому устойчивый существенный выигрыш не доказан.
- Runtime и capture hooks сняты; самостоятельный HIP scout, точный probe
  patch и все артефакты сохранены. Это gate собственного scalar-dot пути,
  не измерение Radiance WMMA/TP2. Полный контракт и все пары: D142.
- По решению пользователя направление INT2 MTP draft head закрыто;
  дальнейшие прогоны не планируются. Следующий фокус — prompt evaluation.

## 2026-10-03 - D141: batched GPU greedy verification не дала существенного wall-выигрыша

- Прототип возвращал ID каждой verify row: `16 байт` вместо `3 973 120 байт`
  logits для четырёх строк. ROCm0 ARGMAX прошёл `10/10` проверок против CPU,
  включая vocabulary 248320; успешные L0/L2 ответы сохранили прежние SHA-256.
- Qwen3.8 UD-Q4_K_M, dual ROCm, ctx49152, b8192/ub1024, q8/q8, MTP n3,
  temperature=0, warmup отдельно: первая A/B/A серия имела дрейф контроля
  `32.18 -> 38.98` ток/с. Повторная соседняя пара: кандидат `39.0883`, контроль
  `38.7301` ток/с (`+0.925%`), acceptance `171/249` против `172/246`.
  Aggregate `10.0097` против `10.0213` (`-0.116%`); существенного выигрыша нет.
- Runtime-прототип снят. Сохранены full-vocabulary ARGMAX tests, EOS-aware
  hash wrapper, сырые артефакты и точный probe patch. D140 правки сохранены.
  Полный контракт, ограничения по drift/acceptance и измерения: D141.

## 2026-09-30 - D104 закрыто: dual layer split не вернул скорость одиночного декода

- Исследование G1-G28 закрыто без принятого ускорения. На одинаковой MXFP4 L0
  конфигурации G22: соло ROCm0 `31.0079` ток/с, dual `ROCm1,ROCm0` 50/50
  `27.2834` ток/с (`-12.0%`). Даже первый настоящий split 95/5 в G25
  добавлял `1.77-1.83 мс/токен` к wall-времени, хотя сумма HIP event-окон
  выросла лишь на `0.12-0.15 мс`. Прямая передача 20 КиБ занимает около
  `0.5 мс`; оставшаяся разница между окнами и wall не разложена полностью.
- Балансировка, асинхронные/peer-копии, настройки графов и pipeline,
  MMVQ-маршрут и контроль частот не дали проверенного выигрыша. RDP на этом
  dual-run воспроизводимо портит токены, поэтому профиль RDP не является
  основанием для оптимизации. Модель, помещающуюся на одну карту, запускать
  соло для интерактивного декода; dual layer split оставлять для вместимости
  или выигрыша prefill. Пересмотр — только при новом механизме и парном
  тесте корректности и wall TPS. Подробности: D104 §22.

## 2026-09-29 - D104 G28: RDP портит dual-GPU ответ, встроенная HIP-трасса работает

- A/B/A на одном MXFP4 GGUF и бинарнике: с запущенной до сервера RDP
  двухкарточный `ROCm1,ROCm0 -sm layer -ts 1,1` отвечает только `/`
  (`48/64` токена, пустой `content`); соло ROCm0 с RDP отвечает «четыре»;
  без RDP тот же dual отвечает «четыре» и нормально отвечает на «привеет»;
  повторный запуск RDP снова воспроизводит `/`. Причина ограничена сочетанием
  RDP и этого Windows ROCm dual-run. Для нормального чата RDP нужно закрыть
  до запуска сервера и перезапустить уже подключённый процесс.
- Без RDP встроенные `GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING`,
  `GGML_SCHED_SPLIT_TIMING` и `GGML_TRACE_CUDA_HOST_STAGE` дали корректный
  ответ и `206` replay-окон на каждой GPU: медианы ROCm1/ROCm0
  `14.035/14.469 ms`; медиана измеренной передачи 20 КиБ `0.543 ms`.
  Это безопасная диагностика стадий, не RGP per-dispatch профиль и не
  доказательство ускорения. `wpr -start GPU -filemode` отказал с `0xc5585011`
  из-за системной политики профилирования. Артефакты и ограничения: D104 §21,
  `build_logs/bench/d104-g28-safe-dual-*`.

## 2026-09-29 - D104 G27: установлен Radeon Developer Tool Suite

- Официальный ZIP AMD RDTS 2026-05-28 распакован в
  `%LOCALAPPDATA%\Programs\RadeonDeveloperToolSuite-2026-05-28-1806`;
  RDP `3.5.0.18` и RGP `2.7.0.32` имеют действительные подписи AMD.
  Добавлены ярлыки в меню «Пуск». CLI увидел обе RX 9070 XT.
- RDP CLI создал HIP-профиль MXFP4-пробы на ROCm0. Захват с dispatch 1000
  открылся в RGP и содержит `vecdot_mxfp4_q8_1` из replay графа, но лишь
  одно событие — полного тайминга графа пока нет. Два CLI-захвата ROCm1
  не завершились в лимит и не создали профиль; без RDP та же проба прошла,
  сброса драйвера не было. При запущенном после RDP двухкарточном
  `llama-server` статус стал **Ready**, кнопка **Capture profile** активна,
  но единственный `HIP` **Capture target** выбран автоматически и недоступен
  для смены: это соединение, не выбор физической карты. Для проверки ROCm1
  нужен отдельный запуск приложения с `-dev ROCm1` и сверка GPU в RGP.
  Код и драйвер
  не менялись; подробности и артефакты: D104 §20, `build_logs/bench/d104-rdts-*`.

## 2026-09-28 - D104 G26: интернет-исследование dual-GPU ROCm

- [ROCm #5030](https://github.com/ROCm/rocm-systems/issues/5030) описывает
  такую же Windows 11 пару RX 9070 XT: `hipDeviceCanAccessPeer=0` с ReBAR;
  разработчики указывают на проверку совместимости в Windows PAL/KMT.
  Это ограничение текущего драйвера, не доказанный предел RDNA4: локальный
  Linux ROCm 10 P2P gate (2026-09-06) получил `can_access=1` на двух RX 9070 XT.
- [llama.cpp #27825](https://github.com/ggml-org/llama.cpp/pull/27825)
  merged HIP AllReduce ускоряет `-sm tensor`, не текущий `-sm layer`;
  #25319 и #28874 по async/reorder ещё draft. Официальные
  [RDP](https://gpuopen.com/manuals/rdp_manual/) и
  [RGP](https://gpuopen.com/manuals/rgp_manual/quickstart/) поддерживают HIP
  на RX 9000/Windows 11. Следующий тест: проверить, видят ли они HIP graph
  replay на обоих GPU, затем сравнить dispatch timing и промежутки solo/95/5.
  Захват пока не выполнен; runtime не менялся. Подробности: D104 §19.

## 2026-09-28 - D104 G25: минимальный настоящий split стоит 1.8 мс на токен

- `-ts 99,1` при `ROCm0,ROCm1` не создал двухкарточную работу: ROCm1 имел
  ноль байтов модели и не запускал граф. При `-ts 95,5` ROCm1 получил 56-узловой
  финальный граф и 832 MiB модели/контекста. Чередование соло/95/соло/95
  дало decode `31.5419/29.8168/31.5576/29.8848 t/s`. Полный шаг вырос на
  `1.77-1.83 мс`, хотя сумма HIP event-окон — лишь на `0.12-0.15 мс`.
- В 95/5 передача `l_out-62` (20 КБ) заняла `27.466 мс` вместе с ожиданием
  производителя; сама host-staged передача с синхронизацией — `0.481 мс`.
  Peer copy дал `29.5228 t/s`, не восстановив скорость; корректность этого
  диагностического режима отдельно не проверялась. Изменений runtime нет.
  Подробности и артефакты: D104 §18, `build_logs/bench/d104-g25-*`.

## 2026-09-28 - D104 G24: стен-время дуо уходит в два последовательных ожидания GPU

- Временный фазовый таймер в сервере и `common_sampler_sample` не изменил
  измеренную скорость заметно: чистый контроль `32.2593/28.2038 t/s`
  (соло/дуо), с таймером `32.2348/27.9357`. За 61 устойчивый токен медианы
  `llama_decode` составили `2.004/18.990 мс`, начальное ожидание GPU в
  сэмплере `28.900/15.885 мс`, работа после ожидания `0.303/0.349 мс`,
  промежуток между токенами `0.018/0.021 мс`. Полный медианный шаг
  `31.244/35.421 мс`. В дуо первый этап завершается в `llama_decode`, а
  второй — при сэмплировании; штраф не находится в CPU сэмплере.
- Три отдельных дуо токена ждали завершения второго этапа `27.3-27.5 мс`
  вместо обычных `~16 мс`; причина этих выбросов ещё не установлена.
  Точный раздел времени на GPU исполнение и очередь также остаётся открытым.
  Временные хуки удалены после замера. Подробности и артефакты: D104 §17,
  `build_logs/bench/d104-g24-{phase,sync}-{solo,dual}*`.

## 2026-09-28 - D104 G23: HIP event окна включают ожидание; 80/20 не ускорил сервер стабильно

- Начальное событие, добавленное в HIP-граф, изменило внешнее окно: соло
  `21.670 -> 31.446 мс`, дуо `14.816 + 15.409 -> 16.754 + 17.059 мс`
  (контроль с событием только в конце против события только в начале),
  хотя decode t/s изменился намного меньше. Внутренние event-окна
  поэтому не измеряют исходный граф без возмущения.
- Синтетический MXFP4 контроль с теми же 8 GB и 2112 узлами: один граф и два
  графа подряд дали `9.469/9.458 мс` event и `15.868/15.852 мс` wall на ROCm0.
  Барьер между двумя графами поднял event до `14.412 мс`, но wall только до
  `16.030 мс`; ROCm1 повторил эффект. Измеренная в G22 разница сумм окон
  `~8.5 мс` сама по себе не доказывает лишнюю работу ядер. Доля хостового
  ожидания в реальном дуо пока не измерена.
- Чередующийся серверный 50/80/50/80: decode `26.4798/27.4903/26.9270/26.8683`
  t/s, prefill `1898/1419/1908/1417` t/s. 80/20 ускорил лишь первый
  decode A/B и замедлил prefill примерно на 26%, поэтому настройка не
  принята. Все временные runtime хуки удалены. Детали и логи: D104 §16.

## 2026-09-28 - D104 G22: «дополнительная скорость» была скоростью прогрева

- Перепроверены артефакты `d104-g20-catch-1..5`: числа 28.2253-28.8772 t/s,
  сообщённые как результат, на самом деле `run.json` `warmup.decode_tps`
  (16 токенов). `metrics.csv` и `summary.md` дают для L0 на 64 токенах
  27.2927-27.7150 t/s. Вывод D104 §14.5 о прибавке ~1 t/s, сокращении
  разрыва дуо/соло и «экономии хоста» ~1.4 мс/токен ОТОЗВАН.
- Соседние G22-контроли, тот же MXFP4 `q8_0/q8_0` KV, L0, spec none:
  соло ROCm0 31.0079 и дуо ROCm1,ROCm0 27.2834 t/s; повтор с хостовой
  трассировкой графа 31.2731 / 27.2399. Сопоставимый G18 контроль
  31.3527 / 27.3927. Устойчивой дополнительной скорости нет.
- Медианы HIP event-окон G22: соло 20.981-20.995 мс, дуо
  14.629-14.696 + 14.853-14.983 мс. Стартовое событие стоит до вызова
  `cudaGraphLaunch`, поэтому окно может включать задержку хоста; медиана всего
  хостового вызова `eval_ms` 1.252 мс соло и 0.640 + 0.612 мс дуо. Эта
  погрешность не объясняет ~8.5 мс разницы сумм окон. Вычитание медиан окон
  из стен-времени не является прямым замером времени сэмплинга/хоста.
- Отдельная проба 20 КБ (`d104-g22-host-path.log`, 12 повторов): завершение
  D2H/H2D 0.08-0.14 мс на каждой карте для pageable/pinned буфера. Это
  собственная карта, а не межкарточная цепочка; результат задаёт масштаб
  сырой копии. Строка `l_out-32` ~16.6 мс в дуо включает ожидание завершения
  графа ROCm1, а не медленную передачу 20 КБ. Медианы планировщика за 64
  токена: копирование входов ROCm1 1.027 мс, вызов графа 0.663 мс,
  `l_out-32` 16.651 мс, все входы ROCm0 17.618 мс, вызов графа 0.636 мс.
  Эти интервалы перекрываются с окнами GPU и не суммируются напрямую;
  стоимость сэмплера отдельно ещё не выделена. Подробности: D104 §15.

## 2026-09-27 - D104 G18: the duo decode loss is a serialized sampling loop, not device bandwidth

- The loss flips sign with the harness, same model, same split, same cards
  (`MXFP4-requant`, f8 KV, `b8192/ub1024`, `-sm layer`, `ts 1,1`): server lane
  (sampling) solo `30.03-31.77` vs dual `24.52-26.09 t/s` (`0.77-0.87x`); plain
  `llama-bench` tg64 (no sampling, `-p 512 -b 1024 -ub 512`) solo `29.88/29.62`
  vs dual **`30.29 t/s`** (`1.01x`), and with bench2-style batch/context
  (`-p 4000 -b 8192 -ub 1024`) solo `29.92` vs dual `28.92-30.38` (`0.97-1.02x`).
  In the sampling loop the next token's embedding exists only after the last
  layer ran on the second card, so the chain is strictly serial and the split
  only adds cost (host is on the critical path: `l_out-32` 20480 B
  `ROCm1->ROCm0` `copy=21.0 ms` median per token = source-stream drain).
- No platform ceiling: two whole models decoded **simultaneously**, one per card:
  `ROCm0 27.42` (solo 29.88) + `ROCm1 27.32` (solo 29.62) = **54.74 t/s = 1.83x**
  one card. Section 9.2's "~601 GB/s aggregate for two cards" is refuted.
- In-kernel cycle accounting at matched shapes (MMVQ dense kernel,
  `GGML_MMVQ_CYCLES`, graphs off, one process per lane) shows the split lane
  spending **fewer** cycles per byte than solo: `0.93x` at 5120x248320, `0.79x`
  at 5120x17408, `0.72x` at 17408x5120, `0.81-0.83x` at the other shapes
  (medians per shape). Kernels are not the cause. Instrument pitfall: the
  done-flag spin must be `volatile`, otherwise the compiler hoists the load and
  the measured span collapses to the watcher block's own runtime.
- The per-stage GB/s "law" is a stage-length artifact: with `-ts 0.01,0.99` the
  card holding 13.644 GB runs at **716 GB/s** and with `-ts 0.99,0.01` at
  **774 GB/s**, both above solo's `659 GB/s`, while the 50/50 stages price at
  `459/479 GB/s`. Context is flat (ctx 256 vs 4096: solo `30.60/30.47`, split
  `23.10/23.00`).
- MTP keeps the ratio: solo `30.03 -> 57.23/56.01`, dual `25.32 -> 52.35/48.55/
  45.38 t/s` (draft n=2, acceptance 39/47-37/51) -> `0.87-0.91x`, i.e. today's
  MTP path does not pipeline drafts across devices.
- Verdict: for one stream, layer split is structurally `<=` solo on this fork;
  use one card (optionally + MTP, `56-57 t/s`) and the second card for parallel
  sequences (`1.83x` aggregate). A dual single-stream win needs drafts in flight
  plus a scheduler that overlaps stage A of draft `k+1` with stage B of draft
  `k`; measure that in the sampling lane, never in `llama-bench` alone. Full
  section: `docs/research/major-topology/D104_ROCM_DUAL_GPU_EXCHANGE_DECOMPOSITION.md`
  section 11.

## 2026-09-27 - D104 G19: external research (upstream llama.cpp + official ROCm/HIP docs)

- Upstream never solved the single-stream dual-GPU decode loss and does not
  treat it as a bug: `docs/multi-gpu.md` documents layer split as pipeline
  parallelism ("processes tokens sequentially", a batch-throughput mode);
  canonical issue #24026 (PP on ROCm gives no uplift, closed as not planned,
  author had no P2P); PP mechanism #6017 (merged 2024-03-13) is event-sync +
  `GGML_SCHED_MAX_COPIES=4` for overlapping ubatches in prefill only. Our
  `GGML_SCHED_PIPELINE_COPIES`/`ASYNC_SPLIT_COPY` are fork-only knobs.
- The one upstream match for our mechanism is **draft PR #28874** (open
  ~2026-09-14, no reviews): with `n_copies==1` the user-input path of
  `compute_splits` synchronizes the whole split backend at every boundary of
  every decode step; fix = copy user inputs before cross-device inputs. Locally
  our 21 ms stall is the *other* branch (`ggml_backend_synchronize(input_backend)`,
  `ggml-backend.cpp:~1814`), because HIP implements `cpy_tensor_async`
  (`runtime_backend.inc:88`). Also watch: #25319 (async sched copies), #28676
  (Windows multi-GPU silent corruption, gfx1100+gfx1201 — correctness only).
- ROCm/HIP docs: cross-device `hipStreamWaitEvent` is the documented sync
  primitive (multi_device.rst; `hipEventDisableTiming` recommended for sync
  events); host-staged transfer is the official fallback for
  `hipDeviceCanAccessPeer()==0`; Windows HIP SDK has no RCCL and this driver
  reports no peer capability (G12). G26 corrects the earlier architectural
  inference: Linux ROCm 10 reports peer capability on two RX 9070 XT.
  Multi-device graphs are undocumented (nodes inherit capture context); Windows
  graph capture works locally but is officially unsupported. Pinned host memory
  up to 3x pageable for host transfers (our staging slot is already pinned).
  AMD SMI/perf-determinism are Linux-only → clocks can only be tested by
  keep-alive work injection.
- Plan (non-MTP, 50/50, sampling lane): (1) trace which path
  `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE` actually takes (cross-device wait vs
  silent sync fallback) — zero code change; (2) event-decompose the handoff
  (drain/D2H/H2D/launch gap); (3) A/B staging-slot variants to remove the
  per-token `cudaEventSynchronize`; (4) port the #28874 ordering; (5) duty-cycle
  keep-alive A/B to close the G15-vs-G9 contradiction; (6) pinned-vs-pageable
  micro-benchmark of the 20 KB handoff; (7) explicitly not: multi-device graphs,
  peer copy, Windows clock tooling. Details + URLs: D104 doc section 12.

## 2026-09-27 - D104 G20: handoff механика + две моды дуо-лейна (бистабильность)

- Шаг 1 плана G19 выполнен: `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1` на
  HIP/Windows работает (302 trace-строки, 0 fallback), `l_out-32` = 0.014-0.065
  мс. НО блок остаётся через другую дверь: следующая за async-цепочкой
  CPU-копия `rs_s_copy` (4 B) делает `ggml_backend_synchronize(split_backend)`
  (ggml-backend.cpp ~1818) и ждёт ВЕСЬ граф продюсера через D2H→event→H2D
  (измерено 22.0 мс). Sync-путь платит то же ожидание явно (17 мс на
  l_out-32) — async лишь переносит ожидание, не убирает.
- Реордер в духе #28874 (CPU-входы раньше cross-device; сплиты с host-весами
  без реордера) механически убрал блок (rs_s_copy 0.125 мс), но perf
  нейтрален: блок перекрыт уже бегущим графом продюсера. Правка ОТКАЧЕНА
  (правило: нет выигрыша — нет кода), рантайм = HEAD.
- КЛЮЧЕВОЕ: дуо-лейн БИСТАБИЛЕН — быстрый режим ~27.5 и медленный ~24 t/s,
  переключения между сериями без корреляции с бинарём/env/соло-прогревом
  (хронология: 18:17 27.7 → 18:30-19:40 22.9-24.6 → 20:00-20:08 26.3-27.7 →
  20:20+ 23.0-25.0). Соло стабилен 31.4-32.3 на ОБЕИХ картах в любом режиме;
  prefill тоже бистабилен (1893-1940 vs 2040-2088).
- Окна устройств в медленном режиме: растёт ТОЛЬКО окно НЕдисплейной ROCm1
  (14.549 → 19.666 мс), ROCm0 стабильна (14.981 → 15.040). Гипотеза:
  частота/p-state ROCm1 падает в паузе ~21 мс между её стадиями; дисплейная
  карта иммунна (display держит частоты); согласуется с G15 duty-пробой
  (−7.7..−12.4% при паузах 6-26 мс) и объясняет весь исторический разброс
  дуо 22.9-27.7. Хендовер понят и ограничен: оба пути стоят одинаково.
- Отозвано: «async staging = −3.6 t/s» (пара trace-off/trace-on была жертвой
  переключения моды). Честные пары (быстрый режим, чередование A-B-A-B):
  OFF 27.2-27.7 vs ON 26.3-27.3 = ~−0.5..−1.0 t/s.
- ПРАВИЛО: A/B на дуо-лейне только чередованием A-B-A-B в одном временном
  окне + окна устройств как индикатор моды; одиночные пары «до/после»
  невалидны. СЛЕДУЮЩИЙ ШАГ (приоритет №1): keep-alive A/B на ROCm1
  (G19-план №5) — env-gated фоновый поток с крошечным ядром; если медленная
  мода исчезнет — фикс = «держать вторую карту занятой», а не «ускорить
  хендовер». Подробно: D104 doc §13.

## 2026-09-27 - D104 G21: гипотеза idle-clock ОПРОВЕРГНУТА активным воспроизведением

- duty-проба на ROCm1 (8 ГБ буфер, паузы 0/6/13/26 мс, с/без keep-alive
  2 мс/16 КБ параллельно): kernel ms/chunk ПЛОСКИЙ (6.48-6.65 мс), GB/s
  614-619, стен юнита 12.93-13.03 — паузы НЕ замедляют ядра в обоих случаях.
  Единственный эффект: cyc/byte при 26 мс = 0.83-0.87 (SM-часы проседают, но
  ядро память-лимитировано и время не растёт). G15-числа (−7.7..−12.4% при
  паузах 6-26 мс) НЕ воспроизводятся — отозваны как доказательство.
- Два независимых аргумента против модели «idle-половина токена»: (1) соло
  на ROCm1 имеет тот же паттерн (стадия ~14.5 мс + пауза ~17 мс) и стабилен
  31.4-31.6 t/s даже в медленном периоде дуо (D3, 20:50); (2) подпись
  медленного режима = prod-окно +35% (14.5→19.7 мс) — duty/частотный эффект
  масштаба 0-3% её не даёт.
- Медленный режим НЕ воспроизводится по требованию: 5 дуо-прогонов подряд
  (22:11-22:13, d104-g20-catch-1..5) = 27.29-27.72 t/s по 64 токенам —
  обычный быстрый режим. Ранее указанные 28.2-28.9 относились к прогреву на
  16 токенах; исправление и таблица в D104 §14.5. Не
  вызывается ни паузами, ни плотной серией, ни бинарём/env. Похоже на
  внешний периодический фактор.
- РЕШЕНИЕ: keep-alive направление (G19 №5) ЗАКРЫТО как опровергнутое — в
  рантайм keep-alive не добавляем. Медленный режим ловить «в моменте»:
  (1) дуо-прогон с GGML_TRACE_CUDA_GRAPH_DEVICE_TIMING=1 (окна), (2) сразу
  `d104-duty-probe.exe 1 2 2 "0" 3 1` на ROCm1 — если GB/s далеко ниже ~615,
  карта в деградированном состоянии (часы памяти); если GB/s нормальный при
  широких окнах — деградация дуо-специфична, следующий зонд — хост/PCIe;
  (3) Get-Process на предмет посторонних GPU-пользователей в этот момент.
- Лейн в обычном быстром режиме (дуо 27.29-27.72). Открыта декомпозиция
  хендовера (G19 №2); pinned-vs-pageable 20 КБ (№6) измерен в D104 §15.

## 2026-09-27 - D104 G9: split penalty is not graph length, handoff or idle time

- Uneven splits (`llama-bench tg32`, MXFP4, `-dev ROCm0/ROCm1 -sm layer`) lower
  per-node cost as a stage grows, but only buy `+6.0%` wall from `50/50` to
  `80/20` and never reach the solo `5.82 us/node`: `20/80` `6.27/23.17 ms`
  (813/2843 nodes), `50/50` `13.90/14.57 ms` (1890/1766), `80/20`
  `21.20/6.18 ms` (3030/626). The last device additionally pays `~1.8 ms` of
  `lm_head` per token it carries.
- Lengthening the work per decode step does not help: `-np 2` greedy over 64
  tokens gives `33.19 -> 60.03` tok/s solo (`1.81x`) and `29.37 -> 52.98`
  split (`1.80x`), so the split/solo ratio stays `0.885 -> 0.883` while the
  per-stage window only grows `13.96 -> 14.68 ms` for twice the tokens.
- One-card synthetic split (`scripts/research/d104_duty_probe.hip`, 8 GB of
  real q5_K blocks through the production `ncols_dst=1` `mul_mat_vec_q` loop):
  one stage `12.935 ms` (`618.5 GB/s`) on ROCm1 and `12.832 ms` (`623.4 GB/s`)
  on ROCm0; two stages `+1.1% / +0.0%`; plus a real 20 KB host-staged
  boundary `+2.7% / +2.2%`; plus a 2 ms idle `+18.2% / +18.3%` (mostly lost
  duty cycle). Kernel rate after an idle gap loses only about `+4%`
  (`1.689 -> 1.737 / 1.751 / 1.761 ms` per 1 GB chunk at `0 / 500 / 2000 /
  8000 us`).
- Instrument correction: with a drained queue, a HIP event recorded after a
  host wait is timestamped before that wait, so `device_ms` came out as
  `gap + kernel`. An uncorrected `sleep_for` version (Windows rounds it to
  `~15.6 ms`) produced a fictitious `3.6x` collapse. Interpret previously
  recorded split-stage windows with this in mind.
- In-graph instrument surface (`scripts/research/d104_capture_probe.hip`,
  ROCm 7.2 / gfx1201 / Windows): capture on the legacy default stream fails
  with `operation not permitted when stream is capturing` (a dedicated
  non-blocking stream works in all three capture modes), and
  `hipEventRecord` inside a capture returns `no error` but leaves no
  event-record node in the graph (2 kernel nodes only). Per-kernel in-graph
  timing therefore needs in-kernel timestamps/byte counters or an explicitly
  built graph (`hipGraphAddEventRecordNode`), not captured events.
- Burst clocks (`s_memrealtime` is unavailable for gfx1201, so the clock comes
  from in-kernel `clock64()` over a host wall outside the gap): on ROCm0 a
  `1.7 ms` burst after `>= 6 ms` idle runs `12-14%` slower than the identical
  burst run back-to-back, with `cycles/byte` flat (`0.976-0.995`) - a real
  power-state ramp of about `13%` in SM clock; ROCm1 shows only `+1.0-1.7%`.
  At real stage size (`12.9 ms` stream, `14 ms` idle) the loss is `~0-1%` on
  both cards, so DVFS is real but explains at most `~1%` of the `~13%` `50/50`
  deficit. A per-stage host cost of `~0.15 ms` (ROCm1) / `~1.0 ms` (ROCm0) on
  a drained queue is idle-independent and is the next thing to measure in the
  real split.
- In-kernel `clock64()` accounting with both timestamps on ONE SM (the counter is
  per-SM, so cross-SM subtraction was the old G10b bug: a watcher block spins on
  the highest-index block's finish flag) locates the `50/50` deficit inside the
  kernels: for identical MXFP4 shapes in the no-graph lane, `cyc/byte` is
  `0.006005` solo against `0.006916` (dev0) and `0.006828` (dev1) in the split,
  i.e. `+14-15%`. With `+13%` wall time per byte over the same arm, that gives
  `f_sm` ratio `1.15/1.13 ~= 1.02` (SM clock unchanged) and a per-device
  effective bandwidth ratio of `0.87`. The split therefore loses ~`13%` of
  per-card memory throughput while the SM clock and the host path stay put -
  consistent with the monotone dependence on split balance, and not
  reproducible by the two-server test because that arm keeps both cards
  continuously busy.
- Physical contention between the two cards is ruled out: two independent
  `llama-server` instances (one per card, same MXFP4 model) decoding at the same
  time keep their solo rates (`ROCm1 32.298 -> 32.251 ms/token`, `ROCm0 29.808
  -> 29.886`, ratios `0.999`/`1.003`, aggregate `55.5 t/s`). Graph churn is
  ruled out too: on the `50/50` lane the state trace shows `use=1 update=0
  props_changed=0` for 21 consecutive steps on both devices. Peer copy
  (`GGML_ROCM_ENABLE_PEER_COPY=1`, `29.375`) and peer plus async stage
  (`29.307`) stay within noise of the `29.082` control, and
  `GGML_HIP_DISABLE_GRAPHS=1` is worse (`28.359`), so none of those is the lever.
  The MMVQ cycle probe needs the no-graph lane and only covers the shapes it
  samples (`~83` launches/token, `~2.2 GB/token` of `~14.5 GB`).
- Consequences measured next (`d104_duty_probe.exe` with the same one-SM
  counter, `d104-np2-g11*`): one-card alternation of `12.9 ms` units with
  `13 ms` gaps preserves bandwidth (`0.98`) and only drops the derived clock
  (`0.88`), so it does not reproduce the split's per-byte loss - which revises
  the `f_sm`/bandwidth split above to provisional. The kernel cost also steps up
  only in the balanced regime: `cyc/byte` on dev0 is `0.005989` at `-ts 99/1`
  (solo `0.006005`), `0.005544` at `80/20`, `0.006929` at `50/50`, and the
  graph-lane per-node cost steps from `6.01` to `7.21 us/node` between `90/10`
  and `80/20`. Row split (`-sm row`) is 18x slower (`1.59 t/s`), so it is not a
  candidate despite keeping both cards busy.
- Practical verdict for decode: layer split serializes the token, so it cannot
  beat one card for a model that fits in `16 GB`. Two concurrent streams on ONE
  card give `59.4/60.4 t/s`, the `50/50` split gives `53.8/53.2`, two
  independent servers one card each `55.5`, and a single stream on one card
  `32.85` (`50/50`: `29.3`). Use one card for decode; the second card pays off
  in prefill, long context, or a second model instance.
- Crash forensics (D104 7.22), corrected: the row-split peer-copy sweep produced
  **both** a CRT fail-fast (`llama-bench.exe`, `0xc0000409` in `ucrtbase.dll`,
  `17:51:43/17:52:13/17:54:25/17:55:54`) **and** four GPU watchdog recoveries
  (`LiveKernelEvent`, `P1=141`, dumps `WATCHDOG-20260927-1751/1752/1754/1755`,
  with `20` `Kernel_141_*` dirs in the WER queue). The cause is an opt-in the
  fork explicitly disables: `GGML_ROCM_ENABLE_PEER_COPY=1` removes the
  Windows/RDNA4 guard (`runtime_device.inc:50-53`) and the HIP branch then issues
  a cross-device `cudaMemcpy2DAsync(..., DeviceToDevice)`
  (`runtime_compute.inc:697`) without peer access being granted (that needs
  `GGML_CUDA_P2P`, `runtime_device.inc:552-568`). Default host-staged row split
  ran for minutes with no watchdog (`1.49-1.61 t/s`); with `GGML_CUDA_P2P=1`
  enabled the supported peer path gives `3.98 t/s`, still ~`7x` below layer split.
  Do not enable the knob on this machine. Also today: a full bugcheck `0x3B` at
  `12:47` (minidump `092726-19968-01.dmp`, reboot `12:48:04`, last artifact a
  D104 `L0` ROCm bench at `12:36:27`) and two `amdhip64_7.dll` access violations
  at `16:08`/`16:46` - separate, open, matching the instability already noted in
  `AGENTS.md`. Method note: `C:\Windows\LiveKernelReports` and the WER queue need
  elevation, so an empty non-elevated listing must not be read as "no dumps";
  use Application-log `Windows Error Reporting 1001` instead. `rocblas\library`
  carries `56` gfx1201 Tensile artifacts, so the `Could not initialize Tensile
  host` text is a symptom, not a missing library.
- Peer access does not exist on this machine, measured with a queries-only probe
  (`scripts/research/d104_p2p_capability_probe.hip`): `canAccessPeer(0->1)` and
  `canAccessPeer(1->0)` both return `hipSuccess` with `can=0`, and
  `hipDeviceGetP2PAttribute(native_atomic)` returns `hipErrorInvalidHandle`. So
  the direct device-to-device branch can never be legal here, the `+ GGML_CUDA_P2P=1`
  row of the crash matrix is withdrawn (that knob granted nothing and the run
  used the same illegal traffic without crashing), and the correct repair is to
  make the illegal state unreachable rather than to enable anything: gate
  `ggml_cuda_peer_copy_enabled()` on peer access actually being enabled, log the
  capability per pair, and fall back to host staging on a failed direct copy
  instead of aborting. The safe staging path already exists
  (`GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE`, pinned ring + events,
  `runtime_backend.inc:141-200`) and is neutral everywhere it was measured - row
  split `pp64`/`tg8` `28.03`/`1.49` against `29.12`/`1.49` for scheduler staging,
  layer split `1949.4`/`25.00` against `1967.9`/`25.14` - so the transfer path
  holds no recoverable performance and the decode verdict is unchanged.
- G13 (2026-09-27, `Qwen3.8-27B-UD-MXFP4-requant`, f8 KV, b8192/ub1024, single
  stream, one session): **MTP, not topology, is the decode lever**. One card,
  8k: `31.96` -> `57.67 t/s` with MTP `n3` (`+80%`, acceptance `64.1%`); layer
  split for the same level: `27.55` -> `52.68`, i.e. the split costs `-13.8%`
  plain and `-8.7%` with MTP. **The model fits one card up to 16k with MTP**
  (`48.67 t/s` solo vs `44.39` split at L1), so the second card is optional for
  interactive work up to 16k; at 49k the split is mandatory
  (`13.53 + 3.1 GiB KV` against `~14.9 GiB` free) and gives `38.34` with MTP
  (`-8.8%` against solo L1, but L1 solo cannot hold 49k). `spec-n > 3` is not a
  lever: `n6` `35.65` (accept `38.3%`), `n8` `32.42` (`25.4%`) - acceptance
  collapse, `n3` stays optimal.
- G13 defect: the MTP step is latency-bound and 3x worse on the second card
  (`18.61/18.56/18.62` solo on `ROCm1` vs `57.67` on `ROCm0`, while the same
  card without MTP gives `31.46` and `ROCm0` without MTP `31.96`). Ruled out:
  draft context on the wrong device (0 `ROCm0` mentions in the `-dev ROCm1`
  run), the device handoff (`LLAMA_MTP_DEVICE_HANDOFF=0` -> `18.62`), raw host
  path (`scripts/research/d104_host_path_probe.hip`: 80 KiB H2D `0.107` ms
  `dev0` / `0.105` ms `dev1`), acceptance (identical `0.64062`). The probe shows
  the logged `37-133 ms` for an 80 KiB draft-embedding transfer is a *wait*: the
  MTP loop serializes CPU `GET_ROWS:mtp_tok_embd-64` -> H2D -> tiny graph ->
  sync per step. Large transfers are asymmetric though (`256 MiB` H2D `20.24` ms
  `dev0` = `12.6 GB/s` vs `38.99` ms `dev1` = `6.6 GB/s`) even though both
  report PCIe Gen5 x16, so keep bulk streaming off the second card. Ranked
  paths from here: use one card where it fits; cut the MTP step latency;
  independent drafter on card B (`--model-draft`, needs a small Qwen, none
  local); cross-request prefill/decode pipeline with KV handoff; clock keeper;
  speculative layer pipeline last.
- Verdict: segmentation, host handoff and idleness explain about a third of
  the `~11-13%` split deficit; the rest is still unattributed. Artifacts:
  `build_logs/bench/d104-g9-ts-*`, `build_logs/bench/d104-np2-*`,
  `build_logs/d104-duty-probe.exe`; details in D104 sections 7.14/7.15.
- Production-lane check (`bench2` L2, Q4_K_M, 30609-token prompt, 256 decode,
  `-dev ROCm1,ROCm0 -sm layer`): the `tg32` ratio gain does not scale up -
  decode `23.17` (`1,1`) / `23.37` (`1.2,0.8`) / `23.67` (`1.4,0.6`) /
  `22.92` (`0.8,1.2`) / `23.23` (`1,1` repeat), while prefill falls off with
  asymmetry (`1784 -> 1326 tok/s`). Decode repeatability `0.3%`, prefill drift
  on the identical config `+12.7%`. Keep `1,1`; placement is not a lever here.

## 2026-09-27 - D104 G8: short HIP graphs make MMVQ work more expensive

- Temporary, default-off `ncols_dst=1` MMVQ duplication inside the captured
  HIP graph, `llama-bench tg32`, `f8_e4m3/f8_e4m3`, `b8192/ub1024`, same binary
  and adjacent N=0/1/0 controls: Q4_K_M solo GPU window `22.10 -> 32.46 ms`
  (`+10.36`), dual 50/50 sum `30.46 -> 53.04` (`+22.58`). Fitting MXFP4
  reproduced `21.27 -> 31.41` (`+10.14`) versus `28.32 -> 51.56` (`+23.24`).
- Duplicating only one split device changes only that device's HIP event
  window; graph host launch adds `<=0.5 ms`. With only 32 MXFP4 layers on
  one GPU and the other idle, ROCm0 A/B/A measured `14.05/25.12/14.35 ms`
  and ROCm1 `13.91/25.91/14.10`: the extra cost does not require a second
  active GPU or its transfer. Full and half runs have the same MXFP4 MMVQ
  resource/launch signatures.
- `N=2` is synthetic: solo MXFP4 GPU-window increments were `+10.18` then
  `+4.97 ms`, while split increments stayed `+23.31` then `+20.65 ms` summed.
  Its solo `tg128` wall/GPU time was `73.37/36.51 ms/token` versus baseline
  `30.61/21.30`; `llama_synchronize` held most of the extra wall time. Do not
  interpret duplicated-run wall TPS as MMVQ bandwidth.
- Verdict: the G5 decode excess is in matmul/MMVQ execution, but these tests
  do not separate current clocks, GL2/DRAM traffic and HIP/WDDM scheduling.
  Adrenalin exposes only maximum frequency; this Windows ROCm SDK has no
  SMI/rocprofv3 executable. No MMVQ kernel rewrite is justified yet. Artifact
  set: `build_logs/bench/d104-g8-*`; gate and next counters in
  `docs/research/major-topology/D104_ROCM_DUAL_GPU_EXCHANGE_DECOMPOSITION.md`.
  No runtime change retained; controls returned to the pre-probe values.

## 2026-09-27 - D104 dual ROCm decode gap localized; clock-only explanation unproven

- L0 `f8_e4m3/f8_e4m3`, `b8192/ub1024`, `spec=none`, 64 output tokens:
  MXFP4 solo/50:50 decode `33.01/26.73 tok/s`; Q4_K_M `30.25/24.48`.
  The split adds `7.19/8.62 ms` to summed steady GPU graph windows.
- `GGML_CUDA_ABLATE=MUL_MAT,MUL_MAT_ID` leaves only `0.154/0.221 ms` of that
  GPU-window difference: `97.9%/97.4%` of the excess is in matmul-class work,
  including fused FFN. Ablated outputs are invalid; Q4 solo's chat parser
  returned HTTP 500 *after* its logged 64-token decode, so only internal
  timings were used for that arm.
- MXFP4 `llama-bench` graph windows: full ROCm0 `21.26 ms` (3656 nodes),
  32 layers ROCm0 `14.40 ms` (1704), 32 layers ROCm1 `13.97 ms`; dual stages
  `13.85/14.45 ms`. The slow short graph reproduces with the other GPU idle.
  Full and half placements have the same 10 MMVQ launch signatures (including
  shape, grid, registers and occupancy).
- Controlled post-synchronization idle `0/20/50 ms` on full ROCm0 changed the
  graph median `21.27/22.36/22.33 ms`. A 50-ms gap on 50:50 adds `~4.2 ms`
  **only to physical ROCm0**, independent of device order; ROCm1 changes by
  `<0.2 ms`. Idle sensitivity is real but does not establish current clocks
  or explain the full no-gap penalty. Adrenalin exposes no minimum-frequency
  control on this machine. The temporary `llama-bench` probe was removed and
  the binary rebuilt.
- Prefill correction: `2n/(n+1)` is the ideal for a *fixed number* of balanced
  microbatches, not a global `1.8x` two-GPU ceiling. The earlier `166%` GPU
  density mixed warmup and measured windows; it is withdrawn. Q4 solo `free 0`
  means no headroom, not proven spill. Artifacts: `build_logs/bench/d104-g5-*`,
  `d104-g6-*`, `d104-g7-*`; details and remaining hypotheses in
  `docs/research/major-topology/D104_ROCM_DUAL_GPU_EXCHANGE_DECOMPOSITION.md`.

## 2026-09-14 - Linux ROCm 10: E349 MTP row-contiguity abort FIXED, cost measured as zero

- Fix in `common/speculative.cpp` (build `9504`): the device-row decision moves
  in front of `common_batch_add()`, the in-batch staging row wins whenever it
  exists (same token as the pending row, keeps contiguity), and a mid-batch
  pending row is skipped with a trace instead of failing the batch. Hard error
  kept for any other non-contiguity.
- A/B on the pinned corpus (identical prompt bytes `1400c457da7b88ff`, lane `mtp`,
  handoff on, sparse on, 73.8K prompt, 2 agent turns):
  `non-contiguous MTP device rows` **1 per lane -> 0**; completion hashes
  `3c425d2355e626c7` identical; tools hash identical; acceptance
  **211/296 = 71.28% -> 211/296 = 71.28%**; turn-0 wall **78.80 -> 78.79 s**.
- So the fix is bit-neutral in observable behaviour and costs **nothing** in
  prefill or acceptance. The skip path never fired (preference supplies the row),
  which is why acceptance cannot move.
- `LLAMA_MTP_DEVICE_HANDOFF=0` (+15.8% prompt cost) is no longer needed.
- Artifacts: `/tmp/e349_{A,B,B2}.json` + logs, pinned corpus `/tmp/e349_corpus_A`;
  doc `docs/research/experiments/E349_mtp_device_handoff_row_contiguity_abort.md`.

## 2026-09-14 - Linux ROCm 10: E349 MTP device-handoff row contiguity aborts a long agent session

- Symptom: a ~89K-token agent session (task 6387, f8_e4m3 KV, MTP n2, ctx 151552)
  died with `spec process: non-contiguous MTP device rows: first=1 current=0
  batch_row=196` -> `failed to process speculative batch` -> 4x `no tokens to
  decode` -> `GGML_ABORT` at `tools/server/server-context.cpp:3144`.
- Root cause: the draft catch-up batch in device-handoff mode requires device
  rows to increase by one per added row (`common/speculative.cpp:1760-1768`); the
  check runs after `common_batch_add()` and `return false` leaves the batch
  half-built. Staging row 0 (the pending continuation) can only ever be the
  batch's first row, but a long session hands it back mid-batch. The abort itself
  is upstream's empty-batch guard (`server-context.cpp:3140-3146`, PR #20277),
  which is doing its job.
- Pre-existing since `41a8ca785` (2026-07-14, device handoff), NOT from the E348
  f16-tail change: the error is in probe logs from before that rebuild, and the
  tail only picks KV tensor types.
- Frequency: exactly 1 hit per MTP lane in every probe run with handoff on; also
  1 with sparse prefill fully off (`LLAMA_SPEC_PREFILL_WINDOW=0` +
  `LLAMA_MTP_DEFER_SPARSE_PREFILL=0`), 0 in every `LLAMA_MTP_DEVICE_HANDOFF=0`
  lane. So it is the handoff row mapping, not the sparse policy.
- Only working workaround: `LLAMA_MTP_DEVICE_HANDOFF=0`, measured at **+15.8%**
  on a 73.8K prompt (66.8 -> 77.4 s vs the no-MTP control);
  availability-only until the code is fixed.
- Proposed fix (not applied): decide the row before `common_batch_add()`, prefer
  the staging row when it exists (`device_row = k`, same token, keeps
  contiguity), skip instead of failing when only the pending row remains.
  Validate with `scripts/research/mtp_identity_probe.py` lane `mtp`: zero
  occurrences plus byte-identical greedy outputs.
- Artifacts: `docs/research/experiments/E349_mtp_device_handoff_row_contiguity_abort.md`,
  `/tmp/mtp_*.log`, `/tmp/mtp_handoff.json`.

## 2026-09-14 - Linux ROCm 10: E348 CAUSE FOUND - MTP auto hybrid f16 KV tail breaks agent sessions

- User test, MTP kept on: `LLAMA_VK_MTP_KV_LAST_F16=0` (pure f8_e4m3 target KV)
  makes the agent session use tools and answer normally; the fork default
  (auto tail, last 12 layers f16) loops. Three-arm attribution: `spec=none` fine,
  MTP + auto tail broken, MTP + `LAST_F16=0` fine -> the **hybrid KV tail**, not
  the speculative accept loop.
- What the tail costs at `ctx=151552` (measured, same binary): target KV
  8288 MiB (3552+4736) vs 4736 MiB (1776+2960) = **+3552 MiB**, KV bytes x1.75;
  prefill 971.6 -> 1106.6 t/s (**-13.5%**); decode 28.38 vs 28.24 t/s (neutral).
- Why the tail exists: `src/llama-kv-cache.cpp:166-172` - the MTP draft is
  assumed to read the last transformer layer's KV, so f16 there was meant to
  lift acceptance; auto-enabled in `common/common.cpp:1575-1595` whenever MTP
  meets quantized KV (`12` at ctx >= 98304, else `8`). The evidence behind it is
  Vulkan-lane work (D096/D097/W30, MXFP4/Q3). On ROCm the draft head is fed by
  device-handoff of the NextN hidden state (D094-c8j: HIP default handoff, Vulkan
  0 rows) and keeps its own 592 MiB draft cache, so the tail is charged to the
  target and never read by the draft. It also creates a cache where only the f8
  layers carry the D131 R9 `k_scale` satellites
  (`src/llama-kv-cache.cpp:462-466`).
- Decision pending (not applied, to keep the running A/B valid): stop
  auto-enabling the tail on ROCm, keeping the env override and rollback contract.
- Artifacts: `/tmp/mtp_fp8_ladder2-mtp*.log` (KV sizes + TPS),
  `/tmp/mtp_copies.{json,out}`; docs
  `docs/research/experiments/E348_rocm_fp8_kv_greedy_nondeterminism.md`.

## 2026-09-14 - Linux ROCm 10: E348 fp8-KV MTP attribution - hybrid-KV numeric change, not a proven accept-loop bug

- Trigger: agent session with `Qwen3.8-27B-UD-Q4_K_M` looped under MTP and did
  not loop with `--spec-type none`. User constraint: production lane is always
  fp8 KV (`f8_e4m3/f8_e4m3`).
- New tool `scripts/research/mtp_identity_probe.py` (one server per lane,
  sequential, greedy identity probes + scripted multi-turn tool loop; lane
  repetition is the null test; refuses to run when its port is busy).
- Reproducible result on a 74K-token prompt, fp8 KV, two processes per lane:
  `spec=none` `6e1ecfb6`, MTP with the fork hybrid tail `2dabfc07`, MTP with
  `LLAMA_VK_MTP_KV_LAST_F16=0` `9d558bcd` - all three stable across processes and
  all three different. MTP with fp8 KV silently enables
  `MTP + quantized KV: enabling hybrid KV cache (last 12 layers f16,
  LLAMA_VK_MTP_KV_LAST_F16=12)`, so MTP-on vs MTP-off is not a clean A/B: it
  also changes the target's own KV precision.
- Refuted: fork scheduler default `n_copies = 1`
  (`ggml/src/ggml-backend.cpp`, `GGML_SCHED_PIPELINE_COPIES`).
  `GGML_SCHED_PIPELINE_COPIES=2` returns the same greedy texts as `copies=1`
  (`6e1ecfb6`, `2dabfc07`) and reproduces across processes; it only shifts the
  agent-loop numeric path (`f1ba1a65` vs `b1bf4b38`).
- Rare one-off cross-process drift was seen in exploratory runs (`ffaa2a2e`,
  `34af43f7`, `1556c78d` vs `0078727e` within one run) but did NOT reproduce in
  the clean dedicated run; recorded as environment-sensitive, not a code defect.
- Lane cost (74K prompt): MTP prefill 950-980 vs 1120-1147 tok/s (`-13.5%`),
  decode 25.9-28.4 vs 19.8 tok/s (`+31..43%`).
- Next: three-arm agent-session loop test (none / MTP default / MTP +
  `LLAMA_VK_MTP_KV_LAST_F16=0`); `--flash-attn off` is unusable on quantized KV
  (server will not load).
- Artifacts: `/tmp/mtp_copies.{json,out}`, `/tmp/mtp_fp8_pair.*`,
  `/tmp/mtp_nulltest.*`, `/tmp/mtp_handoff.*`; docs
  `docs/research/experiments/E348_rocm_fp8_kv_greedy_nondeterminism.md`.

## 2026-09-09 - Linux ROCm 10: W30 MTP acceptance long prompts - KV16 REJECTED (prompt eval cost)

- Goal: raise MTP acceptance at L3 (98K ctx, 64.3K synthetic prompt).
- Found: `LLAMA_VK_MTP_KV_LAST_F16=16` raises MXFP4 acceptance **52.3% -> 67.9%**
  (171/252, 5 identical runs, deterministic) and decode 33.8 -> 38.4 (+13.6%)
  - **but prefill drops 1505 -> 1415 (-6%)**, aggregate 5.09 -> 4.92 (worse on
  this prefill-dominated workload).
- VERDICT: **REJECTED** - prompt evaluation throughput is the primary objective;
  the acceptance gain does not justify the -6% prefill cost. KV16/KV32/KV64
  identical; KV12 flaky; KV8 57.3%.
- Rejected levers as well: draft window expansion (2048..32768, some one-off
  87-90%), host handoff, DEFER=0, full-context prefill - flaky or no gain.
- Context/type dependence: L2 (30.6K) KV16 is WRONG (57.9%/42.0 vs 66.0%/49.2
  auto-8) - keep 8 at 49K; Q4_K_M L3 KV16/KV32 stays flaky (54-78%).
- Artifacts: `build_logs/bench/mxfp4-ab/w30l3-*`, `w30l2-mxud-kv16-*`;
  docs `W30_MTP_ACCEPTANCE_LONG_PROMPT.md` (marked REJECTED).

## 2026-09-09 - Linux ROCm 10: W28 L3 (98K) format sweep - MXFP4 wins hold; MTP acceptance drops

- Contract: `ctx=98304`, synthetic context, 64,287 prompt / 256 output,
  batch 8192 / ubatch 1024, f8_e4m3 KV, `ROCm1,ROCm0 -sm layer -ts 1,1`,
  `-ngl 999`, one slot, seed 42, temp 0.2, top-p 0.9, no-warmup. Clean `r1`
  runs (first pass was contaminated by a background Minecraft process and is
  archived as `*-r0-mc`; prompt TPS difference was -8% to -38%).
- Results (Linux L3):
  - Q4_K_M (UD) none: 1539.60 / 20.80 / 4.735
  - Q4_K_M (UD) MTP n3: 1329.83 / 33.27 / 4.568, acceptance 64.5% (167/259)
  - MXFP4-requant (UD) none: 1765.49 / 22.60 / 5.362
  - MXFP4-requant (UD) MTP n3: 1502.55 / 33.68 / 5.081, acceptance 52.4% (155/296)
  - MXFP4-requant (dense) none: 1769.05 / 22.90 / 5.387
  - MXFP4-hybrid-attnQ6 none: 1718.59 / 21.63 / 5.199
  - NVFP4-native none: 473.85 / 21.75 / 1.736
- Findings: MXFP4 prefill +14.7% and aggregate +13.3% vs Q4_K_M (W24/W26
  hold at 98K); MTP acceptance falls to 52-64% (vs 66-78% at L2) so MTP
  aggregate is slightly below spec-none; NVFP4-native not usable; hybrid
  neutral (extra Q6 bytes).
- Artifacts: `build_logs/bench/mxfp4-ab/w28l3-*-r1--*` (7) + 4x `-r0-mc`;
  `index.csv`/`index.md` updated; docs `W28_L3_98K_SWEEP.md`.

## 2026-09-09 - Linux ROCm 10: W26 MXFP4 prefill MMQ routing ACCEPTED (+17-21% prefill, decode neutral)

- Code: `ggml/src/ggml-cuda/mmq.cu` - `ggml_rdna4_mxfp4_mmq_max_ne11()` default 4096
  (env `GGML_MMQ_RDNA4_MXFP4_MAX_NE11` override) + explicit MXFP4 case in the
  RDNA4 `should_use_mmq` switch. NVFP4/Q4_K untouched.
- 3-run A-B-A (same binary, MXFP4-requant, batch 8192/ubatch 1024, f8_e4m3):
  - L1 prefill: A1 1868.58 / **B 2253.06** / A2 1860.53 = **+20.8%**; decode 29.38 vs 29.38 = 0.0%.
  - L2 prefill: A1 1765.78 / **B 2073.57** / A2 1766.62 = **+17.4%**; decode 25.89 vs 25.89 = 0.0%.
  - Aggregate: L1 +9.6%, L2 +10.8%.
- Adoption confirmation (no env): w26mmq-final-l2 prefill 2076.46 / decode 25.92.
- Q4_K control on `Qwen3.8-27B-UD-Q4_K_M.gguf` (plain Q4_K_M removed earlier):
  L2 prefill 1765.82 / decode 23.53 vs W20 baseline 1813-1815/22.29-22.32 -
  decode +5.5% (UD file 3.8% smaller, BW-limited), prefill -2.6% (NextN/unsloth
  layout); routing code for Q4_K unchanged (default 256 -> hipBLAS) -> NO Q4_K
  regression. UD-Q4_K_M is the Q4_K reference moving forward.
- Combined W24+W26 MXFP4: L1 prefill 2253 vs 1894 = +18.9%, decode nw8;
  L2 aggregate 9.76 vs 9.29 = +5.1%.
- Docs: `W26_MXFP4_MMQ_ROUTING_ABA.md`; README row added; W25 "MMQ gap" superseded.

## 2026-09-09 - Linux ROCm 10: W25 MXFP4/NVFP4 hybrid quality; acceptance profile; small_k rejected

- Lever 1 (quality-for-bytes) - found the optimum:
  - MXFP4-hybrid: `output.weight`+`token_embd.weight`+`blk.*.attn_qkv|q|k|v|output.weight` -> Q6_K, rest -> MXFP4.
    PPL 6.9925±0.05375 (bit-identical over 2 runs), +3.13% vs Q4_K (vs 7.1391 pure MXFP4 = -2.16% for +14% weights);
    4.85 bpw / 15.75 GiB; L2 decode 24.26, prefill 1770.
  - NVFP4-native (4.50 bpw): PPL 6.9840±0.05201 = +3.01%; L2 decode 24.81 but prefill 489 t/s (-4x).
  - Both far better than pure MXFP4 (+5.29%). imatrix still impossible for MXFP4/NVFP4.
- Lever 2 (acceptance) - exact profile measured, no gain from controls:
  - `#acc rate/pos = (0.800, 0.600, 0.432)`, mean accept 2.83 (n3).
  - n4: decode 44.155 (acc 50.3%); n2: decode 41.574 (acc 66.2%); p_min .5: decode 44.246 (acc 68.1%).
  - n3 is optimum; acceptance ~66% is a draft-state/target-calibration ceiling, not a tunable knob.
- Lever 3 (decode geometry) - small_k NOT for MXFP4: adding MXFP4 to ggml_cuda_mmvq_is_qwen_hot_type -> L2 25.835 vs 26.252 = -1.6% REJECTED, reverted.
  - Accepted 1-line remains: calc_nwarps RDNA4 ncols=1 MXFP4 -> nwarps=8.
  - MMQ routing gap confirmed: MXFP4/NVFP4 -> ne11<=128 in RDNA4 should_use_mmq (Q4_K<=256); at ubatch 1024 hipBLAS used, WMMA-I8 unused (W23 open, +18-20% prefill possible).
- Docs: `W25_MXFP4_QUALITY_ACCEPTANCE_DEEP.md`; README row added.

## 2026-09-09 - Linux ROCm 10: W24b native BF16->MXFP4 quality gate (PPL 7.1391, gate NOT passed)

- Native path completed: HF `Qwen/Qwen3.8-27B` (55.6 GB safetensors) ->
  upstream converter `--outtype bf16` -> `Qwen3.8-27B-BF16.gguf` (54.6 GB) ->
  `llama-quantize --tensor-type ".*=MXFP4"` -> `Qwen3.8-27B-MXFP4-native.gguf`
  (13,850.58 MiB, 4.25 BPW).
- **imatrix for MXFP4 not implemented** (quantize_mxfp4: `GGML_UNUSED(quant_weights)`
  in this fork and upstream master), so imatrix could not be applied.
- PPL (512 chunks, same contract as W21):
  `Qwen3.8-27B-MXFP4-native.gguf` = **7.1391 +/- 0.05414**
  vs Q4_K 6.7802 = **+5.29%**; vs MXFP4-requant 7.1937 = only -0.76%.
- Verdict: quality gate NOT passed. MXFP4 is format-limited (+5.3% PPL even
  native); keep Q4_K_M as production quality baseline; MXFP4 is a speed-only
  choice. No code change for this lever; models/artifacts:
  `Qwen3.8-27B-BF16.gguf`, `Qwen3.8-27B-MXFP4-native.gguf`, `w24_bf16/`.

## 2026-09-09 - Linux ROCm 10: W24 MXFP4 decode nwarps=8 (+3-5%) accepted; MTP draft precision negative

- Lever 3 (decode weight-stream geometry): RDNA4 `calc_nwarps` in
  `ggml/src/ggml-cuda/mmvq.cu` omitted MXFP4 for ncols=1 (it used 1 warp;
  simple-vec_dot types like Q4_K/Q6_K use 8). Added MXFP4 to the nwarps=8
  whitelist.
  - L1 (8450/128, spec none): decode 29.762 vs 28.342 avg control = **+5.0%**;
    prefill 1872 vs 1891 = -1.0% (noise).
  - L2 (33865/256): decode 26.252 (2 runs) vs 25.478 avg control = **+3.0%**;
    prefill 1773.7 vs 1797.1 = -1.3% (noise).
  - MTP n3 L2 (UD-MXFP4): decode 49.195 vs 48.3167 = **+1.8%**;
    acceptance 169/256 (66.0%) vs 166/264 (62.9%).
  - NVFP4 deliberately excluded (unmeasured). Change accepted in tree.
- Lever 2 (MTP acceptance via draft up-quantization) NEGATIVE:
  - `blk.64.nextn.eh_proj` Q6_K (head-only): L2+MTP decode 47.6868,
    accept 167/263 (63.5%) vs baseline 48.3167 / 62.9% - no gain.
  - `blk.64.*` Q6_K (final block + head): decode 46.7774 (-3.2%),
    accept 166/267 (62.2%) - no gain; extra bytes hurt the BW-bound stack.
  - Conclusion: acceptance gap is NOT draft-precision-limited (local path).
- Lever 1 (native BF16->MXFP4 + imatrix) continued in this session: HF
  `Qwen/Qwen3.8-27B` download, converter, imatrix, PPL gate.
- Artifacts: `build_logs/bench/mxfp4-ab/{mxfp4-nw8-*,mxud-mtp-nw8-l2,mxud-mtp-draftq6-l2,mxud-mtp-lastblockq6-l2}-*`;
  docs `W24_MXFP4_DECODE_NWARPS_MTP_DRAFT.md`.

## 2026-09-09 - Linux ROCm 10: W23 WMMA-I8 prefill +18-20% for MXFP4 (MMQ forced)

- Context: current L1/L2 (batch 8192 / ubatch 1024) run dequant+hipBLAS for
  prefill because MMQ is cut at ne11<=128 for MXFP4 (Q4_K<=256); trace showed
  ZERO mul_mat_q_case on L1 -> WMMA-I8 has NO effect in the default runs.
- Forced-MMQ A/B (GGML_CUDA_FORCE_MMQ_RUNTIME=1, all on WMMA-I8):
  - L1 MXFP4 prefill 2276.99 vs 1894.25 = **+20.2%** (decode 28.19 vs 28.49)
  - L2 MXFP4 prefill 2122.14 vs 1797.15 (avg of 2 controls) = **+18.1%**
    (decode 25.44 vs 25.48; aggregate 9.88 vs 9.29 = +6.4%)
  - Q4_K L1 force = 1847.68 vs 1915.98 = **-3.5%** (G08 confirms hipBLAS is
    the right path for Q4_K; the win is MXFP4-specific: single E8M0 scale +
    int8 A fragment + no dequant pass).
- Action: add MXFP4 MMQ routing at large ubatch (env-gated, default 128),
  validate 3-run A-B-A on L1+L2; likely adoption as default for MXFP4.
- Docs: `W23_MXFP4_MMQ_WMMA_I8_PREFILL.md`; README row added.

## 2026-09-09 - Linux ROCm 10: W22 matrix correction - MMQ prefill already on WMMA-I8

- Source audit + runtime trace (GGML_TRACE_MMQ_PATH=1): on RDNA4 the MMQ
  kernel always launches `mul_mat_q<type,mmq_x,need_check>` with
  `use_dp4a=false`, and `mmq_select_vec_dot` returns `vec_dot_mma`
  (`vec_dot_q8_0_q8_1_mma`) -> the MMQ prefill path is **already running on
  INT8 WMMA** (`mma.cuh:1200` wmma_i32_16x16x16_iu8_w32_gfx12; also
  `load_tiles_mxfp4` writes the MMA layout). W21's "int types stay DP4A" is
  **corrected**.
- Consequence: there is no MMQ-i8 port to implement; matrix hardware is
  already utilized for prefill. MMQ is only 7.8% of prefill time (W17), so
  prefill is not MMQ-compute-bound. WMMA-I8 cannot help decode (MMVQ
  ncols=1) - decode remains bandwidth-limited (W20).
- Remaining real levers: native BF16->MXFP4 quality gate (+imatrix),
  MTP acceptance/state, decode weight-stream geometry, GDN trace.
- Docs: `W22_MATRIX_PREFILL_AUDIT.md`; W21 readme row + note corrected.

## 2026-09-09 - Linux ROCm 10: W21 quality check + matrix audit (WMMA-I8 5.9x)

- MXFP4 quality: perplexity (512 chunks, repo corpus) Q4_K_M **6.7802
  +/-0.0505** vs MXFP4-requant **7.1937 +/-0.0547** -> **+0.4135 (+6.1%)**.
  This is the requant+no-imatrix worst case; native BF16->MXFP4 expected
  closer to Q4_K. Trade: +15% decode / +22% MTP at +0.41 PPL (speed runs OK,
  quality claims need native + imatrix).
- Matrix audit: gfx1201 supports `wmma_i32_16x16x16_iu8_w32_gfx12` (INT8 WMMA
  m16n16k16, signed, 8B/lane A/B, i32 acc). NO native FP4 WMMA on RDNA4
  (rocWMMA f8=MFMA/CDNA only; llama `mma_block_scaled_fp4` = Blackwell only).
  llama.cpp already uses WMMA f16/bf16 for MMQ; int types (MXFP4/Q4_K) stay
  DP4A. MMVQ decode cannot use WMMA (ncols=1) -> decode stays BW-bound.
- Microbenchmark (`scripts/research/w21_bench_wmma_i8.hip`, 8 acc):
  DP4A ~31.8 T MAC/s, WMMA-I8 ~186 T MAC/s -> **5.85-6.30x**.
- Next candidate (W22): env-gated MMQ-i8-WMMA for MXFP4 prefill
  (`load_tiles_mxfp4` already writes int8-layout A; needs i8 mma primitive +
  raw int8 B load + mmq routing); expected prefill win 1.5-3x (not 6x).
- Artifacts: `docs/research/rdna4-architecture/W21_MATRIX_WMMA_I8.md`,
  `scripts/research/w21_bench_wmma_i8.hip`.

## 2026-09-09 - Linux ROCm 10: W20 MXFP4 + for MTP +22.4% (stack 2.17x)

- MXFP4 non-spec L2: +15.30% decode (A-B-A confirmed), prefill noise.
- **MTP n3 L2 A-B-A: Q4 38.9836/39.9387 vs MXFP4 48.3167 -> +22.44% decode**,
  prefill +0.8% (noise). Full stack MXFP4+MTP = **48.32 t/s = 2.17x** the
  Q4 spec-none L2 decode (22.31) and 1.9x Q4+MTP.
- NVFP4 single: decode 28.08 (similar to MXFP4) but **prefill 469 t/s (-4x
  worse - non-Blackwell MMQ not optimized) -> not a dense default**.
- Acceptance on L1 MTP requant dropped 78%->58% (draft also requantized);
  L2 accept ~63% stable - native BF16->MXFP4 should raise both.
- Bottom line (R9700 question): the raw non-spec ceiling on 2x 9070 XT is
  ~25.7 t/s MXFP4 (vs 22.3 Q4); with in-tree MTP n3 it reaches **48.3 t/s
  effective** - 2.17x current Q4 baseline. R9700's 200-280 t/s MUST include
  speculative/custom stack (physical BW ~1.3 TB/s; 27B weights alone would
  cap plain decode ~35 t/s).
- Models: `models/Qwen3.8-27B-{MXFP4,NVFP4,UD-MXFP4}-requant.gguf`.
- Docs: `rdna4-architecture/W20_MXFP4_DECODE_MEASURED.md`.

## 2026-09-09 - Linux ROCm 10: W20 MXFP4 decode +15.3% (first R9700-path result)

- In-tree MXFP4 requant of Qwen3.8-27B (5.01 -> 4.25 BPW, 16 304 -> 13 851 MiB)
  via `llama-quantize --allow-requantize --tensor-type ".*=MXFP4" ... MXFP4_MOE`
  (MXFP4 type/MMVQ/MMQ fully wired; `blackwell_mma_available` false on HIP so
  DP4A path, no WMMA).
- L2 A-B-A (30609 prompt / 256 decode, f8 KV, spec none, ROCm1,ROCm0, no warm):
  decode A 22.3155 / B 25.7168 / A2 22.2934 -> **+15.30%**; prefill -0.76%
  (noise); aggregate +5.17%. L1: 24.46 control / 28.49 = +16.47%.
- Interpretation: decode gain == -15.2% weight bytes (4.25/5.01 BPW);
  confirms W19 revised (bandwidth-limited, not ALU): W16 prefetch /
  W18 instruction cuts all ~0; MXFP4 wins by streaming fewer bytes + simpler
  E8M0 scaling. Prefill unchanged (same MMQ DP4A density).
- Model artifact: `models/Qwen3.8-27B-MXFP4-requant.gguf` (13.85 GB;
  requant quality caution - native BF16->MXFP4 needs full BF16 GGUF which is
  not yet complete).
- Next: NVFP4 A/B; native BF16->MXFP4; MTP n3 + MXFP4 combo (~45 tok/s
  predicted); R9700 280 tok/s needs speculative (physical BW check in W20).

## 2026-09-08 - Linux ROCm 10: W18 dot2-hoist REJECTED (no-gain), W19 interpretation updated

- W18 micro: dot8 (`v_dot8_u32_u4`) = same IPC as DP4A but 2x MAC/instr
  (745 vs 744 Gi/s; 5963 vs 2978 GMAC/s); exact 8-bit activation
  decomposition needs same #instructions -> dot8 not viable.
- W18 dot2-hoist prototype (precompute dmin activation sum once per block,
  bit-identical, `GGML_MMVQ_Q4K_DOT2_HOIST` env): L1 A-B-A decode
  24.1759 / 24.2095 / 24.2057 -> **+0.08% (noise)**; prefill neutral.
  REJECTED; code reverted to HEAD. Artifacts:
  `build_logs/bench/w18-dot2hoist/*`, `/tmp/w18-snap/`, host emulator
  `/tmp/w18_emu/emu.cpp` (0 fails @200k).
- **Updating W19**: removing ~50% of DP4A from the fused q4_K dot loop had no
  effect -> kernel is memory-system/issue limited, not ALU-bound (SQ_BUSY
  100% includes memory-issue cycles). Next experiment: GL2C_EA_RDREQ*
  request-size / L2 hit profile per kernel.
- Docs: `rdna4-architecture/W18_INT4_DOT8_EXACT_PLAN.md`,
  `W19_DECODE_BOTTLENECK_DIAGNOSIS.md`, README, this log; no code changed
  after revert.

## 2026-09-08 - Linux ROCm 10: W19 decode bottleneck diagnosed + W18 exact INT4 plan

- First SPM (hardware counter) decode profile with `rocprofv3 --pmc GPUBusy
  SQ_BUSY_CYCLES ...` on Qwen3.8-27B Q4_K_M, 200 decode tokens, ROCm1,ROCm0:
  MMVQ = **86.7% of kernel time** (fused q4_K 45.9%, 110 calls/token);
  GDN 0.9%, FA 0.57%; kernel time 35.7 ms/token vs wall ~43.9 ms/token
  -> **~19% outside kernels** (~700 launches/token).
- **Compute/issue-bound decision**: fused q4_K `SQ_BUSY_CYCLES` ~470k at
  0.148 ms avg -> ~93-100% of cycles at 3.2-3.4 GHz boost. The kernel is not
  bandwidth-limited (59% peak, W16 prefetch -0.64%, C1b occupancy +1.10%
  exhausted). The lever is instructions, not memory: W18 exact split of q8_1
  byte into `lo + 16*hi` and two `v_dot8_u32_u4` (8 MAC/instr) - bit-identical.
- Counter limitations: L2CacheHit/MemUnitBusy/OccupancyPercent=0 in this group;
  WAVE_DEP_WAIT/VALUInsts group collected 0 PMC rows; 20+ counters -> error 38.
  Artifacts: `/tmp/vkprof4/d4_results.db` (931 MB) + summary; W19 note.
- Docs: `rdna4-architecture/W19_DECODE_BOTTLENECK_DIAGNOSIS.md`,
  `W18_INT4_DOT8_EXACT_PLAN.md`; no code changed this day.

## 2026-09-07 - Linux ROCm 10: W17 profiler tooling adopted - first device profile

- Adopted the only ROCm-10-specific useful item from W17: `rocprofv3`
  per-graph/kernel trace. Added
  `scripts/research/rocprof_summary_top.py` (ranks KERNEL_DISPATCH and
  HIP_GRAPH rows from `rocprofv3 --summary`; validated on a short run;
  parse stops at the section boundary - the all-domain table otherwise
  double-counts every kernel).
- Invocation validated: `rocprofv3 -d DIR -o NAME --hip-graph-trace
  --hip-trace --kernel-trace --stats --summary -D -u msec
  --summary-output-file DIR/summary.txt -- <llama-server ...>`; output is
  flushed on SIGTERM (server needs a second TERM in practice).
- First device-level kernel profile (short: ctx 4096, 19 prompt / 11 out,
  f8_e4m3 KV, flash on, spec none, ROCm1,ROCm0; kernel time 353.42 ms over
  42 distinct kernels):
  - MMVQ family = ~72.6% (fused q4_K ncols=1 alone 113.64 ms / 32.15%),
    confirming weight-stream / decode MUL_MAT (W13/W16) as the correct
    primary target.
  - `gated_delta_net_cuda<128>` = 5.35 ms / **1.51%** (432 calls): W12
    trace 13.5% was sync-inflated; measured real share is below the W14
    modeled 5-8% - no GDN prototype priority.
  - `flash_attn_ext_f16` = 2.00 ms / 0.56%: FP8 K/V WMMA not hot under this
    contract (H80 negative result stands).
  - `__amd_rocclr_copyBuffer` 716 calls / 1.42% + `hipMemcpyAsync` 1150
    calls (51.8% HIP_API time): copy/quantize motion is the next "other"
    cluster after MMVQ.
- ARTIFACTS: `/tmp/w17-run2/w17_results.json` (70 MB, `--hip-trace`) and
  `.../summary.txt`; W17 note updated.

## 2026-09-07 - Linux ROCm 10: W17 feature scan - no new compute candidate; profiler tooling candidate

- Per the "candidates must be ROCm-10-specific" rule, scanned what the new
  stack actually adds (release notes 10.0.0 + local SDK diff 10.0 vs 7.14.1
  + llvm-mc/hipcc ISA probes):
  - Vector `th:TH_LOAD_NT` (b64/b128) is expressible on LLVM 23 (`u64` ->
    `global_load_b64 ... th:TH_LOAD_NT`; native vector -> b128), same in
    7.14.1; but the only measured use (H80 FP8 KV) regressed -28.2% prefill
    / -22.8% decode, closed.
  - No prefetch ISA on gfx1201 (`s_prefetch`/`global_prefetch`/`v_prefetch`
    all fail llvm-mc); `__builtin_prefetch` lowers to loads (W16 measured
    negative).
  - `hipEventDisableTiming`/coalesced events: ggml uses events only in debug
    trace, not hot path. `hipMemGetDefaultMemPool`: parity API, no perf path.
  - Cluster launch attrs identical to 7.14 headers; MMVQ blocks read disjoint
    weight rows - no sharing benefit. HIP DeviceResource/SM partitioning and
    CK a8w8 (MI355X) not applicable to Radeon decode.
- Positive finding: `rocprofv3 --hip-graph-trace` (per-node graph attribution)
  is installed and CLI-verified in 10.0 - useful diagnostic for future
  decode candidates (weight-stream / GDN device trace), i.e. the only
  immediately adoptable ROCm-10-specific item (tooling, no runtime change).
- Verdict: no new compute-kernel candidate from ROCm 10 itself; next compute
  work (if any) stays a ROCm-10-validated C1-family follow-up. Artifacts:
  `W17_ROCm10_FEATURE_SCAN.md`, README.

## 2026-09-07 - Linux ROCm 10: W16 MMVQ K-stream prefetch REJECTED (-0.64%)

- Candidate: software prefetch of the next K-block weights in
  `mul_mat_vec_q` (MLP hypothesis for the ~40-45% of peak BW gap at
  ncols_dst=1). Env-gated `GGML_MMVQ_RDNA4_QWEN_PREFETCH=1` (default off);
  `__builtin_prefetch` is expressible (LLVM IR `llvm.prefetch.p1` survives;
  no H80-style drop); deterministic smoke byte-identical.
- A-B-A on the same L2 49K contract (ctx 49152, b/ub 512/512, f8_e4m3 KV,
  flash on, spec none, no-warmup, seed 42, ROCm1,ROCm0 -sm layer -ts 1,1,
  30609 prompt / 256 out):
  - A (C1b control): decode 22.7642 / prefill 1763.5
  - B (C1b + prefetch): decode 22.6221 / prefill 1748.5
  - A' (C1b control): decode 22.7709 / prefill 1751.6
  - decode delta = **-0.64%** (22.6221 vs 22.7676 interpolation); candidate
    below both controls; prefill also slightly lower (-0.5% aggregate).
- Interpretation: the 3-iteration K loop at 2048 threads/SM (100% occupancy)
  already keeps enough loads in flight; the extra prefetch instructions are
  dead work. The 40-45% "peak BW" figure is a theoretical DRAM ceiling, not
  a per-thread MLP wall - this kernel does not approach it at ncols_dst=1
  for reasons that are not fixed by prefetch.
- VERDICT: REJECTED; prototype reverted (`mmvq.cu` byte-identical to HEAD,
  clean rebuild). Artifacts: `build_logs/bench/q38-w16-prefetch/`; W16 note.
- Lesson: "toolchain can express it" is not a win; only the A-B-A decides.
  Next MMVQ candidate should change the memory system (L2 residency) or the
  geometry, not add instructions to an already-latency-covered loop.

## 2026-09-07 - Linux ROCm 10: C1b staged x/gate reduce fresh A-B-A (+1.10% decode)

- Re-check of W13 C1b (staged x/gate reduce, committed default) against a
  temporary legacy dual-buffer snapshot on the current Linux ROCm 10 build:
  contract ctx 49152, b/ub 512/512, f8_e4m3 KV, flash on, spec none,
  no-warmup, seed 42, ROCm1,ROCm0 -sm layer, 30609 prompt / 256 out.
- Decode: A 22.5448 / B (C1b) 22.7801 / A' 22.5213 -> +1.10% over the
  control interpolation; prefill neutral; aggregate within noise.
- Resource trace: fused q4_K (K=5120/17408) shared 14336 -> 7168 B,
  max_blocks 4 -> 8, occupancy 50% -> 100% - the occupancy lever is fully
  exhausted (thread-limited 2048/256 = 8 CTAs); `[row][lane]` shared layout
  is bank-conflict-optimal, so no further C1b-family change is warranted.
  Residual MMVQ gap is weight-stream bandwidth (separate candidate).
- Artifacts: `build_logs/bench/q38-c1b-fresh/` (base-a, cand-b, base-a2);
  W13 "C1b fresh Linux re-check".

## 2026-09-07 - Linux ROCm 10: C2 MTP draft-batch weight reuse falsified (source audit)

- Candidate C2 (W13): batching 2-4 MTP draft tokens into `ncols_dst 2..4`
  launches would read the weight stream once per draft group instead of per
  draft token. Source audit (`common/speculative.cpp` +
  `src/models/qwen35.cpp` + `tools/server/server-context.cpp`) falsified the
  premise; no GPU runs, verdict source-definitive:
  - The MTP draft context is a SECOND context on the same target model
    (`ctx_type=LLAMA_CONTEXT_TYPE_MTP`) and its graph executes ONLY the last
    transformer block + NextN head (`il = n_layer - nextn_predict_layers`),
    not the full 65-block model - so per-step re-reads are ~170 MB, not
    ~17 GB.
  - Target verification already batches `sampled` + ALL draft tokens into one
    `llama_decode` (`ncols 2..4`), so the dominant full-model weight stream
    is read ONCE per draft group.
  - Draft steps are one token per step per sequence and autoregressively
    dependent (step i+1 samples step i's logits), so within-sequence
    batching is impossible; cross-sequence batching already exists.
- Residual MTP lever is acceptance/tuning, not weight-stream geometry; the
  MTP n2 production row (`+24.97%` decode, 97-99% acceptance) is unchanged.
- W15 (C2) closed. Artifacts: `docs/research/rdna4-architecture/W15_MTP_DRAFT_BATCH_WEIGHT_STREAM_AUDIT.md`.

## 2026-09-07 - Linux ROCm 10: H80 FP8 KV "streaming" candidate REJECTED

- Hypothesis (H80): mark only the FP8 K/V cache reads as non-retained
  (`th:TH_LOAD_NT`) so they no longer evict the Q4_K_M weight stream from
  L2 during decode, without changing the FP8-to-fp32 value semantics of the
  native RDNA4 WMMA KQ path.
- Verification performed on ROCm 10.0.0 / gfx1201, Linux:
  - `hipAccessPolicyWindow` stream attribute: `hipDeviceAttribute
    AccessPolicyMaxWindowSize` returns **0** on gfx1201 and
    `hipStreamSetAttribute(hipLaunchAttributeAccessPolicyWindow, ...)`
    returns `hipErrorInvalidValue` **invalid argument**. The official
    CUDA-style access-policy-window path is **not implemented** on this
    hardware; this closes the "no code change" branch with a runtime probe,
    not a guess.
  - rocWMMA fragment coordinate mapping for `matrix_a, 16,16,16, fp8_e4m3,
    row_major` at the **32-lane** wave size used by gfx12 was derived with
    a byte-addressable probe (`/tmp/fp8_probe/k_32_probe.cu`): each lane
    owns 8 elements, `row = lane & 15`, `col = i + ((lane>>4)&1)*8`,
    address = `row*ldm + col`.
  - A manual reconstruction with `__builtin_nontemporal_load` is
    **bit-identical** to `wmma::load_matrix_sync` at the mma level
    (`mismatches=0`, `/tmp/fp8_probe/k_32_builtin_v.cu`), so the mapping
    is correct.
  - **LLVM vectorization conflict**: on the actual `fattn-wmma-f16.cu`
    kernel the compiler keeps the nontemporal loads **scalar**
    (`global_load_d16_u8 ... th:TH_LOAD_NT`, 1089 occurrences in the
    produced .s) and does not vectorize them into a single `b64`.
    When it does vectorize (`global_load_b64`) it silently **drops the
    `th:TH_LOAD_NT` modifier**. Inline assembly
    `global_load_b64 ... th:TH_LOAD_NT` is accepted by the assembler, but
    cannot be expressed from HIP with the clang register constraints that
    keep the 64-bit flat address coherent (raw probe reads the pointer
    bytes, not memory; server run faults with `HSA_STATUS_ERROR_MEMORY_FAULT`).
- Adjacent L1 fp8 A/B (Qwen3.8-27B-Q4_K_M, dual ROCm layer split, b8192/
  ub1024, f8_e4m3/f8_e4m3 KV, spec none, cold/no-warmup):
  - control (no flag): prefill **1884.37** / decode **26.27** tok/s.
  - scalar NT (`GGML_HIP_F8_KV_STREAMING=1`, per-element builtin):
    prefill **1353.35** / decode **20.27** tok/s.
  - Deltas: **-28.2% prefill, -22.8% decode** - the per-element scalar
    version is a clear regression even though the TH modifier is emitted.
- Conclusion: H80 as implemented is **not viable** on gfx12. The
  streaming hint is only emitted when the reads are scalar, and scalar
  u8 loads destroy the coalesced wmma load pattern; the vector b64 form
  with TH is not reachable from HIP inline asm on this toolchain. The
  prototype was reverted; the fp8-KV win (D098/D099 production rows above)
  remains fully intact. Saved reference:
  `/tmp/h80_prototype_fattn-wmma-f16.cu`.
- Artifacts: `/tmp/fp8_probe/` (mapping + equivalence probes),
  `/tmp/h80_bench/h80-f8-{base,nt}-l1` (A/B), `/tmp/th64.s` (assembler
  b64+TH proof).

## 2026-09-07 - Linux ROCm 10: FP8 KV confirmed across L1/L2/L3 (spec none)

- Completes the three-level sweep on the same layer-split lane
  (`ROCm1,ROCm0`, b8192/ub1024, q8_0 control vs f8_e4m3 candidate):
  - L1 8K (7901/128): q8 `1838.37/24.04`, 9.62 s; f8 `1902.20/24.81`,
    9.31 s. Deltas `+3.47%` prefill, `+3.21%` decode, `-3.22%` total.
  - L2 49K (30609/256): q8 `1321.64...` (see FP8 row), f8 `1814.30/22.61`,
    28.20 s, `+10.59%` prefill, `+2.48%` decode, `-6.83%` total.
  - L3 98K (64287/256): q8 `1555.42...` (see FP8 row), f8 `1555.42/19.92`,
    54.18 s vs q8 `1321.64/19.57`, 61.72 s: `+17.69%` prefill, `+1.77%`
    decode, `-12.22%` total.
- The f8 first-shot warmup is slower (476-476 vs 663-834 tok/s at 553
  tokens, one-time KV quantization plus FP8 path setup) but every measured
  level starting after that still wins; the warmup cost is not part of the
  steady runs and is a per-first-request, not per-request, effect.
- Combined with MTP n2 (previous row), f8 KV is a net win at every context
  size tested; q8_0 remains the rollback. Artifacts:
  `/tmp/bench-rocm10-l1f8/rocm10-l1-{q8kv-control,f8kv-native}-r1`.

## 2026-09-07 - Linux ROCm 10: MTP + native FP8 KV synergy on the 49K lane

- Same dual-GPU layer-split lane, `-dev ROCm1,ROCm0 -sm layer -ts 1,1`,
  `b8192/ub1024`, flash-attn on, spec draft-mtp n2, cold/no-reuse/no-warmup,
  Qwen3.8-27B-Q4_K_M (MTP-native, `qwen35.nextn_predict_layers=27`).
- L2 49K (30609 prompt / 256 decode):
  - q8_0/q8_0 + MTP (r1): prefill `1636.36`, decode `37.01`, total `25.62 s`,
    acceptance `154/201 = 76.6%` (already +67.8% decode vs the spec-none
    q8 lane `22.06`).
  - f8_e4m3/f8_e4m3 + MTP (r2): prefill `1731.67`, decode `46.25`, total
    `23.21 s`, acceptance `168/173 = 97.1%` and `169/171 = 98.8%`.
  - Deltas: `+5.82%` prefill, `+24.97%` decode, `-9.41%` total wall time.
- Acceptance rises from 76.6% to 97-99%: the FP8 KQ/V route makes the MTP
  drafts substantially more accurate on this lane, not merely "no worse".
- Note the f8 first-shot warmup remains slower (~410-460 vs ~610-780 tok/s at
  553 tokens) but the measured level starts after that and shows the gain.
- This is the production combiner: f8 KV + MTP n2 is the best measured ROCm
  L2 config on Linux so far (46.25 tok/s decode, 23.2 s end-to-end vs 30.3 s
  spec-none q8 and 25.6 s MTP q8). Artifacts:
  `/tmp/bench-rocm10-mtp/rocm10-l2-mtp-{q8kv,f8kv}-r*`.

## 2026-09-07 - Linux ROCm 10: native FP8 KV reproduces D098, bigger on b8192

- Candidate: switch KV cache from q8_0/q8_0 to f8_e4m3/f8_e4m3 on the same
  dual-GPU layer-split lane. This activates the fork's native RDNA4 FP8 WMMA
  KQ/V route in FlashAttention (`ggml_cuda_flash_attn_ext_use_rdna4_f8_native_*`,
  default ON when K/V are `GGML_TYPE_F8_E4M3`, D=256 guard), it is not a
  backend code change on this branch - D098/D099 landed on `master`.
- Adjacent A/B, Qwen3.8-27B-Q4_K_M, `-dev ROCm1,ROCm0 -sm layer -ts 1,1`,
  `b8192/ub1024`, flash-attn on, spec none, cold/no-reuse/no-warmup:
  - L3 98K (64287 prompt / 256 decode): q8_0 control (r2) `1321.64/19.57`,
    61.72 s; f8_e4m3 (r2) `1555.42/19.92`, 54.18 s. Deltas `+17.69%`
    prefill, `+1.77%` decode, `-12.22%` total wall time.
  - L2 49K (30609/256): q8_0 control `1640.53/22.06`, 30.26 s; f8_e4m3
    `1814.30/22.61`, 28.20 s. Deltas `+10.59%` prefill, `+2.48%` decode,
    `-6.83%` total.
  - Warmup first-shot is slower on f8 (prefill ~450 vs ~780 tok/s at 553
    tokens) but the measured run starts after that; the level deltas are on
    the steady run.
- Reproduces and beats the `master` D098 numbers (`+4.9% prompt / +5.2%
  decode / +5.0% aggregate` at 49K b512/ub512 on Windows). Quality gate was
  already passed in D098 (MTP acceptance no worse than q8, 49K/98K
  placement); the Linux greedy smoke differs token-for-token from q8 as
  expected when KV quantization changes (temp 0), both outputs are coherent.
- Adoptable without code change: `--cache-type-k f8_e4m3 --cache-type-v
  f8_e4m3` on the ROCm lane is a net win on this hardware; keep q8_0 as the
  rollback and note the quality trade-off for a full production promotion.
- Artifacts: `/tmp/bench-rocm10-fp8/rocm10-{l2,l3}-{q8kv-control,f8kv-native}-r*`.

## 2026-09-06 - ROCm 10 research pass 1: capability audit and A/B

- Installed dist is TheRock ROCm 10.0.0 (`hipconfig --version` = HIP 7.15.26333,
  `.info/version` = 10.0.0, `libhipblaslt.so.1.4`). Both cards are officially
  supported gfx1201. Official docs at rocm.docs.amd.com "latest" are still
  7.14-based; TheRock `RELEASES.md` documents packaging streams, not a feature
  list, so the audit below is from the installed SDK, headers and runtime
  behavior.
- Capability probe (`/tmp/rocm10_cap_probe.cpp`, device attributes only, no
  `hipMemGetInfo`): both GPUs report `vmm attr=1`, `pools attr=1`,
  `managed attr=1`, `coop=1`; `prop.managedMemory=1`,
  `prop.memoryPoolsSupported=1`. So VMM, async pools and managed memory are
  available on Linux ROCm 10 even though the production build ships
  `GGML_HIP_NO_VMM=ON` (the Windows/ROCm 7 legacy flag).
- A/B on the 49K L2 lane (r2 each, adjacent, same binary args as the P2P r3
  rows): VMM-enabled build (`GGML_HIP_NO_VMM=OFF`,
  `build-rocm-vmm-linux`) prefill 1633.81 / decode 22.14 vs NO_VMM
  1649.00 / 22.11. `ROCBLAS_USE_HIPBLASLT=1` (hipBLASLt routing)
  1634.36 / 22.13. Both within run-to-run noise (-0.9% to +0.1%); neither
  is a win. VMM capability does not change layer-split throughput here.
- Unified/managed memory `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` is a fail:
  warmup 37.7 s, prefill 28.2 tok/s, decode 0.88 tok/s at 49K - managed
  pages are backing into system RAM, not VRAM. Run aborted after shot 1
  (soft interrupt, server stopped). Do not enable on this lane.
- IOMMU/ACS status: kernel journal shows `iommu: Default domain type:
  Translated` (not passthrough; official AMD multi-GPU guidance recommends
  `iommu=pt`), but both GPUs are in isolated IOMMU groups (0b:00.0 group 26,
  0e:00.0 group 30) and P2P copies already pass at ~5.7 GB/s, so
  translation is not blocking the current route. rocminfo reports
  `Fabric Support: NO`, `DMAbuf Support: YES`, `VMM Support: YES`,
  `IOMMU Support: None` per agent, `Accessible by all: FALSE` for the GPU
  pools - consistent with a switch-based PCIe P2P path, not a fabric.
- Good-state facts: rocWMMA FATTN already ON in the build
  (`GGML_HIP_ROCWMMA_FATTN=ON` with ROCm 10 headers), HIP graphs ON
  (`GGML_HIP_GRAPHS=ON`), MMQ MFMA ON. These are effectively at their
  defaults and not a "missing" ROCm 10 feature.
- Conclusion: the visible ROCm 10 capabilities that llama.cpp can route
  (VMM pool, hipBLASLt, managed memory) are either already in use, neutral
  on this lane, or catastrophic. No positive result in pass 1; the
  remaining lever is not a runtime flag but the prefill-bound compute path.
- Artifacts: `/tmp/bench-rocm10-research/rocm10-l2-{novmm,vmm,hipblaslt}-r2a`,
  capability probe binary `/tmp/rocm10_cap_probe`, VMM build
  `build-rocm-vmm-linux/`.

## 2026-09-06 - Linux Vulkan (RADV 26.2.2) build and L1-L3 comparison

- Installed the missing `vulkan-headers` and `spirv-headers` (CachyOS extra)
  and built `build-vulkan-linux` with `-DGGML_VULKAN=ON`, CMake 4.4.3, Ninja,
  GCC/G++ 16.2.1. `vulkaninfo` sees both RX 9070 XT natively as
  RADV GFX1201, Mesa 26.2.2-arch3.2, instance 1.4.357, API 1.4.354.
- Identical lane to the ROCm rows: Qwen3.8-27B-Q4_K_M, `Vulkan1,Vulkan0`,
  `-sm layer -ts 1,1`, `b8192/ub1024`, q8_0 KV, spec none, flash-attn on,
  cold/no-reuse/no-warmup. r1 per level.
- L1 (7901 prompt / 128 decode): `1457.69/26.47` prompt/decode tok/s,
  10.256 s total. L2 (30609/256): `1453.23/24.61`, 31.464 s total.
  L3 (64287/256): `1268.87/22.96`, 61.812 s total. All levels produced the
  configured decode count.
- Versus the same-source ROCm 10 rows posted earlier in this log: prefill
  `-20.48%` L1, `-11.11%` L2, `-4.24%` L3; decode `+10.38%` L1, `+11.29%`
  L2, `+17.71%` L3. This is r1 and driver/Mesa-specific, not a headline
  speed claim; the short-prompt prefill gap at L1 needs r3 before ranking.
- Artifacts: `/tmp/bench-vulkan/vk-{l1,l1-l2,l3}-p2p-lane-r1`; server binary
  in `build-vulkan-linux/bin/llama-server`.

## 2026-09-06 - Linux P2P gate: direct ROCm peer copies validated on 49K lane

- Platform change relative to E295 (Windows ROCm 7.1 rejected): Linux ROCm
  10.0.0 TheRock on CachyOS. The capability-only probe now reports
  `can_access=1`, `access_supported=1`, `native_atomic_supported=1` and
  `array_access_supported=1` in both directions (GPU0 `0000:0b:00.0` ->
  GPU1 `0000:0e:00.0` and reverse), performance-rank 2. Devices are two RX
  9070 XT detected natively as gfx1201.
- Correctness ladder passed with `scripts/research/rocm_peer_copy_probe.cpp`
  (`build-rocm-linux/bin/rocm-peer-copy-probe`): `--copy-sync` and
  `--copy-event` both PASS in both directions at 20480 B, 43520 B, 1 MiB,
  20 MiB and 44 MiB, including guard and hash verification. Stress: 100x at
  the two decode sizes and 10x at 20 MiB/44 MiB, all PASS. No driver reset,
  no checksum mismatch. `--copy-event` reproduces the llama.cpp
  source-event/destination-wait ordering.
- Model-level greedy parity on the same dual-GPU lane (`ROCm1,ROCm0`,
  layer split, q8_0 KV, spec none, 64 max tokens, temp 0): direct P2P output
  is byte-identical to the forced host-stage route
  (`GGML_CUDA_NO_PEER_COPY_RUNTIME=1`) - same `sha256=b5d4045c3f466fa9`,
  38 completion tokens, `finish=stop`.
- Matched r3 A/B, Qwen3.8-27B-Q4_K_M, L2 49K (`ctx=49152`, 30609 prompt
  tokens, 256 decode tokens, `b8192/ub1024`, q8_0 KV, spec none, layer
  split): host-stage (mean/sd) `1603.35/1.77` prompt, `18.57/0.02` decode,
  `32878.2/22.4` ms total; direct P2P `1632.98/1.28` prompt, `22.03/0.00`
  decode, `30362.2/16.8` ms total. Deltas: `+1.85%` prompt, `+18.6%`
  decode, `-7.65%` total wall time. The decode and total gains are far
  outside the run-to-run spread; prompt gain is real but small.
- Conclusion: Linux/ROCm 10 unlocks the direct cross-device route that was
  impossible on the installed Windows driver. Keep the guarded probe and the
  P2P capability/validation ladder; the safety contract (directional
  capability checks, fail-closed host staging, no bypass of
  `can_access=0`) stays in force.
- Layer-split copy budget (host-stage trace, same L2 run): 41 cross-device
  copies / 491.1 MiB / 81.4 ms in prefill and 261 copies / 122.8 MiB /
  46.5 ms in decode; the only crossing tensor is `l_out`. Against 19.05 s
  prefill and 13.46 s decode that is 0.43% and 0.35% of wall time. The
  remaining P2P gain in prefill is bounded by an almost-empty copy pipeline:
  the 1.85% measured delta is already within few copies of the ceiling. Our
  P2P copies run at ~5-6 GiB/s; further gain would need fewer bytes, not
  faster transfers.
- Tensor-split probe with P2P (`-sm tensor`, f16 KV, L1 8K, r1): prefill
  `1189.17` tok/s and decode `36.57` tok/s vs layer split `1833.11/23.98`.
  Forced host-stage made tensor split `633.73/25.02`, so P2P is 1.88x on
  tensor prefill and 1.46x on tensor decode - far larger percentage gains
  than layer split, but the tensor topology itself is still slower than
  layer split on this machine and f16 KV is not part of the q8 production
  lane. It only confirms the P2P ceiling explanation: copy-bound topologies
  profit, compute-bound `-sm layer` prefill does not.
- Artifacts: `/tmp/bench-rocm-version/rocm10-l2-{p2p-r3,hoststage-r3,
  p2p-adjacent-r1,hoststage-r1,hoststage-trace-r1}` and
  `rocm10-l1-tensor-f16kv-{p2p,hoststage}-r1`; probe binary in
  `build-rocm-linux/bin/`.

## 2026-09-06 - Linux ROCm 7.14.1/10.0 A/B and bench2 EOG correction

- ROCm 10.0.0 TheRock (`~/rocm`, HIP 7.15.26333) and ROCm 7.14.1 Runfile
  core SDK (`~/rocm714/rocm/core-7.14`, HIP 7.14.60850) were installed
  side-by-side on CachyOS. Both runtimes detect the two RX 9070 XT devices
  natively as gfx1201; no `HSA_OVERRIDE_GFX_VERSION` or driver replacement was
  used. Both servers were built from the same `linux` source with CMake 4.4.3,
  Ninja 1.13.2, GCC/G++ 16.2.1 and AMD HIP Clang 23.0.0.
- Before the harness fix, adjacent L1 runs reproduced the one-token stop on
  both ROCm 10.0.0 and 7.14.1 (`predicted_n=1`). ROCm 7 therefore excludes the
  ROCm 10 runtime as the cause. The earlier attribution to a source regression
  after 572cdc0f7 was also rejected: that binary reproduces the stop when run
  with the current server arguments, and the synthetic prompt is byte-identical.
- Argument isolation found the trigger. With neither cache flag, L1 decoded
  128 tokens; `--cache-ram 0` alone also decoded 128 tokens; only
  `--ctx-checkpoints 0` produced one token. Removing the warmup did not change
  the result. Server logs show why outputs can diverge: checkpoints disabled
  process all 7901 prompt tokens in one logical batch, while the hybrid/recurrent
  checkpoint path splits the tail as 6873 + 1024 + 4 tokens. That partition
  changes the synthetic prompt's terminal logits enough to select EOG; it is
  not a server crash.
- Fix: single-level throughput requests now send `ignore_eos=true`, guaranteeing
  the configured L0-L4 decode token count. Warmup and multi-turn session runs
  keep normal EOG handling. `cache_ram=0` and `ctx_checkpoints=0` remain part of
  the cache-free throughput lane rather than reintroducing checkpoint-copy cost.
- Post-fix adjacent r1, Qwen3.8-27B-Q4_K_M, `b8192/ub1024`, q8_0 KV, spec none,
  `ROCm1,ROCm0`, layer split: ROCm 10 measured L1 `1833.11/23.98` and L2
  `1634.79/22.11`; ROCm 7.14.1 measured L1 `1829.17/23.76` and L2
  `1631.69/21.76` prompt/decode tok/s. Both produced exactly 128/256 decode
  tokens. The r1 delta favors ROCm 10 by about 0.2% prompt and 0.9-1.6% decode,
  which is too small for a speed claim without r3.
- The requested ROCm 10 L3 r1 (`ctx=98304`, 64287 prompt tokens, 256 decode
  tokens) measured `1325.09/19.51` prompt/decode tok/s, 48.515 s TTFT and
  61.637 s total. Against the historical Windows ROCm 7.1 `fork-rocm-l0-l4`
  row (`1404.91/18.51`, 45.733 s TTFT, 59.560 s total), Linux ROCm 10 is
  `-5.68%` prompt, `+5.38%` decode, `+6.08%` TTFT and `+3.49%` total. The
  historical prompt has 36 fewer tokens and also differs in OS, runtime and
  source state, so this is a cross-platform reference rather than a pure ROCm
  version A/B.
- Diagnostic artifacts: `/tmp/bench-rocm-version/` labels
  `rocm-version-rocm{10,714}-l1-r1`, `rocm714-l1-{cache0-only,
  checkpoints0-only,ctx0-no-warmup}-r1`, and
  `rocm{10,714}-ignore-eos-l12-r1`, plus `rocm10-ignore-eos-l3-r1`.

## 2026-08-30 - G06/G07 ROCm 7.2 Q6_K hipBLASLt wall gate

- Exact `gfx1201` Q6_K prefill forms passed standalone offline tuning:
  `5120x1024x17408` improved `1.1359 -> 0.9820 ms` and
  `10240x1024x5120` improved `0.7667 -> 0.5825 ms` versus rocBLAS default.
- A temporary default-off runtime proxy activated the tuned solutions 93 and
  72 times respectively. Long-prompt greedy output was byte-identical to the
  control (SHA-256 `33859FFC4CD7AF5D4C5869753061A776BCB14CAF0B2919957B5E7D7929D81D2C`).
- The no-trace L0 candidate measured `1420.81/24.71` prompt/decode tok/s
  versus neighboring controls `1439.28/24.99` and `1427.83/24.54`:
  `-0.89%` prompt, `-0.24%` decode and `-0.58%` aggregate versus the control
  mean. The optimistic serialized point ceiling was below 1% of TTFT.
- Reject runtime hipBLASLt integration for these buckets. The proxy and CMake
  dependency were removed and the normal hipBLAS server rebuilt. Keep only
  `scripts/research/g06_hipblaslt_single_probe.cpp`; forced Q6_K MMQ also
  regressed prefill by `13.6%`, so the existing selector remains unchanged.
- Evidence: `docs/research/rocm72/05_GGML_GAP_MAP.md`,
  `build_logs/bench/g07-blaslt-compiled-*`, and
  `build_logs/g07-blaslt-{coherence,parity}-*`.

## 2026-08-30 - G07 continuation: cached raw hipBLASLt and rocBLAS solution-index

- Setup isolation: per-call extension setup (`setProblem` +
  `isAlgoSupported` + `initialize`) adds `0.092-0.142 ms`; one-time-descriptor
  raw `hipblasLtMatmul` reduces this to `0.040-0.055 ms` but the N=1024 point
  win is only `0.09-0.10 ms`, leaving no useful margin.
- Full rocBLAS `solution_index` scan across the nine hot Q6_K shapes:
  `−16.3%` to `−41.2%` versus rocBLAS default; device-1 re-check confirmed
  the winners remain faster on the second GPU.
- A default-off runtime gate (`GGML_EXPERIMENTAL_ROCBLAS_Q6_SOLUTIONS=1`)
  dispatched all nine ids (315 calls, `status=0`, trace
  `g07-rocblas-sol-trace-l0-r1`), greedy output byte-identical (SHA-256
  `D1506E2C4B603C1C7DD5CF45F274CF5AF08F313790FB839D1A58358A3AB53075`).
- r3 ladder vs three-control mean: prompt `−0.42%`, decode `+0.50%`,
  aggregate `+0.02%`, TTFT `+0.42%`. Optimistic serialized ceiling is
  `26.1 ms` (`0.95%` of TTFT), below the r1-r3 noise band.
- Revert: no library solution selection survives as a production route. The
  runtime source probe was removed and the normal `hipblasGemmEx` server
  rebuilt; both standalone scouts remain as offline diagnostics. Next Q6_K
  direction is a fused/dequant-free compute body, not library tuning.

## 2026-08-30 - G08: Q4_K prefill MMQ -> dequant+hipBLAS route (promoted)

- Route census: 1430 `mul_mat_q_direct|q4_K` prefill calls and 1310
  `mul_mat_vec_q_direct|q4_K` decode calls on the locked L0.
- MMQ resource trace: Q4_K prefill runs `1` block/SM (`LDS 57856/65536` =
  `88%`, `regs 236`, occupancy `12.50%`, 8 waves); MMVQ decode is already
  `100%` occupancy (`LDS 7168`, `regs 61-76`).
- Standalone hipBLASLt: `17408x1024x5120` `1.038 ms` vs MMQ `2.031 ms`;
  `6144x1024x5120` `0.354 ms` vs `1.659 ms`; `10240x1024x5120` `0.597 ms`
  vs `1.278 ms` (f16 inputs, GEMM volume equivalent).
- Env A/B (`GGML_MMQ_RDNA4_Q4K_MAX_NE11=256`) moves prefill to
  `cublas_backend|q4_K`; decode stays MMVQ; greedy byte-identical (SHA-256
  `D1506E2C4B603C1C7DD5CF45F274CF5AF08F313790FB839D1A58358A3AB53075`).
- r3 neighbor ladder vs three-control mean: prompt `+3.29%`, decode
  `+0.35%`, aggregate `+1.83%`, TTFT `−3.18%` (every candidate run faster
  than every control). Qwen3.6-27B Q4_K_M cross-check `+2.23%`.
- Promoted: `ggml_rdna4_q4k_mmq_max_ne11()` default `1024 -> 256`
  (mmq.cu, env preserved). Rebuilt server `g08-q4k-promote-l0-r1`
  `1476.52 / 24.99` stays in the candidate band.

## 2026-08-30 - G09: RDNA4 f32 cublas GEMM -> f16 inputs + f32 acc (promoted)

- Route trace: 832 `cublas_backend|f32` calls, ~628 ms device time
  (GDN 48x5120 ~258 ms, rotation K/V 64x64/256x256 ~200 ms, both devices).
  All on the pure f32 path (`path=f32`); RDNA4 has no f32 MFMA
  (measured ~0.4-0.85 TF/s).
- Standalone probe: f16-input `48x1024x5120` = 0.0265 ms vs 0.59 ms f32
  (order-of-magnitude gap).
- Prototype: route f32 GEMMs through to_fp16 (src0+src1) + cublasGemmEx
  f16 inputs with `CUBLAS_COMPUTE_32F`/f32 out (`path=fp16 compute=32f`).
- r3 neighbor ladder vs three-control mean: prompt `+5.35%`, decode
  `+0.04%`, aggregate `+2.71%`, TTFT `−5.08%`; byte-identical greedy
  (SHA `D1506E...`). Qwen3.6-27B cross-check `+4.75%`.
- Promoted: RDNA4 default ON in `runtime_compute.inc`
  (`GGML_ROCM_F32_GEMM_F16=0` rollback; verified off = 1482.31 in control
  band, promoted default = 1568.72 without env).
- Remaining f32 decode lane `mul_mat_vec_f_direct|f32` (`5120x48 n=1`) is
  a specialized f32 MMVF kernel and is not covered; conversion+half MMVF
  is the next decode candidate.

## 2026-08-30 - G10: fused two-output GDN MMVF pair (rejected, opt-in)

- Fused the paired narrow f32 GDN matvecs `ssm_alpha` + `ssm_beta`
  (`5120 -> 48`, shared `attn_norm` input, 48 GDN layers, n=1) into one
  two-output launch: `ggml_cuda_mul_mat_vec_f_pair()` (new kernel in
  `mmvf.cu`) + graph-level pair detection in `runtime_graph.inc` with
  concurrent-event bookkeeping for the skipped beta node.
- Isolated HIP probe (`scripts/research/g10_gdn_pair_probe.cpp`): fused vs
  two separate launches is **bit-exact 48/48**; per-pair time
  `0.0038 ms` vs `0.0042 ms` (only ~9% saved, launch-bound geometry).
- Wall A/B (greedy byte-identical `D1506E...`): ON vs OFF means: prompt
  `1566.80` vs `1562.79` (+0.26%, prefill noise - the fusion only touches
  decode), decode `24.84` vs `24.94` (-0.40%), aggregate `12.48` vs
  `12.49`. No measurable gain: in the CUDA-graph capture path the per-node
  launch overhead is already minimized, and the kernel is latency-bound.
- Kept as opt-in (`GGML_ROCM_GDN_PAIR=1`, default OFF) with the standalone
  probe; not promoted.

## 2026-08-31 - G11: Q5_K/Q6_K N=1 MMVQ decode body (rejected, source removed)

- Locked UD/f8 PRE_SYNC census: Q5_K 9520 N=1 calls / `1238.00 ms`
  robust median-sum; Q6_K 1884 calls / `311.38 ms`. Both are already
  100% occupancy (Q5 regs 29/42, Q6 regs 26/36; no LDS limiter).
- Q6 output head `5120x248320` is `1.782 ms` for 994.63 MiB of Q6_K
  payload: `585.3 GB/s` effective, ~91.4% of physical bandwidth.
- Rejected exact candidates: shared-q8 pair streaming (~0.4% weighted
  regression); Q5 `ds.y` reuse (not exact, 27.80 vs 28.28 tok/s); Q6
  non-saturating packed subtract (byte-identical, 27.89 vs 28.24);
  exact Q5 subgroup-sum sidecar (byte-identical, weighted kernel
  `1238.00 -> 1290.78 ms`, +4.26%); compact Q5 pair-dot (byte-identical,
  regs 42 -> 39 but fused weighted `546.31 -> 551.46 ms`, +0.94%, short
  wall 27.23 vs 28.09).
- ROCm `sdot8` is int4 x int4; Q5 x Q8 would need nibble-splitting Q8
  and cannot reduce the instruction count.
- No runtime code retained. Keep current MMVQ bodies/geometry. Reopen Q6
  only with fewer weight bytes; reopen Q5 only with a byte-neutral
  load-time/prepacked layout, not another launch/occupancy/q8-sum tweak.

## 2026-08-28 - D136 short-context Vulkan decode isolation

- Same-toolchain GCC 16 controls reduced the stock-vs-fork decode gap to
  4.2% at L0, 2.6% at L1, and parity at L2 (three-run averages).
- Vulkan timestamp traces excluded flash attention: comparable 4096-KV FA
  work was 50.2 ms / 1008 calls in the fork versus 51.3 ms / 1008 in stock.
  Remaining per-node deltas are distributed across MMVQ and small auxiliary
  kernels; total GPU time per decode block differs by about 2.5%.
- The proposed manual port `f9f33654a` was rejected as a duplicate before
  editing. Fork commit `90488bd1b` is already in `master`, has the identical
  stable patch-id, and owns the active coalesced Q4_K/Q5_K scale-load code.
  The measured fork baseline therefore already contains that optimization.
- No Vulkan shader change was made and no redundant benchmark was run. Next
  candidate: isolate the submission-batching delta around `803b7fcae`.

## 2026-08-28 - D136 night: 30x CPY/GET_ROWS gap isolated to upstream unary/glu sync

- Single-GPU full-layer isolation (fork 19.15 tps / 53.38 ms GPU vs stock
  31.76 tps / 32.60 ms GPU) pins the fork loss to two node types:
  GET_ROWS 121 us and CPY 114 us (stock: 5 us / 3.3 us). All other nodes
  are at parity or faster in the fork; MMVQ q4_K is even 84.3 vs 88.1 us.
  Shaped traces, buffer names (Vulkan device buffers on both sides),
  submit counts (2633 vs 3303) and the 402 MB CPY micro A/B (455 vs
  458 GB/s) are all identical — the raw kernels are NOT slower.
- The only hard runtime divergence on that path: the fork's
  `vk_op_unary_push_constants` / `generic_unary_head.glsl` predate
  upstream `1a7718b4c` (#24215, 2026-06-13), which packs fastdiv L values
  and adds non-contig support. Generated `cpy_f32_f32.spv` /
  `contig_cpy_f32_f32.spv` differ; `get_rows_f32_f32.spv` is identical.
- Conclusion: port `1a7718b4c` (unary/glu layout+shaders, ~18 files)
  as next action; it is the leaf explanation. All temporary traces were
  reverted; both trees `git diff --check` clean. See
  `docs/research/D136_STOCK_VULKAN_DECODE_EDGE.md` §9.

## 2026-08-27 - D135 финал ветки rpc-vulkan: паритет + жизнеспособность 200K

- Итоговая сводка ветки: `docs/research/rpc-vulkan/RPC_BRANCH_FINAL.md`.
- Локальный RPC 14K (pin-host + многопоточные F16-конверсии сервера,
  2/2): `16.76-16.85 agg / 1545.9-1558.3 ptps / 52.8-52.9 tps` против
  no-RPC `16.92/1643.16/48.86` → aggregate −0.4% (паритет), prefill
  −5.2%, decode +8%. Старая база 12.47 agg (без фиксов) → +35%.
- Многопоточные F32↔F16 конверсии: `rpc_f32_to_f16`/`rpc_f16_to_f32` в
  `ggml/src/ggml-rpc/rpc_internal.h`, серверные get/set_tensor
  (`rpc_server.cpp`) — серверный SET 16-19 мс → ~1-3 мс; acceptance
  бит-идентичен (88/153, 93/136).
- Отклонено в D135: `GGML_RPC_SERVER_MAKE_MASK`+`ENABLE_MASK_NULL`
  (decode −68%, NULL-маска = полное внимание), F16-сжатие input_embed
  (регрессия на 3080: серверная конверсия дороже выигрыша; input_embed
  остаётся F32), Q8-активации на 14K (без выигрыша, сеть почти скрыта).
- 3080-lane диагноз (серверный TL, 14K): сеть ~200 мс/уб (20-22%),
  но 46% цикла — простой сервера из-за баланса `-ts 0.8,1,1.4`;
  равный `-ts 1,1,1` хуже (10.61 agg).
- **200K ctx / 116K токенов (спилл)**: локальный 2×9070 XT
  `183.71 ptps / 21.33 tps`; **RPC 3 карты (3080+2×9070 XT)
  `635.28 ptps / 29.83 tps` → prefill ×3.45, decode +40%**. ГЛАВНЫЙ
  ВЫВОД: RPC-связка делает сценарий «промпт больше VRAM двух карт»
  жизнеспособным — 22 слоя+KV на 3080 снимают часть RAM spill.
- Для полного 160K-промпта: фактическая плотность репо-снапшота
  ~3.96 chars/token (не 2.6) → `--real-context-chars 634000
  --real-context-chars-per-token 4.0`.
- Артефакты: `d135-local-rpc-pinhhost-r1/r2`, `d135-local-rpc-mtconv-r1/r2`,
  `d135-dx-14k-rpc3080-tlser-r1`, `d135-smoke-14k-rpc3080-{r1,pinh-r1,
  q8-r1,q8-tl-r1,nof16emb-r1,q8emb-r1/r2,3eq-r1/r2}`,
  `d135-200k-160k-local-r1`, `d135-200k-116k-rpc3080-r1`.

## 2026-08-27 - D135 local RPC: диагностика протокола без 3080

- Новый lane: обе RX 9070 XT локально, сервер `rpc-server -d Vulkan1 -p
  50056`, клиент `--rpc 127.0.0.1:50056 -dev RPC0,Vulkan0 -sm layer -ts 1,1`,
  Qwen3.8-27B-Q4_K_M, `ctx=12288`, `b8192/ub1024`, q8/q8 KV, MTP n4.
- Контроль local no-RPC `-dev Vulkan1,Vulkan0 -ts 1,1`: `16.91-16.92`
  aggregate, `1642.85-1643.16` prompt, `48.86-49.00` decode TPS.
- Local RPC (база): `12.34/1014.87/52.55`. Разрыв prefill `-37.8%`;
  decode через RPC не проседает.
- Диагностика таймлайнами: серверный prefill GRAPH = честные 425 мс GPU
  (матмулы n=1024), не медленнее локальной карты. Разрыв создаёт маска:
  `pin_causal_mask_to_local_backend` пинит её на Vulkan0, копия маски в
  локальный буфер — отдельный split, ждущий событие Vulkan0-графа N-1
  (423 мс/уб), и только потом маска уходит на сервер → серверный
  GRAPH(N) сериализуется с локальным хвостом. В no-RPC оба графа
  перекрываются событиями (стена 515 мс/уб = max(VK1,VK0)+копии).
- Фикс F16 input_embed — шум, оставлен (гигиена). Серверная генерация
  маски (ENABLE_MASK_NULL+SERVER_MAKE_MASK) — отклонено: prefill +2%,
  decode -68% (readback маски на каждый decode-токен).
- РЕШЕНИЕ: `GGML_RPC_MASK_PIN_HOST=1` в `pin_causal_mask_to_local_backend`
  (llama-context.cpp) — маска на host вместо локального GPU. RPC-копия
  маски идёт из CPU без GPU-события, серверный GRAPH(N) перекрывается с
  локальным хвостом. Результат 2/2: `16.61/1517.03/53.63` и
  `16.43/1513.76/51.90` → разрыв prefill `-7.7%`, aggregate `-2.9%`,
  decode ВЫШЕ контроля. Acceptance идентичен (88/153, 93/136) —
  placement-only правка, качество не меняется (PPL не требуется).
- Остаток ~125 мс/уб: GET l_out readback ~20 мс + входы + неполное
  перекрытие. Правка env-gated; дефолт — после проверки 3080-контура.
- ДОБАВЛЕНО (2026-08-27): многопоточные F32↔F16 конверсии сервера
  (`rpc_f32_to_f16`/`rpc_f16_to_f32` в rpc_internal.h, использованы в
  серверных get_tensor/set_tensor вместо однопоточных ggml-хелперов;
  каркас как у q8_0, GGML_RPC_ACT_THREADS=8). Серверный SET входов был
  16-19 мс, GET l_out ~20 мс — в основном однопоточная конверсия.
  Результат 2/2: `16.76-16.85 agg / 1545.85-1558.32 ptps / 52.8-52.9 tps`,
  acceptance 88/153+93/136 бит-идентичен. Разрыв к no-RPC: prefill
  `-5.2%`, aggregate `-0.4%` (паритет), decode `+8%`. Остаток: mini-граф
  49 мс/уб (разрез scheduler) + staging фикс. Повторно отклонено:
  ENABLE_MASK_NULL (decode -68%, NULL-маска = полное внимание).
- Смоук 14K / RTX 3080 (`d135-smoke-14k-rpc3080-r1`, тот же контракт
  d133-r2: `--rpc 192.168.1.60:50052 -dev RPC0,Vulkan0,Vulkan1 -ts 0.8,1,1.4
  ...ctx 12288 b8192/ub1024 mtp n4`): `12.54 agg / 1083.27 ptps / 46.81 tps`
  — «прогресса» не было, потому что: (а) фиксы pin-host/MT-конверсии
  бьют по loopback-узким местам, которых нет на удалённом 3080-lane;
  (б) F16-сжатие input_embed (добавлено 19:34 — ПОСЛЕ d133-r2 18:02)
  оказалось РЕГРЕССИЕЙ на 3080: серверная однопоточная конверсия
  f16→f32 + второй буфер съедали выигрыш от меньшего трафика.
- Прямой замер LAN 2026-08-27: ping RTT 0 мс; 50 МБ scp = 0.77 с →
  ~110 МБ/с (потолок 1 GbE). Сеть НЕ узкое место: 5.6-10 МБ на убатч
  = 50-90 мс из ~500 мс окна (~15-20%).
- 3080-деплой: новый rpc-server (md5 8b2c1ea3…) задеплоен в
  C:\rpc-3080\ (21:05, schtasks перезапуск, порт 50052 OK).
- РЕЗУЛЬТАТ (новый рекорд 14K 3080): `d135-smoke-14k-rpc3080-nof16emb-r1`
  (Q8 activations + GGML_RPC_MASK_PIN_HOST + без F16 input_embed):
  `14.07 agg / 1229.19 ptps / 50.04 tps`, acceptance 96/121+94/128.
  Старый рекорд d133-r2: `13.01/1217.02/39.88`. Prompt +1%, decode +25%.
  Q8 = GGML_RPC_ACT_Q8_0=1 (реализация D134, PPL≈F16).
- ВНИМАНИЕ: откат F16 input_embed НЕ измерен на локальном контуре —
  нужен локальный контроль после отката (mtconv-числа были с F16).
- Owning note: `docs/research/major-topology/D135_RPC_LOCAL_PROTOCOL_DIAGNOSIS.md`.
## 2026-08-27 - D134 R2 Q8 activation wire is a reproducible, PPL-neutral short-lane win

- Priority lane: RPC RTX3080 plus both local Vulkan GPUs,
  `-dev RPC0,Vulkan0,Vulkan1 -ts 0.8,1,1.4`, Qwen3.8-27B-Q4_K_M,
  `ctx=12288`, `b8192/ub1024`, q8/q8 KV, MTP n4, 128 output tokens.
- Clean F16 control `d134-r2-f16-control-r1`: `12.9731` aggregate,
  `1219.395` prompt, `39.185` decode TPS. Existing adjacent R2 control
  `d133-r2-rpc3080-dualvulkan-14k` was `13.0091/1217.015/39.875`.
- Existing opt-in `GGML_RPC_ACT_Q8_0=1`: `d134-r2-q8-wire-r1/r2`
  `14.4432/1296.105/48.175` and `14.3348/1278.785/48.185` aggregate/prompt/decode.
  The two-run center is `+5.68%` prompt and `+10.76%` aggregate versus the
  new F16 control. Acceptance was stable per task at `96/121` and `94/128`
  in both Q8 runs; this is a smoke result, not a PPL/quality clearance.
- Existing opt-in `GGML_RPC_ACT_F8=1` was prompt-negative:
  `13.0656/1167.950/44.160`, `-4.12%` prompt and only `+0.57%` aggregate
  versus F16. Reject for the current prompt-focused R2 lane.
- Quality gate on the same RPC R2 topology, WikiText-2, two chunks,
  `n_ctx=8192`, `b1024/ub1024`: F16 `PPL=4.9183 +/- 0.12282` versus Q8
  `PPL=4.9194 +/- 0.12287` (`+0.0011`, about `+0.02%`). The initial
  `b8192` attempt hit the Vulkan pinned-memory buffer limit and was discarded;
  the final control and candidate used identical safe settings.
- Existing scheduling opt-ins were negative on this short Q8 R2 lane:
  Q8+run-ahead `13.84/1238.59/46.37`, Q8+async `14.03/1229.90/49.28`,
  and Q8+both `13.71/1223.71/45.98` aggregate/prompt/decode TPS. Keep them
  default-off; they do not improve the RPC wire route here.
- Q8 diagnostic reduced observed `GET_TENSOR` calls from `103` to `88`; the
  14 full `l_out-16` reads changed from 10,485,760 F16 wire bytes to
  5,570,560 block-Q8 bytes. Large-read client wait moved `5393.4 -> 5248.2`
  ms total (`385.2 -> 374.9` ms/read). Keep protocol/receive effects and
  remote graph timing separate from this speed claim.
- Verdict: retain Q8 as an RPC-only opt-in candidate; the short PPL gate is
  neutral and the repeated R2 speed signal is positive, but do not enable it
  by default yet. Next measure the receive/protocol path around the smaller
  payload and keep longer quality evidence separate.
- Owning note: `docs/research/major-topology/D134_RPC_BOUNDARY_WIRE_GATES.md`.

## 2026-08-27 - D133 RPC topology controls identify the boundary candidate

- Locked 14K smoke controls on Qwen3.8-27B-Q4_K_M, context `12288`,
  batch/ubatch `8192/1024`, q8/q8 KV, MTP n=4, 128 output tokens:
  local dual Vulkan `1636.54/48.67` prompt/decode TPS; remote RTX3080 plus
  Vulkan1 `933.05/41.165`; remote RTX3080 plus both local GPUs
  `1217.015/39.875`. All runs completed 2/2 tasks with comparable MTP
  acceptance (`54.57%`, `57.89%`, `55.73%`).
- RPC-first placement is required: `RPC0,Vulkan1` for the two-device lane and
  `RPC0,Vulkan0,Vulkan1` for the production three-device lane.
- Diagnostic timeline: 206 synchronous `GRAPH_COMPUTE` commands took
  `7277.0 ms` on the remote server; 103 client-side `GET_TENSOR` waits took
  `8484.7 ms`, including 14 `l_out-16` transfers of 20 MiB logical size at
  `385.2 ms` average. The remote GET handlers themselves took only
  `328.4 ms` total (`19.0 ms` average for the 14 large handlers).
- Verdict: the next RPC experiment should target serialized command/receive
  behavior or activation wire volume, with diagnostic and clean speed runs
  kept separate. D133 adds no runtime change; D132 remains closed.
- Owning note: `docs/research/major-topology/D133_RPC_TOPOLOGY_CONTROL_MATRIX.md`.

## 2026-08-26 - model file mappings are released after device upload (RAM fix)

- Problem: with mmap (default), an entire GGUF file stayed mapped for the
  whole model lifetime, so even a fully VRAM-resident model pinned its file
  in host memory - especially on Windows, where `llama_mmap::unmap_fragment`
  is a no-op. A partial 30 GB VRAM / 50 GB RAM scenario would pin ~80 GB.
- Fix (branch rpc-vulkan, default-on): after `load_tensors` copies weight
  ranges into device buffers, compute the still-referenced mapping intervals
  (tensor `data` pointers + `buffer_from_host_ptr` bases) and release
  everything else, per file. New `llama_mmap::unmap_ranges()`: POSIX unmaps
  the gaps inside the tracked fragments; Windows cannot partially unmap a
  file view, so it remaps the kept ranges at their original addresses with
  `MapViewOfFileEx` (allocation-granularity aligned, merged) and falls back
  to the full view on any failure (correctness wins). Whole-unreferenced
  mappings use `llama_mmap::unmap()`. A mapping that still hosts CPU-side
  tensors is kept owned by the model (the remapped views belong to it until
  teardown); Windows tracks every active view and releases them all in the
  destructor.
- Rollback env: `LLAMA_KEEP_MMAPPED_WEIGHTS=1` keeps the old behavior.
- Validation (Vulkan):
  * Qwen3.8-27B-Q4_K_M 16.34 GiB, `-ngl 999`: CPU_Mapped 682.03 MiB
    (input embeddings) + Vulkan0/1 7455.29/8207.60 MiB; log
    `released 1 model file mappings / 15632.3 MiB`; no warnings, clean
    teardown, Host footprint after load 683 MiB (was ~16.3 GiB pre-fix).
  * Qwen3.5-9B Q5_K_M 6.28 GiB, `-ngl 999`: CPU_Mapped 666.88 MiB +
    Vulkan 2558.63/3059.89 MiB; released 5606.2 MiB; prompt 1661.27,
    decode 61.80.
  * Qwen3.5-9B, `-ngl 10`: CPU_Mapped 4116.77 MiB kept, released 2156.3 MiB
    (only the device-copied ranges).
- Impact: the 80 GB Qwen3.8 Flash Next target (30 GB VRAM + 50 GB RAM) is
  now structurally possible - GPU-copied weight ranges leave RAM after load,
  while the CPU-offloaded 50 GB stays zero-copy on the mmap.

## 2026-08-26 - D132 RPC Q8_0 boundary wire clears the 94K gate

- The RPC-first split boundary is F32 `l_out-*`: 20,971,520 bytes per
  1024-token ubatch. Existing F16 wire is 10,485,760 bytes; opt-in block
  Q8_0 is 5,570,560 bytes (`-46.875%` versus F16).
- Protocol `5.0.1` adds fail-closed Q8_0 negotiation. Parallel conversion
  used 16 client threads and the remote server default of 8; final logits
  remain F16.
- Locked 94K lane: adjacent F16 rf59 `1016.82/37.59`; Q8_0 plus run-ahead
  rf62 `1065.39/40.48`, exact repeat rf63 `1062.35/38.45`. Center is
  **1063.87/39.47**, `+4.63%` prompt, with `0.29%` repeat spread.
- Local dual-Vulkan rf64 `1443.85/50.67` matches rf22
  `1441.99/51.19`; no common-path regression was detected.
- Retain as opt-in pending a separate PPL/quality gate. Full H81/P2
  inter-ubatch overlap remains open. Design and negatives: D132.

## 2026-08-14 - W12 decode-token census: MUL_MAT dominates, track paused

- Whole-lane node-timing census (GGML_TRACE_CUDA_NODE_TIMING + SYNC, 49K
  lane, 32 tokens, r001-w12-census-r1): MUL_MAT 63% (sync-inflated, true
  >=50%), GATED_DELTA_NET 13.5%, FLASH_ATTN_EXT 10.4%, rest <3% each.
- Verdict: the decode weight stream is the bottleneck; FA micro-opts are
  capped (~10-20% of the token) and can never clear the whole-lane >=3%
  gate alone. Next candidates (W12 "Direction set"): MMVQ/MMQ weight-stream
  work, then GDN per-token audit; FA shelf leftovers demoted.
- Parser script: scripts/research/w12_decode_token_census.py. Doc:
  docs/research/rdna4-architecture/W12_DECODE_TOKEN_CENSUS.md.
- Track PAUSED here by user request (Qwen 3.8 27B support is next).

## 2026-08-14 - phase 3 batch 2: debt close + cleanup

- Loser branches consolidated into defaults (winners per 2.5/W10): removed
  GGML_MMVQ_QWEN_FORCE/DISABLE_SMALL_K, GGML_MMVQ_Q3K_DISABLE_PAIRDOT,
  the entire GGML_MMVQ_Q3K_RDNA4_VK16 kernel family (~270 lines),
  GGML_MMQ_RDNA4_Q3/PQ2/Q4Q5_FORCE_MMQ_X, GGML_RDNA4_MOE_MMQ_STAGING.
  Default routes are unchanged (all these envs were never set anywhere).
- Moved ggml/src/ggml-cuda/PERF_RESEARCH_NOTES.md to docs/research/.
- ENV_VARS.md and W11 updated (removed list, retained production knobs,
  Vulkan sinks-heavy suite gap documented as a known open item).
- Validation: ROCm build clean (llama-server + test-backend-ops); runtime
  MUL_MAT/MUL_MAT_ID q3_K 33/33 and q4_K/q6_K 74/74 on ROCm0.

## 2026-08-14 - phase 3: debt cleanup landed, env registry, GPU1 outage

- 3.3 landed as f704ad8f2: dead FA scaffolding removed (Vulkan F8_P2-P5 +
  transforms, F8_NATIVE_DECODE, HALF_CMP, ROCm phase census, GUI P5 default).
  Validation: ROCm FLASH_ATTN_EXT f8 19/19; Vulkan 4037/4290 (remaining
  failures pre-existing non-f8 sinks-heavy cases).
- System incident: two hard hangs ~14:44 and ~15:21 (WHEA 0x124 PCIe +
  AMD_WATCHDOG + video watchdog, LiveKernelReports 20260814-1448/1521).
  Machine has prior-day watchdog dumps (Aug 8-13). Aftermath: the second
  RX 9070 XT is DISABLED by Windows (PnP code 22) - dual-GPU lanes are down
  until the device is re-enabled; single-GPU lanes remain usable.
- 3.2 MTP production track CONFIRMED on the debt-cleaned binary
  (f07aede1b, 49K dual-ROCm, f8 KV, fresh boot after GPU1 re-enable):
  draft-mtp n=2 decode 39.98 t/s (acceptance 78/96) vs adjacent spec=none
  22.72 t/s = 1.76x; the 38.9 t/s target is met. MTP stays the production
  decode configuration on ROCm.
- 3.4 env registry written: docs/research/ENV_VARS.md (180 live GGML_* vars,
  grouped; removed-by-cleanup list; server-side LLAMA_* and bench vars).
- 3.2 MTP production confirmation is blocked by the GPU1 outage.

## 2026-08-14 - R001 RDNA4 architecture exploitation track opened

- New branch `research/rdna4-arch-exploit`; D100-D102 committed on
  `d100-rocm-execution-gap` (`bffa79f33`).
- Phase 1 constraint: research only, no new builds and no benchmarks.
- Extracted the gfx1201 code objects from the existing `ggml-hip.dll`
  (`.hip_fat` section, 129 RDC code objects) and disassembled them with
  `llvm-objdump -d --mcpu=gfx1201`; artifacts untracked in
  `docs/research/rdna4-architecture/isa/`.
- First facts (W00): the 49K full-native decode kernel
  `flash_attn_ext_f16<256,16,4,64,float,...,native_f8_kq,native_f8_v>` uses
  248 VGPR / 50 SGPR, 0 AGPR, no stack, 4x wave64 = 256 threads, so the
  register file admits exactly one CTA per CU (63,488 of 65,536 VGPR) while
  LDS (29,568 B) would admit two; wave-slot occupancy is 4/16.
- D103 deprioritized; H75 closed as deferred, H76-H78 opened.

- Details: `docs/research/rdna4-architecture/README.md`,
  `docs/research/rdna4-architecture/W00_ISA_EXTRACTION_AND_KERNEL_FACTS.md`

## 2026-08-14 - R001 phase 1: gfx1201 constants verified and kernel ISA audited

- No builds, no benchmarks (GPUs reserved for the subproject); work from the
  existing `ggml-hip.dll` and official docs.
- Official RDNA4 ISA manual (707 pp, docs.amd.com khub) downloaded; LLVM
  AMDGPUUsage fetched. Verified: wave64 required for the decode kernel, VOPD
  is wave32-only, 106 SGPR + VCC, max 256 VGPR per wave, 128 KiB LDS per WGP
  (64 KiB per work-group, 64 DWORD banks), WMMA fp32 C/D = 4 VGPR/lane in
  wave64, WMMA D-matrix hazard requires a V_NOP/VALU gap, `V_CVT_SR_FP8_F32`
  stochastic-rounding exists. See W01.
- Static ISA audit of the production decode kernel (W02): 1077 instructions
  of which 788 are `s_wait_alu` (73%); tile loads are per-lane scalar
  `global_load_u8`; barriers are already split (8 signal + 8 wait); softmax
  reductions use `ds_bpermute_b32`; P requant is 4 `v_cvt_pk_fp8_f32`.
- Phase-2 shelf seeded: stochastic-rounding requant, vectorized tile loads +
  ds_swizzle redistribution, register cut toward 2 CTAs/CU, wave32 redesign
  (VOPD + dynamic VGPR). Nothing admitted.
- Details: `docs/research/rdna4-architecture/{W01,W02,README}.md`,
  H76-H78 updated.

## 2026-08-14 - R001 phase 1: phase map, occupancy model, PV cost hypothesis

- Corrected the production-kernel identity: the full-native decode route is
  the 8-warp instantiation `<256,16,8,128,float,...,1,1,0>` (156 VGPR / 46
  SGPR), not the 4-warp one; the 4-warp instantiations serve KQ-only/V-only
  routes. W00/W01/W02 updated.
- Verified the LLVM occupancy model (AMDGPUBaseInfo.cpp): gfx12 wave64, 512
  VGPR units per SIMD, granule 8, 16 waves/EU -> 156 VGPR = 3 waves per
  SIMD = 12 per CU -> one 8-wave CTA per CU; 2 CTAs need <= 128 VGPR.
- Mapped the D102 census phases onto the ISA (W03): PV costs 2x KQ per WMMA
  because its B-fragments (P_f8) are loaded from LDS inside the WMMA chain
  while KQ's B (Q_b) sits in registers; the fp32 VKQ merge roundtrip is only
  2.0%. Accumulators are 12 of 156 VGPR - the working set dominates.
- H77 corrected (threshold <= 128 VGPR), H79 opened.
- Details: `docs/research/rdna4-architecture/{W00,W01,W02,W03,README}.md`.

## 2026-08-14 - R001 phase 2 closed + phase 3 debt cleanup batch 1

- Phase 2 verdicts: H80 blocked (toolchain), H79 neutral, SR requant rejected
  (NMSE worse), H77 rejected (-3.8% decode; grid 192 = 2x96 CUs already
  saturates the 2-CTA occupancy). No accepted candidate -> no 98K confirmation
  and no D104 re-census. All rejected code reverted; verdicts in RESULTS_LOG
  and HYPOTHESES.
- 3.3 debt cleanup batch 1 landed: Vulkan FA F8_P2-P5 + transform machinery,
  GGML_VK_FA_F8_NATIVE_DECODE, GGML_VK_FA_HALF_CMP, dead fa_q8/qscale
  prealloc, ROCm D102 phase census, GUI GGML_VK_FA_F8_P5 defaults.
  Validation: both backends build; ROCm f8 19/19; Vulkan suite 4037/4290
  (253 failures all non-f8, pre-existing sinks-heavy gap - not touched by
  this diff; see W11).

## 2026-08-14 - R001 phase 2: baselines, H80 blocked, H79/H77 neutral, SR rejected

- Adjacent baselines (49K lane, f8 KV, dual ROCm, cold-first, spec=none):
  decode 21.12 t/s / 1653.7 ptps; MTP draft-mtp n=2: decode 38.55 t/s
  (acceptance 78/96), 1575.9 ptps - matches the D089-era 38.9 level.
- 2.1 H80 REJECTED-BLOCKED: streaming cache hints cannot be expressed with
  ROCm 7.1 (AOMP-18). __builtin_nontemporal_load compiles but is silently
  dropped (byte-level encoding diff = zero across the whole TU23), and
  llvm-mc parses no glc/slc/nt/cache_policy/th modifier for global_load.
  Deferred until a toolchain can express the gfx12 TH field (ISA Table 13).
- 2.2 H79 REJECTED (neutral): W03 premise corrected - P_f8 B-fragments were
  already prefetched into registers (ds_load_u16 batched, median 226 instrs
  from the next wmma). Candidate prefetched V_a one chain ahead; identical
  instruction counts, rescheduled PV region, A/B 49K: decode 21.60 vs 21.70
  (control) t/s = -0.5% (noise), prefill +0.5%. Below the 3% gate; reverted.
- 2.3 SR REQUANT REJECTED (quality): V_CVT_SR_FP8_F32 dithering WORSE the
  P requant - native_v=1 test cases ERR 0.0011-0.0013 vs RNE ~0.0007
  (test-backend-ops FLASH_ATTN_EXT f8: 12/19 vs 19/19). At pre-scale 128 the
  E4M3 mantissa is already well covered and RNE bias is small; dithering
  only adds variance. Reverted.
- 2.4 H77 REJECTED: (a) premise falsified - the decode grid is at most
  (1, 8, 24) = 192 blocks = exactly 2 CTAs/CU on 96 CUs, so a 3rd CTA would
  sit idle during decode (fattn-wmma-f16.cu:42). (b) the register-acc
  variant (VKQ f16 tile removed, LDS 29,568 -> 21,120 B) still regressed:
  VGPR 156 -> 181 (6 -> 5 waves/SIMD), A/B 49K decode 21.49 vs 22.33 t/s
  (-3.8%), prefill -3.7%. Correctness was fine (19/19). Reverted.

## 2026-08-14 - R001 phase 0 closed: W10 gemm audit, ISA tails, backend debt audit

- W10: decode = MMVQ (M<=4, K=5120, N in {5120, 17408}), prefill = MMQ
  stream-k; hipBLAS is a last-resort fallback off the hot path. Q3_K batch
  cap 1 on RDNA4 and the QWEN small-K toggle pairs flagged for 2.5.
- W01 tails closed: LDS banks are 512x32 two-port RAMs (1R/1W per clock,
  ISA 12.1); ISA 11.6 recommends GLOBAL_LOAD_B128/TR_B128 for WMMA fragment
  loads (feeds H78); WMMA throughput rates are NOT published anywhere
  official (ISA + LLVM checked).
- W11: backend debt audit written (Vulkan FA F8_P2-P5/NATIVE_DECODE/HALF_CMP,
  census scaffolding, env-var zoo; live fallbacks documented; removal order
  set for phase 3).
- Phase 0 complete; phase 2 plan: docs/research/rdna4-architecture/PHASE2_PLAN.md.

## 2026-08-14 - R001 phase 1: wave32 correction, softmax/requant stream, KV vs L2

- Major correction: the kernels are **wave32**, not wave64. Evidence: 45
  VOPD `v_dual_*` inside the production kernel body (VOPD is illegal in
  wave64 per ISA 7.8), 5-step 32-lane `ds_bpermute` reductions, `vcc_lo` /
  `exec_lo` only; no `-mwavefrontsize` flag in the build (ROCm hip-clang
  builds gfx1201 as wave32). W00-W03 updated.
- Occupancy recomputed (LLVM model, wave32): 156 VGPR -> 6 waves/SIMD =
  24/CU; the kernel already runs 2 CTAs per CU and LDS (29,568 B) is the
  binding constraint; 3 CTAs need <= 21,845 B. H77 rewritten.
- W04: softmax/requant stream is already fully optimized (VOPD pairs,
  `v_max3_num_f32`, hardware `v_exp_f32`, packed `v_cvt_pk_fp8_f32` from
  `__hip_cvt_float2_to_fp8x2`); only untried requant op = stochastic
  `V_CVT_SR_FP8_F32`.
- W09: KV = 128 KiB/token (64 layers, 4 KV heads x 256, fp8) -> 3 GiB per
  GPU at 49K vs 64 MB L2; KV stream is use-once per token. H80 opened
  (streaming cache-policy hints on KV loads, phase-2 only).
- Details: `docs/research/rdna4-architecture/{W00-W04,W09,README}.md`.

## 2026-08-14 - D102 ROCm full-FP8 fused-body phase census

- Template-bounded `clock64()` census inside the D256 full-native decode
  kernel, env-gated (`GGML_ROCM_FATTN_PHASE_CENSUS=1`, `Q->ne[1] <= 4`);
  production instantiation byte-identical.
- 49K census, 192 blocks per device, both GPUs agree: P*V `55.4%`,
  KQ `28.3%`, softmax+P requant `14.3%`, merge `2.0%`.
- No phase owns 60%, so D102 closes without a prototype; the fused body is
  jointly MMA/register/bandwidth bound. The open lever is the fp32 VKQ
  materialization cost inside the P*V phase (H75, D103), validated 98K-first
  because the FA kernel is only ~20% of a 49K decode token.
- Output mechanism: HIP on Windows cannot host-copy device symbols
  (`invalid device symbol`), a sync symbol copy in an `atexit` handler hangs
  an unkillable process after teardown, and sync copies inside capture poison
  the graph. The kept mechanism writes deltas directly into pinned host
  memory via a device pointer installed by a captured init kernel.
- Census run distorted by design (decode `19.70` vs `22.82-22.94` adjacent
  controls) from the per-step pinned writes and fence; phase shares cover
  only the chunk loop and are unaffected.
- Focused ROCm0 FP8 correctness: `2/2` production path, `2/2` census path.

- Details: `docs/research/major-topology/D102_ROCM_FP8_FUSED_BODY_PHASE_CENSUS.md`

## 2026-08-14 - D101 ROCm full-FP8 long-KV phase ceiling

- The 49K full-native center measured `1794.77/22.815/5.625` for
  prompt/decode/aggregate. KQ-only fell to `1745.31/19.60/5.29` (`-14.1%`
  decode), and the portable reference fell to `1694.78/17.31/5.01`
  (`-24.1%`). Both native FP8 phases remain material production wins.
- A default-off PB8 result-combine prototype computed shared exponential
  scales and denominator once rather than in all 256 D lanes. ROCm0 native-V
  correctness passed `2/2`, and exact route proof passed on both GPUs.
- The same-binary A-B-A was neutral: controls centered at `22.865 tok/s` and
  the candidate measured `22.91` (`+0.20%`) with slightly lower prompt and
  aggregate throughput. The prototype and its environment gate were removed.
- No 98K run was admitted because neither phase rollback nor the bounded
  prototype cleared the 49K `>=3%` gate. No production policy changed.

- Details: `docs/research/major-topology/D101_ROCM_FP8_LONG_KV_PHASE_CEILING.md`

## 2026-08-13 - D100 ROCm long-context execution-gap diagnosis

- Adjacent 49K full-FP8 controls measured `1814.35/22.66/9.05` for
  `spec=none` and `1746.27/38.89/10.57` for MTP n2 with `76.62%` acceptance.
- Stable graph replay and asynchronous HIP event timing reject host dispatch
  as the dominant ceiling: steady launch is about `0.6 ms` per graph, while
  N=1 device graphs are `18.829/19.642 ms` p50 at 49K and
  `21.329/22.192 ms` at 98K across ROCm1/ROCm0.
- Rejected and removed full-FP8 topology probes: 16 waves (`-1.85%` decode),
  an unsupported rocWMMA 8-column fragment layout, 32 KV slices (`-1.35%`),
  and 4 KV slices (`+0.31%`, noise in an A-B-A bracket).
- Keep default-off whole-graph device timing, FA launch-geometry tracing and
  the trace summarizer. No production policy changed.

- Details: `docs/research/major-topology/D100_ROCM_LONG_CONTEXT_EXECUTION_GAP.md`

## 2026-08-13 - D096 D6 independent ROCm draft-FP8 cache

- Stopped the target-context `LLAMA_VK_MTP_KV_LAST_F16` precision tail from
  overriding explicitly selected MTP/NextN draft-cache types.
- On the adjacent dual-ROCm 49K bracket, explicit draft FP8 reduced the draft
  KV allocation `192 -> 96 MiB`, kept acceptance identical at `81.25%`, and
  matched draft f16 within noise: `1566.52/33.90/5.4647` versus
  `1569.50/33.94/5.4690` prompt/decode/aggregate.
- Excluded pre-fix `d096-d6-rocm49k-mainf8-draftf8-r2` from the comparison:
  its log proves the shared target-tail override still kept the one-layer draft
  cache in f16 at 192 MiB.
- Keep draft f16 as the safe default. Full FP8 is an explicit supported mode
  via `-ctkd f8_e4m3 -ctvd f8_e4m3`. D5 remains diagnostic-only and R9 is
  closed without a runtime sidecar because neither has a production advantage.

## 2026-08-13 - D002/D028/D094 research-program closure

- Closed and parked the P002 D002 large-N ROCm body program after the
  D013-D027 rejection fence; D078 remains a separate promoted small-N MTP
  topology.
- Closed and parked the D028 Vulkan `2.4 TPS` target after D029-D033 rejected
  the nearest whole-FFN, all-Q3, Q3S, FA-stack and q3-octa families.
- Closed D094 after seven cycles. Retained the graphics-queue and q8
  pre-dequant wins; transferred native-FP8, mixed-K/V and MTP follow-up to the
  active D096 roadmap. This administrative closure adds no new TPS claim.

## 2026-08-13 - D099 ROCm FP8 production hardening

- Extended gfx12 native ownership by phase: KQ supports
  D=64/80/96/112/128/256; P*V supports D=64/128/256. D80/D96/D112 safely
  convert V because their four-wave native merge has multiple accumulator
  groups (and D112 also exceeds the local LDS fence in the full-native model).
- Added portable HIP fallback for all otherwise supported F8 FA shapes,
  compile-time exclusion of gfx12 FP8 device bodies on older targets,
  one-sided mixed K/V types and exact-alias allocation ownership.
- Validation: gfx1201 build, compile-only gfx1100 build, and `19/19` ROCm0
  focused FA cases pass. The retained D256 production route is included.
- Adjacent dual-ROCm 49K bracket: exact q8 center
  `8.7217 aggregate / 1740.51 prompt / 21.94 decode`; FP8
  `9.0811 / 1809.62 / 22.96`, or `+4.12%/+3.97%/+4.65%`.

- Details: `docs/research/major-topology/D099_ROCM_FP8_PRODUCTION_HARDENING.md`

## 2026-07-15 - E314 ROCm IMROPE normalization fusion

- Confirmed that Qwen3.6 uses interleaved MRoPE (`mode=40`), which is outside
  the existing Vulkan normal/NeoX fusion route.
- A correctness-matching HIP `RMS_NORM + MUL + IMROPE` prototype reduced
  decode `32.33 -> 29.81 tok/s` (`-7.8%`) on the dual short lane.
- Rejected and removed the prototype; continue MTP work at the acceptance and
  long-prompt state level.

- Details: `docs/research/experiments/E314_rocm_imrope_rms_mul_fusion.md`

## 2026-07-14 - E313 ROCm event-chained host staging

- Added an opt-in pinned-host ring that queues source D2H, a cross-device
  event wait, destination H2D, and the second HIP graph without a host barrier.
- Dual 30K baseline r2 prompt improved `1767.23 -> 1813.96 tok/s` (`+2.65%`),
  decode was neutral within run variance, and aggregate improved `+1.88%`.
- MTP n3 prompt improved `1740.24 -> 1772.67 tok/s`; decode and 44.44%
  acceptance were unchanged.
- Keep `GGML_ROCM_ASYNC_CROSS_DEVICE_STAGE=1` opt-in pending larger-context and
  repeated-session stability coverage.

- Details: `docs/research/experiments/E313_rocm_async_cross_device_stage.md`

## 2026-07-14 - E312 ROCm output topology correction

- Found that forcing ROCm output to the first device added a second PCIe
  boundary to the layer pipeline.
- Removing `LLAMA_OUTPUT_DEVICE=ROCm1` raised 30K prompt evaluation
  `1024.06 -> 1770.25 tok/s` while keeping both GPUs active.
- Equal `ROCm1,ROCm0` layer split remains the production balance; nearby split
  and reversed-order sweeps traded too much prompt or decode.

- Details: `docs/research/experiments/E312_rocm_dual_output_topology.md`

## 2026-07-14 - E311 ROCm Q3_K Vulkan-style VK16

- Added an opt-in one-wave Q3_K N=1 kernel with 36/60 VGPR direct/fused.
- Short dual decode improved `29.82 -> 30.76-30.92 tok/s`, but the gain did not
  survive the correct 30K output topology.
- Keep the route off by default; remove the rejected x4, two-row, shuffle, and
  unroll variants.

- Details: `docs/research/experiments/E311_rocm_q3k_vulkan_vk16.md`

## 2026-07-14 - E293 ROCm RDNA4 rocWMMA FlashAttention restore

- Found that fresh production ROCm caches had
  `GGML_HIP_ROCWMMA_FATTN=OFF`; Qwen3.6 D256 prefill therefore fell through
  to the generic tile kernel.
- Enabled rocWMMA by default, added automatic bundled-header discovery, and
  made the GUI ROCm build option default-on.
- Full-build trace confirmed 192 D256 rocWMMA launches with 16 columns per
  block for the 11.6k prompt.
- Matched 11.6k r3 prompt/decode/aggregate improved
  `1713.61/28.02/2.1696 -> 1930.26/30.71/2.4403 tok/s`.
- Matched 30.1k prompt improved `1369.24 -> 1761.34 tok/s` (`+28.64%`),
  with server evaluation time reduced `22535.10 -> 17652.29 ms`.
- Matched `ctx=131072` 53.5k prompt improved
  `1091.68 -> 1557.94 tok/s` (`+42.71%`), with server evaluation time reduced
  `49745.56 -> 35067.14 ms` and decode neutral.
- Qwen-shaped D256/GQA6/q8_0 FlashAttention correctness passed `1/1`; focused
  Q3_K `MUL_MAT` remained `11/11`.
- Build-time rollback: `-DGGML_HIP_ROCWMMA_FATTN=OFF`.

- Details: `docs/research/experiments/E293_rocm_rdna4_rocwmma_fattn_restore.md`

## 2026-07-14 - E292 ROCm packed padded-Q3_K dequant

- Replaced four scalar Q3_K lane reconstruction chains in HIP prompt staging
  with a packed, byte-borrow-safe implementation.
- gfx1201 kernel size fell `1216 -> 800` bytes, instructions `210 -> 142`,
  global loads `14 -> 10`, and VGPRs `15 -> 12`, without spills.
- Synchronized Q3_K conversion improved `8.14%`; clean prompt eval improved
  `0.72-1.52%` from 7.8k through 30.1k prompts.
- Enabled by default for HIP with
  `GGML_CUDA_Q3K_PADDED_DEQUANT_PACKED=0` as rollback. CUDA is unchanged.
- Decode route tracing confirmed the staging kernel is not used by the MMVQ
  decode path.

- Details: `docs/research/experiments/E292_rocm_q3k_packed_dequant_probe.md`

Compact ledger of completed experiments.

| Date | ID | Short Name | Baseline TPS | Candidate TPS | Delta | Decision | Artifacts |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 2026-07-14 | E313 | ROCm event-chained host staging | dual 30K sync r2 `1767.23` prompt / `26.77` decode / `5.855` aggregate; MTP `1740.24/29.49/5.90` | async r2 `1813.96/26.65/5.965`; MTP `1772.67/29.48/5.99` | baseline prompt `+2.65%`, aggregate `+1.88%`, decode `-0.45%`; MTP prompt `+1.86%`, aggregate `+1.53%`, decode neutral | Keep opt-in pending larger-context and repeated-session driver validation | `build_logs/agent-workload/e313-*`, `docs/research/experiments/E313_rocm_async_cross_device_stage.md` |
| 2026-07-14 | E312 | ROCm dual output topology | forced first-device output `1024.06` prompt / `26.48` decode | monotonic last-device output `1770.25/26.72` | prompt `+72.9%`, decode `+0.9%` | Use dual `ROCm1,ROCm0`, equal layer split, and no ROCm output override | `build_logs/agent-workload/e312-*`, `docs/research/experiments/E312_rocm_dual_output_topology.md` |
| 2026-07-14 | E311 | ROCm Q3_K Vulkan-style VK16 | short dual decode `29.82`; correct 30K `26.72` | short `30.76-30.92`; correct 30K `26.34` | short `+3.15-3.69%`; no long gain | Keep off-by-default short-decode research gate | `build_logs/agent-workload/e311-*`, `docs/research/experiments/E311_rocm_q3k_vulkan_vk16.md` |
| 2026-07-14 | E293 | ROCm RDNA4 rocWMMA FlashAttention restore | full tile: 11.6k r3 `1713.61` prompt / `28.02` decode; 30.1k `1369.24`; 53.5k `1091.68/22.30/0.3210` | full rocWMMA: 11.6k `1930.26/30.71`; 30.1k `1761.34`; 53.5k `1557.94/22.47/0.4551` | prompt `+12.64%` at 11.6k, `+28.64%` at 30.1k, `+42.71%` at 53.5k; 53.5k server time `-29.51%` | Enable rocWMMA and bundled-header discovery by default; retain CMake OFF rollback | `build_logs/agent-workload/e293-*`, `docs/research/experiments/E293_rocm_rdna4_rocwmma_fattn_restore.md` |
| 2026-07-14 | E292 | ROCm packed padded-Q3_K dequant | scalar staging conversion `820.041 ms`; 7.9k r3 prompt `1739.80` | packed conversion `753.251 ms`; 7.9k r3 prompt `1766.33` | conversion `-8.14%`; prompt `+0.72%` to `+1.52%` over 7.8k-30.1k | Keep packed HIP staging default with runtime scalar rollback | `build_logs/agent-workload/e292-*`, `docs/research/experiments/E292_rocm_q3k_packed_dequant_probe.md` |
| 2026-07-14 | E282 | MTP device hidden-state handoff | LoL-active bracketed `none` mean: `1420.11` prompt / `29.04` decode / `5.06` aggregate TPS | mean of two device-handoff window-256 runs: `1404.66` prompt / `38.28` decode / `5.23` aggregate TPS, identical `50.33%` acceptance | prompt `-1.09%`, decode `+31.83%`, aggregate `+3.36%` | Keep backend-resident NextN handoff and make 256 the built-in recent-window default; keep `LLAMA_MTP_DEVICE_HANDOFF=0` rollback | `docs/research/experiments/E282_mtp_device_hidden_handoff.md`, `build_logs/agent-workload/e279-lol-vulkan32k-*`, `build_logs/agent-workload/e282-lol-vulkan32k-mtp-default256-n128.*` |
| 2026-07-11 | E280 | Vulkan GPU1 primary/output residency | GPU1-primary equal layer split: prompt `1860.21 tok/s`, accounted `Vulkan1 7915 / Vulkan0 8586 MiB` | `LLAMA_OUTPUT_DEVICE=Vulkan1`: prompt `1793.75 tok/s`, accounted `Vulkan1 8920 / Vulkan0 7582 MiB`; all-KV diagnostic: `814.82 tok/s`, `Vulkan1 KV 4352 MiB`, `Vulkan0 6347 MiB` total | output route frees `1004 MiB` on GPU0 at `-3.6%` r1 prompt; all-KV is `-56.2%` | Keep GPU1-primary plus output relocation in GUI. Keep `LLAMA_KV_DEVICE=Vulkan1` explicit/off by default; reject literal all-KV and uneven layer split as performance defaults | docs/research/experiments/E280_vulkan_gpu1_primary_residency.md, build_logs/agent-workload/e280-vulkan-gpu1-output-smoke.server.log, build_logs/agent-workload/e280-vulkan-all-kv-gpu1-smoke.server.log |
| 2026-07-11 | E279 | Vulkan batched recurrent checkpoint | reused 7k prefix + 15-token tail: sequential transfer `33.362 ms`, prompt `180.553 ms` / `83.08 tok/s` | batched 50/46 tensor reads: transfer `27.376 ms`, prompt `165.787 ms` / `90.48 tok/s` | transfer `-17.9%`, prompt wall `-8.2%`, prompt TPS `+8.9%`; deterministic rollback output identical | Keep batch callback with `LLAMA_CHECKPOINT_BATCH_READ=0` rollback. Correct earlier attribution: the main 98k collapse remains small-N long-KV attention, tracked by H63 | docs/research/experiments/E279_vulkan_batched_recurrent_checkpoint.md, build_logs/agent-workload/e279-incremental-*-r2.server.log, build_logs/agent-workload/e279-rollback-*-r1.server.log |
| 2026-07-11 | E278 | Vulkan MTP long-KV first-graph diagnosis | 16-token GUI autotune: none `27.13`, MTP n3 `18.02` decode tok/s | honest 128-token A/B: none `29.15`, MTP n3 `38.78` decode tok/s | MTP `1.33x` decode; aggregate `4.10 -> 4.12`; prompt `1449.41 -> 1401.10` | Keep autotune at 128 tokens and env-gated server phase trace. First verify is about 630 ms then 42-49 ms; ordinary/exact warmup did not survive long prefill and was reverted | docs/research/experiments/E278_vulkan_mtp_long_kv_round_phases.md, build_logs/agent-workload/e278-vulkan-49k-n3-server-phase-r1.*, build_logs/agent-workload/e278-vulkan-49k-n3-mt128-r1.*, build_logs/agent-workload/e278-vulkan-49k-none-mt128-r1.* |
| 2026-07-11 | E277 | MTP deferred accepted-prefix catch-up | immediate `38.49` decode tok/s | deferred `38.65` decode tok/s | `+0.42%` (noise) with identical `81/136` acceptance | Reject and revert prototype. Keep `process` phase timing; it showed NextN read primarily synchronizes required target verify rather than exposing removable draft catch-up work | docs/research/experiments/E277_rocm_mtp_deferred_accept_catchup.md, build_logs/agent-workload/h60-rocm-n3-phase-process-r1.*, build_logs/agent-workload/e277-rocm-n3-immediate-128-r1.*, build_logs/agent-workload/e277-rocm-n3-deferred-128-r1.* |
| 2026-07-11 | D078 | RDNA4 Q3_K small-N DP4A MMQ | MTP n3 WMMA `34.9170` decode tok/s; same-build spec-none `25.02` | MTP n3 DP4A `41.2505` decode tok/s, `23.4532` aggregate TPS | `+18.14%` decode vs MTP control; `1.65x` decode vs spec none | Keep DP4A as the RDNA4 Q3_K default for N=2..4; N=5 remains opt-in. Long 56k-token prompt still gains `1.41x` decode (`19.02 -> 26.85`) but prefill dominates end-to-end | docs/research/major-topology/D078_P002_ROCM_MTP_SMALLN_DP4A_MMQ.md, build_logs/agent-workload/d078-rocm-n3-control-r3.*, build_logs/agent-workload/d078-rocm-n3-dp4a-r3.*, build_logs/agent-workload/d078-rocm-131k-none-r1.*, build_logs/agent-workload/d078-rocm-131k-mtp-n3-r1.* |
| 2026-05-28 | D075 | P003 Q4 lossless pack v1 (quality-safe storage prototype) | D074 confirmed runtime-applied residency shift but still as GPU->Host redistribution, not quality-safe compressed storage | Added `q4_metacomp_lossless_pack.py` to build fail-closed lossless artifacts from selected Q4 tensors: per-entry zlib-packed payload with offset table plus crc32/sha256 contracts and full roundtrip verification. Smoke artifact (`8` selected tensors) produced raw `1,066,106,880` bytes -> packed `1,045,885,219` bytes (ratio `0.981032`, saved `19.28 MiB`) | no TPS delta; storage-format prototype only | Keep as the correct quality-safe direction. This stage proves exact payload restoration, but VRAM/runtime wins require next-stage runtime decode route with fail-closed fallback | docs/research/major-topology/D075_P003_Q4_LOSSLESS_PACK_V1.md, scripts/research/q4_metacomp_lossless_pack.py, build_logs/agent-workload/q4metacomp-losslesspack-smoke-qwen36-27b-q4ks-r1.q4_metacomp_lossless_pack.json, build_logs/agent-workload/q4metacomp-losslesspack-smoke-qwen36-27b-q4ks-r1.q4_metacomp_lossless_pack.bin |
| 2026-05-28 | D074 | P003 H54-B guarded runtime application (CPU residency proof) | D073 had sidecar reader integration but no runtime-applied tensor placement change | Added env-gated applied path in `llama-model-loader` with `LLAMA_Q4_METACOMP_FORCE_CPU_SELECTED=1`: validated sidecar-selected Q4 tensors are forced to CPU-compatible buft selection (default path unchanged, fail-closed preserved). Applied run confirms `forced_cpu=128`; model buffers moved from control `Vulkan0 11665.45 MiB / Vulkan_Host 3708.06 MiB` to candidate `Vulkan0 8619.29 MiB / Vulkan_Host 6754.22 MiB` | residency shift: GPU `-3046.16 MiB`, Host `+3046.16 MiB` (applied behavior proven) | Keep as guarded applied milestone only. This proves runtime application but is residency redistribution, not true payload compression; next stage must shrink resident bytes via compressed storage/decode route | docs/research/major-topology/D074_P003_H54B_GUARDED_RUNTIME_APPLICATION_CPU_RESIDENCY.md, src/llama-model-loader.cpp, src/llama-model-loader.h, build_logs/agent-workload/q4metacomp-forcecpu-vulkan130k-big-c152k-b512-ub256-r1.server.log, build_logs/agent-workload/q4fitauto-vulkan130k-big-c152k-b512-ub256-r2.server.log |
| 2026-05-28 | D073 | P003 H54-B guarded runtime reader integration | D072 produced guarded runtime-sidecar artifact, but core runtime had no sidecar reader yet | Integrated env-gated fail-closed sidecar probe in `llama-model-loader.cpp`: reads `LLAMA_Q4_METACOMP_SIDECAR` only when `LLAMA_Q4_METACOMP_ENABLE=1`, parses `selected` names, validates tensor existence and Q4 type, emits runtime validation counters, and keeps legacy path as fallback on all parse/env/row failures | no TPS delta; runtime integration milestone | Keep as guarded integration. Default path unchanged; next stage is applying validated rows to real runtime Q4 transform route plus controlled A/B and quality checks | docs/research/major-topology/D073_P003_H54B_GUARDED_RUNTIME_READER_INTEGRATION.md, src/llama-model-loader.cpp |
| 2026-05-28 | D072 | P003 H54-B guarded runtime sidecar MVP | D071 provided guarded C1+C2 projection but runtime-facing artifact contract was not materialized | Implemented `q4_metacomp_guarded_runtime_sidecar.py` and generated bounded MVP sidecar `q4metacomp-guarded-runtime-sidecar-qwen36-27b-q4ks-r3` (64 selected rows, fail-closed policy). Sampled selected entropy `3.867974 -> 3.279216 bpw` (`delta=-0.588758`) with explicit env-gated enable/rollback metadata | no TPS delta; runtime-sidecar prototype artifact | Keep as guarded runtime-sidecar MVP only. No default runtime behavior changed; next stage is runtime reader integration + controlled A/B + quality checks | docs/research/major-topology/D072_P003_H54B_GUARDED_RUNTIME_SIDECAR_MVP.md, scripts/research/q4_metacomp_guarded_runtime_sidecar.py, build_logs/agent-workload/q4metacomp-guarded-runtime-sidecar-qwen36-27b-q4ks-r3.q4_metacomp_guarded_runtime_sidecar.json, build_logs/agent-workload/q4metacomp-guarded-runtime-sidecar-qwen36-27b-q4ks-r3.q4_metacomp_guarded_runtime_sidecar.md |
| 2026-05-28 | D071 | P003 H54-B guarded prototype plan | D070 authorized H54-B for guarded prototype but no concrete C1+C2 manifest/fallback contract existed yet | Implemented `q4_metacomp_guarded_prototype.py` and generated `q4metacomp-guarded-prototype-qwen36-27b-q4ks-r1`: projected `15.004 -> 12.130 GiB` with C1 `1.373 GiB` and C2-safe `1.501 GiB`; target headroom `0.870 GiB`; selection `348/348` under `nrmse<=0.115` and entropy-gain threshold `>=0.45 bpw` | no TPS delta; guarded prototype planning artifact | Keep as guarded planning pass only. Runtime A/B and task-quality validation remain mandatory before any default/runtime rollout | docs/research/major-topology/D071_P003_H54B_GUARDED_PROTOTYPE_PLAN.md, scripts/research/q4_metacomp_guarded_prototype.py, build_logs/agent-workload/q4metacomp-guarded-prototype-qwen36-27b-q4ks-r1.q4_metacomp_guarded_prototype.json, build_logs/agent-workload/q4metacomp-guarded-prototype-qwen36-27b-q4ks-r1.q4_metacomp_guarded_prototype.md |
| 2026-05-28 | D070 | P003 H54-B final analytical gate | D067-D069 established stable H54-B entropy wins from fast to wide scope, but prototype authorization still required explicit quality + complexity contracts | Final analytical gate (`q4c2-value-aware-final-qwen36-27b-q4ks-r1`) on top of wide artifact (`348` tensors, `45,613,056` sampled elements): `new_entropy=3.277495` (`<=3.7701`), `weighted_nrmse=0.101327` (`<=0.115`), `complexity_index=1.127917` (`<=1.35`), all checks PASS | no TPS delta; analytical final package | Authorize guarded prototype for H54-B. This is not default rollout: runtime A/B + task-quality validation remain mandatory | docs/research/major-topology/D070_P003_H54B_FINAL_ANALYTICAL_GATE.md, scripts/research/q4_c2_value_aware_final_gate.py, build_logs/agent-workload/q4c2-value-aware-final-qwen36-27b-q4ks-r1.q4_c2_value_aware_final_gate.json, build_logs/agent-workload/q4c2-value-aware-final-qwen36-27b-q4ks-r1.q4_c2_value_aware_final_gate.md |
| 2026-05-28 | D069 | P003 H54-B value-aware wide gate | D068 representative gate passed on 48 tensors; required broad all-Q4 confirmation before full-gate packaging | Wide run across all detected Q4 tensors (`348`) with per-tensor cap (`131,072` elements) measured entropy `3.864270 -> 3.277495 bpw` (`delta=-0.586775`), weighted `NRMSE=0.101327`, feasible tensors `348/348` under corridor upper bound `3.77` | no TPS delta; analytical wide screen | Keep H54-B as primary route and proceed to final full-gate package with explicit quality and decode-complexity contracts | docs/research/major-topology/D069_P003_H54B_VALUE_AWARE_WIDE_GATE.md, scripts/research/q4_c2_value_aware_gate.py, build_logs/agent-workload/q4c2-value-aware-qwen36-27b-q4ks-wide-r3.q4_c2_value_aware_gate.json, build_logs/agent-workload/q4c2-value-aware-qwen36-27b-q4ks-wide-r3.q4_c2_value_aware_gate.md |
| 2026-05-28 | D068 | P003 H54-B value-aware fast gate R2 | D067 first positive fast gate on 24 tensors indicated H54-B could cross corridor; required broader representative confirmation | Representative spread sample (`48` tensors, `12,582,912` sampled elements) with structured artifacts (`q4c2-value-aware-qwen36-27b-q4ks-fast-r2`) measured entropy `3.865866 -> 3.277582 bpw` (`delta=-0.588283`), weighted `NRMSE=0.101195`, feasible tensors `48/48` under corridor upper bound `3.77` | no TPS delta; analytical fast screen | Keep H54-B as active route and advance to full analytical gate (full corpus + explicit quality/complexity contracts) | docs/research/major-topology/D068_P003_H54B_VALUE_AWARE_FAST_GATE_R2.md, scripts/research/q4_c2_value_aware_gate.py, build_logs/agent-workload/q4c2-value-aware-qwen36-27b-q4ks-fast-r2.q4_c2_value_aware_gate.json, build_logs/agent-workload/q4c2-value-aware-qwen36-27b-q4ks-fast-r2.q4_c2_value_aware_gate.md |
| 2026-05-28 | D067 | P003 H54-B value-aware quantization fast gate | D065 rejected H54-A (rotation/permutation) because entropy is permutation invariant; next branch requires changing quantization mapping itself | Fast sampled gate (`q4c2-value-aware-qwen36-27b-q4ks-fast-r1`) on 24 Q4 tensors with capped per-tensor sample (`262,144` elements) measured average entropy `3.870042 -> 3.267969 bpw` (`-0.602073`), feasible tensors `24/24` under corridor upper bound `3.77` | no TPS delta; analytical fast screen | Keep H54-B and advance to full analytical gate with quality-normalized error and decode-complexity proxy checks | docs/research/major-topology/D067_P003_H54B_VALUE_AWARE_FAST_GATE.md, scripts/research/q4_c2_value_aware_gate.py, build_logs/agent-workload/q4c2-value-aware-qwen36-27b-q4ks-fast-r1.log |
| 2026-05-28 | D063 | P003 H53 nibble reorder gate | D061/D062 showed current C2 formulations cannot reach corridor; H53 proposes nibble reordering within superblocks to create compressible runs | Two-part gate: empirical (`q4c2-nibble-reorder-qwen36-27b-q4ks-fast-r1`, 24 tensors, sorted nibbles per block) found `Hcond delta=0.000000 bpw` (block boundaries dominate); analytical (`q4c2-reorder-analytical-r1`, 11 block sizes × 4 encoding methods) found `0` feasible configs under corridor `3.57-3.77 bpw`; best overall `N=32768, run_length, net=0.0096 bpw` (far below corridor) | no TPS delta; analytical fast screen | Reject H53: symbol-level reordering cannot solve P003 because Q4 quantization itself produces ~3.865 bpw entropy; only ~0.135 bpw headroom exists before any overhead; next direction is changing quantization to produce lower-entropy payloads (H54) | docs/research/major-topology/D063_P003_H53_NIBBLE_REORDER_GATE.md, scripts/research/q4_c2_nibble_reorder_gate.py, scripts/research/q4_c2_reorder_analytical_gate.py, build_logs/agent-workload/q4c2-nibbler-order-qwen36-27b-q4ks-fast-r1.q4_c2_nibble_reorder_gate.json, build_logs/agent-workload/q4c2-reorder-analytical-r1.q4_c2_reorder_analytical_gate.json |
| 2026-05-28 | D062 | P003 H50 rANS micropage fast gate | D060 admitted H50 as projection-only continuation candidate pending real analytical gates | Fast rANS micropage overhead model anchored to D055 full entropy (`H1=3.864885`) scanned page/header/inefficiency grid and found `0` feasible configs under corridor `<=3.7701`; best modeled point `3.882697 bpw` (`8192` symbols/page, `64`-bit header, `0.010` coder overhead) | no TPS delta; analytical fast screen | Mark current H50 order-0 micropage formulation as negative. Park route until entropy model is redesigned; do not run full unsampled in this form | docs/research/major-topology/D062_P003_H50_RANS_MICROPAGE_FAST_GATE.md, scripts/research/q4_c2_rans_micropage_gate.py, build_logs/agent-workload/q4c2-rans-micropage-qwen36-27b-q4ks-fast-r1.q4_c2_rans_micropage_gate.json |
| 2026-05-28 | D061 | P003 H49 conditional entropy fast gate | D060 admitted H49 for analytical continuation under projection-only criteria (`bpw<=3.7701`, `complexity<=1.35`) | Fast conditional-entropy atlas on sampled Q4 scope (`max_tensors=24`, `max_blocks_per_tensor=131072`) measured global `H1=3.867718 bpw` and `H(X_t|X_{t-1})=3.867718 bpw` with delta `0.000000`; tensor-level deltas were only `~0.000004-0.000006 bpw` | no TPS delta; analytical fast screen | Mark current naive first-order H49 formulation as negative. Do not run full unsampled in this form; require context-model redesign before next fast gate | docs/research/major-topology/D061_P003_H49_CONDITIONAL_ENTROPY_FAST_GATE.md, scripts/research/q4_c2_conditional_entropy_atlas.py, build_logs/agent-workload/q4c2-condent-atlas-qwen36-27b-q4ks-fast-r1.q4_c2_conditional_entropy_atlas.json |
| 2026-05-28 | D060 | P003 C2 reopen admission gate (H49-H52) | D059 closed H45-H47/H48 cycle with no feasible policy and denied prototype unlock for current portfolio | Projection-only admission screen `q4c2-reopen-admission-qwen36-27b-q4ks-r1` under inherited constraints (`bpw<=3.7701`, `complexity<=1.35`) admitted `H49/H50`, parked `H51` (compression miss) and `H52` (complexity miss) | no TPS delta; analytical continuation gate | Reopen continuation queue only for H49/H50 under theory-only mode. Keep prototypes blocked; require fresh analytical closures before any implementation authorization | docs/research/major-topology/D060_P003_Q4_C2_REOPEN_ADMISSION_GATE.md, scripts/research/q4_c2_reopen_admission_gate.py, build_logs/agent-workload/q4c2-reopen-admission-qwen36-27b-q4ks-r1.q4_c2_reopen_admission.json |
| 2026-05-28 | D059 | P003 Ck-5 mixed-policy optimizer gate | Ck-4 (D058) left no standalone primary route; only H45 remained auxiliary (`3.864885 bpw`, complexity `1.5125`) | Mixed-policy grid optimizer (`q4c2-mixed-policy-qwen36-27b-q4ks-r1`, 5% share step over H45/H46/H47/fallback) found `0` feasible policies under payload corridor `[3.57, 3.7701]` and complexity budget `<=1.35`; best searched payload remained H45-only `3.864885 bpw` with complexity `1.5125` | no TPS delta; analytical checkpoint closure | Close Ck-5 with negative feasibility. Deny prototype unlock for current P003 portfolio: no candidate/mix satisfies both compression and complexity gates. Re-open only with materially new C2 hypothesis and fresh proof | docs/research/major-topology/D059_P003_Q4_CK5_MIXED_POLICY_OPTIMIZER_GATE.md, scripts/research/q4_c2_mixed_policy_optimizer.py, build_logs/agent-workload/q4c2-mixed-policy-qwen36-27b-q4ks-r1.q4_c2_mixed_policy.json |
| 2026-05-28 | D058 | P003 Ck-4 decode complexity budget gate | Ck-1..Ck-3 full gates established modeled payload signals: H45 `3.864885`, H46 `3.999999`, H47 `4.500000` vs required upper bound `3.7701 bpw` | Analytical decode-budget model (`q4c2-decode-budget-qwen36-27b-q4ks-r1`) computed complexity index from weighted event proxies (bit ops/table/branch/random/state), hard primary budget `<=1.35`; outcomes: H45 `1.5125` auxiliary-only, H46 `1.2570` reject-primary (compression gap too large), H47 `1.7040` reject-primary | no TPS delta; analytical checkpoint closure | Close Ck-4. No standalone primary C2 candidate survives; carry H45 only as auxiliary into Ck-5 mixed-policy optimizer, keep H46/H47 closed unless materially new evidence appears | docs/research/major-topology/D058_P003_Q4_CK4_DECODE_COMPLEXITY_BUDGET_GATE.md, scripts/research/q4_c2_decode_budget.py, build_logs/agent-workload/q4c2-decode-budget-qwen36-27b-q4ks-r1.q4_c2_decode_budget.json |
| 2026-05-28 | D057 | P003 Ck-3 full tuple atlas gate | D056-fast showed negative tuple-coding signal on sampled scope and required full unsampled confirmation | Full unsampled tuple atlas `q4c2-tuple-atlas-qwen36-27b-q4ks-full-r1` (`348` Q4 tensors, `10.983 GiB` payload, `23.585B` symbols) produced best modeled bpw under fixed-code+escape proxy: `L2=4.500000 (K=256,cov=1.0)`, `L3=5.514632 (K=1024,cov=0.538009)`, `L4=5.242693 (K=16,cov=0.001827)`; run completed with live progress in `592.7s` | no TPS delta; full analytical checkpoint closure | Close Ck-3 as complete. Reject H47 as primary route for current tuple coding formulation because modeled bpw stays far above required corridor `3.57-3.77`; re-open only with materially different coding model and proof. Prototype unlock remains blocked until Ck-4/Ck-5 | docs/research/major-topology/D057_P003_Q4_CK3_TUPLE_ATLAS_FULL_GATE.md, scripts/research/q4_c2_tuple_atlas.py, build_logs/agent-workload/q4c2-tuple-atlas-qwen36-27b-q4ks-full-r1.q4_c2_tuple_atlas.json |
| 2026-05-28 | D056 | P003 Ck-3 fast tuple atlas gate | Ck-1/Ck-2 full gate D055 closed symbol/active-symbol checkpoints; Ck-3 tuple atlas remained open | Fast sampled tuple atlas `q4c2-tuple-atlas-qwen36-27b-q4ks-fast-r1` (`L=2,3,4`, `K=16/64/256/1024`, `max_tensors=24`, `max_blocks_per_tensor=131072`) produced best modeled bpw `4.500003` (`L=2`), `5.528656` (`L=3`), `5.242850` (`L=4`) under fixed-code+escape proxy | no TPS delta; analytical fast screen only | Keep H47 conditional only; no prototype unlock. Run full unsampled Ck-3 next to confirm corpus-scale signal before final reject/keep decision | docs/research/major-topology/D056_P003_Q4_CK3_TUPLE_ATLAS_FAST_GATE.md, scripts/research/q4_c2_tuple_atlas.py, build_logs/agent-workload/q4c2-tuple-atlas-qwen36-27b-q4ks-fast-r1.q4_c2_tuple_atlas.json |
| 2026-05-28 | D055 | P003 Ck-1/Ck-2 full symbol+escape atlas gate | D054 fast sampling indicated narrow entropy headroom and dominant `K_active=16` tails but remained non-final due caps | Full unsampled atlas `q4c2-symbol-atlas-qwen36-27b-q4ks-full-r1` (`max_tensors=0`, `max_blocks_per_tensor=0`) measured `348` Q4 tensors, `10.983 GiB` payload analyzed, global entropy `3.864885 bpw`, entropy ratio `0.966221`, and active-symbol histogram dominated by `K=16` (`91,735,445` blocks), with `K<=14` only `1,052` blocks | no TPS delta; full analytical checkpoint closure | Close Ck-1/Ck-2 as complete. Keep H45 with strict overhead/runtime budgets; downgrade H46 as primary route for dominant tensors. Prototype unlock remains blocked until Ck-3/Ck-4/Ck-5 | docs/research/major-topology/D055_P003_Q4_CK1_CK2_SYMBOL_ESCAPE_FULL_GATE.md, build_logs/agent-workload/q4c2-symbol-atlas-qwen36-27b-q4ks-full-r1.q4_c2_symbol_atlas.json, scripts/research/q4_c2_symbol_atlas.py |
| 2026-05-28 | D054 | P003 Ck-1/Ck-2 fast symbol+escape atlas gate | D052-D053 set C2 payload corridor about `3.57-3.77 bpw` and required theory-only checkpoints before prototypes | Fast sampled atlas `q4c2-symbol-atlas-qwen36-27b-q4ks-fast-r1` on largest Q4 tensors (`max_tensors=24`, `max_blocks_per_tensor=131072`) measured global payload entropy `3.867718 bpw`, entropy ratio `0.966929`, and active-symbol histogram dominated by `K=16` (`3,133,359` blocks; `K<=14` only `36`) | no TPS delta; Ck-1/Ck-2 analytical evidence only | Keep H45 (entropy route) open with stricter overhead budget; lower confidence in H46 sparse-alphabet/escape gains for dominant tensors; no prototype unlock yet, require unsampled full atlas + Ck-3/Ck-4 | docs/research/major-topology/D054_P003_Q4_CK1_CK2_SYMBOL_ESCAPE_FAST_GATE.md, scripts/research/q4_c2_symbol_atlas.py, build_logs/agent-workload/q4c2-symbol-atlas-qwen36-27b-q4ks-fast-r1.q4_c2_symbol_atlas.json |
| 2026-05-28 | D053 | P003 C2 theory portfolio pre-prototype | D050-D052 numeric constraints: target13 needs `2.004 GiB` savings; metadata-only ceiling `1.373 GiB`; residual `0.631 GiB`; payload corridor about `3.57-3.77 bpw` | Theory-only portfolio defined (no code prototypes): EBNS entropy-bounded nibble stream, SPRE superblock palette remap with escapes, PDNT tuple dictionary coding, LAMC2 layer-adaptive mixed policy; each with explicit compression/correctness/runtime/integration pre-prototype gates | no TPS delta; design gate only | Freeze implementation prototypes for C2 until analytical package is complete. Continue with entropy/symbol/tuple atlases and ranked candidate selection under strict no-quality-loss/no-performance-collapse constraints | docs/research/major-topology/D053_P003_Q4_THEORY_PORTFOLIO_PREPROTOTYPE.md, docs/research/major-topology/D052_P003_Q4_C2_REQUIREMENTS_TABLE.md, docs/research/major-topology/D050_P003_Q4_TARGET13_FEASIBILITY_GATE.md |
| 2026-05-28 | D052 | Q4 MetaComp C2 requirements table | D050/D051 established target13 residual gap after metadata-only path: `0.631 GiB` at full metadata compaction (`3.7701 bpw` payload requirement) | C2 requirements sweep from target-json (`q4metacomp-c2req-target13-qwen36-27b-q4ks-r1`): required payload bpw ranges from `3.5701` (if metadata save fraction `0.60`) to `3.7701` (if metadata save fraction `1.00`) | converts residual-gap result into concrete payload-side bpw gates for C2 | Promote C2 numeric corridor as a hard design gate. Reject payload-side ideas that cannot demonstrate offline effective payload average in approximately `3.57-3.77 bpw` depending on achieved C1 metadata fraction | docs/research/major-topology/D052_P003_Q4_C2_REQUIREMENTS_TABLE.md, scripts/research/q4_metacomp_c2_requirements.py, build_logs/agent-workload/q4metacomp-c2req-target13-qwen36-27b-q4ks-r1.q4_metacomp_c2_requirements.md |
| 2026-05-28 | D051 | Q4 MetaComp phase1 tensor plan gate | D050 proved global target13 infeasible for metadata-only: required `2.004 GiB`, metadata ceiling `1.373 GiB`, unresolved `0.631 GiB` (`0.2299 bpw` payload-side gap) | Phase1 planner run `q4metacomp-phase1plan-target13-qwen36-27b-q4ks-r1` allocates metadata-first savings per tensor and saturates major Q4 tensors at `meta_save_frac=1.0`; unresolved global gap remains `0.631 GiB` | confirms converter-only Phase1 cannot close target; C2 payload-side path is mandatory | Keep Phase1 converter as C1 but design it with explicit C2 hook (payload-side auxiliary stream + per-tensor fallback), because metadata path alone is mathematically insufficient for 13 GiB | docs/research/major-topology/D051_P003_Q4_PHASE1_TENSOR_PLAN_GATE.md, scripts/research/q4_metacomp_phase1_plan.py, build_logs/agent-workload/q4metacomp-phase1plan-target13-qwen36-27b-q4ks-r1.q4_metacomp_phase1_plan.md |
| 2026-05-28 | D050 | Q4 MetaComp target13 feasibility gate | D049 phase0 estimator already showed metadata-only projection at `meta_save_frac=0.60`: total `14.180 GiB` (`0.824 GiB`, `5.49%` saved) | Target solver run `q4metacomp-target13-qwen36-27b-q4ks-r1` on `models/Qwen3.6-27B-Q4_K_S.gguf` for `13.0 GiB`: required savings `2.004 GiB`; max metadata-only savings `1.373 GiB`; even full metadata removal predicts `13.631 GiB`; remaining gap `0.631 GiB` and extra payload reduction need `0.2299 bpw` | metadata-only route proven insufficient for 13 GiB target; hard quantitative gap identified | Keep P003 open but split into mandatory dual component: metadata compaction (C1) + payload-side average-bpw reduction without Q3 class transition (C2). Continue with converter/correctness gates and new payload-side design track | docs/research/major-topology/D050_P003_Q4_TARGET13_FEASIBILITY_GATE.md, scripts/research/q4_metacomp_target_solver.py, build_logs/agent-workload/q4metacomp-target13-qwen36-27b-q4ks-r1.q4_metacomp_target.md |
| 2026-05-28 | D049 | Q4 MetaComp phase0 estimator gate | Q4 practical lane baselines from D048: full offload fit check fails (`q4fit-vulkan130k-big-c152k-b512-ub256-r1`), fit-auto baseline `q4fitauto-vulkan130k-big-c152k-b512-ub256-r1` = `0.1178 TPS`, prompt `427.86`, decode `4.15`; quality baseline `q4metacomp-bfcl-default8-r1` = `8/8` | Phase 0 estimator run on `models/Qwen3.6-27B-Q4_K_S.gguf` with `meta_save_frac=0.60` (`q4metacomp-estimate-qwen36-27b-q4ks-r1`): predicted total savings `884441088` bytes (`0.824 GiB`, `5.49%`), Q4-only savings `6.67%` | projected model-footprint reduction significant but not enough alone to close full-offload fit gap on 16 GB VRAM | Keep P003 open and advance to Phase 1 converter + roundtrip checks. Treat metadata compaction as a meaningful contributor, likely to be combined with additional runtime memory measures for full practical-lane recovery | docs/research/major-topology/D049_P003_Q4_METACOMP_PHASE0_ESTIMATE.md, scripts/research/q4_metacomp_estimator.py, build_logs/agent-workload/q4metacomp-estimate-qwen36-27b-q4ks-r1.q4_metacomp_estimate.md, build_logs/agent-workload/q4fit-vulkan130k-big-c152k-b512-ub256-r1.server.log, build_logs/agent-workload/q4fitauto-vulkan130k-big-c152k-b512-ub256-r1.diagnostics.md |
| 2026-05-28 | D048 | Q4 MetaComp kickoff baselines | Q4 practical 130k lane fit check with full offload `q4fit-vulkan130k-big-c152k-b512-ub256-r1` fails before readiness (`ngl=999`, projected VRAM above free target); working Q4 fit-auto baseline `q4fitauto-vulkan130k-big-c152k-b512-ub256-r1`: `0.1178 TPS`, prompt `427.86`, decode `4.15` | quality baseline for the same Q4 track: BFCL-lite default 8-case subset `q4metacomp-bfcl-default8-r1` = `8/8` (`100%`) | kickoff baseline capture for new track; no speed candidate yet | Start a dedicated Q4-MetaComp research branch aimed at reducing runtime VRAM while keeping Q4 payload semantics. Proceed with format/estimator first, then correctness and fused runtime gates | docs/research/major-topology/D048_P003_Q4_METACOMP_KICKOFF.md, build_logs/agent-workload/q4fit-vulkan130k-big-c152k-b512-ub256-r1.server.log, build_logs/agent-workload/q4fitauto-vulkan130k-big-c152k-b512-ub256-r1.diagnostics.md, build_logs/agent-workload/q4metacomp-bfcl-default8-r1.bfcl_lite.summary.md |
| 2026-05-28 | D047 | Vulkan 130k big-prompt q3quad gate | D043 lowtile3 practical baseline `d043-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b512-ub256-r1`: `0.1787 TPS`, prompt `636.09`, decode `21.53` | no-q3quad candidate on same lane `d047-vulkan130k-big-c152k-lowtile3-noq3quad-noreuse-mt16-b512-ub256-r1` (`GGML_VK_Q3K_QUAD_DEQUANT=0`): `0.1748 TPS`, prompt `622.40`, decode `21.36`, prompt `90656.93 ms`, decode `749.16 ms` | wall `-2.18%`, prompt `-2.15%`, decode `-0.79%` vs D043 | Reject disabling q3quad dequant for this practical lane; keep q3quad enabled and continue route-level Q3_K/FFN/body work under `ubatch<=256` | docs/research/major-topology/D047_P002_VULKAN_BIG_PROMPT_Q3QUAD_GATE.md, build_logs/agent-workload/d047-vulkan130k-big-c152k-lowtile3-noq3quad-noreuse-mt16-b512-ub256-r1.diagnostics.md, build_logs/agent-workload/d043-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b512-ub256-r1.diagnostics.md |
| 2026-05-27 | D046 | Vulkan 130k big-prompt b640 gate | D043 lowtile3 practical baseline `d043-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b512-ub256-r1`: `0.1787 TPS`, prompt `636.09`, decode `21.53` | b640 candidate on same lane `d046-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b640-ub256-r1`: `0.1640 TPS`, prompt `583.47`, decode `21.92`, prompt `96706.21 ms`, decode `730.01 ms` | wall `-8.23%`, prompt `-8.27%`, decode `+1.81%` vs D043 | Reject `batch=640` for the practical lane. Keep `batch=512/ubatch=256` and continue with route-level Q3_K/FFN/body hypotheses under the `ubatch<=256` VRAM constraint | docs/research/major-topology/D046_P002_VULKAN_BIG_PROMPT_B640_GATE.md, build_logs/agent-workload/d046-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b640-ub256-r1.diagnostics.md, build_logs/agent-workload/d043-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b512-ub256-r1.diagnostics.md |
| 2026-05-27 | D045 | Vulkan 130k big-prompt bn256 gate | D043 lowtile3 practical baseline `d043-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b512-ub256-r1`: `0.1787 TPS`, prompt `636.09`, decode `21.53` | no-bn256 candidate on the same lane `d045-vulkan130k-big-c152k-lowtile3-nobn256-noreuse-mt16-b512-ub256-r1` (`GGML_VK_DISABLE_AMD_BN256_DEFAULT=1`): `0.1669 TPS`, prompt `593.85`, decode `21.66`, prompt `95016.08 ms`, decode `738.72 ms` | wall `-6.60%`, prompt `-6.64%`, decode `+0.60%` vs D043 | Reject disabling bn256 default for this practical lane. Keep bn256 auto-default behavior and continue on route-level Q3_K/FFN/body work with `ubatch<=256` | docs/research/major-topology/D045_P002_VULKAN_BIG_PROMPT_BN256_GATE.md, build_logs/agent-workload/d045-vulkan130k-big-c152k-lowtile3-nobn256-noreuse-mt16-b512-ub256-r1.diagnostics.md, build_logs/agent-workload/d043-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b512-ub256-r1.diagnostics.md |
| 2026-05-27 | D044 | Vulkan 130k big-prompt ub512 abort | D043 practical lane at `ubatch=256` remained in the expected corridor (`0.1787 TPS`, prompt `636.09`, decode `21.53`) | D044 `ubatch=512` run `d044-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b512-ub512-r1` was aborted before completion; prefill progress stayed far behind (`n_tokens 12288 -> 24064`, progress `0.2178 -> 0.4265`) and no diagnostics were produced | no comparable TPS result; runtime behavior showed severe slowdown at `ub512` | Close as aborted/out-of-lane and enforce practical VRAM rule: do not run `ubatch > 256` on this Vulkan 130k big-prompt lane unless explicitly requested | docs/research/major-topology/D044_P002_VULKAN_BIG_PROMPT_UB512_ABORT.md, build_logs/agent-workload/d044-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b512-ub512-r1.server.log |
| 2026-05-27 | D043 | Vulkan 130k big-prompt lowtile3 gate | D041 no-reuse practical baseline `d041-vulkan130k-big-c152k-noreuse-mt16-b512-ub256-r1`: `0.1766 TPS`, prompt `628.88`, decode `21.46` | lowtile3 candidate on the same lane `d043-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b512-ub256-r1` (`GGML_VK_QK_LOW_TILE_SPLIT_K=3`): `0.1787 TPS`, prompt `636.09`, decode `21.53`, prompt `88706.65 ms`, decode `743.02 ms` | wall `+1.19%`, prompt `+1.15%`, decode `+0.33%` vs D041 | Keep as a small positive gate only; it does not close the practical target gap (`prompt 900`, `decode 30`). Continue Vulkan-only with larger Q3_K/FFN/body routes, not lowtile-only iteration | docs/research/major-topology/D043_P002_VULKAN_BIG_PROMPT_LOWTILE3_GATE.md, build_logs/agent-workload/d043-vulkan130k-big-c152k-lowtile3-noreuse-mt16-b512-ub256-r1.diagnostics.md, build_logs/agent-workload/d041-vulkan130k-big-c152k-noreuse-mt16-b512-ub256-r1.diagnostics.md |
| 2026-05-27 | D042 | Vulkan 130k big-prompt first4 host-KV gate | D041 no-reuse practical baseline `d041-vulkan130k-big-c152k-noreuse-mt16-b512-ub256-r1`: `0.1766 TPS`, prompt `628.88`, decode `21.46` | First4 direct host-KV candidate `d042-vulkan130k-big-c152k-first4-noreuse-mt16-b512-ub256-r1` (`LLAMA_VK_KV_HOST_LAYERS=4`, `LLAMA_VK_KV_HOST_POSITION=first`, `LLAMA_VK_KV_HOST_DIRECT=1`): `0.1768 TPS`, prompt `629.61`, decode `20.93`, `Vulkan0 KV 1728 MiB`, `Vulkan_Host_Direct 576 MiB`, splits `2` | wall tie `+0.11%`, prompt `+0.12%`, decode `-2.47%` | Reject first4 host-KV placement as a practical speed route. It does not move toward `prompt 900 / decode 30` and slightly regresses decode. Continue Vulkan-only work on true Q3_K/FFN/body scaling, not KV placement sweeps | docs/research/major-topology/D042_P002_VULKAN_BIG_PROMPT_FIRST4_GATE.md, build_logs/agent-workload/d042-vulkan130k-big-c152k-first4-noreuse-mt16-b512-ub256-r1.diagnostics.md, build_logs/agent-workload/d042-vulkan130k-big-c152k-first4-noreuse-mt16-b512-ub256-r1.server.log |
| 2026-05-27 | D041 | Vulkan 130k big-prompt no-reuse control | D040 practical Vulkan reuse lane `p002-vulkan130k-big-c152k-b512-ub256-r1`: `0.1758 TPS`, prompt `626.06`, decode `21.60`, prompt `90127.14 ms`, decode `740.84 ms`, `56425` prompt tokens | Same lane with no-reuse and prompt-cache/checkpoint disabled: `d041-vulkan130k-big-c152k-noreuse-mt16-b512-ub256-r1` `0.1766 TPS`, prompt `628.88`, decode `21.46`; decode sanity `max_tokens=64` `d041-vulkan130k-big-c152k-noreuse-mt64-b512-ub256-r1`: prompt `631.73`, decode `20.09` | no-reuse vs D040 (max=16) is effectively flat: wall `+0.46%`, prompt `+0.45%`, decode `-0.65%`; checkpoint removal does not recover target gap | Reject reuse/checkpoint overhead as the primary practical-lane limiter. Keep Vulkan-only focus and move next route to true long-prompt Q3_K/FFN/body scaling; practical targets `prompt 900` and `decode 30` remain unmet (`~629` / `~21`) | docs/research/major-topology/D041_P002_VULKAN_BIG_PROMPT_NOREUSE_CONTROL.md, build_logs/agent-workload/d041-vulkan130k-big-c152k-noreuse-mt16-b512-ub256-r1.diagnostics.md, build_logs/agent-workload/d041-vulkan130k-big-c152k-noreuse-mt64-b512-ub256-r1.diagnostics.md, build_logs/agent-workload/p002-vulkan130k-big-c152k-b512-ub256-r1.diagnostics.md |
| 2026-05-27 | D040 | P002 130k big-prompt backend delta | Practical Vulkan lane `p002-vulkan130k-big-c152k-b512-ub256-r1`: `0.1758 TPS`, prompt `626.06 tok/s`, decode `21.60 tok/s`, prompt `90127.14 ms`, decode `740.84 ms`, `56425` prompt tokens | Same-lane ROCm run `p002-rocm130k-big-c152k-b512-ub128-r1`: `0.1023 TPS`, prompt `363.81 tok/s`, decode `13.82 tok/s`, prompt `155096.18 ms`, decode `1157.78 ms`, `56425` prompt tokens | Vulkan vs ROCm on the same practical big-prompt lane: wall `+71.85%`, prompt `+72.08%`, decode `+56.30%` | Keep this as the practical backend checkpoint and continue next speed hypothesis on Vulkan prompt-side Q3_K/FFN/body work. Do not treat this as a ROCm route reopen; ROCm remains behind on this lane from measured evidence | docs/research/major-topology/D040_P002_130K_BIG_PROMPT_BACKEND_DELTA.md, build_logs/agent-workload/p002-vulkan130k-big-c152k-b512-ub256-r1.diagnostics.md, build_logs/agent-workload/p002-rocm130k-big-c152k-b512-ub128-r1.diagnostics.md |
| 2026-05-27 | D039 | BFCL q3 tool-call pilot | Explicit `chat_template_kwargs.enable_thinking=true` on a 25-case BFCL-lite public subset is a quality baseline, not TPS: `d039-bfcl-lite-thinktrue25-r1` produced `16/25`, with failures mostly `wrong_call_count` from no tool calls at `max_tokens=384`; category pass rates were `simple_python 5/5`, `multiple 3/5`, `parallel 1/5`, `parallel_multiple 2/5`, `irrelevance 5/5` | Default D038 guard on the same active Vulkan 130k q4/q4 lane: smoke `d039-bfcl-lite-default-r1` produced `8/8`, expanded `d039-bfcl-lite-default25-r1` produced `24/25`; category pass rates were `simple_python 5/5`, `multiple 5/5`, `parallel 4/5`, `parallel_multiple 5/5`, `irrelevance 5/5` | quality delta `+32 pp` on the 25-case pilot; TPS is not the target metric and this is not an official BFCL leaderboard score | Keep the D038 default-on guard. It transfers to BFCL-style public single-turn tool data, but D039 leaves one open failure class: repeated parallel-call undercoverage (`parallel_1` emitted only the `d_time=4` call and missed `d_time=10`). Next code work should target retry/repair after no-tool-call length failures and repeated parallel undercoverage while preserving explicit thinking control | docs/research/major-topology/D039_P002_BFCL_Q3_TOOL_CALL_PILOT.md, scripts/research/bfcl_lite_pilot.py, build_logs/agent-workload/d039-bfcl-lite-default25-r1.bfcl_lite.summary.md, build_logs/agent-workload/d039-bfcl-lite-thinktrue25-r1.bfcl_lite.summary.md, build_logs/agent-workload/BFCL_LITE_RECENT.md |
| 2026-05-27 | D038 | Q4 tool-call thinking guard | D038 q4/q4 tool-call baseline on the active Vulkan 130k lane is a quality baseline, not TPS: `d038-toolcall-q4-baseline-r1/r2` both produced `2/4` pass rate, `0.8958` mean score, `0` invalid JSON args, and `0` unexpected tools; smoke `d038-toolcall-smoke-seed42-r1/r2` produced `0/2`, `0.3833` mean score, with the model reasoning about tool calls but emitting no `tool_calls` | Server-side guard on the same q4/q4 lane, now default-on and disableable with `LLAMA_SERVER_TOOL_CALL_THINKING_GUARD=0`: `d038-toolcall-q4-thinkguard-r2` produced `4/4` pass rate, `1.0000` mean score, `0` invalid JSON args, and `0` unexpected tools; smoke `d038-toolcall-smoke-thinkguard-m384-r2` produced `2/2`, `1.0000` mean score; no-env post-promotion smoke `d038-toolcall-smoke-default-m384-r1` also produced `2/2`, `1.0000` mean score | quality delta `+50 pp` full pass rate and `+100 pp` smoke pass rate; TPS is not the target metric | Promote the guard as default q4/q3 tool-call reliability compensation. It only changes tool-call chat-template rendering and respects explicit request `enable_thinking`; do not globally disable thinking or call this a speed improvement. Keep env rollback for compatibility A/B, and next test public-style agent benchmarks plus a smarter fallback that retries after no-tool-call/length failures | docs/research/major-topology/D038_P002_Q4_TOOL_CALL_THINKING_GUARD.md, docs/research/TOOL_CALL_WORKLOAD_BENCH.md, build_logs/agent-workload/d038-toolcall-q4-thinkguard-r2.toolcalls.summary.md, build_logs/agent-workload/d038-toolcall-smoke-thinkguard-m384-r2.toolcalls.summary.md, build_logs/agent-workload/d038-toolcall-smoke-default-m384-r1.toolcalls.summary.md |
| 2026-05-27 | D037 | Vulkan q8 KV stability gate | Guarded q4/q4 default remains D036 `d036-vulkan130k-default-directkv-last3-b512-ub256-r3`: `1.9410 TPS`, prompt `1049.28`, decode `40.2033`, `Vulkan_Host_Direct KV 432.00 MiB`, graph splits `2`; postpatch q4 smoke `d037-vulkan130k-q4default-postpatch-smoke-b512-ub256-r1`: `1.9480 TPS`, prompt `1054.28`, decode `40.15` | q8/q8 no-host fails fit (`16164 MiB` projected vs `15221 MiB`, need `1967 MiB` reduction). q8/q8 last8 direct host-KV fits but is slow: `d037-vulkan130k-q8kv-directkv-last8-b512-ub256-r1` `0.3630 TPS`, prompt `187.94`, decode `34.36`, graph splits `2`; opt-in auto selector `LLAMA_VK_KV_HOST_AUTO_Q8=1` chooses last `8/16` direct host-KV. Mixed q4/q8 and q8/q4 fit narrowly but time out with `34` graph splits and `Vulkan_Host TG 208.79 MiB`; no-FA fails because quantized V cache requires Flash Attention | q8/q8 direct last8 is `-81.30%` wall vs D036 and prompt collapses by about `-82%`; mixed K/V has no usable TPS because fallback splits the graph | Keep q4/q4 D036 as the default speed/stability profile. Keep q8/q8 only as explicit stability/offline opt-in via `LLAMA_VK_KV_HOST_AUTO_Q8=1` with last `8/16` direct host-KV layers. Reject mixed q4/q8 and q8/q4 on this Vulkan/RDNA lane until mixed-KV FA support exists for the active device; keep the new mixed-KV warning so users see the fallback reason | docs/research/major-topology/D037_P002_VULKAN_Q8_KV_STABILITY_GATE.md, build_logs/agent-workload/d037-vulkan130k-q8kv-directkv-last8-b512-ub256-r1.diagnostics.md, build_logs/agent-workload/d037-vulkan130k-q8kv-autoq8-last8-smoke-b512-ub256-r1.server.log, build_logs/agent-workload/d037-vulkan130k-kq4-vq8-mixedwarn-postpatch2-b512-ub256-r1.server.log |
| 2026-05-27 | D036 | Vulkan direct host-KV decode recovery | D035 default guard `vscode-vulkan130k-defaultguard-b512-ub256-r2`: `1.8736 TPS`, prompt `1014.61`, decode `37.59`, ordinary `Vulkan_Host KV 576.00 MiB`, graph splits `10`; accepted speed comparator remains D012 r3 `2.0013 TPS`, prompt `1053.1067`, decode `42.7233` | Default direct host-KV last3 `d036-vulkan130k-default-directkv-last3-b512-ub256-r3`: `1.9410 TPS`, prompt `1049.28`, decode `40.2033`, min decode `40.14`, `Vulkan0 KV 1872.00 MiB` plus `Vulkan_Host_Direct KV 432.00 MiB`, graph splits `2`; last2 negative control returned to slow pocket (`0.3510 TPS`, prompt `181.35`) | `+3.60%` wall vs D035 and decode restored above `40 tok/s`; still `-3.01%` wall vs accepted D012 r3 | Keep as default-stability/decode recovery: auto Qwen35-like 130k Vulkan guard now uses last `3/16` direct pinned host-KV layers. Do not call this a new speed baseline; D012 remains comparator and next speed route still needs true Q3_K compute-body/compressed-dot work | docs/research/major-topology/D036_P002_VULKAN_DIRECT_HOST_KV_DECODE_RECOVERY.md, build_logs/agent-workload/d036-vulkan130k-default-directkv-last3-b512-ub256-r3.diagnostics.md, build_logs/agent-workload/d036-vulkan130k-directkv-last2-b512-ub256-r1.diagnostics.md |
| 2026-05-27 | D035 | Vulkan D012 default guard hardening | Fresh same-lane slow-pocket control `p002-resume-d012-control-r1`: `0.3582 TPS`, prompt `185.11`, decode `41.37`, full `Vulkan0 KV 2304.00 MiB`, graph splits `2`; accepted speed comparator remains D012 r3 `2.0013 TPS`, prompt `1053.1067`, decode `42.7233` | Guarded defaults plus narrow host-KV recovery `vscode-vulkan130k-defaultguard-b512-ub256-r2`: `1.8736 TPS`, prompt `1014.61`, decode `37.59`, `Vulkan0 KV 1728.00 MiB` plus `Vulkan_Host KV 576.00 MiB`, graph splits `10`; ub512 lowtile2 probe reached `1.9045 TPS`, prompt `1078.00`, decode `20.94` | recovery `+423%` vs fresh slow pocket; still `-6.38%` vs accepted D012 r3 and decode below D012 | Keep guarded source defaults for AMD `bn256`, Q3_K quad dequant, Q3 low-tile split-K, and the narrow Qwen35-like Vulkan host-KV residency guard. Treat this as default-stability hardening, not a new speed baseline; run confirm3 before final promotion wording and do not use the `0.3582 TPS` pocket as a speed baseline | docs/research/major-topology/D035_P002_VULKAN_D012_DEFAULT_GUARD_HARDENING.md, build_logs/agent-workload/vscode-vulkan130k-defaultguard-b512-ub256-r2.diagnostics.md, build_logs/agent-workload/p002-resume-d012-control-r1.diagnostics.md |
| 2026-05-27 | D034 | Vulkan 130k residency recheck and KV-host recovery probes | Accepted D012 Vulkan baseline remains `2.0013 TPS`, prompt `1053.1067`, decode `42.7233`; fresh same-lane controls in this session fell into a `0.36-0.39 TPS` full-server slow pocket while direct `llama-bench pp4096` stayed fast (`1066.39 tok/s`) and `ctx=65536` full server stayed fast (`1.9212 TPS`) | Best diagnostic recovery `d034-vulkan-130k-kvhost14-fulltile-lowtile2-ub512-r1`: `1.9826 TPS`, prompt `1078.72`, decode `36.98`; full KV/V-host variants reached `1.7369-1.9312 TPS`; full-tile Q3 store point improved direct pp4096 `1066.39 -> 1085.72 tok/s` but full 130k device run stayed `~0.39 TPS` | no accepted gain vs D012; best recovery still below baseline and target | Close D034 as residency diagnostic and revert code prototypes. Do not compare future candidates against the `0.37 TPS` slow-pocket controls. Backend-host KV proves a VRAM threshold but pays decode back; full-tile Q3 store is a micro-route below the D028/D030 gate. Next work still needs a true Q3_K compute body/compressed-dot route or a lifetime design that preserves decode while recovering residency | docs/research/major-topology/D034_P002_VULKAN_130K_RESIDENCY_RECHECK.md, build_logs/agent-workload/d034-vulkan-130k-kvhost14-fulltile-lowtile2-ub512-r1.diagnostics.md, build_logs/agent-workload/d034-vulkan-130k-q3-fulltile-store-r1.diagnostics.md, build_logs/agent-workload/d034-vulkan-64k-fulltile-store-r1.diagnostics.md |
| 2026-05-27 | D033 | Vulkan 130k q3-octa prebuild gate | D032 requires true Q3_K body/compressed-dot work near `1.18-1.20x` local before FA stack can carry. Existing gate target: required hotspot local `1.2081x` | Candidate q3-octa/`LOAD_VEC_A=8` successor estimate `+20.00%`, projected total `1.1360x`; prebuild matched E087 corrected Q3_K `LOAD_VEC_A=8`, measured `-1.50%` (`947.44` vs E086 `961.82`) | prebuild gate rejects before shader build | Reject q3-octa/`LOAD_VEC_A=8` as D033 route. It is too close to the measured negative E087 family and does not clear the target-closing gate; do not spend shader build/server A/B time unless a new topology changes more than per-invocation dequant/load width | docs/research/major-topology/D033_P002_VULKAN_Q3_OCTA_PREBUILD_GATE.md, build_logs/agent-workload/d033-vulkan-q3-octa-prebuild-gate.md |
| 2026-05-27 | D032 | Vulkan 130k Q3+FA 2.4 stack gate | D012 Vulkan baseline `2.0013 TPS`; D030 all-Q3 point `5691.67 ms`; D010 full-trace FA point `693.77 ms`; D030 required savings `1174.57 ms` | FA `1.5x` saves only `231.26 ms`, leaving `943.31 ms` Q3 savings (`1.1987x` local); FA `2.0x` still leaves `827.68 ms` Q3 savings (`1.1702x` local) | design gate keeps Q3 first and rejects FA-only pivot | Do not pivot to FA-only work for Vulkan `2.4 TPS`. A target-closing stack likely needs a true Q3_K body/compressed-dot route near `1.18-1.20x` local plus a substantial FA win; smaller Q3 work leaves too much for FA to carry | docs/research/major-topology/D032_P002_VULKAN_Q3_FA_STACK_2P4_GATE.md, scripts/research/vulkan_q3_fa_stack_2p4_gate.py, build_logs/agent-workload/d032-vulkan-q3-fa-stack-2p4-gate.md |
| 2026-05-27 | D031 | Vulkan 130k Q3S layout-body 2.4 gate | D012 Vulkan baseline `2.0013 TPS`; D030 all-Q3 point `5691.67 ms`, target `4517.10 ms`, required savings `1174.57 ms` | Compact Q3S/signed-nibble plus predecoded-scale family: S001 static ops `1491 -> 1375` (`7.78%`), optimistic all-Q3 upper-bound `442.87 ms`; runtime signed-nibble hot5 lost (`1.5186` vs `1.5798 TPS`); D026 residency `+2.980 GiB` all-Q3 raw / `+4.206 GiB` aligned | design gate rejects compact layout-body route before code | Reject compact Q3S/signed-nibble plus predecoded-scale layout-body work as the next Vulkan `2.4 TPS` route. It cannot explain the needed all-Q3 point savings, existing runtime evidence is negative, and residency cost is too high for the 16 GB 130k lane. D032 must be a true Q3_K compute body or compressed-dot route that reduces matrix work itself | docs/research/major-topology/D031_P002_VULKAN_Q3S_LAYOUT_BODY_2P4_GATE.md, scripts/research/vulkan_q3s_layout_body_2p4_gate.py, build_logs/agent-workload/d031-vulkan-q3s-layout-body-2p4-gate.md |
| 2026-05-27 | D030 | Vulkan 130k all-Q3 2.4 gate | D012 Vulkan baseline `2.0013 TPS`; D028 target requires `1.2600x` local speedup on all-Q3 or `1.2722x` on the D012 selected-Q3 point. D009/D012 all-Q3 point is `5691.67 ms`; target point time is `4517.10 ms`, so required savings are `1174.57 ms` | Nearby candidates: q3quad/tile stack already saved `184.81 ms` and is in D012; scale-only helpers E088/E080/E101 were negative; signed-nibble hot5 runtime lost (`1.5186` vs `1.5798 TPS`); Q8_1/int-dot E099 was strongly negative; expanded layouts exceed residency budget | design gate rejects nearby all-Q3 old families before code | Reject extending old q3quad/tile, scale-only metadata/helper reuse, signed-nibble-only storage, Q8_1/int-dot, broad fp16/int8 expanded layouts, and neighboring tile tweaks as first routes to Vulkan `2.4 TPS`. D031 must be a new Q3_K compute body or layout-body pair that removes actual matmul/dequant work and includes residency/resource gates | docs/research/major-topology/D030_P002_VULKAN_ALLQ3_2P4_GATE.md, scripts/research/vulkan_allq3_2p4_gate.py, build_logs/agent-workload/d030-vulkan-allq3-2p4-gate.md |
| 2026-05-27 | D029 | Vulkan 130k whole-FFN 2.4 gate | D012 Vulkan baseline `2.0013 TPS`; D028 target requires `1.3872x` local speedup on dense FFN. D009/D012 point totals: gate/up `2759.96 ms`, down `1417.34 ms`, dense FFN `4177.30 ms`; dense FFN target point time `3011.38 ms`, so required savings are `1165.92 ms` | Activation-only whole-FFN fusion saves at most `2.09 GiB` GLU hidden write/read traffic across the active prefill graph; naive full streaming has either `222214.1 ms` gate/up recompute lower bound (`0.0188x` local) or `83.67 GiB` partial output R/W | design gate rejects obvious whole-FFN variants before code | Reject activation-only whole-FFN fusion and naive streaming as first Vulkan `2.4 TPS` routes. D007 proves the non-adjacent graph surface exists, but merely avoiding hidden materialization is too small, while streaming is blocked by recompute or partial-output traffic. Reopen whole-FFN only if it reduces Q3_K matmul work itself or becomes part of a broader all-Q3 dataflow | docs/research/major-topology/D029_P002_VULKAN_WHOLE_FFN_2P4_GATE.md, scripts/research/vulkan_ffn_wholeblock_2p4_gate.py, build_logs/agent-workload/d029-vulkan-whole-ffn-2p4-gate.md |
| 2026-05-27 | D028 | Vulkan 130k 2.4 TPS target gate | D012 Vulkan opt-in stack `d012-vulkan-130k-glu-fast-q3quad-bn256-lowtile3-confirm3`: `2.0013 TPS`, prompt `1053.1067`, decode `42.7233`, `7970` prompt tokens | New target `2.4 TPS` on the same lane requires `1.1992x` wall speedup; if decode/overhead stay flat, prompt eval must reach about `1277.25 tok/s` (`1.2128x`) | target gate only; no source speed claim | Reopen Vulkan major-topology speed work with D012 as the baseline. Gate/up-only needs `1.908x` local and down-only `3.077x`, so the next candidate must touch whole dense FFN (`1.387x` local) or all-Q3 (`1.260x` local). ROCm remains paused after D013-D027 unless a stronger compressed-GEMM/FFN dataflow proof appears | docs/research/major-topology/D028_P002_VULKAN_2P4_TARGET_GATE.md, scripts/research/vulkan_2p4_target_gate.py, build_logs/agent-workload/d028-vulkan-130k-2p4-target-gate.md |
| 2026-05-27 | D027 | ROCm 130k compact signed-nibble Q3_K layout scout | Raw padded Q3_K unpack/shared-tile point: `262144` blocks `0.1975 ms` global unpack, `0.0793 ms` shared; `1048576` blocks `0.8297 ms` global unpack, `0.3382 ms` shared | Compact `160 B/block` signed-nibble + int8 scales layout: `262144` blocks `0.2111 ms` global unpack (`0.9353x`), `0.0901 ms` shared (`0.8810x`); `1048576` blocks `0.9408 ms` global unpack (`0.8819x`), `0.4868 ms` shared (`0.6947x`) | local point loses; correctness clean (`qs_mismatches=0`, `df_mismatches=0`, `max_abs=0`) | Reject compact signed-nibble persistent Q3_K layout when used only to simplify unpack. D026 already showed aligned compact layout costs `+2.99 GiB` FFN-only / `+4.21 GiB` all-Q3 residency, and D027 shows it is slower than raw padded Q3_K in both global and shared-tile unpack. Future layout work must change the compute body, not just hmask/scale unpack | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, scripts/research/rocm_q3k_compact_layout_scout.cpp, build_logs/agent-workload/d027-rocm-q3k-compact-layout-scout-r1.txt, build_logs/agent-workload/d027-rocm-q3k-compact-layout-scout-large-r1.txt |
| 2026-05-27 | D026 | ROCm 130k persistent Q3_K layout memory gate | Actual Q3_K footprint from `Qwen3.6-27B-Q3_K_S`: FFN Q3_K `6.848 GiB` GGUF / `6.973 GiB` runtime padded; all Q3_K `9.640 GiB` GGUF / `9.815 GiB` runtime padded | Persistent layout expansion vs runtime padded: compact signed-nibble raw `+2.117 GiB` FFN-only / `+2.980 GiB` all-Q3; compact aligned `+2.988 GiB` / `+4.206 GiB`; MMA-ready int8+fp16 `+10.957 GiB` / `+15.423 GiB` | no implementation; residency gate rejects expanded layout | Reject persistent MMA-ready expanded Q3_K layout for the 130k ROCm route: even FFN-only int8+fp16 expansion adds about `11 GiB` on an already spill-sensitive 16 GB lane. Compact signed-nibble layouts remain only a guarded point-kernel idea because they still keep nibble unpack work and must prove enough speedup to offset `2.1-4.2 GiB` extra residency | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, scripts/research/rocm_q3_layout_memory_gate.py, build_logs/agent-workload/d026-rocm-q3-layout-memory-gate.md |
| 2026-05-27 | D025 | ROCm 130k full-FFN streaming design gate | Analytical point model from D024/D023: materialized paired gate/up+SwiGLU plus down reference `3.6452 + 1.4914 = 5.1366 ms` | Naive full streaming without hidden materialization and `64` down-row tiles has a recompute lower bound `293.1074 ms` (`0.0175x`); hidden-tile partial output accumulation at hidden tile `128` adds `680.0 MiB` output read/write traffic per layer | no implementation; design gate fails before code | Reject naive whole-FFN streaming as the next ROCm route. Without a new cross-down-row hidden sharing mechanism it either recomputes gate/up for every down-row tile or writes partial outputs many times; both lose before Q3_K work is counted. Future FFN work must solve hidden sharing first or move to a different compressed-GEMM/layout proof | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, scripts/research/rocm_ffn_streaming_gate.py, build_logs/agent-workload/d025-rocm-ffn-streaming-gate.md |
| 2026-05-27 | D024 | ROCm 130k FFN pair+SwiGLU WMMA scout | Paired local point baselines: two `Q3_K -> f16 -> rocBLAS` GEMMs followed by SwiGLU. `17408x128x5120` `3.6452 ms`; `5120x128x17408` `3.0370 ms`; small `128x128x512` correctness baseline `0.0546 ms` | Pair64 shared-B WMMA gate/up+SwiGLU body: `6.8151 ms` (`0.5349x`) on `17408x128x5120`, `8.2056 ms` (`0.3701x`) on `5120x128x17408`; small correctness passed with `max_abs=0`, `rmse=0` | no speed promotion; loses by `1.9x-2.7x` against even the paired rocBLAS+SwiGLU point baseline | Reject pair-only FFN gate/up+SwiGLU shared-B WMMA as a runtime route. It broadens beyond isolated GLU but the double Q3_K unpack and two accumulator streams outweigh saved B traffic. Future FFN work needs a stronger down-projection streaming design or a different compressed-GEMM/layout proof before runtime integration | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, scripts/research/rocm_ffn_pairglu_scout.cpp, build_logs/agent-workload/d024-rocm-ffn-pairglu-small-r1.csv, build_logs/agent-workload/d024-rocm-ffn-pairglu-p002-17408x128x5120.csv, build_logs/agent-workload/d024-rocm-ffn-pairglu-p002-5120x128x17408.csv |
| 2026-05-27 | D023 | ROCm 130k streaming dequant+rocBLAS chunk sweep | In-process full `Q3_K -> f16 -> rocBLAS` point baselines: `17408x128x5120` `1.6031 ms`, `5120x128x17408` `1.4914 ms` in the best-chunk comparison runs | Best streaming pipeline chunk `8192`: `1.7697 ms` (`0.9058x`) on `17408x128x5120`, `1.5974 ms` (`0.9336x`) on `5120x128x17408` | no speed promotion; larger chunks approach but do not beat local baseline | Reject streaming dequant+rocBLAS chunk sizing as a P002 route. It is still slower than the local full-dequant point baseline and prior runtime cublas/dequant staging showed synchronization/lifetime risk. Do not build another runtime wrapper unless a new point proof first exceeds local baseline by a meaningful margin | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, scripts/research/rocm_q3flashmatmul_scout.cpp, build_logs/agent-workload/d023-rocm-q3-pipeline-chunk8192-17408x128x5120.csv, build_logs/agent-workload/d023-rocm-q3-pipeline-chunk8192-5120x128x17408.csv |
| 2026-05-27 | D022 | ROCm 130k upstream-stock control | Current fork ROCm P002 baseline `p002-rocm-ub128-current-confirm3`: `1.5200 TPS`, prompt `801.71`, decode `29.07` | Imported upstream-stock binary `build-rocm-upstream-stock/bin/llama-server.exe`: `0.5720 TPS`, prompt `294.40`, decode `21.96` | `-62.37%` wall vs current fork baseline | Reject upstream-stock rollback as a speed route. The current fork is much faster on the same P002 lane, so the ROCm gap to 2 TPS is not explained by a local regression against the old stock import. Continue with local ROCm topology/dataflow work unless a newer upstream commit is explicitly being synced and rebenchmarked | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, build_logs/agent-workload/d022-rocm130k-upstream-stock-r1.diagnostics.md |
| 2026-05-27 | D021 | ROCm 130k multi-row WMMA Q3Flash scout | In-process `Q3_K -> f16 -> rocBLAS` point baselines: `17408x128x5120` `1.5909 ms`, `5120x128x17408` `1.4678 ms`; ROCm P002 lane baseline remains `1.5200 TPS` | P4 `64x64x128` multi-row WMMA: `3.0377 ms` (`0.5237x`) on `17408x128x5120`, `3.5702 ms` (`0.4111x`) on `5120x128x17408`; secondary `10240`/`6144` shapes stayed at `0.4982x` / `0.4112x`; small correctness passed with `max_abs=0`, `rmse=0` | no speed promotion; P4 improves P3 gate/up (`0.4215x -> 0.5237x`) but remains far below local rocBLAS and does not improve down/reverse or secondary forms | Reject per-block Q3Flash/WMMA B-reuse as a runtime route. The matrix-core dataflow is better than P3 on one hot shape but still about `1.9x` slower than the point baseline and cannot approach the corrected D002 local gate. Keep as diagnostic evidence only; next ROCm route needs a stronger compressed-GEMM topology or broader FFN-level scheduling | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, scripts/research/rocm_q3flashmatmul_scout.cpp, build_logs/agent-workload/d021-rocm-q3flash-p4-small-r1.csv, build_logs/agent-workload/d021-rocm-q3flash-p4-p002-17408x128x5120.csv, build_logs/agent-workload/d021-rocm-q3flash-p4-p002-5120x128x17408.csv, build_logs/agent-workload/d021-rocm-q3flash-p4-p002-10240x128x5120.csv, build_logs/agent-workload/d021-rocm-q3flash-p4-p002-6144x128x5120.csv |
| 2026-05-27 | D020 | ROCm 130k compute-vbuffer single-chunk control | ROCm P002 baseline `p002-rocm-ub128-current-confirm3`: `1.5200 TPS`, prompt `801.71`, decode `29.07` | `GGML_ROCM_COMPUTE_VBUFFER_SINGLE_CHUNK=1` on the same lane: `1.5067 TPS`, prompt `798.48`, decode `28.78` | `-0.87%` wall vs baseline; prompt/decode both slightly lower | Reject single-chunk compute vbuffer mode as a speed route for the active 130k lane. Keep only as an allocator/layout causality control; it does not explain the gap to 2 TPS and does not change the need for FFN/Q3_K dataflow or matrix-core-preserving compressed GEMM work | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, build_logs/agent-workload/d020-rocm130k-vbuffer-singlechunk-r1.diagnostics.md |
| 2026-05-27 | D019 | ROCm 130k wider-N direct Q3Flash scout | In-process `Q3_K -> f16 -> rocBLAS` point baselines: `17408x128x5120` `1.5857 ms`, `5120x128x17408` `1.4849 ms`; ROCm P002 lane baseline remains `1.5200 TPS` | Scalar direct Q3Flash wide32: `5.8322 ms` (`0.2719x`) on `17408x128x5120`, `5.9205 ms` (`0.2508x`) on `5120x128x17408`; wide64 was slower; small correctness passed with `max_abs=0` | no speed promotion; direct scalar route remains about `4x` slower than local rocBLAS reference | Reject wider-N scalar direct Q3Flash tiling as a runtime route. It improves over P0 but remains far below the local baseline and cannot approach the corrected `~2.04x` local gate for the measured `~0.47` Q3_K share. Keep only as diagnostic scout code; next ROCm route must preserve matrix-core occupancy or broaden to FFN-level dataflow | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, scripts/research/rocm_q3flashmatmul_scout.cpp, build_logs/agent-workload/d019-rocm-q3flash-wide-small-r1.csv, build_logs/agent-workload/d019-rocm-q3flash-wide-p002-17408x128x5120.csv, build_logs/agent-workload/d019-rocm-q3flash-wide-p002-5120x128x17408.csv |
| 2026-05-26 | D014-D018 | ROCm 130k MMQ/GLU micro-route rejection fence | ROCm P002 current corridor remains `~1.52 TPS`, prompt `~796-802 tok/s` on `ctx=131072,b512/ub128,q4_0/q4_0,spec=none,no-reuse,no-prime` | D014 GLU contiguous full `1.5059 TPS`, prompt `795.62`; D015 dense Q3_K staging prompt `684.45`; D016 padded b4 loads prompt `760.23`; D017 Q3Flash active-shape scout mixed (`1.0654x` on `17408x128x5120`, `0.9101x` on `5120x128x17408`); D018 dual-Y prompt `735.68` | no speed promotion; all below 2 TPS route gate | Reject/revert GLU-only fast path, dense Q3_K staging, padded b4 loads, Q3Flash active-shape runtime promotion, and dual-Y MMQ dataflow. Existing CUDA/HIP `gate+up+GLU` fusion is vector-only (`ncols=1`) and does not apply to the active MMQ `ncols=128` prefill lane. Next ROCm route must change larger FFN/Q3_K dataflow or prove a new compressed-GEMM topology first | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, build_logs/agent-workload/d014-rocm130k-glu-contig-full-r1.diagnostics.md, build_logs/agent-workload/d015-rocm130k-dense-q3k-staging-max1-r1.diagnostics.md, build_logs/agent-workload/d017-rocm-q3flash-p002-17408x128x5120.csv, build_logs/agent-workload/d018-rocm130k-q3k-dualy-max1-r1.diagnostics.md |
| 2026-05-26 | D002/D013 | ROCm 130k Q3_K padded fix + negative route gates | ROCm P002 baseline `p002-rocm-ub128-current-confirm3`: `1.5200 TPS`, prompt `801.71`, decode `29.07`; fresh control `d013-rocm130k-current-control-r1`: `1.5144 TPS`, prompt `800.56` | Padded partial-slice fix preserved `ub128` near baseline (`1.5074 TPS`) and made `ub256` runnable but slow (`1.4138 TPS`, prompt `744.40`). Other gates: Q3_K cublas/dequant threshold prompt `429.99`, ROCm `--no-mmap` `1.5028 TPS`, src1 quant pure sync `793.596 ms`, y32/w2 prompt `662.48` | no speed promotion; correctness-only plus rejected probes | Keep Q3_K padded partial-slice correctness fix and default-off `GGML_TRACE_MMQ_SRC1_QUANT_TIMING`. Reject `ub256`, forced cublas/dequant, ROCm `--no-mmap`, activation quant reuse as primary route, and y32/w2 geometry. Next ROCm route must change Q3_K body/dataflow or touch a larger share | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, build_logs/agent-workload/d013-rocm130k-ub256-paddedfix-full-r1.diagnostics.md, build_logs/agent-workload/d013-rocm130k-q3k-cublas-threshold0-max1-r1.diagnostics.md, build_logs/agent-workload/d013-rocm130k-q3k-src1quant-presync-r1.server.log |
| 2026-05-26 | D012 | Vulkan 130k q3quad + GLU 2 TPS stack | D005 default split-K anchor `d005-vulkan-default-splitk-confirm3`: `1.7898 TPS`, prompt `934.81`, decode `43.59` | Confirmed stack `d012-vulkan-130k-glu-fast-q3quad-bn256-lowtile3-confirm3`: `2.0013 TPS`, prompt `1053.1067`, decode `42.7233`; required env `GGML_VK_ALLOW_GRAPHICS_QUEUE=1`, `GGML_VK_AMD_LARGE_MATMUL_VARIANT=bn256`, `GGML_VK_QK_LOW_TILE_SPLIT_K=3`, `GGML_VK_Q3K_QUAD_DEQUANT=1`, plus `--no-mmap` | `+11.82%` wall vs D005; prompt `+12.65%`; clears 2 TPS on r3 | Keep GLU contiguous split fast path as default. Keep `bn256`, lowtile3, and q3quad as measured opt-in stack pending correctness/resource promotion hardening. Reject m10240 q3quad, vector-return q3quad, lowtile2/4, downsplit6, MMVQ disable, and no-graphics variants | docs/research/major-topology/D012_P002_VULKAN_Q3QUAD_GLU_2TPS_STACK.md, build_logs/agent-workload/d012-vulkan-130k-glu-fast-q3quad-bn256-lowtile3-confirm3.diagnostics.md, build_logs/agent-workload/d009-vulkan-130k-q3quad-pipeline-bn256-lowtile3-route-ceiling.md |
| 2026-05-26 | D007 | Vulkan 130k FFN block route gate | Kept speed baseline remains D005 `1.7898 TPS`; D007 is max-token-1 trace-only | Strict adjacent matcher: `64` Q3_K gate/up+GLU candidates, `63` prefill candidates, `16` strict whole-block prefill matches, `47` next-op `VIEW` rejects. Simple `VIEW` matcher recovered `0`; non-adjacent dependency scan recovered `64/64` Q3_K blocks with `gap=3` for 17 and `gap=4` for 47 | no TPS claim | Keep default-off trace extension. Do not implement strict adjacent whole-FFN shader; next source gate is non-adjacent whole-FFN ceiling/design plus correctness scout | docs/research/major-topology/D007_P002_VULKAN_FFN_BLOCK_ROUTE_GATE.md, build_logs/agent-workload/d007-vulkan-130k-ffn-scanblock-trace-r1.server.log |
| 2026-05-26 | D006 | Vulkan 130k output/residency placement | Kept speed baseline remains D005 `d005-vulkan-default-splitk-confirm3`: `1.7898 TPS`, prompt `934.81`, decode `43.59`; fresh full-output check after power-limit correction cliffed at `0.3252 TPS`, prompt `163.67`, decode `41.65` | `LLAMA_NO_OUTPUT_OFFLOAD` `d006-vulkan-130k-no-output-ub512-powerplus-r1`: `1.7551 TPS`, prompt `955.88`, decode `22.13`; `LLAMA_OUTPUT_HOST_GPU_DEV` `d006-vulkan-130k-output-host-gpudev-ub512-r1`: `1.7769 TPS`, prompt `968.32`, decode `22.28` | no promotion; prompt recovered but decode roughly halved and no 2 TPS result | Reject output placement as launch/default speed route. Keep only as default-off diagnostic if retained; next Vulkan work must be a major-topology source design with residency model, not ubatch/output sweeps | docs/research/major-topology/D006_P002_VULKAN_RESIDENCY_OUTPUT_PLACEMENT.md, build_logs/agent-workload/d006-vulkan-130k-d005-default-powerplus-r1.diagnostics.md, build_logs/agent-workload/d006-vulkan-130k-output-host-gpudev-ub512-r1.diagnostics.md |
| 2026-05-26 | D005 | Vulkan 130k Q3_K FFN-down split-K default | Paired r3 control `d005-vulkan-control-confirm3`: `1.6679 TPS`, prompt `867.95`, decode `43.30`; previous current check `p002-vulkan-ub256-current-r1`: `1.6654 TPS` | `d005-vulkan-default-splitk-confirm3`: `1.7898 TPS`, prompt `934.81`, decode `43.59`; point split-K 3 moved dense FFN down `2188.84 -> 1626.31 ms`; split-K 4 was catastrophic | `+7.31%` wall vs paired control; prompt `+7.70%`; decode tied | Keep as default for Q3_K FFN-down `m=5120,k=17408,n>=128`. Rollback with `GGML_VK_Q3K_FFN_DOWN_SPLIT_K=0/1`; do not pursue higher split counts blindly | docs/research/major-topology/D005_P002_VULKAN_FFN_DOWN_SPLITK.md, build_logs/agent-workload/d005-vulkan-default-splitk-confirm3.diagnostics.md, build_logs/agent-workload/d005-vulkan-postsplit-route-ceiling.md |
| 2026-05-26 | D004 | Vulkan 130k FFN route ceiling correction | Current Vulkan anchor `p002-vulkan-ub256-current-r1`: `1.6654 TPS`, prompt `866.47`, decode `43.42`; target `2.0 TPS` requires `1.2009x` total speedup | Corrected `vulkan_route_ceiling.py` now matches dense FFN families for all `n`, not only historical `n=1024`. P002 route shares: dense FFN gate/up `34.91%`, down `24.61%`, gate/up+down `59.52%`, all Q3_K `80.50%`; gate/up-only dual-A model projects only `1.114x` wall | no TPS claim; analytical/design gate only | Reject gate/up-only FFN fusion as next standalone source prototype. Next Vulkan work must touch the broader dense-FFN route, Q3_K layout/repack, or enough of the all-Q3 path to plausibly reach `2 TPS` | docs/research/major-topology/D004_P002_VULKAN_FFN_ROUTE_CEILING.md, build_logs/agent-workload/d004-vulkan130k-route-ceiling-corrected.md, build_logs/agent-workload/d004-vulkan130k-ffn-gateup-route-model.md |
| 2026-05-26 | D002/S002D | ROCm 130k `ub256` raw-storage escape gate | ROCm P002 baseline remains `p002-rocm-ub128-current-confirm3`: `1.5200 TPS`, prompt `801.71`, decode `29.07`; S002C default padded `ub256` fails assert | `GGML_CUDA_Q3K_PADDED_STORAGE=0` + `GGML_CUDA_Q3K_PADDED_STORAGE_MMQ=0` avoided the assert but `d002-rocm-ub256-paddedoff-max1-r1` hit the 90 s hard timeout on a `max_tokens=1` request after only `6144 / 7970` prompt tokens | no speed result; raw fallback is far below active prompt corridor | Reject raw-storage `ub256` as a speed escape. Keep ROCm at `ub128`; reopen `ub256` only through padded-storage/view/copy correctness that preserves fast padded MMQ | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, build_logs/agent-workload/d002-rocm-ub256-paddedoff-max1-r1.server.log, build_logs/agent-workload/d002-rocm-ub256-paddedoff-max1-r1.diagnostics.md |
| 2026-05-26 | D002/S002C | ROCm 130k `ubatch=256` shape gate | ROCm P002 baseline remains `p002-rocm-ub128-current-confirm3`: `1.5200 TPS`, prompt `801.71`, decode `29.07` | `d004-rocm-ub256-current-r1` exited before readiness with `ggml-cuda.cu:1017 GGML_ASSERT(size % sizeof(block_q3_K) == 0)` in `ggml_cuda_q3k_padded_storage_nblocks_from_raw_slice` | no speed result; correctness/storage gate failed | Reject `ub256` as a current ROCm shape candidate. Keep `ub128`; revisit only through padded-storage/view/copy correctness work | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, build_logs/agent-workload/d004-rocm-ub256-current-r1.server.log |
| 2026-05-26 | D003 | Vulkan 130k `ub>=320` cliff recovery | Current Vulkan `ub256` check `p002-vulkan-ub256-current-r1`: `1.6654 TPS`, prompt `866.47`, decode `43.42`; prompt gate `d003-vulkan-ub256-gfxq-control-r1`: `869.70 tok/s` | Existing-route probes rejected: `GGML_VK_Q3K_NGT256_MEDIUM=1` `141.33 tok/s` on `ub384`; `GGML_VK_Q3K_SPLIT_N256=1` `204.42 tok/s` vs `211.55` `ub384` control. `GGML_VK_ENABLE_MEMORY_PRIORITY=1` recovered `ub320` prompt `174.21 -> 808.73 tok/s`, but full wall was `1.5562 TPS`; on `ub256` it tied at `1.6646 TPS` | `ub320+memory_priority` full wall `-6.56%` vs current `ub256`; `ub288+memory_priority` prompt `802.00`, `ub384+memory_priority` still cliff `199.99` | Reject as speed route. Keep memory priority as diagnostic/recovery evidence only; next 2 TPS work must change Q3_K/FFN/FA body/layout, not promote larger ubatch | docs/research/major-topology/D003_P002_VULKAN_UBATCH_CLIFF_GATE.md, build_logs/agent-workload/d003-vulkan-ub320-memory-priority-full-r1.diagnostics.md, build_logs/agent-workload/d003-vulkan-ub320-memory-priority-r1.diagnostics.md |
| 2026-05-26 | D002/S002B | ROCm 130k MMQ recenter + stream-K threshold gate | Same-lane neighbor control `d002-rocm130k-control-neighbor-r1`: `1.5206 TPS`, prompt `802.81`, decode `28.50`; 3-run current baseline `p002-rocm-ub128-current-confirm3`: `1.5200 TPS`, prompt `801.71`, decode `29.07` | `GGML_MMQ_RDNA4_STREAM_K_MIN_NE11=1`: point Q3_K MMQ `5754.612 -> 5571.978 ms`, but full wall `1.5196 TPS`, prompt `802.05`, decode `28.64` | Wall `-0.07%` vs neighbor control; the old `1.3984 -> 1.5200` ROCm lift is baseline recenter, not this knob | Reject stream-K threshold forcing. Keep ROCm 130k active baseline at `1.5200 TPS`; D002 remains open only for a real Q3_K body/dataflow scout | docs/research/major-topology/D002_P002_ROCM_LOW_LEVEL_Q3K_BODY.md, build_logs/agent-workload/d002-rocm130k-q3k-streamk-min1-r1.mmq-summary.md, build_logs/agent-workload/p002-rocm-ub128-current-confirm3.diagnostics.md |
| 2026-05-26 | E265 | 130k short cold baseline | Planned heavy 130k shape `b2048/ub512,max_tokens=64,safe-fill=0.88` was too slow for quick iteration; scout evidence: Vulkan c32k `b2048/ub512` `0.2256 TPS` / `70.92s`, ROCm c32k `b1024/ub256` hard-timeout `90.01s` | Measured quick baseline at `ctx=131072,b512/ub128,q4/q4,real-context-chars=24576,max_tokens=16`: Vulkan `1.6115 TPS` / `9.93s`, prompt `830.98`, decode `42.53`; ROCm `1.3984 TPS` / `11.44s`, prompt `725.21`, decode `31.44` | Vulkan and ROCm both fit the target 10-20s quick window; larger ubatch is rejected as the default start shape | Keep `b512/ub128`, `real-context-chars=24576`, `max_tokens=16` as the primary dense 27B 130k cold quick baseline. Treat full safe-fill as a separate heavy residency stress mode | docs/research/experiments/E265_130k_short_cold_baseline.md, build_logs/agent-workload/scout-vulkan130k-quick-c24k-b512-ub128-r1.diagnostics.md, build_logs/agent-workload/scout-rocm130k-quick-c24k-b512-ub128-r1.diagnostics.md |
| 2026-05-26 | E264 | Vulkan 12k FFN f16 src1 gate | Paired default control `e264-vulkan12k-ffn-f16src1-control-r1`: `7.1320 TPS`, prompt `1016.23 tok/s`, decode `40.89 tok/s` | gate/up F16 src1 r1: `5.9323 TPS`, prompt `817.31`, decode `40.34`; down-only F16 src1 r1: `6.8000 TPS`, prompt `961.87`, decode `40.37` | gate/up wall `-16.82%`; down-only wall `-4.65%` | Reject and revert source prototype. Per-layer FFN activation casts lose prompt throughput before any B-side traffic saving can pay back | docs/research/experiments/E264_vulkan12k_ffn_f16_src1_gate.md, build_logs/agent-workload/e264-vulkan12k-ffn-f16src1-control-r1.diagnostics.md, build_logs/agent-workload/e264-vulkan12k-ffn-f16src1-gate-r1.diagnostics.md, build_logs/agent-workload/e264-vulkan12k-ffn-f16src1-down-r1.diagnostics.md |
| 2026-05-26 | E260 | Vulkan 12k no-code transfer gates | E257 best `b7168/ub1024,q4/q4` r3: `7.0319 TPS`, prompt `999.22 tok/s`, decode `40.93 tok/s` | graphics queue r1: `6.8663`, prompt `974.75`, decode `40.06`; graphics queue + `--no-mmap` r1: `6.8743`, prompt `975.84`, decode `40.10`; `b8192/ub1024` r1: `6.7312`, prompt `951.24`, decode `40.10`; `GGML_VK_DISABLE_F16=1` r1: `5.2700`, prompt `710.49`, decode `40.92` | wall `-2.36%`, `-2.24%`, `-4.28%`, and `-25.06%` vs E257 | Reject. Older graphics-queue/no-mmap, larger-batch, and broad f16-disable/f32acc-style transfer ideas do not help the current dense 27B Vulkan 12k shape; keep q4/q4 `b7168/ub1024`, default queue, mmap, f16 enabled | docs/research/experiments/E260_vulkan12k_queue_mmap_batch_gates.md, build_logs/agent-workload/e260-vulkan12k-graphicsq-b7168-ub1024-r1.diagnostics.md, build_logs/agent-workload/e260-vulkan12k-graphicsq-nommap-b7168-ub1024-r1.diagnostics.md, build_logs/agent-workload/e261-vulkan12k-b8192-ub1024-r1.diagnostics.md, build_logs/agent-workload/e263-vulkan12k-disable-f16-b7168-ub1024-r1.diagnostics.md |
| 2026-05-26 | E259 | Vulkan 12k practical KV/shape gates | E257 best `b7168/ub1024,q4/q4` r3: `7.0319 TPS`, prompt `999.22 tok/s`, decode `40.93 tok/s` | `b7680/ub1024,q4/q4` r1: `6.9795`; f16/f16 r1: `7.1417`; f16/f16 r3: `7.0543 TPS`, prompt `1008.37`, decode `40.00` | f16 r3 wall `+0.32%`, prompt `+0.92%`, decode `-2.27%`; shape r1 negative | Do not change default. Keep E257 q4/q4 `b7168/ub1024`; f16 KV is a manual diagnostic/noise-level 12k option, not a +20% route | docs/research/experiments/E259_vulkan12k_practical_kv_shape_gates.md, build_logs/agent-workload/e259-vulkan12k-shape-b7680-ub1024-r1.diagnostics.md, build_logs/agent-workload/e259-vulkan12k-kvf16-b7168-ub1024-r3.diagnostics.md |
| 2026-05-26 | E258 | Vulkan Q3_K transpose-A route | Paired default control `e258-vulkan12k-control-postbuild-r1`: `6.9827 TPS`, prompt `994.75`, decode `40.09` | `GGML_VK_Q3K_TRANSPOSE_A=1`: `6.9053 TPS`, prompt `1008.34`, decode `35.76`; route trace proved `matmul_q3_k_f32_transa_f16acc_aligned_l` active | wall `-1.11%`; prompt `+1.37%`, decode `-10.80%` | Reject and revert source prototype. Backend-private transposed Q3_K storage improved prefill slightly but hurt decode enough to lose cold wall TPS | docs/research/experiments/E258_vulkan_q3k_transpose_a_route.md, build_logs/agent-workload/e258-vulkan12k-q3k-transa-r1.diagnostics.md, build_logs/agent-workload/e258-vulkan12k-control-postbuild-r1.diagnostics.md |
| 2026-05-26 | E257 | Vulkan 12k dense 27B prefill rebaseline | Previous Vulkan 12k q4 shape `b6144/ub2048` r3: `6.6895 TPS`, prompt `947.36 tok/s` | `b7168/ub1024` r3: `7.0319 TPS`, prompt `999.22 tok/s`; trace shows `MUL_MAT q3_K` `82.71%`, FA `9.60%` | wall `+5.12%`, prompt `+5.47%` | Keep as current Vulkan dense Qwen3.6-27B cold 12k profile. Update GUI preset and active autotune batch step to include `7168`; continue only with new Q3_K topology for source changes | docs/research/experiments/E257_vulkan12k_27b_prefill_rebaseline.md, build_logs/agent-workload/e257-vulkan12k-shape-b7168-ub1024-r3.diagnostics.md, build_logs/agent-workload/e257-vulkan12k-perflog-r1.server.log |
| 2026-05-25 | E256 | ROCm 27B ubatch fine gate | Latest clean dense 27B control `ubatch=2048`: `7.5254 TPS` | `ubatch=1536`: `7.47`; `1792`: `7.46`; `2560`: `7.32` | all below/near control and below historical best | Reject. Dense 27B cold target is not a fine `ubatch` retune; continue H42 route-body work | docs/research/experiments/E256_rocm_27b_ubatch_fine_gate.md, build_logs/agent-workload/e256-rocm12k-ub1536-r1.diagnostics.md, build_logs/agent-workload/e256-rocm12k-ub1792-r1.diagnostics.md, build_logs/agent-workload/e256-rocm12k-ub2560-r1.diagnostics.md |
| 2026-05-25 | E255 | A3B cold 10 TPS practical profile | Dense `Qwen3.6-27B-Q3_K_S` current clean control is `7.5254 TPS` on the same 12k/no-reuse shape | `Qwen3.6-35B-A3B-UD-IQ3_XXS`, same `ctx=12288,b6144,ub2048,q4_0/spec=none`: r1 `19.64 TPS`; r3 aggregate `22.1407 TPS`, prompt mean `2179.07 ms`, decode mean `678.62 ms`, errors `0` | clears practical cold `10 TPS` target by `2.21x`; not an apples-to-apples 27B speedup | Keep as a GUI practical cold >10 profile and continue the separate dense 27B-Q3 H42 kernel target | docs/research/experiments/E255_a3b_cold_10tps_profile.md, gui/model_presets.json, build_logs/agent-workload/e255-a3b12k-cold-control-r3.diagnostics.md |
| 2026-05-25 | E253 | ROCm src1 reuse + batch8192 stack | `batch=8192/ubatch=2048` no-env control: `7.2756 TPS`, prompt `6636.51 ms`, decode `2113.16 ms` | same shape with `GGML_EXPERIMENTAL_CUBLAS_SRC1_F16_REUSE=1`, `MIN_NCOLS=1`: `2.4701 TPS`; attempted max-ncols guard still measured `2.6003` at b8192 and `2.5578` at b6144, then was reverted | broad reuse collapsed prefill (`~23 s` prompt), not a stack win | Reject the stack and reclassify E248 as unstable after current rebuild. Do not recommend src1 reuse as a launch/autotune opt-in until the lifetime/scheduling issue is explained | docs/research/experiments/E253_rocm_src1_reuse_batch8192_stack.md, build_logs/agent-workload/e253-rocm12k-b8192-control-r1.diagnostics.md, build_logs/agent-workload/e253-rocm12k-b8192-src1reuse-r1.diagnostics.md, build_logs/agent-workload/e253b-rocm12k-b6144-src1guard-r1.diagnostics.md |
| 2026-05-25 | E252 | ROCm cuBLAS fast16 compute gate | Rebuilt no-env control `e252-rocm12k-fast16-control-r1`: `7.3314 TPS`, prompt `6564.49 ms`, decode `2115.64 ms` | `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F_FAST_16F=1` reached the first prompt chunk then failed in `hipblasGemmEx` with `CUBLAS_STATUS_NOT_SUPPORTED` for `HIP_R_16F x HIP_R_16F -> HIP_R_32F` | no TPS candidate; API gate failed | Reject and reverted the experimental env knob. ROCm 7.1 Windows does not expose this f32-output fast16 GEMM contract for the active Q3_K path | docs/research/experiments/E252_rocm_cublas_fast16_compute_gate.md, build_logs/agent-workload/e252-rocm12k-fast16-control-r1.diagnostics.md, build_logs/agent-workload/e252-rocm12k-fast16-candidate-r1.diagnostics.md |
| 2026-05-25 | E251 | Q4 MTP fit-auto cold gate | `Qwen3.6-27B-Q4_K_S.gguf` with default runner behavior still passed `-ngl 999` and failed fit before readiness | Correct fit-auto run with `--gpu-layers -1`, `b4096/ub512`, `--spec-type mtp --spec-draft-n-max 3`: `1.17 TPS`, `54.61 s` for 64 tokens | far below Q3 cold baseline and 10 TPS target | Reject Q4 MTP fit-auto as a pragmatic cold escape; CPU/GPU placement cost dominates when full offload does not fit | docs/research/experiments/E251_q4_mtp_fitauto_cold_gate.md, build_logs/agent-workload/e251-q4mtp-cold-fitauto-nglminus1-b4096ub512-r1.diagnostics.md |
| 2026-05-25 | E250 | ROCm Q3 MTP cold target gate | `Qwen3.6-27B-Q3_K_S_mtp.gguf`, exact active shape `b6144/ub2048`, `spec=none`: hard timeout at `30.01 s` before prompt eval completed | same MTP GGUF, smaller `b4096/ub512`, `--spec-type mtp --spec-draft-n-max 3`: MTP head registered but hard timeout at `30.00 s` before prompt eval completed | no TPS; both below target by timeout before generation | Reject local Q3_MTP GGUF as a 10 TPS cold route. Do not promote MTP for Q3 cold-first runs without a lighter compatible MTP GGUF or a prompt-overhead fix | docs/research/experiments/E250_rocm_q3_mtp_cold_target.md, build_logs/agent-workload/e250-q3mtp-cold-specnone-r1.server.log, build_logs/agent-workload/e250-q3mtp-cold-b4096ub512-mtp-r1.server.log |
| 2026-05-25 | E249 | ROCm hipBLASLt grouped GEMM gate | current-like rocBLAS separate pair was prepared as comparator but grouped route failed before timing | `hipBLASLt` grouped GEMM for `17408x5120@n2048` returned no algorithms for f32 output, fast16 compute, and f16 output variants | no timing candidate; API/algorithm gate failed | Reject `hipBLASLt` grouped GEMM on current ROCm 7.1 Windows for active Q3_K FFN pairing. Keep scout only as diagnostic; do not add runtime linkage | docs/research/experiments/E249_rocm_hipblaslt_grouped_gemm_gate.md, scripts/research/rocm_hipblaslt_grouped_gemm_scout.cpp, build_logs/agent-workload/e249-hipblaslt-grouped-main-f32.csv, build_logs/agent-workload/e249-hipblaslt-grouped-main-f16-fast16.csv |
| 2026-05-25 | E248 | ROCm cuBLAS adjacent src1 f16 reuse | 3-run same-lane control: aggregate `7.8981` TPS, median `8.02`, prompt mean `5988.23 ms`, decode mean `2076.79 ms` | `GGML_EXPERIMENTAL_CUBLAS_SRC1_F16_REUSE=1`, `MIN_NCOLS=1`: aggregate `7.9608` TPS, median `8.17`, prompt mean `5948.21 ms`, decode mean `2058.56 ms`; trace smoke confirmed `429` adjacent hits | aggregate `+0.79%`, median `+1.87%`; prompt `-40.02 ms`, decode `-18.23 ms` | Keep as opt-in positive micro-route, not default. Adjacent-only key/epoch guard avoids E215 long-gap stale activation risk; broaden only after more lanes/correctness coverage | docs/research/experiments/E248_rocm_cublas_src1_f16_reuse.md, build_logs/agent-workload/e248-rocm12k-control-final3.diagnostics.json, build_logs/agent-workload/e248-rocm12k-src1-reuse-min1-final3.diagnostics.json |
| 2026-05-25 | E246 | ROCm Q3_K streaming cuBLAS pipeline | Standalone in-process `Q3_K -> fp16 -> rocBLAS` point baseline: `17408x5120@n2048 5.1528 ms`, `5120x17408@n2048 5.3959 ms`, `10240x5120@n2048 3.2504 ms`, `6144x5120@n2048 1.9787 ms` | Chunked Q3_K dequant + rocBLAS pipeline: `4.3862 ms`, `4.6166 ms`, `2.5051 ms`, `1.6113 ms` | Point wins: `1.1748x`, `1.1688x`, `1.2975x`, `1.2281x` | Keep as first H42 point-positive route after direct Q3FlashMatmul failed. Next step is env-gated runtime prototype with persistent auxiliary rocBLAS handles/streams; do not create handles per matmul or use under graph capture until pool/stream lifetime is proven | docs/research/experiments/E246_rocm_q3k_streaming_cublas_pipeline.md, scripts/research/rocm_q3flashmatmul_scout.cpp, build_logs/agent-workload/e245-q3flash-hot*-pipeline-*.csv |
| 2026-05-25 | E245 | ROCm Q3FlashMatmul P0/P2 scout | Cold wall baseline `7.58 TPS`; standalone point baseline `dequant Q3_K padded -> f16 -> rocBLAS`: `17408x5120@n128 2.3884 ms`, `5120x17408@n128 2.1506 ms`, `17408x5120@n2048 5.1259 ms` | Direct scalar P0, corrected RDNA4 WMMA P1, and shared-A WMMA P2 all correctness-clean after B-fragment fix; best hot point was P2 `17408x5120@n128 7.7691 ms`, actual-N point `17408x5120@n2048 80.7312 ms` | Best P2 only `0.307x` baseline at `n128`; actual `n2048` point `0.063x`; far below `>=1.10x` promotion gate | Reject runtime integration. Keep standalone scout as layout/correctness harness; continue H42 only with a different compressed-GEMM topology that avoids repeated A-dequant per broad-N tile and preserves matrix-core occupancy | docs/research/experiments/E245_rocm_q3flashmatmul_p0.md, docs/research/Q3FLASHMATMUL_IMPLEMENTATION_PLAN.md, scripts/research/rocm_q3flashmatmul_scout.cpp, build_logs/agent-workload/e245-q3flash-*.csv |
| 2026-05-25 | E244 | ROCm Q3_K multi-chunk GEMM gate | Separate prompt chunks in standalone rocBLAS scout: main FFN `17408x5120` synthetic `3*n2048+n1345 = 11.7008 ms`; reverse FFN `5120x17408` `11.4727 ms`; E241 cold baseline `7.6932 TPS` | Combined `n=7489` GEMM: `17408x5120` `10.9411 ms`, reverse `10.7176 ms`; n6144 check confirms full-chunk-only gain is moderate (`-5.32%` main, `-3.48%` reverse) | GEMM-local `~5-7%` on main shapes; optimistic conversion+GEMM route ceiling about `1.0756x` wall (`~8.28 TPS` projected vs `9.23` +20% target) before overhead | Keep as stack/design clue, not standalone implementation. Do not build a naive full-prompt route because full f32 FFN outputs are hundreds of MiB and risk the known residency cliffs; revisit only as streaming graph scheduling that recycles chunk outputs | docs/research/experiments/E244_rocm_q3k_multichunk_gemm_gate.md, build_logs/agent-workload/e244-rocblas-multichunk-*.csv |
| 2026-05-25 | E243 | ROCm GDN num-warps point gate | GDN sync point default: `1002.233 ms` total, robust `<1 ms` sum `999.479 ms`; trace TPS `7.4809` | `GGML_GDN_NUM_WARPS=2`: `987.097 ms` total, robust `<1 ms` sum `984.521 ms`; trace TPS `7.4870` | about `-1.5%` local GDN only, trace wall tie | Reject and revert. Too small for wall A/B, especially after E230's larger GDN point win failed no-trace wall conversion | docs/research/experiments/E243_rocm_gdn_num_warps_point_gate.md, build_logs/agent-workload/e243-rocm12k-gdn-warps4-point-r1.server.log, build_logs/agent-workload/e243-rocm12k-gdn-warps2-point-r1.server.log |
| 2026-05-25 | E242 | ROCm rocBLAS concurrent pair gate | Standalone sequential pair: main `6.9594 ms`, tail `4.4483 ms` | Two-stream concurrent pair: main `7.0088 ms`, tail `3.8136 ms`; batched remains `22x-26x` slower | main `+0.71%` slower; tail `-14.27%` faster but low wall share | Reject runtime graph pairing. Main FFN bucket does not improve, tail-only win is below complexity threshold | docs/research/experiments/E242_rocm_rocblas_concurrent_pair_gate.md, scripts/research/rocm_rocblas_pair_scout.cpp, build_logs/agent-workload/e242-rocblas-concurrent-pair-17408x5120n2048-r1.csv, build_logs/agent-workload/e242-rocblas-concurrent-pair-17408x5120n1345-r1.csv |
| 2026-05-25 | E241 | ROCm cold baseline + ngram GUI defaults | Current same-snapshot cold control: `7.6932` TPS, prompt `6204.02 ms`, decode `30.74 tok/s`, errors `0` | GUI/server/bench/autotune/large-context ngram profile aligned to measured repeated/session `ngram-mod 12/16/32`; no cold speed candidate | +20% current cold target is about `9.23` TPS; prefill-only path needs roughly `1.30x` local prefill speed | Keep `12/16/32` as repeated/session launch profile, keep cold-first validation on `spec=none`, continue structural Q3_K/GDN route work | docs/research/experiments/E241_rocm_cold_baseline_and_ngram_gui_defaults.md, build_logs/agent-workload/e241-rocm12k-cold-control-r1.diagnostics.md |
| 2026-05-25 | E240 | ROCm mid-ubatch 3072 gate | E226 cold reference `7.8890` TPS, prompt mean `5978.04 ms`, decode `30.45 tok/s` | `batch=6144,ubatch=3072`: `7.7050` TPS, prompt mean `6196.89 ms`, decode `30.83 tok/s`, errors `0` | `-2.33%` aggregate, prompt slower | Reject. Midpoint avoids the `ubatch=4096` timeout but does not beat active `ubatch=2048`; do not continue batch-size search | docs/research/experiments/E240_rocm_mid_ubatch_3072_gate.md, build_logs/agent-workload/e240-rocm12k-cold-b6144-ub3072-r1.diagnostics.md |
| 2026-05-25 | E239 | ROCm Q3_K padded dequant half2 gate | Robust Q3_K split control: total `3785.823 ms`, `src0_ms=517.104`, prompt trace `1082.69 tok/s` | Half2 padded-dequant candidate: total `3776.429 ms`, `src0_ms=495.805`, prompt trace `1082.28 tok/s`; correctness smoke passed `11/11` | `src0_ms -4.12%`, below promotion gate; prompt trace tied/slightly lower | Reject and revert runtime probe. Staging-only dequant half2 stores are too small while Q3_K remains GEMM-dominated | docs/research/experiments/E239_rocm_q3k_padded_dequant_half2_gate.md, build_logs/agent-workload/e239-rocm12k-q3k-half2-control-r1.server.log, build_logs/agent-workload/e239-rocm12k-q3k-half2-candidate-r1.server.log |
| 2026-05-25 | E238 | ROCm FFN tall GEMM gate | E217 current route for `(17408,5120,2048)`: `189` gate/up pairs, bucket total `1415.111 ms`, GEMM `1147.612 ms` | Standalone tall GEMM looked positive (`5.6638 -> 4.5001 ms` main), but runtime point route activated `230` times and timed out; robust `ncols=2048` route was `4304.43 ms`, GEMM `2158.94 ms` on `187` rows | runtime point much slower; in-runtime GEMM alone regressed before GLU/output cost | Reject and revert runtime prototype. Keep standalone scout as diagnostic only; library-shape wins must pass in-runtime point gate before wall A/B | docs/research/experiments/E238_rocm_ffn_tall_gemm_gate.md, scripts/research/rocm_rocblas_tall_pair_scout.cpp, build_logs/agent-workload/e238-rocm12k-q3k-ffn-tall-point-r1.server.log |
| 2026-05-25 | E237 | ROCm dense Q3_K MMQ staging gate | Exact current-MMQ point `17408x5120@2048`: `2053.749 ms`, prompt trace `1056.65 tok/s` | Existing RDNA4 staging enabled for dense Q3_K: exact point `2496.968 ms`, prompt trace `996.00 tok/s`; route activation confirmed (`rdna4_staging_eff=1`) | point `+21.58%` slower; shared memory `40448 -> 61956 B` | Reject and revert runtime probe. Do not extend the MoE/RDNA4 staging path to dense Q3_K; current-MMQ body remains exhausted for H42 | docs/research/experiments/E237_rocm_q3k_mmq_staging_gate.md, build_logs/agent-workload/e237-rocm-q3k-mmqstaging-control-r1.server.log, build_logs/agent-workload/e237-rocm-q3k-mmqstaging-candidate-r1.server.log |
| 2026-05-25 | E236 | ROCm secondary f32 route gate | E228 kernel-full trace: `cublas_backend/f32` all `551.298 ms`, robust `443.826 ms` | no runtime candidate; selector/code check shows existing direct f32 paths do not cover the broad `ncols=2048/1382` SSM family | no wall speed claim; f32-first ceiling below +20% target | Reject f32-first route work. Treat f32 SSM/attention as later stack candidates only after Q3_K moves; continue H42/H43 Q3_K body/layout/topology work | docs/research/experiments/E236_rocm_secondary_f32_route_gate.md, build_logs/agent-workload/e228-rocm12k-cold-triage-kernelfull-r1.server.log |
| 2026-05-25 | E235 | ROCm FFN f16-intermediate gate | Standalone current-style FFN `n=2048`: `9.7029 ms`; tail `n=1382`: `7.9951 ms` | f16-intermediate route: main `10.8515 ms`, tail `6.7055 ms` | main `+11.84%` slower; tail `-16.13%` local | Reject broad/main FFN f16-intermediate route. Tail-only signal is too small and correctness-heavy for the next +20% path; require route-ceiling model before revisiting | docs/research/experiments/E235_rocm_ffn_f16_intermediate_gate.md, scripts/research/rocm_ffn_f16_intermediate_scout.cpp |
| 2026-05-25 | E234 | ROCm rocBLAS f16-output gate | Runtime wall control `7.89` TPS; point control `17408x5120@2048` sum `1417.51 ms`, `10240x5120@2048` sum `813.75 ms` | Broad point worsened largest shape to `1599.70 ms`; narrow `10240x5120@2048` wall `7.63` TPS | wall `-3.3%` for narrow candidate | Reject and revert runtime env route. F16-output-only has standalone signal, but f16-output plus convert-back shifts cost into `dst_ms`; revisit only with a larger f16-intermediate graph correctness plan | docs/research/experiments/E234_rocm_rocblas_f16_output_gate.md, scripts/research/rocm_rocblas_output_scout.cpp, build_logs/agent-workload/e234-rocm12k-q3k-f16out-wall-10240-r1.diagnostics.md |
| 2026-05-25 | E233 | ROCm rocBLAS layout contract gate | Current `A^T*B` contract: `17408x2048x5120` `3.6408 ms`, `5120x2048x17408` `3.2421 ms` | Hypothetical pretransposed `A*B`: `3.7694 ms`, `3.7714 ms`; smaller shapes also slower | `+3.5%` to `+16.3%` slower | Reject. Do not implement transposed fp16 staging for rocBLAS; current `transA=T` contract is better before even counting staging cost | docs/research/experiments/E233_rocm_rocblas_layout_contract_gate.md, scripts/research/rocm_rocblas_transpose_scout.cpp |
| 2026-05-25 | E232 | ROCm rocBLAS pair/batched GEMM gate | Two separate default GEMMs: `(17408,2048,5120)` pair `6.2697 ms`; `(17408,1345,5120)` pair `4.6582 ms` | `rocblas_gemm_batched_ex` batch=2: `170.0158 ms` and `126.8518 ms` | about `27x` slower | Reject. Library-level gate/up batching is not a speed route; do not implement runtime pairing on top of rocBLAS batched GEMM. Keep scout utility only | docs/research/experiments/E232_rocm_rocblas_pair_batched_gate.md, scripts/research/rocm_rocblas_pair_scout.cpp, build_logs/agent-workload/e232-rocblas-pair-scout-17408x5120n2048-r1.csv |
| 2026-05-25 | E231 | ROCm ubatch host timing gate | Diagnostic cold `triage_diff` with sync timing: total parsed ubatch time `6524.83 ms` | Host slices tiny: build `3.97 ms`, alloc `2.91 ms`, inputs `35.24 ms`; sync `5775.89 ms`, compute_call `704.98 ms` | no wall candidate; host overhead rejected | Reject scheduler/host-overhead-first route. Continue with GPU route-body/layout work because graph build/allocation/input overhead is not the cold +20% limiter | docs/research/experiments/E231_rocm_ubatch_host_timing_gate.md, build_logs/agent-workload/e231-rocm12k-ubatch-sync-timing-r1.server.log |
| 2026-05-25 | E230 | ROCm GDN chunk-size gate | Paired cold control r1: `7.8474` TPS, prompt mean `6036.77 ms`, decode `30.81 tok/s`; GDN sync point baseline `1017.705 ms` | GDN point best chunk `4096`: `813.862 ms` (`-20.03%` local); wall candidate `GGML_GDN_CHUNK_SIZE=4096`: `7.7753` TPS, prompt mean `6118.88 ms`, decode `30.765 tok/s` | point win but wall `-0.92%` | Reject default change. Larger GDN chunks reduce synchronized GDN timing but do not improve no-trace cold wall; classify as bottleneck shift/non-critical sync cost and continue beyond GDN launch-count tuning | docs/research/experiments/E230_rocm_gdn_chunk_gate.md, build_logs/agent-workload/e230-rocm12k-gdn-point-chunk4096-r1.server.log, build_logs/agent-workload/e230-rocm12k-cold-gdn-control-r1.diagnostics.md, build_logs/agent-workload/e230-rocm12k-cold-gdn-chunk4096-r1.diagnostics.md |
| 2026-05-25 | E229 | ROCm rocBLAS solution-index scout | E228 trace showed Q3_K GEMM dominates: robust Q3_K split `3783.195 ms`, GEMM `2906.403 ms` (`76.82%`) | isolated scout only: confirmed `(5120,2048,17408)` solution `60017` `3.1253 -> 2.5927 ms` (`0.8296x`); `(17408,1345,5120)` solution `60014` `2.5876 -> 2.3975 ms`; dominant `(17408,2048,5120)` rejected (`3.3551 -> 3.3833 ms`) | projected best-case about `121 ms` trace savings before runtime overhead; no wall speed claim | Reject as next +20% route. Keep standalone scout utility, but do not add direct rocBLAS runtime plumbing. Metrics/flags (`device/cu`, `cu-efficiency`, `fp16-alt`) regressed; continue with broader Q3_K body/topology or GDN stack work | docs/research/experiments/E229_rocm_rocblas_solution_scout.md, scripts/research/rocm_rocblas_solution_scout.cpp, build_logs/agent-workload/e229-rocblas-solution-scout-5120x17408n2048-confirm-r1.csv |
| 2026-05-25 | E228 | ROCm cold Q3_K GEMM recenter | E226 same-task cold-control r3: `7.8890` TPS, prompt mean `5978.04 ms`, decode `30.45 tok/s` | diagnostic traces only: Q3_K split robust total `3783.195 ms` with GEMM `2906.403 ms` (`76.82%`); full trace `MUL_MAT/q3_K` `4159.323 ms` (`54.16%` traced total); rocBLAS top GEMMs all emitted with `solution_index 0` | no wall speed claim | Keep as route map. Current cold bottleneck is GEMM-side Q3_K cuBLAS, not fp16/src1 staging. Next candidate should scout GEMM solution/body/topology for `17408x5120@2048` and `5120x17408@2048`, starting default-off and point-level | docs/research/experiments/E228_rocm_cold_q3k_gemm_recenter.md, build_logs/agent-workload/e228-rocm12k-cold-triage-q3k-splittrace-r1.diagnostics.md, build_logs/agent-workload/e228-rocm12k-cold-triage-kernelfull-r1.diagnostics.md, build_logs/agent-workload/e228-rocm12k-rocblas-bench.log |
| 2026-05-25 | E227 | Cold-first ngram/Vulkan gate after GUI profile | E226 same-task cold-control r3: `7.8890` TPS, prompt mean `5978.04 ms`, decode `30.45 tok/s` | ROCm ngram `12/16/32`: `7.8987` TPS; ROCm ngram `24/48/64`: `7.8976`; Vulkan q4 spec-none: `6.7552`; Vulkan graphics queue + `--no-mmap`: `7.0101` | ngram ties (`+0.12%` max); best Vulkan `-11.14%`; +20% target remains about `9.47` TPS | Reject as cold-first route. Keep `12/16/32` only as repeated/session GUI launch profile; continue with structural ROCm point-level Q3_K split timing rather than more no-code spec/backend gates | docs/research/experiments/E227_cold_first_ngram_vulkan_gate.md, build_logs/agent-workload/e227-rocm12k-cold-ngram12-16-32-r1.diagnostics.md, build_logs/agent-workload/e227-rocm12k-cold-ngram24-48-64-r1.diagnostics.md, build_logs/agent-workload/e227-vulkan12k-cold-q4-graphicsq-nommap-r1.diagnostics.md |
| 2026-05-25 | E226 | ROCm post-H43 repeated-session route | Same two-task cold-control r3, reuse off, `spec=none`: `7.8890` TPS, prompt mean `5978.04 ms`, decode `30.45 tok/s` | Reuse/checkpoints + `ngram-mod 12/16/32` r3: `14.1202` TPS, prompt mean `2606.59 ms`, decode `35.0967 tok/s`; reuse-only r3 was `13.5774` TPS | `+78.99%` vs same-task cold-control; `+4.00%` vs reuse-only | Keep as practical repeated/session stack, not a cold-first kernel claim. Prompt checkpoints are the main win; ngram adds a smaller bursty decode lift after reuse. Invalid parallel timeout artifacts are excluded from evidence | docs/research/experiments/E226_rocm_session_reuse_post_h43.md, build_logs/agent-workload/e226-rocm12k-cold-two-task-specnone-r3-seq.diagnostics.md, build_logs/agent-workload/e226-rocm12k-session-reuse-specnone-r3.diagnostics.md, build_logs/agent-workload/e226-rocm12k-session-reuse-ngram12-16-32-r3-seq.diagnostics.md |
| 2026-05-25 | E225 | ROCm MTP runtime overhead gate | Same MTP GGUF with `spec=none`: `7.5617` TPS, prompt `1182.62 tok/s`, decode `30.50 tok/s` | `--spec-type mtp --spec-draft-n-max 3`: `0.8547` TPS, prompt `106.12 tok/s`, decode `14.96 tok/s`; local acceptance high (`45/53`, `0.84906`) but runtime overhead dominates | `-88.7%` wall | Reject as current speed route; code probes for target hidden-only and MTP-head reduced-output crashed in scheduler and were reverted. MTP remains correctness/architecture work, not near-term +20% ROCm TPS source | docs/research/experiments/E225_rocm_mtp_runtime_overhead_gate.md, build_logs/agent-workload/e225-rocm12k-mtpmodel-specnone-control-r1.diagnostics.md, build_logs/agent-workload/e225-rocm12k-mtpmodel-mtp-d3-cand-r1.diagnostics.md |
| 2026-05-25 | E224 | ROCm post-H43 baseline and batch gate | Post-H43 active lane baseline `b=6144,ub=2048`: `7.5575` TPS (`1180.65` prompt tok/s, `30.59` decode tok/s) | nearby no-code shape probes: `b8192/ub2048` tiny r1 noise, `b12288/ub2048` tie, `b8192/ub4096` timeout both default and single-chunk negative control | no speed claim; +20 target from active lane is about `9.07` TPS | Reject batch retuning as next route. Outer batch boundary is not limiter; `ub=4096` remains a cliff. Continue only structural/spec/session/decode routes | docs/research/experiments/E224_rocm_post_h43_baseline_and_batch_gate.md, build_logs/agent-workload/e224-rocm12k-active6144-baseline-r1.diagnostics.md |
| 2026-05-24 | E223 | ROCm Q3_K padded default-on rollout | E222 hardened physical-layout predicates; E221 showed earlier default-on failure mode | HIP default-on with explicit opt-out (`...=0`) across `ggml-cuda` + MMQ: broad Q3_K correctness smokes pass in no-env, explicit-off, explicit-on (`13/13` each); A/B benchmarks: 12k lane `7.20 -> 7.25` TPS, 32k lane `11.03 -> 11.07` TPS | 12k `+0.69%`, 32k `+0.36%` (r1) | Keep and promote as new HIP default policy. Preserve explicit env opt-out; retain E219-E222 safety hardening and physical-layout guards | docs/research/experiments/E223_rocm_q3k_padded_default_on_rollout.md, build_logs/agent-workload/e223-rocm-q3k-noenv-broad-smoke.txt, build_logs/agent-workload/e223-rocm-q3k-explicit-off-broad-smoke.txt, build_logs/agent-workload/e223-rocm-q3k-explicit-on-broad-smoke.txt, build_logs/agent-workload/e223-rocm12k-defaultoff-control-r1.diagnostics.md, build_logs/agent-workload/e223-rocm12k-defaulton-candidate-r1.diagnostics.md, build_logs/agent-workload/e223-rocm32k-defaultoff-control-r1.diagnostics.md, build_logs/agent-workload/e223-rocm32k-defaulton-candidate-r1.diagnostics.md |
| 2026-05-24 | E222 | ROCm Q3_K MMVQ physical-layout guard | E221 rollback restored opt-in policy and highlighted default-on failure mode (`3/13` pass no-env) | MMVQ Q3_K padded detection switched from env-presence gate to physical allocation proof to align with E220 model; no-env and opt-in broad Q3_K backend smokes both `13/13` | no speed claim; correctness-hardening prerequisite for future policy work | Keep. Remove env-vs-layout divergence class in MMVQ so future default-policy experiments cannot misinterpret Q3_K storage there | docs/research/experiments/E222_rocm_q3k_mmvq_physical_layout_guard.md, build_logs/agent-workload/e222-rocm-q3k-noenv-broad-smoke.txt, build_logs/agent-workload/e222-rocm-q3k-optin-broad-smoke.txt |
| 2026-05-24 | E221 | ROCm Q3_K padded default-on gate | E219/E220 safety-hardening under opt-in policy | HIP default-on attempt for padded gates failed no-env Q3_K correctness smoke: multiple `MUL_MAT`/`MUL_MAT_ID` NaN or high-error rows, only `3/13` pass; after rollback, opt-in smoke returned to `13/13` pass | no speed claim; correctness gate failed | Reject default-on and revert policy patch. Keep H43 default-off until root cause of no-env divergence is found; retain E219/E220 safety hardening | docs/research/experiments/E221_rocm_q3k_padded_default_on_gate.md, build_logs/agent-workload/e221-rocm-q3k-defaulton-broad-smoke.txt, build_logs/agent-workload/e221b-rocm-q3k-after-revert-broad-smoke.txt |
| 2026-05-24 | E220 | ROCm Q3_K padded runtime physical guards | E219 added one view fail-closed guard, but runtime checks still mixed allocation-intent and physical-layout predicates | canonical padded smokes stayed green (prompt/decode passes, broad Q3_K `13/13`); quick 12k r1 A/B `7.22` control vs `7.18` padded | no speed claim; correctness hardening, wall tie/noise on quick r1 | Keep. Runtime padded paths now require physical padded allocation proof, and MMQ/backend view surfaces fail closed for unsupported padded-owner Q3_K views. Continue H43 as correctness-first route | docs/research/experiments/E220_rocm_q3k_padded_runtime_physical_guards.md, build_logs/agent-workload/e220-rocm-q3k-padded-physical-broad-smoke.txt, build_logs/agent-workload/e220b-rocm-q3k-padded-viewguard-broad-smoke.txt, build_logs/agent-workload/e220-rocm12k-control-r1.diagnostics.md, build_logs/agent-workload/e220-rocm12k-padded-r1.diagnostics.md |
| 2026-05-24 | E219 | ROCm Q3_K padded view fail-closed guard | E216 left Q3_K view semantics open under padded owner storage | canonical padded smokes all pass after guard: prompt-like `MUL_MAT` pass, decode-like pass, broad Q3_K `13/13` pass | no speed claim; safety-only hardening | Keep fail-closed guard. Abort on unsupported Q3_K view into physically padded owner storage to avoid silent raw-vs-padded offset corruption while H43 remains default-off | docs/research/experiments/E219_rocm_q3k_padded_view_fail_closed_guard.md, build_logs/agent-workload/e219-rocm-q3k-padded-viewguard-prompt-smoke.txt, build_logs/agent-workload/e219-rocm-q3k-padded-viewguard-decode-smoke.txt, build_logs/agent-workload/e219-rocm-q3k-padded-viewguard-broad-smoke.txt |
| 2026-05-24 | E218 | ROCm Q3_K FFN gate/up pair-fusion gate | E217 top cuBLAS Q3_K bucket `(17408,5120,2048)` is `1415.111 ms`, with GEMM `1147.612 ms` and src1 staging `82.721 ms` | analytical screen only: shared `src1` staging across adjacent `ffn_gate`/`ffn_up` can save at most about `82.7 ms` on a `~9.15 s` trace wall before overhead | projected ceiling `~0.9%` wall for simple pairing; below coding threshold | Reject the cheap pair-fusion/cache subcase. A real H42 FFN route must improve GEMM/body efficiency or fused epilogue/intermediate traffic, not only reuse shared activation staging | docs/research/experiments/E218_rocm_q3k_ffn_pair_fusion_gate.md, docs/research/experiments/E217_rocm_q3k_padded_postshift_trace.md |
| 2026-05-24 | E217 | ROCm Q3_K padded post-shift trace | current H43 padded-storage opt-in route after E216 | trace-only: cuBLAS Q3_K rows `1396`, robust cuBLAS split sum `3786.896 ms`; top `(17408,5120,2048)` bucket `1415.111 ms` with GEMM `1147.612 ms`; no-graph MMVQ rows `10817`, robust sum `1499.842 ms`, top fused Q3_K buckets `459.146 ms` and `298.079 ms` | no speed claim; bottleneck classification only | Keep as route map. H43 shifted/safed storage but the active prefill bottleneck is still GEMM-side large-Q3_K cuBLAS, so the next H42 speed branch must be a new route body/topology. Decode remains Q3_K MMVQ body work; use no-graph diagnostics for point timing, not wall claims | docs/research/experiments/E217_rocm_q3k_padded_postshift_trace.md, build_logs/agent-workload/e217-rocm-q3k-padded-postshift-r1.diagnostics.md, build_logs/agent-workload/e217-rocm-q3k-padded-postshift-mmvq-nograph-r1.diagnostics.md |
| 2026-05-24 | E216 | ROCm Q3_K padded partial set/get | E213 opt-in padded route remained default-off; partial/2D set-get was still an obvious raw-vs-padded safety gap | block-aligned partial and 2D host set/get now map raw `block_q3_K` slices to physical `block_q3_K_padded` offsets; build passed; Q3_K prompt/decode smokes passed; broad smoke `total=52`, `supported=13`, `unsupported=39`, `supported_errors=0` | no speed claim; correctness/default-readiness only | Keep as default-off safety work. This removes another H43 fragility point without changing default policy. Padded storage is still not default-ready until Q3_K view semantics and real split-buffer padded storage policy are covered | docs/research/experiments/E216_rocm_q3k_padded_partial_setget.md, build_logs/agent-workload/e216-rocm-q3k-padded-partial-broad-smoke.csv |
| 2026-05-24 | E215 | ROCm Q3_K cuBLAS src1 reuse gate | E192 Q3_K cuBLAS split had `src1_ms=364.309 ms`; no code candidate | new trace instrumentation found `1396` rows, `412` src1 keys, total `348.555 ms`; repeated rows `235.972 ms`, but safe tight `gap=1` reuse only `112.408 ms`; trace context `7.0269 TPS`, errors `0` | no speed claim; safe cache ceiling about `112 ms` on `~9.1 s` trace wall before overhead | Reject cache prototype; keep default-off `GGML_TRACE_CUBLAS_SRC1_REUSE` instrumentation. Long-gap repeats are prompt chunks with changed activation data, and the immediate reuse ceiling is too small for a risky f16 activation cache after overhead/graph safeguards | docs/research/experiments/E215_rocm_q3k_cublas_src1_reuse_gate.md, build_logs/agent-workload/e215-rocm-q3k-cublas-src1-reuse-r1.diagnostics.md |
| 2026-05-24 | E214 | ROCm Q3_K large MMQ-X topology gate | trace context `6.7422`; exact `17408x5120@2048` MMQ point `2078.510 ms`, robust `<10 ms` `2062.360 ms`; resources `183 regs`, `40448 B`, `6.25% occ` | `GGML_MMQ_RDNA4_Q3_FORCE_MMQ_X=64` trace context `6.6220`; exact point `2494.060 ms`, robust `2476.660 ms`; resources `142 regs`, `30976 B`, `12.50% occ` | point `+19.99%` slower, robust `+20.09%` slower; trace wall `-1.78%` | Reject. Smaller `mmq_x` improves resource telemetry but adds enough extra tile/workgroup work to make the dominant H42 bucket much slower. Do not sweep MMQ-X further inside the current Q8-staged large-MMQ body; next H42 needs a new body or graph/storage scheduling route | docs/research/experiments/E214_rocm_q3k_large_mmq_x_topology_gate.md, build_logs/agent-workload/e214-rocm-q3k-mmqx128-point-r1.diagnostics.md, build_logs/agent-workload/e214-rocm-q3k-mmqx64-point-r1.diagnostics.md |
| 2026-05-24 | E213 | ROCm Q3_K padded physical layout gate | E212 validated opt-in route, still default-off | post-patch opt-in regression r1 `11.9068`, prompt `1213.25`, decode `30.55`; broad smoke `total=52`, `supported=13`, `supported_errors=0`; MMQ route proof `q3k_padded=1` | no speed claim; safety/default-readiness only | Keep. MMQ/MMVQ now use padded accessors only when the tensor is physically allocated with the padded Q3_K size, so raw split/compute shards are not interpreted as padded just because env is set. This moves H43 closer to default-readiness but does not make it default | docs/research/experiments/E213_rocm_q3k_padded_physical_layout_gate.md, build_logs/agent-workload/e213-rocm-q3k-padded-physical-broad-smoke.csv, build_logs/agent-workload/e213-rocm-q3k-padded-physical-regression-r1.diagnostics.md |
| 2026-05-24 | E212 | ROCm Q3_K padded storage revalidation | control r1 `11.7304`; control r3 `12.0989`, prompt `1258.0533`, decode `30.1600` | padded opt-in r1 `11.9473`; padded opt-in r3 `12.1813`, prompt `1259.2167`, decode `30.6267` | r1 `+1.85%`; r3 `+0.68%` wall, median `+0.67%`, decode `+1.55%`, errors `0` | Keep as validated opt-in, not default. The committed H43 padded-storage/MMQ route still works after E209/E210 and reverted E211, but r3 shows a modest decode-side gain and default-readiness still needs broader tensor movement/view/MoE and split-buffer policy coverage | docs/research/experiments/E212_rocm_q3k_padded_storage_revalidation.md, build_logs/agent-workload/e212-rocm-q3k-padded-reval-control-r3.diagnostics.md, build_logs/agent-workload/e212-rocm-q3k-padded-reval-candidate-r3.diagnostics.md |
| 2026-05-24 | E211 | ROCm Q3_K padded MMVQ u32 load gate | padded route point trace `10.97 TPS`; Q3_K MMVQ robust sum `1363.700 ms` | temporary padded-only `get_int_b4` load helper trace `10.24 TPS`; robust sum `1472.573 ms` | MMVQ point `+7.98%` slower; hot fused buckets raised regs `94 -> 97` and occupancy fell `100% -> 87.5%` | Reject and revert before wall A/B. Even storage-aware packed32 loads increase live state on ROCm enough to hurt the fused Q3_K MMVQ route; do not return to padded-helper load rewrites without a compiler/resource proof | docs/research/experiments/E211_rocm_q3k_padded_mmvq_u32_load_gate.md, build_logs/agent-workload/e211-rocm-q3k-padded-mmvq-u32-baseline-point-r1.diagnostics.md, build_logs/agent-workload/e211-rocm-q3k-padded-mmvq-u32-candidate-point-r1.diagnostics.md |
| 2026-05-24 | E210 | ROCm Q3_K padded storage split guard | E201/E209 opt-in single-GPU padded route | split-buffer tensors now stay raw-layout under the padded-storage predicate; non-split route still traces `q3k_padded=1` | no TPS claim; build passed; broad Q3_K smoke `total=52`, `supported=13`, `supported_errors=0`, including `MUL_MAT_ID` rows | Keep as default-off safety work. This prevents raw split-buffer shards from being interpreted as 112-byte padded blocks, while preserving the single-GPU opt-in route. Real split-buffer padded storage remains unimplemented | docs/research/experiments/E210_rocm_q3k_padded_storage_split_guard.md, build_logs/agent-workload/e210-rocm-q3k-padded-broad-smoke.txt, build_logs/agent-workload/e210-rocm-q3k-padded-route-proof.txt |
| 2026-05-24 | E209 | ROCm Q3_K padded storage async safety | existing E201-P2a opt-in speed route remained default-off | async set/get now pack/unpack Q3_K padded storage; async 2D and device-device copies fail closed | no TPS claim; build and Q3_K `MUL_MAT` smokes pass for raw, padded prompt-like, and padded decode-like shapes | Keep as default-off safety work. This closes an obvious raw 110-byte vs physical 112-byte async-copy hazard, but H43 still is not default-ready until split buffers, partial views, and broader tensor-movement semantics are covered | docs/research/experiments/E209_rocm_q3k_padded_storage_async_safety.md |
| 2026-05-24 | E208 | ROCm Q3_K large-MMQ stream-k gate | forced-MMQ default stream-k trace `6.7987`; exact `17408x5120@2048` point `2150.169 ms` | no-stream-k trace `6.9106`; exact point `2071.570 ms` | forced-MMQ point `+3.65%`, but still ~`5.48 ms/call` vs cublas ~`3.7 ms/call` | Reject as promotion path. Stream-k is a secondary tax inside current large MMQ, not the H42 root cause. Do not tune stream-k/selector further for large Q3_K prefill; next route must change body/topology or graph/storage scheduling | docs/research/experiments/E208_rocm_q3k_large_mmq_streamk_gate.md, build_logs/agent-workload/e208-rocm-q3k-17408-defaultstreamk-point-r1.diagnostics.md, build_logs/agent-workload/e208-rocm-q3k-17408-nostreamk-point-r1.diagnostics.md |
| 2026-05-24 | E207 | ROCm Q3_K padded hotshape MMQ gate | trace context `7.4805`; exact `10240x5120@2048` MMQ robust point `483.000 ms` | trace context `7.4638`; exact point `483.606 ms`, `q3k_padded=1` | point `+0.13%` slower; wall trace context `-0.22%` | Reject without wall promotion. Padded storage helps the small MMQ route from E201-P2a, but it does not rescue the large-prefill current-MMQ body even on the only E204-R2 locally plausible bucket. Continue H42 only with a new route body/topology, not selector/padded-loader salvage | docs/research/experiments/E207_rocm_q3k_padded_hotshape_mmq_gate.md, build_logs/agent-workload/e207-rocm-q3k-hotshape-10240-raw-point-r1.diagnostics.md, build_logs/agent-workload/e207-rocm-q3k-hotshape-10240-padded-point-r1.diagnostics.md |
| 2026-05-24 | E206 | ROCm Q3_K cublas row-chunk topology probe | control trace `11.36`; points: `6144x5120@2048 sum=453.422 ms`, `17408x5120@2048 sum=2809.796 ms` | rowchunk `6144` trace `11.29`, point `548.155 ms`; rowchunk `17408` trace `11.26`, point `2952.568 ms` | point regressions: `6144 +20.9%`, `17408 +5.1%`; wall also down | Reject and revert runtime probe. Row splitting raises both staging and GEMM cost rather than relieving the H42 bottleneck. Keep only default-off `GGML_TRACE_CUBLAS_SPLIT_TIMING_PRE_SYNC=1` instrumentation; next H42 needs a genuinely new direct/fused body or H43 padded-storage correctness | docs/research/experiments/E206_rocm_q3k_cublas_row_chunk_probe.md, build_logs/agent-workload/e206-rocm-q3k-rowchunk-control-r1.diagnostics.md, build_logs/agent-workload/e206-rocm-q3k-rowchunk-6144-r1.diagnostics.md, build_logs/agent-workload/e206-rocm-q3k-rowchunk-17408-r1.diagnostics.md |
| 2026-05-24 | E201-P1a | ROCm Q3_K padded block/dequant correctness probe | default Q3_K `MUL_MAT` smoke `supported=1` | `GGML_CUDA_Q3K_PADDED_DEQUANT_PROBE=1` smokes `supported=1`; route trace confirmed `cublas_backend` for `m=16,n=1,k=256` and `m=1,n=64,k=256` | no TPS claim; correctness/instrumentation gate only | Keep as default-off H43 instrumentation. This validates `raw Q3_K -> padded block -> fp16 dequant` but does not implement backend-private padded storage, set/get/view/copy, or MMVQ/MMQ padded accessors. Do not use for server speed claims | docs/research/experiments/E201_rocm_q3k_padded_storage_p1.md, build_logs/agent-workload/e201-rocm-q3k-padded-dequant-probe.md |
| 2026-05-24 | E201-P1b/P1c | ROCm backend-private Q3_K padded storage + dense MMVQ accessor | no-trace control r3 `12.0761 TPS`, prompt `1259.06`, decode `29.9933`; traced control prompt `7036.66 ms`, decode `30.95 tok/s` | padded storage r3 `12.1572 TPS`, prompt `1260.0033`, decode `30.4333`; traced post-MMVQ prompt `6841.85 ms`, decode `30.56 tok/s`; valid no-CUDA-graph MMVQ point shows Q3_K fused `17408` `76.090 -> 72.740 ms` | r3 wall `+0.67%`, decode eval `+1.47%`, prompt neutral; cublas hot buckets slightly lower (`17408x5120@2048` `1424.346 -> 1393.866 ms`) | Keep default-off `GGML_CUDA_Q3K_PADDED_STORAGE=1` as H43 opt-in route/instrumentation, not default. Correctness slice passed (`MUL_MAT` storage route and CPY fail-closed), but split buffers, partial views, MMQ, and MoE remain uncovered. Next work must add padded-aware prefill/MMQ body or a broader decode route; for decode point timing set `GGML_CUDA_DISABLE_GRAPHS=1` | docs/research/experiments/E201_rocm_q3k_padded_storage_p1.md, build_logs/agent-workload/e201-rocm-q3k-padded-storage-p1.md, build_logs/agent-workload/e201-rocm-q3k-padded-storage-wall-cand-r3.diagnostics.md |
| 2026-05-24 | E201-P2a | ROCm Q3_K padded storage + MMQ tile loader | decode-biased short lane r3 `30.2390 TPS`, prompt `708.8467`, decode `31.1767`; MMQ point Q3_K `ncols=159` `252.526 ms` | padded storage + MMQ r3 `30.9884 TPS`, prompt `735.3667`, decode `31.9167`; active prompt-heavy r1 `11.8483 -> 12.0795 TPS`; MMQ point Q3_K `231.453 ms`, route `q3k_padded=1` | short-lane r3 wall `+2.48%`, decode eval `+2.37%`, prompt eval `+3.74%`; active r1 wall `+1.95%`; point `+8.34%` faster | Keep default-off opt-in route requiring both `GGML_CUDA_Q3K_PADDED_STORAGE=1` and `GGML_CUDA_Q3K_PADDED_STORAGE_MMQ=1`. This removes the earlier small-prompt MMQ fallback tax and is a real wall win, but not default-ready until split buffers, partial views, MoE, and broader storage semantics are covered. Large `ncols=2048` prefill still needs H42/body work | docs/research/experiments/E201_rocm_q3k_padded_storage_p1.md, build_logs/agent-workload/e201-rocm-q3k-padded-storage-mmq-p2.md, build_logs/agent-workload/e201-rocm-q3k-padded-storage-mmq-p2-wall-cand-r3.diagnostics.md, build_logs/agent-workload/e201-rocm-q3k-padded-storage-mmq-p2-active-cand-r1.diagnostics.md |
| 2026-05-24 | E202 | Q3_K gate-fast 6144 expansion | apples `12.3456` / rg `12.2928` (A1.2 guard baseline in current real-context lane) | apples `12.3814` / rg `12.3104` (A1.3 with `ncols_x==6144 || >8192`) | apples `+0.29%`; rg `+0.14%`; no new resource cliff (`5120/6144/17408` remain in `70/88/95` corridor in this run) | Keep as small positive/no-regression step; do not call generalized policy yet. Point-ms review caveat: MMVQ bucket means did not improve uniformly (`5120`/`6144` slower, `17408` near-tie), so treat this as system-level small win, not proven point-level kernel speedup. Require cross-model/cross-lane confirmation before broader promotion | docs/research/experiments/E202_e165_long_bottleneck_investigation.md, build_logs/agent-workload/e202-e165-a12c-baseline-apples-r1.diagnostics.md, build_logs/agent-workload/e202-e165-a12c-baseline-rg-r1.diagnostics.md, build_logs/agent-workload/e202-e165-a13-cand-apples-r1.diagnostics.md, build_logs/agent-workload/e202-e165-a13-cand-rg-r1.diagnostics.md, build_logs/agent-workload/e202-review-point-ms-comparison.md |
| 2026-05-24 | E203 | ROCm Q3_K transient staging reuse probe | E103/E192 route evidence: repeated staging exists, but persistent cache is too large and no temporal-locality proof existed yet | one diagnostic trace with new event-gap fields: repeated-key summary `repeats=1047`, `mean_gap=349.00`, `min=max=349`, no repeats with `gap<=128` | no TPS claim; structural rejection of the simple transient-reuse branch | Reject as the immediate next route. Repeated Q3_K staging is real, but the keys recur on a fixed long cadence rather than a short sibling burst, so a cheap same-step reuse cache is not the right next implementation. Escalate to H42 hot-shape direct route work | docs/research/experiments/E203_rocm_q3k_transient_staging_reuse_probe.md, build_logs/agent-workload/e203-rocm-q3k-transient-reuse-r1.server.log, build_logs/agent-workload/e203-rocm-q3k-transient-reuse-r1.diagnostics.md |
| 2026-05-24 | E204 | ROCm Q3_K hot-shape direct gate | E192 large-Q3_K cublas split shows route-body bottleneck, but the exact future direct-route surface still needed activation proof | fail-closed hot-shape gate matched `1140` route events on the practical lane, concentrated on `17408/5120/10240/6144` Qwen forms with `ncols=2048/1345` | no TPS claim; strong activation evidence for the next direct-route branch | Keep and advance. Unlike H41, this gate proves the future route is broad enough to matter. The next code branch should be a real shape-scoped direct `Q3_K x F16` prototype, still env-gated and validated by build + trace before speed claims | docs/research/experiments/E204_rocm_q3k_hotshape_direct_gate.md, build_logs/agent-workload/e204-rocm-q3k-hotshape-gate-r1.server.log, build_logs/agent-workload/e204-rocm-q3k-hotshape-gate-r1.diagnostics.md |
| 2026-05-24 | E204-R1 | ROCm Q3_K hot-shape direct prototype v0 | E204 gate proved activation surface (`1140` hot-shape matches) | env-gated override forced those matches onto current `mul_mat_q_direct_hotshape`; same-lane trace run was `6.18 TPS`, prompt `907.78`, decode `30.94` | strong negative on wall/prompt for the current direct-MMQ route | Reject the naive route transfer but keep the larger H42 direction open. This prototype proves the existing direct `mul_mat_q` path is not a drop-in replacement for the hot cublas Q3_K shapes; any continued H42 work needs a genuinely new shape-specialized kernel/topology, not another selector override | docs/research/experiments/E204_rocm_q3k_hotshape_direct_gate.md, build_logs/agent-workload/e204-rocm-q3k-hotshape-directproto-r1.server.log, build_logs/agent-workload/e204-rocm-q3k-hotshape-directproto-r1.diagnostics.md |
| 2026-05-24 | E204-R2 | ROCm Q3_K hot-shape direct prototype v1 narrow salvage | H42-v0 root-cause trace showed only one bucket was locally favorable on current MMQ: `10240x5120@2048` (`0.713x` vs E192 cublas split), while the other 7 hot buckets were slower | added exact H42 route filters (`MATCH_ROW_DIFF`, `MATCH_NE00`, `MATCH_NCOLS`) and isolated only `10240x5120@2048`; decisive trace showed exactly `144` route hits and no other hot bucket | selector salvage failed at lane level: trace control `7.6054 TPS` vs v1 trace `7.6028 TPS`; no-trace control `7.6054 TPS` vs v1 no-trace `7.5544 TPS` | Keep the exact filters only as instrumentation. The current MMQ body is exhausted as an H42 vehicle, even on the single locally favorable bucket. Next H42 work must change kernel/body topology for the dominant `17408x5120` family or remove `src0` staging without routing through today's Q8-staged MMQ path | docs/research/experiments/E204_rocm_q3k_hotshape_direct_gate.md, build_logs/agent-workload/e204-rocm-q3k-hotshape-directproto-v1-10240x5120-2048-r2.diagnostics.md, build_logs/agent-workload/e204-rocm-q3k-hotshape-directproto-v1-notrace-control-r1.diagnostics.md, build_logs/agent-workload/e204-rocm-q3k-hotshape-directproto-v1-notrace-10240x5120-2048-r1.diagnostics.md |
| 2026-05-24 | E200 | ROCm Q3_K padded storage inventory | current-tree Q3_K `MUL_MAT` correctness smoke passes for `m=16,n=1,k=256` and `m=1,n=64,k=256` on `ROCm0` | no runtime candidate; inventory/design gate only | no TPS claim; static map finds plain buffer `14`, split buffer `8`, async/view/copy `16`, dequant `3`, MMVQ vecdot `7`, MMQ `15`, MMVQ policy `10` touchpoints | Keep inventory and proceed only to env-gated P1/P2 correctness prototype. Do not attempt decode-only padded MMVQ or speed benchmark before Q3_K `MUL_MAT` correctness passes under padded storage | docs/research/experiments/E200_rocm_q3k_padded_storage_inventory.md, build_logs/agent-workload/e200-rocm-q3k-storage-inventory.md, build_logs/agent-workload/e200-rocm-q3k-mulmat-current-smoke.csv, build_logs/agent-workload/e200-rocm-q3k-mulmat-current-n64-smoke.csv |
| 2026-05-24 | E199 | ROCm Q3_K padded layout gate | E196 clean ROCm r3 `31.9233`, decode `32.3833`; Vulkan comparator r3 `40.8007`, decode `41.795` | no runtime candidate; analytic layout gate only | no TPS claim; 112-byte replacement overhead all Q3_K `+179.47 MiB` (`1.818%`); parity requires `1.5763x` local at optimistic `59.5%` share or `3.1228x` at conservative `32.0%` share | Reject quick paths and defer full storage project. Transient repack, duplicate padded copy, and vecdot-only 32-bit load rewrite are not valid transfers of Vulkan's packed32 route. The only plausible path is backend-private ROCm Q3_K padded storage with broad buffer/kernels correctness work | docs/research/experiments/E199_rocm_q3k_padded_layout_gate.md, build_logs/agent-workload/e199-rocm-q3k-padded-layout-gate.md |
| 2026-05-24 | E198 | ROCm MMVQ q8 activation cache | same-binary clean baseline r1 `31.9368`, decode `32.50`, prompt `634.43`, `0` errors | q8 cache r1 `31.8573`, decode `32.405`, prompt `632.375`, `0` errors; trace gate `303` hits / `777` misses | wall `-0.25%`, decode `-0.29%`; cache hit rate `28.1%` but buffers only `11.5-39.2 KB` | Reject and revert. Vulkan-like q8 activation reuse exists for `attn_norm-*` and `attn_post_norm-*`, but it is not a dominant clean-wall bottleneck under HIP graph capture. Do not repeat q8 activation-cache-only probes without a fresh synchronized trace proving `quantize_row_q8_1_cuda` is a large node-time share | docs/research/experiments/E198_rocm_mmvq_q8_activation_cache.md, build_logs/agent-workload/e198-rocm-mmvq-q8-cache-build.log, build_logs/agent-workload/e198-rocm-mmvq-q8-cache-trace-r1.server.log, build_logs/agent-workload/e198-rocm-current-baseline-r1.diagnostics.md, build_logs/agent-workload/e198-rocm-mmvq-q8-cache-r1.diagnostics.md |
| 2026-05-24 | E197 | ROCm Q3_K wave64 topology gate | E196 clean ROCm r3 `31.9233`, decode `32.3833`; hot Q3_K resource buckets `676.110/554.893/415.253 ms` | wave64 clean r1 `31.6788`, decode `32.365`, `0` errors; hot Q3_K buckets `681.567/557.519/418.187 ms`, block `(64,1,1)` | wall `-0.77%`; local hot buckets `+0.47%` to `+0.81%` slower | Reject and revert. Route activation worked and the build passed, but wave64 did not lower regs/occupancy or timing. Removing the explicit cross-warp reduction is not the current limiter; keep the baseline `(32,2,1)` Q3_K small-k topology and avoid wave64/row-warp repeats without a new measured load-pressure signal | docs/research/experiments/E197_rocm_q3k_wave64_topology_gate.md, build_logs/agent-workload/e197-wave64-vs-e196-trace-compare.md, build_logs/agent-workload/e197-wave64-q3k-resource-summary.md, build_logs/agent-workload/e197-rocm-q3k-wave64-clean-r1.diagnostics.md |
| 2026-05-23 | E196 | ROCm decode route recapture | current clean ROCm r3 `31.9233`, decode `32.3833 tok/s` | current clean Vulkan r3 `40.8007`, decode `41.795 tok/s`; ROCm route trace Q3_K fused/direct/mul_q split `56.95%/31.33%/11.72%` | backend gap `+27.81%` for Vulkan; required ROCm decode speedup about `1.278x` | Keep diagnostic. H39 remains Q3_K route-body dominated; next ROCm candidate must be topology-level Q3_K work, not generic fusion, launch/graph toggles, static SWIGLU specialization, lower-VGPR-only variants, direct-only nwarps, pair-dot/preload, or q8 layout as standalone patches | docs/research/experiments/E196_rocm_decode_route_recapture.md, build_logs/agent-workload/e196-rocm-decode-clean-r3.diagnostics.md, build_logs/agent-workload/e196-vulkan-decode-clean-r3.diagnostics.md, build_logs/agent-workload/e196-current-rocm-vulkan-decode-route-delta-q3k.md |
| 2026-05-23 | E195 | ROCm Q3_K static SWIGLU no-bias gate | clean H39 r1 `31.9110`, decode `32.45`; resource fused Q3_K `580.240 ms` | candidate r1 `30.6142`, decode `31.11`; resource fused Q3_K `580.369 ms` | wall `-4.06%`, decode `-4.13%`; local fused Q3_K tie/slightly worse despite `ncols_x=5120` regs `84 -> 46` | Reject and revert. Lower VGPR/occupancy counters did not translate to lower fused-Q3 time or wall speed; do not pursue static branch-removal micro-specializations without instruction-level evidence | docs/research/experiments/E195_rocm_q3k_static_swiglu_nobias_gate.md, build_logs/agent-workload/e195-static-swiglu-resource-compare.md, build_logs/agent-workload/e195-rocm-q3k-static-swiglu-cand-clean-r1.diagnostics.md |
| 2026-05-23 | E194 | ROCm RDNA4 `sdot4` primitive gate | current RDNA4 `sudot4(true,true)` path builds | temporary `sdot4` path fails build on `gfx1201`: `needs target feature dot1-insts` | no runtime TPS; compile gate fail | Reject and revert. Keep the existing RDNA4 `sudot4(true,true)` primitive; revisit only as a compiler/target-feature gate before runtime benchmarking | docs/research/experiments/E194_rocm_rdna4_sdot4_primitive_gate.md, build_logs/agent-workload/e194-sdot4-build.log |
| 2026-05-23 | E193 | ROCm L1 `--no-mmap` residency gate | same-session control r1 `12.7743`, prompt `1243.96`, decode `31.77` | `--no-mmap` r1 `12.6940`, prompt `1234.43`, decode `31.65` | `-0.63%` aggregate, prompt `-0.77%`, decode `-0.38%` | Reject. CPU fallback `--no-mmap` lesson does not transfer to full-offload ROCm L1; current wall remains Q3_K route/staging/GEMM, not model mmap paging | docs/research/experiments/E193_rocm_l1_nommap_residency_gate.md, build_logs/agent-workload/e193-l1-control-r1.diagnostics.md, build_logs/agent-workload/e193-l1-nommap-r1.diagnostics.md |
| 2026-05-23 | E192 | ROCm Q3_K cuBLAS split recapture | E191 route finding: real-context `MUL_MAT forward` dominated by `cublas_backend q3_K` (`3891.530 ms`, `78.70%`) | diagnostic split only: Q3_K split `5213.358 ms`, `src0_convert_ms=1637.070`, `src1_ms=364.309`, `gemm_ms=3203.883` | no speed candidate; route budget says conversion-only is insufficient for all top shapes | Keep diagnostic. H35 remains alive, but only as a large route branch: new non-persistent fused/direct Q3_K x F16 route or graph-scheduling change. Do not repeat fp16 cache, existing-MMQ forcing, compute16, hipBLASLt, or ubatch sweeps | docs/research/experiments/E192_rocm_q3k_cublas_split_recapture.md, build_logs/agent-workload/e192-rocm-q3k-cublas-split-r1.diagnostics.md |
| 2026-05-23 | E191 | ROCm post-pairdot bottleneck recapture | clean post-E190 default code, real-context trace | diagnostic trace only: `6.8100 TPS`, prompt `1045.3`, decode `29.28`, prompt tokens `7489`; parsed `MUL_MAT forward` `4944.803 ms` | no speed candidate; route map changed from MMVQ-local to large prompt Q3_K wall bottleneck | Keep diagnostic. E190's local MMVQ win did not move wall because real-context lane is dominated by `cublas_backend q3_K`; split follow-up should target H35 large-Q3 route before another MMVQ micro-probe | docs/research/experiments/E191_rocm_post_pairdot_bottleneck_recapture.md, build_logs/agent-workload/e191-rocm-postpairdot-trace-r1.diagnostics.md |
| 2026-05-23 | E190 | ROCm Q3_K fused pair-dot probe | paired real-context control r3 `12.9580`, decode mean `31.4433`, prompt mean `1284.85`; local resource bucket `615.144 ms` | pair-dot r3 `12.8560`, decode mean `31.3267`, prompt mean `1271.2333`; follow-up host-gated pairdot-off trace `7.6747 TPS` vs pairdot-on `7.6684 TPS` | original wall `-0.79%`, decode `-0.37%`, prompt `-1.06%`; follow-up near-tie despite fused regs `95 -> 84` when pair-dot is disabled | Reject as optimization direction; keep only the experimental host-side disable knob. Pair-dot on/off A/B now shows that even lower VGPR pressure does not create a point-ms or wall win, so the next Q3_K branch must change route-body/layout economics rather than another shared-`q8_1` helper tweak | docs/research/experiments/E190_rocm_q3k_fused_pairdot_probe.md, build_logs/agent-workload/e190-rocm-q3k-pairdot-control-realctx-r3.diagnostics.md, build_logs/agent-workload/e190-rocm-q3k-pairdot-cand-realctx-r3.diagnostics.md, build_logs/agent-workload/e190-rocm12k-pairdot-on-trace-r1.diagnostics.md, build_logs/agent-workload/e190-rocm12k-pairdot-off-trace-r1.diagnostics.md |
| 2026-05-23 | E189 | ROCm Q3_K fused pair-dot budget gate | E187 L1 r3 `12.4256`; prompt/decode split `6069.3967/4197.9733 ms` | no runtime candidate yet | analytic only: `+2%` decode kernel projects `1.0081x` wall; `+5%` projects `1.0199x` | Design gate only. Most plausible current H39 route-body follow-up is a streaming Q3_K fused pair-dot, but it must pass resource/timing gate before any r3 benchmark | docs/research/experiments/E189_rocm_q3k_fused_pairdot_budget_gate.md |
| 2026-05-23 | E188 | L1 route evidence + fusion control | baseline r3 `12.4256`, decode mean `30.49`; sync-trace run `10.76` diagnostic | disable-fusion r3 `12.1909`, decode mean `30.0167` | disable-fusion `-1.89%` aggregate on paired r3 | Keep as gate evidence with resolved verdict. Synctrace confirms active Q3_K direct/fused route (`ncols_dst=1`, `small_k=1`, `nwarps=2`); disable-fusion is negative and remains only a control path | docs/research/experiments/E188_l1_route_evidence_and_fusion_control.md, build_logs/agent-workload/e187-l1-baseline-synctrace-r1.server.log, build_logs/agent-workload/e188-l1-disablefusion-r3.diagnostics.md |
| 2026-05-23 | E187 | Route-chain L1 baseline lock | no prior locked baseline for this guided cycle | r1 `11.8389`; r3 `12.4256`; resource run `12.07` | baseline establishment, no candidate delta | Keep. Established clean L1 control with r3 stability and MMVQ resource snapshot for next stack tests | docs/research/experiments/E187_route_chain_l1_baseline_lock.md, build_logs/agent-workload/e187-l1-baseline-r3.diagnostics.md, build_logs/agent-workload/e187-l1-baseline-resources-r1.server.log |
| 2026-05-23 | E186 | Neutral/small-plus route-chain audit | no runtime benchmark baseline (documentation audit) | no benchmark candidate (documentation audit) | no TPS claim | Keep audit. Consolidated 22 neutral/small-plus experiments into bottleneck-shift map, separated "not squeezed enough" vs low-ceiling paths, and defined route-chain protocol to test sequential bottleneck acceleration instead of single-knob wins | docs/research/archive/2026-05-fast-probe-cycle/NEUTRAL_SMALL_PLUS_AUDIT.md, docs/research/archive/2026-05-fast-probe-cycle/ROUTE_CHAIN_FOLLOWUP_PLAN.md |
| 2026-05-22 | E185 | DFlash speed gate ROCm q3 4k | cold `spec=none` `25.93`; reuse baseline `25.09` | cold DFlash ext-draft `2.96`; cold DFlash self-draft `1.69`; reuse DFlash self-draft `1.71` | large regressions: `0.114x` to `0.068x` (`-88.6%` to `-93.2%`) | Reject speed claim. Current DFlash path is substantially slower on this lane; external-draft run also showed repeated decode init failures (`failed to initialize batch`, `ret=-1`). Status: closed 2026-09-24 — DFlash was rejected (its draft path cost more VRAM than MTP at long context) and removed from the tree; history kept, see docs/local/CLEANUP_2026-09-24.md for the removal | docs/research/experiments/E185_dflash_speed_gate_rocm_q3_4k.md, build_logs/agent-workload/e185-rocm4k-short-spec-none-r1.diagnostics.md, build_logs/agent-workload/e185-rocm4k-short-dflash-r1.diagnostics.md, build_logs/agent-workload/e185-rocm4k-short-dflash-selfdraft-r1.diagnostics.md, build_logs/agent-workload/e185-rocm4k-reuse-spec-none-r1.diagnostics.md, build_logs/agent-workload/e185-rocm4k-reuse-dflash-selfdraft-r1.diagnostics.md |
| 2026-05-22 | E184 | DFlash runtime e2e smoke | no benchmark baseline (runtime gate) | no benchmark candidate (runtime gate) | no TPS claim | Keep runtime gate. DFlash server launched with draft model, `/health` and `/completion` passed, response carried `speculative.type=dflash`, and shutdown left no stray server process. Status: closed 2026-09-24 — DFlash was rejected (its draft path cost more VRAM than MTP at long context) and removed from the tree; history kept, see docs/local/CLEANUP_2026-09-24.md for the removal | docs/research/experiments/E184_dflash_runtime_e2e_smoke.md |
| 2026-05-22 | E183 | DFlash parser hardening and tests | no runtime benchmark baseline (parser gate) | no benchmark candidate (parser gate) | no TPS claim | Keep hardening pass. Added cross-field DFlash parse validation (`n-min<=n-max`, `accept-low<=accept-high`) and expanded `test-arg-parser` with DFlash positive/negative coverage. Status: closed 2026-09-24 — DFlash was rejected (its draft path cost more VRAM than MTP at long context) and removed from the tree; history kept, see docs/local/CLEANUP_2026-09-24.md for the removal | docs/research/experiments/E183_dflash_parser_hardening_and_tests.md, common/arg.cpp, tests/test-arg-parser.cpp |
| 2026-05-22 | E182 | DFlash phase1-4 integration pass | no runtime benchmark baseline (integration gate) | no benchmark candidate (integration gate) | no TPS claim | Keep integration pass. DFlash now has draft-backed runtime path, optional CUDA/HIP helper hooks, server adaptive depth controller, and GUI mode wiring across launch/benchmark flows. Status: closed 2026-09-24 — DFlash was rejected (its draft path cost more VRAM than MTP at long context) and removed from the tree; history kept, see docs/local/CLEANUP_2026-09-24.md for the removal | docs/research/experiments/E182_dflash_phase1_to_phase4_integration.md, common/common.h, common/arg.cpp, common/speculative.cpp, include/llama.h, src/llama-context.cpp, ggml/include/ggml-cuda.h, ggml/src/ggml-cuda/ggml-cuda.cu, tools/server/server-context.cpp, gui/llama_gui.py, gui/server_tab.py, gui/benchmark_tab.py, gui/build_tab.py |
| 2026-05-22 | E181 | DFlash phase-0 CLI skeleton | no runtime baseline (implementation gate) | no benchmark candidate (implementation gate) | no TPS claim | Keep phase-0. Added `--spec-type dflash` enum/CLI wiring and explicit fail-closed runtime path so DFlash is visible but cannot silently run without full implementation. Status: closed 2026-09-24 — DFlash was rejected (its draft path cost more VRAM than MTP at long context) and removed from the tree; history kept, see docs/local/CLEANUP_2026-09-24.md for the removal | docs/research/experiments/E181_dflash_phase0_cli_skeleton.md, common/common.h, common/arg.cpp, common/speculative.cpp |
| 2026-05-22 | E180 | H39 Q3_K q8_1 x4 transient layout gate | r3 control `12.1378 TPS` / decode mean `27.93 tok/s` (`r1 11.7534`) | r3 candidate `12.0940 TPS` / decode mean `28.00 tok/s` (`r1 11.8823`) | r1 looked `+1.10%`, but r3 pair was `-0.0438 TPS` (`0.9964x`) | Reject and revert. Isolated q8_1 x4 transient layout did not hold wall gain after r3 confirmation; keep baseline path unchanged | docs/research/experiments/E180_rocm_q3k_q8x4_layout_gate.md, build_logs/agent-workload/e180-rocm-q3k-q8x4-control-r3.diagnostics.md, build_logs/agent-workload/e180-rocm-q3k-q8x4-cand-r3.diagnostics.md |
| 2026-05-22 | E179 | H39 Q3_K direct nwarps4 split | E177 control r1 `29.5387 TPS` / `31.97 tok/s`; Q3_K direct ncols1 `271.708 ms`, block `(32,2,1)`, regs `88` | direct-only nwarps4 r1 `28.2361 TPS` / `30.46 tok/s`; direct ncols1 `315.459 ms`, block `(32,4,1)`, regs `45`, occ `100%` | wall `-4.41%`; decode `-4.72%`; direct local `+16.1%` slower | Reject and revert. Lower VGPR / higher occupancy loses to reduced row-grid granularity and scheduling cadence; future Q3_K route must preserve grid width or reduce real work | docs/research/experiments/E179_rocm_q3k_direct_nwarps4_split.md, build_logs/agent-workload/e179-h39-rocm-q3-direct-nwarps4-trace-r1.server.log |
| 2026-05-22 | E178 | H39 Q3_K small_k negative control | E177 control r1 `29.5387 TPS` / `31.97 tok/s` | `GGML_MMVQ_QWEN_DISABLE_SMALL_K=1` r1 `26.2521 TPS` / `28.16 tok/s` | wall `-11.12%`; decode `-11.92%` | Reject. Keep E151 RDNA4 Qwen-hot `small_k`; row batching is necessary, not the residual bottleneck | docs/research/experiments/E178_rocm_q3k_smallk_negative_control.md, build_logs/agent-workload/e178-h39-rocm-disable-smallk-r1.diagnostics.md |
| 2026-05-22 | E177 | H39 RDNA4 Q4_K nwarps1 | same-session control r1 `29.5387 TPS` / `31.97 tok/s`; Q4_K bucket `79.060 ms`, avg `0.1098 ms`, regs `62`, block `(32,8,1)` | Q4_K nwarps1 r1 `29.2799 TPS` / `31.69 tok/s`; Q4_K bucket `78.250 ms`, avg `0.1087 ms`, regs `25`, block `(32,1,1)` | wall `-0.88%`; local Q4_K only `~1.01x` faster, below required local speedup | Reject and revert. Upstream RDNA3 Q4_K nwarps1 signal does not transfer to RDNA4/Qwen3.6-Q3_K_S H39; Q4_K is secondary and barely improves locally | docs/research/experiments/E177_rocm_rdna4_q4k_nwarps1_probe.md, build_logs/agent-workload/e177-h39-rocm-q4k-nwarps1-trace-r1.server.log |
| 2026-05-22 | E176 | H39 f32 M-RoPE MMVF 16/24 | same-build no-env control r1 `30.0378 TPS` / `32.44 tok/s`; target cublas shapes total `61.955 ms` in E169 | MMVF 16/24 r1 `29.0836 TPS` / `31.47 tok/s`; target shapes improved locally to `25.651 ms` and `19.917 ms` | wall `-3.18%`; target local `1.31x-1.42x` faster but only `~2.11%` trace share | Reject and revert. The route activation works and improves tiny f32 M-RoPE GEMMs, but the share is too small and same-build wall TPS regressed | docs/research/experiments/E176_rocm_f32_mrope_mmvf_gate.md, build_logs/agent-workload/e175-rocm-mmvf-f32-16-24-trace-r1.server.log |
| 2026-05-22 | E173 | H39 RMS block-size gate | same-session control r1 `28.8451 TPS` / `31.19 tok/s`; E169 default RMS `5120,1,1,1` avg `0.0778 ms` | block256 r1 `28.1982 TPS` / `30.42 tok/s`; block512 r1 `28.7389 TPS` / `31.04 tok/s`; block256 RMS avg `0.0915 ms` | block256 `-2.24%` aggregate and `+17.6%` slower main RMS bucket; block512 `-0.37%` aggregate | Reject and revert. Smaller RMS blocks increase per-thread loop/reduction cost on the dominant one-token `5120` row; simple RMS block-size retuning does not have the needed local speedup | docs/research/experiments/E173_rocm_rms_block_size_gate.md, build_logs/agent-workload/e171-rocm-rms-block256-trace-r1.server.log |
| 2026-05-22 | E171 | H40 DFlash integration preparation | no runtime baseline (planning-only) | no candidate run (planning-only) | no TPS claim | Keep prep package. Added staged DFlash port plan with explicit vendoring map, phase gates, and ROCm-safe rollout order so implementation can start immediately after active ROCm tuning branch finishes. Status: closed 2026-09-24 — DFlash was rejected (its draft path cost more VRAM than MTP at long context) and removed from the tree; the prep plan and its experiment stub were deleted with the removal; history kept, see docs/local/CLEANUP_2026-09-24.md for the removal | docs/research/HYPOTHESES.md |
| 2026-05-22 | E170 | H39 Q3_K MMVQ VDR2 | E151 best r3 `30.3145 TPS` / `32.2467 tok/s`; E163 dominant fused `0.355 ms`, `84 regs`, `87.5% occ` | VDR2 r1 `26.8812 TPS` / `28.90 tok/s`; dominant fused `0.409 ms`, `141 regs`, `56.25% occ` | aggregate `-11.33%`; decode `-10.38%`; dominant fused bucket `+15.2%` slower | Reject and revert. Larger per-thread Q3_K fragment size halves scheduling granularity but pushes the fused FFN kernel into a register cliff; direct kernels also slow despite higher nominal occupancy | docs/research/experiments/E170_rocm_q3k_mmvq_vdr2.md, build_logs/agent-workload/e170-rocm-decode-q4-q3-vdr2-r1.diagnostics.md, build_logs/agent-workload/e170-rocm-decode-q4-q3-vdr2-resources-r1.server.log |
| 2026-05-22 | E169 | H39 post-E151 route gate | no speed claim | decode-only sync trace: `MUL_MAT` `54.20%`, Q3_K fused `20.18%`, Q3_K direct `19.67%`, `RMS_NORM+ROPE+SET_ROWS` `11.67%`, FA `1.53%` | diagnostic only | Keep as planning gate. Secondary RMS/ROPE fusion has limited standalone ceiling; next high-ceiling branch must change Q3_K topology across fused and direct buckets rather than more local dot-loop tweaks | docs/research/experiments/E169_rocm_decode_poste151_route_gate.md, build_logs/agent-workload/e169-rocm-decode-q4-poste151-opshare-r1.server.log |
| 2026-05-22 | E168 | H39 Q3_K streaming vec-dot | E151 best r3 `30.3145 TPS` / `32.2467 tok/s`; E163 fused `5120->8704` `0.355 ms`, `84 regs` | streaming-dot r1 `28.4937 TPS` / `30.80 tok/s`; fused `5120->8704` `0.362 ms`, `84 regs` | aggregate `-6.01%` vs best; total parsed MMVQ `1075.567 -> 1087.373 ms` | Reject and revert. Streaming q8 values removed local arrays but did not reduce fused-register count and slowed the highest-share Q3_K buckets; original helper is already scalarized well enough | docs/research/experiments/E168_rocm_q3k_streaming_vecdot.md, build_logs/agent-workload/e168-rocm-decode-q4-q3-streaming-dot-r1.diagnostics.md, build_logs/agent-workload/e168-rocm-decode-q4-q3-streaming-dot-resources-r1.server.log |
| 2026-05-22 | E167 | H39 Q3_K small-k row-warp | E151 best r3 `30.3145 TPS` / `32.2467 tok/s`; E163 fused `5120->8704` `0.355 ms` | row-warp r1 `27.2886 TPS` / `29.37 tok/s`; fused `5120->8704` `0.383 ms`; fused `17408->2560` `0.242 ms` | aggregate `-9.98%` vs best; total parsed MMVQ `1075.567 -> 1133.910 ms` | Reject and revert. Removing shared cross-warp reduction and reaching 100% occupancy lost more from reduced K-split latency hiding than it saved; Q3_K small-k should keep the current K-split route | docs/research/experiments/E167_rocm_q3k_smallk_rowwarp.md, build_logs/agent-workload/e167-rocm-decode-q4-q3-rowwarp-r1.diagnostics.md, build_logs/agent-workload/e167-rocm-decode-q4-q3-rowwarp-resources-r1.server.log |
| 2026-05-22 | E166 | H39 Q3_K fused pair-dot | E151 best r3 `30.3145 TPS` / `32.2467 tok/s`; E163 dominant fused bucket `0.355 ms`, `84 regs` | paired-dot r3 `29.84 TPS`; eval `31.11/32.10/31.98 tok/s`; resource trace dominant fused bucket `0.362 ms`, `95 regs` | aggregate `-1.57%` vs best; dominant fused bucket slower despite occupancy `87.5% -> 100%` | Reject and revert. Reusing `q8_1` activation loads in a paired Q3_K dot raised register pressure and did not improve the highest-share fused bucket; future interleave helpers need shape-level win before r3 promotion | docs/research/experiments/E166_rocm_q3k_fused_pair_dot.md, build_logs/agent-workload/e166-rocm-decode-q4-q3-fused-pair-dot-r3.diagnostics.md, build_logs/agent-workload/e166-rocm-decode-q4-q3-fused-pair-dot-resources-r1.server.log |
| 2026-05-22 | E165 | H39 Q3_K fused preload-y | post-revert clean r1 `28.8295 TPS` / `31.18 tok/s` | preload-y r1 `29.1718 TPS` / `31.26 tok/s`; resource trace dominant fused bucket `0.355 -> 0.376 ms` | runtime noise; dominant fused bucket slower; regs `84 -> 136`, occupancy `87.5% -> 68.75%` | Reject and revert. Preloading shared `q8_1` activation looked plausible but raised live values/register pressure enough to lose occupancy; future fused Q3_K probes need resource gate before r3 | docs/research/experiments/E165_rocm_q3k_fused_preload_y.md, build_logs/agent-workload/e165-rocm-decode-q4-q3-fused-preload-y-r1.diagnostics.md, build_logs/agent-workload/e165-rocm-decode-q4-q3-fused-preload-y-resources-r1.server.log |
| 2026-05-22 | E164 | H39 Q3_K direct rpb4 | post-revert clean r1 `28.8295 TPS` / `31.18 tok/s`; E163 direct main bucket `0.156 ms` | direct-rpb4 r1 `28.6520 TPS` / `30.96 tok/s`; direct main bucket `0.160 ms` | decode `-0.71%` vs same-session clean; local direct buckets slower despite higher occupancy | Reject and revert. Larger row packing improved reported occupancy but cut grid-level latency hiding; row-packing probes must require shape-level timing improvement, not just better occupancy | docs/research/experiments/E164_rocm_q3k_direct_rpb4.md, build_logs/agent-workload/e164-rocm-decode-q4-direct-rpb4-r1.diagnostics.md, build_logs/agent-workload/e164-rocm-decode-q4-direct-rpb4-resources-r1.server.log |
| 2026-05-22 | E163 | H39 MMVQ resource trace | no speed claim | `GGML_TRACE_MMVQ_RESOURCES=1` added; clean trace: fused Q3_K `84 regs` / `512 B shared` / `56 waves`; direct Q3_K `88 regs` / `256 B shared` / `56 waves` | diagnostic only | Keep diagnostic infrastructure. H39 MMVQ is not shared-memory limited; future fused/direct Q3_K probes should gate on regs, occupancy, and shape-level timing before promotion | docs/research/experiments/E163_rocm_mmvq_resource_trace.md, build_logs/agent-workload/e163-rocm-decode-q4-mmvq-resources-r1.server.log |
| 2026-05-22 | E162 | H39 fused MMVQ SWIGLU specialization | E161 clean r3 `30.1073 TPS` / `32.03 tok/s`; E151 promoted r3 `30.3145 TPS` / `32.2467 tok/s` | fast SWIGLU no-bias r1 `28.0887 TPS` / `30.33 tok/s` | decode `-5.31%` vs E161 clean | Reject and revert. Compile-time branch removal in fused MMVQ likely hurt resource/scheduling enough to lose; future fused-MMVQ work needs resource evidence before specialization | docs/research/experiments/E162_rocm_fused_mmvq_swiglu_specialization.md, build_logs/agent-workload/e162-rocm-decode-q4-fast-swiglu-r1.diagnostics.md |
| 2026-05-22 | E161 | H39 Q3_K microprobe audit | clean E151 policy r3 `30.1073 TPS` / `32.03 tok/s` on active H39 | bit-ops+rpb2 r3 `30.1884 TPS` / `32.12 tok/s`; bit-ops+rpb1 r3 `28.3481 TPS` / `30.05 tok/s` | bit-ops tied/noise `+0.28%` decode; rpb1 regressed `-6.18%` decode vs clean | Reject the uncommitted micro stack for default. E158 `rows_per_block=1` was C01-only and loses the active H39/E151 route; E157 bit-ops are not significant on the active lane. Source returned to E151/E152 code before continuing | docs/research/experiments/E161_rocm_q3k_microprobe_audit.md, build_logs/agent-workload/e161-rocm-decode-q4-dirty-scalebitops-rpb1-r3.diagnostics.md, build_logs/agent-workload/e161-rocm-decode-q4-scalebitops-rpb2-r3.diagnostics.md, build_logs/agent-workload/e161-rocm-decode-q4-cleanpost-rpb2-r3.diagnostics.md |
| 2026-05-22 | E160 | H39 Q3_K MMVQ wrapper modulo-hoist probe | E159 post-revert r1 `28.7343 TPS` / decode `29.635`; E158 r3 `28.9509` / decode `29.7217` | hoist r1 `29.0879 TPS` / decode `29.945`; hoist r3 `28.9219 TPS` / decode `29.7033` | r1 looked `+1.23%`, but r3 vs E158 was `-0.10%` aggregate and `-0.06%` decode | Reject and revert. One-run uplift was not stable; post-revert sanity returned to `28.79 TPS` on the same C01 lane contract. Superseded by E161 active-lane audit. | ggml/src/ggml-cuda/vecdotq.cuh, build_logs/agent-workload/c01-e160-q3k-wrapper-hoist-r1.diagnostics.md, build_logs/agent-workload/c01-e160-q3k-wrapper-hoist-r3.diagnostics.md, build_logs/agent-workload/c01-e160-postrevert-rpb1-r1.diagnostics.md |
| 2026-05-22 | E159 | H39 Q3_K MMVQ RDNA4 nwarps=3 midpoint probe | E158 r1 `28.8222 TPS` / decode `29.72` | nwarps3 r1 `26.6919 TPS` / decode `27.62` | aggregate `-7.39%`; decode `-7.07%` | Reject and revert. Midpoint between `nwarps=2` and `nwarps=4` is not viable on this lane; post-revert recovery run returned to `28.73 TPS` (`c01-e159-postrevert-rpb1-r1`). | ggml/src/ggml-cuda/mmvq.cu, build_logs/agent-workload/c01-e158-q3k-rpb1-r1.diagnostics.md, build_logs/agent-workload/c01-e159-q3k-nwarps3-r1.diagnostics.md, build_logs/agent-workload/c01-e159-postrevert-rpb1-r1.diagnostics.md |
| 2026-05-22 | E158 | H39 Q3_K MMVQ RDNA4 rows-per-block policy | E157 r3 `28.9231 TPS` / decode `29.6967` on C01 | q3_k `rows_per_block=1` r3 `28.9509 TPS` / decode `29.7217` on C01 | C01 aggregate `+0.10%`; decode `+0.08%` | Superseded/rejected for active default by E161. On active H39, the same stack dropped to `30.05 tok/s` vs clean E151 policy `32.03 tok/s`; keep `rows_per_block=2` for RDNA4 Q3_K small-k | build_logs/agent-workload/c01-q3k-scalebitops-r3.diagnostics.md, build_logs/agent-workload/c01-e158-q3k-rpb1-r3.diagnostics.md, docs/research/experiments/E161_rocm_q3k_microprobe_audit.md |
| 2026-05-22 | E157 | H39 Q3_K MMVQ scale decode bit-ops | rollback clean r3 `28.6873 TPS` / decode `29.4583` on C01 | bit-ops r3 `28.9231 TPS` / decode `29.6967` on C01 | C01 aggregate `+0.82%`; decode `+0.81%` | Hold/reject for active default by E161. Active H39 rerun was only `32.03 -> 32.12 tok/s`, within noise, so source remains reverted. Can be reconsidered only with a stronger paired active-lane confirmation | build_logs/agent-workload/rollback-postcheck-c01-r3.diagnostics.md, build_logs/agent-workload/c01-q3k-scalebitops-r3.diagnostics.md, docs/research/experiments/E161_rocm_q3k_microprobe_audit.md |
| 2026-05-22 | E152 | H39 post-E151 residual trace | E149 sync trace diagnostic | E152 post-E151 sync trace diagnostic | no speed claim | Keep E151; use E152 only as topology evidence. Post-E151 trace confirms RDNA4 Q3_K `nwarps=2` / `small_k=1` and residual Q3_K MMVQ remains fused `64.62%` / direct `35.38%` of parsed Q3_K time. Route-delta parser was fixed to normalize MMVQ `grid.x * block.y` for `small_k ncols_dst=1`; next work should target a larger fused/direct Q3_K decode branch | docs/research/experiments/E152_rocm_poste151_residual_trace.md, build_logs/agent-workload/e152-rocm-decode-q4-poste151-synctrace-mt16-r1.diagnostics.md, build_logs/agent-workload/e152-rocm-vulkan-decode-route-delta-q3k.md, build_logs/agent-workload/e152-poste151-vs-e149-sync-compare.md |
| 2026-05-22 | E151 | H39 RDNA4 Q3_K MMVQ `nwarps=2` | clean post-rebuild r3 `28.1123 TPS` / `29.77 tok/s` | Q3_K `nwarps=2` r3 `30.3145 TPS` / `32.2467 tok/s` | decode `+8.32%`; aggregate `+7.83%` | Keep. Restores a current RDNA4 Q3_K MMVQ launch policy that lets Qwen-hot small-k use two warps/two rows per block. Real `llama-server` sanity passed with normal thinking text and no repeated-symbol corruption. Remaining Vulkan q4 decode gap is about `1.27x`; next trace should measure the post-E151 residual Q3_K fused/direct split | docs/research/experiments/E151_rocm_q3k_mmvq_warps2_decode.md, build_logs/agent-workload/e151-rocm-decode-q4-cleanpost-r3.diagnostics.md, build_logs/agent-workload/e151-rocm-decode-q4-q3warps2-r3.diagnostics.md, build_logs/agent-workload/e151-rocm-decode-q4-q3warps2-live-sanity-r1.diagnostics.md |
| 2026-05-22 | E150 | H39 ROCm fusion-disable gate | clean `28.1374 TPS` / `30.08 tok/s` | `GGML_CUDA_DISABLE_FUSION=1` `26.6406 TPS` / `28.61 tok/s` | decode `-4.89%`; aggregate `-5.32%` | Reject disabling fusion. The fused Q3_K MMVQ path is helpful, but E149 says it is still the main ROCm decode target; next audit/optimize fused FFN Q3_K shapes, not removal | docs/research/experiments/E150_rocm_decode_fusion_gate.md, build_logs/agent-workload/e150-rocm-decode-q4-clean-r1.diagnostics.md, build_logs/agent-workload/e150-rocm-decode-q4-disablefusion-r1.diagnostics.md |
| 2026-05-22 | E149 | H39 ROCm decode parity audit | E116 ROCm q4 `29.1685 TPS` / `29.625 tok/s` | E116 Vulkan q4/f16 `39.8801-40.2753 TPS` / `40.8683-41.2283 tok/s` | target gap about `1.38x` decode eval | Open H39; no runtime code. Fresh ROCm non-sync trace: `MUL_MAT forward 77.84%`, `RMS_NORM+ROPE+SET_ROWS 3.26%`; sync companion: `MUL_MAT forward+fused 53.80%`, `RMS_NORM+ROPE+SET_ROWS 11.83%`; Vulkan comparator: Q3_K matvec routes `70.05%`, `ROPE+SET_ROWS 0.60%`; graph-disable control tied. Route-delta tool finds decode-only Q3_K ROCm `mul_mat_vec_q_fused 63.78%` / direct `36.22%`; first code audit should target fused FFN Q3_K shapes `m=17408,n=1,k=5120` and `m=5120,n=1,k=17408` | docs/research/experiments/E149_rocm_decode_parity_audit.md, docs/research/VULKAN_ROCM_DECODE_ANALYSIS.md, scripts/research/rocm_vulkan_decode_route_delta.py, build_logs/agent-workload/e149-rocm-decode-q4-trace-r1.server.log, build_logs/agent-workload/e149-rocm-decode-q4-synctrace-mt16-r1.server.log, build_logs/agent-workload/e149-vulkan-decode-q4-perflog-r1.server.log, build_logs/agent-workload/e149-rocm-vulkan-decode-route-delta-q3k.md |
| 2026-05-12 | E001 | H02 analytic gate | 9.85 | 16.23 (projected) | +64.7% (projected) | Proceed to microbench | docs/research/experiments/E001_H02_analytic_gate.md |
| 2026-05-12 | E001-R1 | H02 runtime ub480 no-prime A/B | 9.9270 | 9.9056 | -0.22% | Revert; zero draft coverage | docs/research/experiments/E001_H02_analytic_gate.md |
| 2026-05-12 | E002 | H08 historical ub824/832 cliff | 10.17 | 3.60 | -64.6% | Superseded as current target | docs/research/experiments/E002_H08_measured_ubatch_cliff.md |
| 2026-05-12 | E002-R1 | H08 current ub480/490 boundary | 9.9751 | 0.0000 | fail at 490+ | Use ub480 as current best; target 480/490 | docs/research/experiments/E002_H08_measured_ubatch_cliff.md |
| 2026-05-12 | E007 | H08 ub490 physical cap recon | 4.0122 | 9.7788 | +143.7% vs ub490 cliff | Candidate fix: cap physical n_ubatch to 480 | docs/research/experiments/E007_H08_current_ub480_490_recon.md |
| 2026-05-12 | E003 | ngram formula vs observed | 9.43 / 9.85 | 9.81 / 10.84 | mixed (+4.1%, +10.1%) | Coverage-aware acceptance required | docs/research/experiments/E003_ngram_formula_observed_crosscheck.md |
| 2026-05-12 | E004 | coverage-aware formula validation | 9.85 | 10.84 | +10.1% (observed) | Adopt coverage-aware projections | docs/research/experiments/E004_coverage_aware_formula_validation.md |
| 2026-05-12 | E005 | speculative model batch validation | mixed | mixed | 5/6 fit wins for coverage-aware | Keep H09, add overhead-aware next step | docs/research/experiments/E005_spec_model_batch_validation.md |
| 2026-05-12 | E006 | full retest + scientific audit | E001-E005 | reproduced | all 5 experiments PASS reproducibility | Continue with stronger statistical protocol | docs/research/experiments/E006_full_retest_and_scientific_audit.md |
| 2026-05-12 | E007-R1 | H08 reserve-size fix for ub490+ | 4.0122 (ub490 no-cap old) / 9.7788 (ub480 cap) | 9.81 (ub490 no-cap patched) / 9.80 (ub512 no-cap patched) | +144.5% vs ub490 cliff / +0.3% vs ub480 | Keep; cliff removed without physical cap | build_logs/agent-workload/e007-fix-ub490-nocap-full.csv, build_logs/agent-workload/e007-fix-ub512-nocap-full.csv, build_logs/agent-workload/e007-fix-ub480-baseline-full.csv, docs/research/experiments/E007_H08_current_ub480_490_recon.md |
| 2026-05-12 | E007-R2 | H08 auto mode check (no preferred) | 9.80 (ub490 no-preferred) | 3.98 (ub512 no-preferred) | -59.4% at ub512 | Keep guard policy; generic auto not sufficient yet | build_logs/agent-workload/e007-autofix2-ub490-nopref-full.csv, build_logs/agent-workload/e007-autofix2-ub512-nopref-full.csv, build_logs/agent-workload/e007-autofix2-ub512-pref480-full.csv, docs/research/experiments/E007_H08_current_ub480_490_recon.md |
| 2026-05-12 | E007-R3 | H08 large-context ceiling break | 9.9751 (`ctx=32768,b=2560,ub=480`) | 10.8176 (`ctx=32768,b=5120,ub=1024`) | +8.45% | Keep; new 32k ceiling after PP reserve fix | build_logs/agent-workload/gui-autotune-Qwen3.6-27B-Q3_K_S-20260512-073021-autotune-summary.csv, build_logs/agent-workload/gui-autotune-Qwen3.6-27B-Q3_K_S-20260512-114709-autotune-summary.csv, build_logs/agent-workload/gui-autotune-Qwen3.6-27B-Q3_K_S-20260512-114709-cfg01.server.log, docs/research/experiments/E007_H08_current_ub480_490_recon.md |
| 2026-05-12 | E008 | H11 ROCm compute vbuffer residency | 302.87 tok/s (`ctx32768,ub904`, single chunk) | 1038.19 tok/s (`ub904`) / 1114.58 tok/s (`ub1024`) | +242.8% at ub904 | Keep; default ROCm compute vbuffer chunking at 256 MiB | build_logs/agent-workload/native-singlechunk-ctx32768-ub904-mt1-r1.server.log, build_logs/agent-workload/native-defaultchunk-ctx32768-ub904-mt1-r1.server.log, build_logs/agent-workload/native-final-ctx32768-ub1024-mt1-r1.server.log, docs/research/experiments/E008_H11_rocm_compute_vbuffer_residency.md |
| 2026-05-13 | E010 | H13 RDNA4 MoE MMQ staging | pp512/2048/4096: 2868.82/3634.31/3614.84, tg128: 97.96 | pp512/2048/4096: 2887.18/3644.80/3611.46, tg128: 102.14 | +0.64% / +0.29% / -0.09% prefill, +4.26% tg128 (`r=1`) | Iterate (NO-GO for current staged layout on active shapes); keep safety fallback | build_logs/agent-workload/e010-rdna4-moe-mmq-baseline-ub1024-r1-postfix.jsonl, build_logs/agent-workload/e010-rdna4-moe-mmq-staging-ub1024-r1-postfix.jsonl, build_logs/agent-workload/e010-rdna4-moe-mmq-staging-tracecheck-v2.log, docs/research/experiments/E010_H13_rdna4_moe_mmq_staging.md |
| 2026-05-13 | E011 | H14 C01 shape-presence + narrow stream-k gate | 9.34 (`review_bug+patch_sim`, `r1`) | 9.36 (TPS run) / 6.56 (trace run) | +0.2% TPS noise, trace regression | Reject; target 139/140 gate not activated on this lane slice (`ncols_max=192`) | build_logs/agent-workload/e011-c01-two-tasks-r1-baseline.csv, build_logs/agent-workload/e011-c01-two-tasks-r1-candidate-nostreamk139140.csv, build_logs/agent-workload/e011-c01-two-tasks-trace-r1-baseline-mmqtiming.server.log, build_logs/agent-workload/e011-c01-two-tasks-trace-r1-candidate-nostreamk139140-mmqtiming.server.log, docs/research/experiments/E011_H14_c01_shape_presence_streamk_gate.md |
| 2026-05-13 | E012 | H14 C01 dual-metric stream-k gate (full practical sweep) | 14.27 (`skmin=256`) | 14.43 (`skmin=144`) + hotspot improved (`MUL_MAT forward -60.259 ms`) | +1.12% TPS vs baseline point + hotspot-positive | Keep-as-knob (best point `skmin=144`), default unchanged pending extra confirmation | build_logs/agent-workload/e012-c01-sweep-summary.md, build_logs/agent-workload/e012-c01-two-tasks-r1-sweep-skmin-*.csv, build_logs/agent-workload/e012-c01-two-tasks-trace-r1-sweep-skmin-256-mmqtiming-nohard.server.log, build_logs/agent-workload/e012-c01-two-tasks-trace-r1-sweep-skmin-144-mmqtiming-nohard.server.log, build_logs/agent-workload/e012-c01-trace-compare-skmin256-vs-144-nohard.md, docs/research/experiments/E012_H14_c01_dual_metric_streamk_gate.md |
| 2026-05-13 | E013 | H15 RDNA4 MMVQ Q3_K decode fast path | 9.1629 (`control-postrevert-r3`) | 9.3847 (`q3warps2-r3`) | +2.42%, bootstrap CI `[+0.2019,+0.2442]` TPS | Keep; RDNA4 `Q3_K/ncols_dst=1` uses `nwarps=2`; Q4_K unchanged | build_logs/agent-workload/e013-h15-control-postrevert-r3.csv, build_logs/agent-workload/e013-h15-q3warps2-r3.csv, build_logs/agent-workload/e013-h15-baseline-r1.server.log, build_logs/agent-workload/e013-h15-q3warps2-r1.server.log, docs/research/experiments/E013_H15_rdna4_mmvq_q3q4_decode_fastpath.md |
| 2026-05-13 | E013-R1 | H15 Q3_K MMVQ 4-warps follow-up | 9.3847 (`q3warps2-r3`) | 9.2136 (`q3warps4-r3`) | -1.82%, bootstrap CI `[-0.2072,-0.1335]` TPS | Reject; keep `nwarps=2` | build_logs/agent-workload/e014-h15-q3warps4-r3.csv, docs/research/experiments/E013_H15_rdna4_mmvq_q3q4_decode_fastpath.md |
| 2026-05-14 | E014 | H16 C01 post-E013 MMQ selector/resource pressure | 9.41 (`default-r1`) | mixed: force-x valid points regress; real `x104` timeout; `lb1` target-regressed | no target-positive keep candidate | Reject selector/resource probes; continue with deeper Q3_K compute/load specialization | build_logs/agent-workload/c01-poste013-*.csv, build_logs/agent-workload/c01-poste013-r1-resources.server.log, docs/research/experiments/E014_H16_c01_poste013_mmq_selector_pressure.md |
| 2026-05-14 | E015 | H17 RDNA4 MMQ y64/w4 | 9.3974 (`control-postrevert-r3`) | 9.6080 (`rdna4-y64w4-r3`) | +2.24%, bootstrap CI `[+0.1855,+0.2368]` TPS | Keep; RDNA4 MMQ uses `mmq_y=64,nwarps=4` | build_logs/agent-workload/c01-e015-control-postrevert-r3.csv, build_logs/agent-workload/c01-e015-rdna4-y64w4-r3.csv, build_logs/agent-workload/c01-e015-rdna4-y64w4-trace-r1.server.log, docs/research/experiments/E015_H17_rdna4_mmq_y64_w4.md |
| 2026-05-14 | E016 | H17 y64/w4 force-x follow-up | 9.6080 (`mmq_x=96`, r3 ref) | best force-x r1: 9.06 (`x112`) | all force-x candidates below ref | Reject; keep default `mmq_x=96` selector | build_logs/agent-workload/c01-e016-y64w4-forcex*.csv, docs/research/experiments/E016_H17_y64w4_forcex_followup.md |
| 2026-05-14 | E017 | H18 C01 Q3_K theory gate + kpair8 | 9.6080 (`E015 r3 ref`) | 9.59 (`kpair8-r1`) | below ref | Reject; keep theory gate, revert kpair8 code | scripts/research/c01_mmq_q3_theory_gate.py, build_logs/agent-workload/c01-e017-rdna4-q3-kpair8-r1.csv, docs/research/experiments/E017_H18_c01_q3_theory_gate_kpair8.md |
| 2026-05-14 | E018 | H18 Q3_K prefill scale preload | 9.6080 (`E015 r3 ref`) / target `9048.863 ms` | 9.6317 r1 / target `9103.787 ms` | target `+54.924 ms` regression | Reject; non-trace TPS was noise, code reverted | build_logs/agent-workload/c01-e018-q3-scale-preload-r1.csv, build_logs/agent-workload/c01-e018-q3-scale-preload-trace-r1.server.log, docs/research/experiments/E018_H18_c01_q3_prefill_scale_preload.md |
| 2026-05-14 | E019 | H18 Q3_K load_tiles scale fusion | 9.6080 (`E015 r3 ref`) | 8.2082 (`fuse-scales-r1`) | -14.57% | Reject; code reverted and server rebuilt | build_logs/agent-workload/c01-e019-q3-loadtiles-fuse-scales-r1.csv, docs/research/experiments/E019_H18_c01_q3_load_tiles_fuse_scales.md |
| 2026-05-14 | E020 | H18 Q3_K half-scale compact x96 | 9.6080 (`E015 r3 ref`) / target `9551.391 ms` | 9.6017 r3 / target `9451.261 ms` | runtime -0.07%, target -100.130 ms | Research-positive but no default; code reverted | build_logs/agent-workload/c01-e020-q3-halfscale-compact-r3.csv, build_logs/agent-workload/c01-e020-q3-halfscale-compact-trace-r1b.server.log, docs/research/experiments/E020_H18_c01_q3_halfscale_compact_x96.md |
| 2026-05-14 | E021 | H13 dense Q3 MMQ staging | 9.6080 (`E015 r3 ref`) | 8.6216 (`dense-q3-staging-r1`) | -10.27%; target avg +25.9% slower | Reject; code reverted and server rebuilt | build_logs/agent-workload/c01-e021-dense-q3-staging-r1.csv, build_logs/agent-workload/c01-e021-dense-q3-staging-activation-r1.server.log, docs/research/experiments/E021_H13_c01_dense_q3_mmq_staging.md |
| 2026-05-14 | E022 | H08 C05 GDN chunk192 | 9.6080 (`E015 r3 ref`) | 9.58 (`chunk192-r1`) | below ref | Reject; keep default GDN chunk policy | build_logs/agent-workload/c05-gdn-chunk192-r1.csv, docs/research/experiments/E022_H08_c05_gdn_chunk192_probe.md |
| 2026-05-16 | E023 | H19 RDNA4 F32 cuBLAS GemmEx | 9.6080 (`E015 r3 ref`) / target avg `0.1712 ms` | 9.42 (`gemmex-r1`) / target avg `0.1850 ms` | -1.96%; target avg +8.1% slower | Reject; code reverted and server rebuilt | build_logs/agent-workload/c01-e023-rdna4-f32-gemmex-r1.csv, build_logs/agent-workload/c01-e023-rdna4-f32-gemmex-trace-r1.server.log, docs/research/experiments/E023_H19_rdna4_f32_cublas_gemmex.md |
| 2026-05-16 | E024 | H08 C05 GDN chunk128 | 9.6080 (`E015 r3 ref`) | 9.43 (`chunk128-r1`) | -1.85% | Reject; no code changes | build_logs/agent-workload/c01-e024-gdn-chunk128-r1.csv, docs/research/experiments/E024_H08_c05_gdn_chunk128_probe.md |
| 2026-05-16 | E025 | current-environment no-code retests | 9.4111 (`E015 retest`) | best candidate 9.3837 (`streamk144-r3`) | -0.29% best candidate | Reject all no-code retests; use 9.4111 as same-session baseline | build_logs/agent-workload/c01-e015-rdna4-y64w4-r3-retest-20260516.csv, build_logs/agent-workload/c01-retest-current-*.csv, docs/research/experiments/E025_current_environment_retests.md |
| 2026-05-16 | E026 | H05/H09 FATTN + ngram current-lane probe | 9.4111 (`E015 retest`) | 9.7225 (`ngram-mod 24/48/64`) / FATTN share 2.58% trace | +3.31% aggregate but bootstrap CI crosses zero; FATTN ceiling ~0.25-0.30% wall for 10% local win | FATTN: no code probe; ngram-mod keep only as opt-in repeated-task candidate; ngram-simple/match12 reject | build_logs/agent-workload/e026-current-fattn-*.server.log, build_logs/agent-workload/e026-current-ngram-*.csv, docs/research/experiments/E026_fattn_ngram_current_lane.md |
| 2026-05-16 | E027 | H18 C01 force-x sub-32KiB probe | 9.4111 (`E015 retest`) | 8.90 (`x64-r1`); `x72` invalid/no-op | `x64` -5.43%; `x72` fell back to `mmq_x=96` | Reject; force-x below-32KiB path closed unless tile geometry changes | build_logs/agent-workload/c01-return-20260516-r1-resources.server.log, build_logs/agent-workload/c01-e027-forcex72-trace-r1.server.log, build_logs/agent-workload/c01-e027-forcex64-current-r1.csv, docs/research/experiments/E027_H18_c01_forcex_sub32k_probe.md |
| 2026-05-16 | E028 | C01 ngram-mod 24/48/64 confirmation | 9.4890 (`clean-control-r3`) | 10.3689 (`ngram244864-r6`) | +9.27%; bootstrap CI `[+0.5192,+1.3106]` TPS | Keep as opt-in repeated/steady-task preset; no default, no code changes | build_logs/agent-workload/c01-e028-clean-control-r3.csv, build_logs/agent-workload/c01-e028-ngram244864-r6.csv, build_logs/agent-workload/c01-e028-ngram244864-r6.server.log, docs/research/experiments/E028_C01_ngram244864_confirmation.md |
| 2026-05-16 | E029 | C01 cold-first ngram 24/48/64 recheck | 9.2468 (`cold-control-r6`) | 10.2456 (`cold-ngram244864-r6`) | +10.80%; bootstrap CI `[+0.6980,+1.3441]` TPS | Keep as opt-in accelerated profile; default stays spec=none due speculative variance | build_logs/agent-workload/c01-e029-cold-control-r1.csv, build_logs/agent-workload/c01-e029-cold-ngram244864-r1.csv, build_logs/agent-workload/c01-e029-cold-control-r3.csv, build_logs/agent-workload/c01-e029-cold-ngram244864-r3.csv, build_logs/agent-workload/c01-e029-cold-control-r6.csv, build_logs/agent-workload/c01-e029-cold-ngram244864-r6.csv, build_logs/agent-workload/c01-e029-cold-ngram244864-r6.server.log, docs/research/experiments/E029_C01_cold_ngram244864_recheck.md |
| 2026-05-16 | E030 | C01 cold/warm metric split | 9.4569 all / 9.47 cold / 9.45 warm (`clean-split-r2`) | 10.0476 all / 9.46 cold / 10.72 warm (`ngram244864-split-r2`) | all +6.25%; cold neutral; warm +13.4% | Correct metric contract; ngram is warm/session opt-in, not cold-first default | build_logs/agent-workload/c01-e030-clean-split-r2.csv, build_logs/agent-workload/c01-e030-ngram244864-split-r2.csv, build_logs/agent-workload/c01-e030-resume-r1-resources.server.log, docs/research/experiments/E030_C01_cold_warm_metric_split.md |
| 2026-05-16 | E031 | C01 Q4_K force-x sub-32KiB | 9.4522 (`q4force-control-r1`) | 9.4026 (`q4force-x80-r1`) | -0.52%; bootstrap CI `[-0.0591,-0.0400]` TPS | Reject; code reverted and server rebuilt | build_logs/agent-workload/c01-e031-q4force-control-r1.csv, build_logs/agent-workload/c01-e031-q4force-x80-r1.csv, docs/research/experiments/E031_C01_q4_forcex_sub32k_probe.md |
| 2026-05-16 | E032 | C01 F32 MMF wide SSM probe | 6.3561 trace TPS (`mmfwide-control-r1`) | 6.4398 trace TPS (`mmfwide-candidate-r1`) | +1.32% trace-only but target no-activation | Reject; F32 SSM stayed `cublas_backend`; code reverted and server rebuilt | build_logs/agent-workload/c01-e032-mmfwide-control-r1.csv, build_logs/agent-workload/c01-e032-mmfwide-candidate-r1.csv, docs/research/experiments/E032_C01_f32_mmf_wide_ssm_probe.md |
| 2026-05-16 | E033 | non-C01 scan + ngram GUI preset | q4 trace `9.58`; graphopt control `11.00` | TurboKV trace `9.23`; graphopt `10.98`; GUI ngram knobs kept | WHT fusion no-go (`2.531 ms` total); graphopt -0.02 TPS; GUI feature kept | Keep GUI opt-in ngram defaults `24/48/64`; reject WHT fusion/graphopt as immediate code speedups | build_logs/agent-workload/h12-tkv-wht-*.server.log, build_logs/agent-workload/g01-rdna4-graphopt-q4-*.csv, build_logs/agent-workload/g02-moe-q4-*.jsonl, docs/research/experiments/E033_non_c01_accel_scan_and_ngram_gui.md |
| 2026-05-17 | E034 | non-C01 MoE MMQ route scan | rebuilt control `pp512=674.33`, `pp2048=3537.34`, `tg128=101.70` | scoped staging `pp512=655.51`, `pp2048=3455.64`, `tg128=99.78`; broad forced-MMQ incomplete/unstable | scoped staging -2.79% / -2.31% / -1.89%; broad forced-MMQ hung after mixed `pp512+98%`, `pp2048-10.9%` | Reject; no code kept. Route trace useful: routed IQ experts already MMQ, shared `q6_K` remains backend; any future force-MMQ must be narrowly shape-scoped | build_logs/agent-workload/g034-moe-*.jsonl, build_logs/agent-workload/g034-moe-*-verbose.log, docs/research/experiments/E034_non_c01_moe_mmq_route.md |
| 2026-05-17 | E035 | non-C01 Q6_K short-prompt MMQ gate | `pp512=670.38`, `pp2048=3539.89`, `tg128=103.07` | broad Q6 gate `pp512=1327.10`, `pp2048=2214.66`, `tg128=103.59`; shared-expert gate `pp512=606.46`, `pp2048=3510.79`, `tg128=101.89` | broad gate `pp512 +97.96%` but `pp2048 -37.44%`; shared-expert gate regressed all metrics | Reject; code reverted. Broad Q6 spike is real but source is not shared-expert route and must be traced before another selector | build_logs/agent-workload/g035-moe-q6-*.jsonl, docs/research/experiments/E035_non_c01_q6_mmq_short_prompt.md |
| 2026-05-17 | E036 | C01 E020 pre-sync companion + H06 gate snapshot | E015 trace bucket total `9579.561 ms` (`pre_sync=1282.705`) | E020 trace bucket total `9479.791 ms` (`pre_sync=1476.664`) | bucket total `-99.770 ms`, but pre_sync `+193.959 ms` offset kernel win | Keep as diagnostic evidence; keep E020 reverted; promote H06 to active next gate | docs/research/experiments/E036_H18_c01_e020_presync_companion.md, build_logs/agent-workload/c01-e015-rdna4-y64w4-trace-r1.server.log, build_logs/agent-workload/c01-e020-q3-halfscale-compact-trace-r1b.server.log, build_logs/agent-workload/decode-trace-current-ctx12288-ub192-r1.server.log |
| 2026-05-17 | E037 | H06 QKV+RoPE prefill gate | attention-adjacent slice `575.093/3303.800 ms` (`17.41%`) | projected ceiling `+1.74%..+3.48%` CUDA_NODE for 10-20% local gain | code-anchored gate passed; proceed to guarded prototype | Proceed; implement env-gated graph-path prototype with strict fallback | docs/research/experiments/E037_H06_qkv_rope_prefill_gate.md, src/llama-graph.cpp, src/llama-kv-cache.cpp, build_logs/agent-workload/decode-trace-current-ctx12288-ub192-r1.server.log |
| 2026-05-17 | E038 | H06 Q/K rotation graph fusion screen | `11.2031 TPS` (`control-r1`) | `11.1688 TPS` (`fused-r1`) | `-0.31%` | Reject; temporary graph-level fusion reverted and rebuilt | docs/research/experiments/E038_H06_qk_rot_graph_fusion_screen.md, build_logs/agent-workload/c01-e038-h06-control-r1.csv, build_logs/agent-workload/c01-e038-h06-fused-r1.csv, src/llama-graph.cpp |
| 2026-05-17 | E039 | C01 post-E038 trace recenter | steady `MUL_MAT forward`: q3 route `78.64%` | qtype11 histogram top: `ncols_max=192` (`53048` hits) | center unchanged after rollback | Keep checkpoint; next probes must stay q3_K ncols192-focused | docs/research/experiments/E039_C01_post_e038_trace_recenter.md, build_logs/agent-workload/c01-e039-poste038-trace-r1.server.log, build_logs/agent-workload/c01-e039-poste038-trace-r1.csv |
| 2026-05-17 | E040 | workflow audit: C01 benchmark contract | C01 prefix had mixed params in historical comparisons | audit reported `8` unique signatures across `126` rows | dominant drift in `max_tokens/no_reuse/ubatch/spec_mode/extra_args` | Keep process fix; require signature match before A/B conclusions | docs/research/experiments/E040_workflow_audit_bench_contract.md, scripts/research/bench_history_audit.py, build_logs/agent-workload/BENCH_HISTORY.csv |
| 2026-05-17 | E041 | documentation consistency audit | core docs had mixed active/historical task-set wording | active contract normalized to `triage_diff,review_bug` in C01 workflow docs | ambiguity removed for new runs; historical records preserved | Keep; use updated contract for all new C01 quick runs | docs/research/experiments/E041_documentation_consistency_audit.md, BENCHMARKS.md, docs/research/decode-hotspots/C01_RESUME_PLAYBOOK.md, docs/research/decode-hotspots/DECODE_TRACE_CHECKLIST.md, docs/research/decode-hotspots/C01_mul_mat_forward.md |
| 2026-05-17 | E042 | deep hypothesis math/workflow upgrade | many C01 candidates were low-ceiling or late-validated | added required-local-speedup gate and external method references | shifts selection to high-share/high-feasibility centers before coding | Keep process upgrade; use math/activation/coupling/comparability gates as mandatory pre-implementation checks | docs/research/experiments/E042_deep_hypothesis_math_and_workflow_upgrade.md, scripts/research/required_local_speedup.py |
| 2026-05-17 | E043 | hypothesis shortlist by ceiling gate | needed practical candidate queue after E042 math gate | for C01 share `0.3901` and goal `+2%` wall, required local gain is `>=5.29%`; low-ceiling runtime ideas were filtered | established keep shortlist and wired optional preflight hard-fail into benchmark harness | Keep and use E043 shortlist for next runtime probes; treat process/modeling hypotheses as enabling tracks | docs/research/experiments/E043_hypothesis_shortlist_by_ceiling.md, scripts/research/hypothesis_shortlist_by_ceiling.py, scripts/agent_workload_bench.py |
| 2026-05-17 | E044 | RDNA4 ROCm runtime/allocator deep-dive (phase A) | 9.23 (`runtime-base-r1`) | 9.24 best (`no-pinned-r1`), most variants 9.22-9.23 | best +0.11% (noise); graphopt/single-chunk -0.11% | Runtime-only knobs rejected as defaults; continue to deeper code-level ROCm changes | build_logs/agent-workload/c01-e044-runtime-base-r1.csv, build_logs/agent-workload/c01-e044-runtime-rocblas-hipblaslt-r1.csv, build_logs/agent-workload/c01-e044-runtime-no-pinned-r1.csv, build_logs/agent-workload/c01-e044-runtime-hipblaslt-no-pinned-r1.csv, build_logs/agent-workload/c01-e044-runtime-rdna4-graphopt-on-r1.csv, build_logs/agent-workload/c01-e044-runtime-singlechunk-r1.csv, docs/research/experiments/E044_rdna4_rocm_runtime_allocator_deep_dive.md |
| 2026-05-17 | E044-R1 | RDNA4 MMF-F32 route override | 9.24 (`c01-e044b-mmf-f32-base-r1`) | hard-timeout at 30.01s (`c01-e044b-mmf-f32-r1`) | fail; runtime HIP kernel incompatibility | Reject and revert; MMF F32 route cannot be forced on RDNA4 without compatible device code | build_logs/agent-workload/c01-e044b-mmf-f32-base-r1.csv, build_logs/agent-workload/c01-e044b-mmf-f32-r1.csv, build_logs/agent-workload/c01-e044b-mmf-f32-postrevert-r1.csv, docs/research/experiments/E044_rdna4_rocm_runtime_allocator_deep_dive.md |
| 2026-05-17 | E044-R2 | RDNA4 no-batched-cublas-f32 route probe | 9.22 (`c01-e044r2-base-r1`) | 9.22 (`c01-e044r2-nobatchedf32-r1`) | 0.00% (tie) | Reject and revert; route swap gave no cold-first benefit | build_logs/agent-workload/c01-e044r2-base-r1.csv, build_logs/agent-workload/c01-e044r2-nobatchedf32-r1.csv, docs/research/experiments/E044_rdna4_rocm_runtime_allocator_deep_dive.md |
| 2026-05-17 | E045 | Prefill ubatch 2048 recenter | 11.4240 (`ub1024-r3`) | 11.6534 (`ub2048-r3`) | +2.01%; prompt eval +4.41%, decode -1.61% | Keep as current cold-first prefill search baseline; no code/default change yet. Reject GDN chunk/fast-exp and broad forced-MMQ gates | build_logs/agent-workload/prefill-current-ub1024-base-r3.csv, build_logs/agent-workload/prefill-current-ub2048-base-r3.csv, build_logs/agent-workload/prefill-current-ub2048-trace-r1.server.log, docs/research/experiments/E045_prefill_ubatch2048_recenter.md |
| 2026-05-17 | E046 | H20 RDNA4 large Q3_K cuBLAS compute16 route | 11.7908 (`cublas16-base-r1`) | 11.4146 (`force16-r1`) | -3.19%; prompt eval -4.91% | Reject; existing `GGML_CUDA_FORCE_CUBLAS_COMPUTE_16F=1` route is slower on large-prefill Q3_K | build_logs/agent-workload/prefill-e046-cublas16-base-r1.csv, build_logs/agent-workload/prefill-e046-cublas16-force16-r1.csv, docs/research/experiments/E046_H20_rdna4_large_q3_cublas_compute16.md |
| 2026-05-17 | E047 | H08 prefill ubatch2048 GDN chunk sweep | 11.82 (`gdn-base-r1`) | best 11.73 (`chunk256-r1`); larger chunks 11.45-11.48 | best -0.76%; larger chunks about -3% | Reject; keep default RDNA4 `chunk_size=128` for this lane | build_logs/agent-workload/prefill-e047-gdn-base-r1.csv, build_logs/agent-workload/prefill-e047-gdn-chunk256-r1.csv, build_logs/agent-workload/prefill-e047-gdn-chunk512-r1.csv, build_logs/agent-workload/prefill-e047-gdn-chunk1024-r1.csv, build_logs/agent-workload/prefill-e047-gdn-chunk2048-r1.csv, docs/research/experiments/E047_H08_prefill_ub2048_gdn_chunk_sweep.md |
| 2026-05-17 | E048 | H21 prefill ubatch2048 hipBLASLt route | 11.5443 (`hipblaslt-base-r1`) | 11.5557 (`hipblaslt-on-r1`) | +0.10%; prompt eval +0.04% | Reject as noise; do not promote `ROCBLAS_USE_HIPBLASLT=1` for this lane | build_logs/agent-workload/prefill-e048-hipblaslt-base-r1.csv, build_logs/agent-workload/prefill-e048-hipblaslt-on-r1.csv, docs/research/experiments/E048_H21_prefill_ub2048_hipblaslt_route.md |
| 2026-05-17 | E049 | H22 prefill cuBLAS split timing | diagnostic-only | Q3_K traced calls: `src0 32.29%`, `src1 6.74%`, `GEMM 60.97%`; target `6144x5120@ncols2048` src0 dequant `78.23%` | no TPS claim; sync trace ran at 11.01 TPS; default-off sanity 11.92 TPS | Keep env-gated instrumentation; use it to select dequant-oriented work, not route-wide GEMM toggles | build_logs/agent-workload/prefill-e049-cublas-split-trace-r1.csv, build_logs/agent-workload/prefill-e049-cublas-split-trace-r1.server.log, build_logs/agent-workload/prefill-e049-posttrace-default-r1.csv, docs/research/experiments/E049_H22_prefill_cublas_split_timing.md, ggml/src/ggml-cuda/ggml-cuda.cu |
| 2026-05-17 | E050 | H23 prefill Q3 dequant-shape MMQ screen | E049 target cuBLAS split `1839.27 ms` | broad forced-MMQ target shape `2529.35 ms` | target local +37.52% slower; broad route 10.05 TPS | Reject; do not implement shape-specific large-prefill Q3_K MMQ override | build_logs/agent-workload/prefill-e050-broad-mmq-timing-r1.csv, build_logs/agent-workload/prefill-e050-broad-mmq-timing-r1.server.log, docs/research/experiments/E050_H23_prefill_q3_dequant_shape_mmq_screen.md |
| 2026-05-17 | E051 | H24 Q3_K dequant128 probe | 11.6534 (`ub2048-r3`) / 11.92 same-session default smoke | 11.46 (`q3dequant128-r1`) | -1.66% vs r3 baseline; -3.86% vs same-session smoke | Reject and revert; keep original 64-thread Q3_K dequant kernel | build_logs/agent-workload/prefill-e051-q3dequant128-r1.csv, docs/research/experiments/E051_H24_q3k_dequant128_probe.md |
| 2026-05-18 | E052 | H21 C01 hipBLASLt Stream-K env gate | 9.3660 (`c01-h21-hipblaslt-control-r1`) | 9.2753 (`on-r1`), 9.2692 (`sel2-r1`), 9.2741 (`sel2-grid64-r1`), 9.2515 (`sel2-maxcus32-r1`) | -0.97%..-1.22% | Reject; all hipBLASLt/Stream-K env variants regressed on C01 lane | build_logs/agent-workload/c01-h21-hipblaslt-control-r1.csv, build_logs/agent-workload/c01-h21-hipblaslt-on-r1.csv, build_logs/agent-workload/c01-h21-hipblaslt-sel2-r1.csv, build_logs/agent-workload/c01-h21-hipblaslt-sel2-grid64-r1.csv, build_logs/agent-workload/c01-h21-hipblaslt-sel2-maxcus32-r1.csv, build_logs/agent-workload/c01-h21-hipblaslt-sel2-log-r1.server.log, docs/research/decode-hotspots/C01_mul_mat_forward.md |
| 2026-05-18 | E053 | Post-C01 selection gate | 11.7681 (`control-r1`) | diagnostic: Q3_K split `src0 32.66%`; GDN prompt share `14.76%`; H06 slice `18.48%` | no candidate delta | Proceed to P1 with stricter gate; require `>=25%` local Q3_K dequant/layout win or combined dequant+GEMM effect for `>=2%` aggregate | build_logs/agent-workload/prefill-e053-control-r1.csv, build_logs/agent-workload/prefill-e053-cublas-split-r1.server.log, build_logs/agent-workload/prefill-e053-gdn-trace-r1.server.log, build_logs/agent-workload/prefill-e053-kernel-full-r1.server.log, docs/research/experiments/E053_post_c01_selection_gate.md |
| 2026-05-18 | E054 | H25 Q3_K cuBLAS staging detail | diagnostic-only | Q3_K `src0_alloc_ms 6.12 ms`, `src0_convert_ms 3370.32 ms`; target `6144x5120@ncols2048` convert `1430.88 ms` | no TPS claim; trace `11.1878 TPS` | Proceed to guarded Q3_K fp16 conversion/layout probe; allocation/reuse is not the P1 bottleneck | build_logs/agent-workload/prefill-e054-cublas-split-detail-r1.server.log, build_logs/agent-workload/prefill-e054-cublas-split-detail-r1.csv, docs/research/experiments/E054_H25_q3k_cublas_staging_detail.md, ggml/src/ggml-cuda/ggml-cuda.cu |
| 2026-05-18 | E055 | H26 Q3_K half2 store conversion | 11.7681 (`E053 control-r1`) / E054 Q3_K `src0_convert_ms 3370.32 ms` | 11.86 (`q3half2-r1`); detail Q3_K `src0_convert_ms 3317.06 ms`, target convert `1425.06 ms` | full-lane +0.78%; local Q3_K convert -1.58%, target -0.41% | Reject and revert; simple half2 store packing is far below the `>=25%` local gate | build_logs/agent-workload/prefill-e055-q3half2-r1.csv, build_logs/agent-workload/prefill-e055-q3half2-detail-r1.server.log, docs/research/experiments/E055_H26_q3k_half2_store_probe.md |
| 2026-05-18 | E056 | H26 Q3_K half2 r3 recheck | 11.6726 (`control-r3`) | 11.6375 (`q3half2-r3`) | -0.30% aggregate | Reject and revert; small-gain policy adopted, but H26 did not confirm at r3 | build_logs/agent-workload/prefill-e056-control-r3.csv, build_logs/agent-workload/prefill-e056-q3half2-r3.csv, docs/research/experiments/E056_H26_q3k_half2_r3_recheck.md |
| 2026-05-18 | E057 | H27 Q3_K explicit unroll4 | 11.6726 (`E056 control-r3`) | 11.58 (`q3unroll4-r1`) | r1 below control; no r3 | Reject and revert; explicit unroll4 is not a stackable small win | build_logs/agent-workload/prefill-e057-q3unroll4-r1.csv, docs/research/experiments/E057_H27_q3k_unroll4_probe.md |
| 2026-05-18 | E058 | small-gain runtime recheck | 11.6132 (`control-r3`) | 11.6618 hipBLASLt; 11.5714 no-pinned; 11.5915 combo | hipBLASLt +0.42% aggregate but median below control; others negative | Reject as promotion; keep hipBLASLt on watchlist only, no default/profile recommendation | build_logs/agent-workload/prefill-e058-control-r3.csv, build_logs/agent-workload/prefill-e058-hipblaslt-r3.csv, build_logs/agent-workload/prefill-e058-nopinned-r3.csv, build_logs/agent-workload/prefill-e058-hipblaslt-nopinned-r3.csv, docs/research/experiments/E058_small_gain_runtime_recheck.md |
| 2026-05-18 | E059 | external RDNA4 llama.cpp research | research-only | upstream #18537/#18816, hipfire, TileKernels, Vulkan/RADV, hipBLASLt docs | no TPS claim | Keep ranked leads; open H28/H29; do not repeat broad Q3_K `ne11=2048` MMQ | docs/research/experiments/E059_external_rdna4_llama_research.md |
| 2026-05-19 | E060 | H03 ngram+MTP chain smoke | 13.53 (`mtp`) / 10.91 (`ngram-mod`) | 13.54 (`ngram-mtp`) | +0.07% vs MTP; +24.1% vs ngram | Keep opt-in experimental; viable fallback, no default speed claim | build_logs/agent-workload/hybrid-spec-ngram-mtp-fallback-smoke-autotune-summary.csv, build_logs/agent-workload/hybrid-spec-ngram-mtp-fallback-smoke-cfg03.server.log, docs/research/experiments/E060_H03_ngram_mtp_chain_smoke.md |
| 2026-05-19 | E061 | Vulkan vs ROCm mini A/B | 6.3327 prompt-heavy ROCm / 27.9781 decode-biased ROCm | 4.2206 prompt-heavy Vulkan / 35.2850 decode-biased Vulkan | prompt-heavy -33.4%; decode-biased +26.1% | Keep ROCm default for prompt-heavy target; Vulkan is interesting decode-heavy opt-in only | build_logs/agent-workload/e061-rocm-mini-ctx12288-q3ks.csv, build_logs/agent-workload/e061-vulkan-mini-ctx12288-q3ks.csv, build_logs/agent-workload/e061-rocm-decode-mini-q3ks.csv, build_logs/agent-workload/e061-vulkan-decode-mini-q3ks.csv, docs/research/experiments/E061_vulkan_rocm_mini_ab.md |
| 2026-05-19 | E062 | Vulkan prefill research | 4.5539 Vulkan default rerun / 6.3327 ROCm | 4.7172 Vulkan `GGML_VK_DISABLE_MMVQ=1` | +3.6% vs Vulkan rerun; still -25.5% vs ROCm | Keep ROCm default; use Vulkan `GGML_VK_DISABLE_MMVQ=1` only as prompt-heavy opt-in probe; next code candidates are K-quant transpose/repack/alignment | build_logs/agent-workload/e062-vulkan-default-rerun-ctx12288-q3ks.diagnostics.md, build_logs/agent-workload/e062-vulkan-disable-mmvq-ctx12288-q3ks.diagnostics.md, build_logs/agent-workload/e062-vulkan-disable-mmvq-b-ub-matrix.md, docs/research/experiments/E062_vulkan_prefill_research.md |
| 2026-05-19 | E063 | Vulkan K-quant transpose-A probe | 4.7172 Vulkan E062 best | 4.3765 transpose-A + DISABLE_MMVQ | -7.2% vs E062 best | Reject and revert; upstream #22970 does not cover active Q3_K_S bottleneck | build_logs/agent-workload/e063-vulkan-transposea-disablemmvq-ctx12288-q3ks.diagnostics.md, docs/research/experiments/E063_vulkan_transpose_a_probe.md |
| 2026-05-19 | E064 | Vulkan AMD proprietary large matmul | 4.7172 Vulkan E062 best / 6.3327 ROCm | 6.2619 large tile + DISABLE_MMVQ r1; 6.18 r3 | +32.8% vs E062 best; near ROCm | Keep opt-in `GGML_VK_FORCE_AMD_LARGE_MATMUL=1`; not universal default pending broader AMD validation | build_logs/agent-workload/e064-vulkan-force-amd-large-disablemmvq-ctx12288-q3ks-r3.diagnostics.md, docs/research/experiments/E064_vulkan_amd_large_matmul_probe.md |
| 2026-05-19 | E065 | Vulkan Q3_K alignment + large tile | 7.3868 ROCm same-session `b4096/ub1024` r3 / 6.18 E064 r3 | 6.4180 aggregate / 6.38 median (`b4096/ub1024`, r3) | -13.1% vs fresh ROCm; +3.85% vs E064 r3 | Keep as opt-in RDNA4/Vulkan improvement; not ROCm-level vs fresh control | build_logs/agent-workload/e065-vulkan-q3k-align-large-mmvq-default-b4096-ub1024-ctx12288-q3ks-r3.diagnostics.md, build_logs/agent-workload/e065-rocm-control-b4096-ub1024-ctx12288-q3ks-r3.diagnostics.md, docs/research/experiments/E065_vulkan_q3k_alignment_rocm_level.md |
| 2026-05-19 | E066 | Vulkan GDN chunked probe | 6.4180 E065 r3 | 5.4760 chunked GDN r1 | -14.7% vs E065 | Reject and revert; upstream #20377-style chunked GDN is slower on this lane | build_logs/agent-workload/e066-vulkan-gdnchunk-large-b4096-ub1024-ctx12288-q3ks.diagnostics.md, docs/research/experiments/E066_vulkan_gdn_chunked_probe.md |
| 2026-05-19 | E067 | Vulkan Q3_K packed32 matmul loads | 875.25 pp7488 restored E065 | 836.22 pp7488 packed32 probe | -4.5% prompt gate | Reject and revert; wider aligned loads add too much shift/register pressure | build_logs/agent-workload/e067-vulkan-env-sweep-pp7488.md, docs/research/experiments/E067_vulkan_q3k_packed32_matmul_probe.md |
| 2026-05-19 | E068 | Vulkan AMD large matmul WN tile | 7.3868 ROCm r3 / 6.4180 Vulkan E065 r3 | 7.6446 Vulkan `wm32-wn32` r3 | +3.5% vs ROCm; +19.1% vs E065 before later correction | Superseded/rejected by later validation as corrupt/undercovered; do not use `wm32-wn32` as profile | build_logs/agent-workload/e068-vulkan-large-wm32-wn32-b4096-ub1024-ctx12288-q3ks-r3.diagnostics.md, docs/research/experiments/E068_vulkan_amd_large_matmul_tile_tuning.md |
| 2026-05-19 | E069 | Vulkan decode MMVQ probes | 37.91 baseline r3 decode-biased / 39.1935 long decode r1 | best code probe 37.96 r3; no-code force-MMVQ 37.86 r1 | code probe +0.13% aggregate but median not better; other probes -6%..-12% | Reject and revert code probes; decode headroom remains in deeper Q3_K MMVQ specialization | build_logs/agent-workload/e069-vulkan-decode-q3scale-packed32-128-r3.diagnostics.md, build_logs/agent-workload/e069-vulkan-decode-postknob-base128-r3.diagnostics.md, docs/research/experiments/E069_vulkan_decode_mmvq_probe.md |
| 2026-05-19 | E070 | H30 RDNA4 Q4_K/Q5_K MMQ selector | Q4 pp512 `57.30`; full Q4 active lane `122.23s` timeout-scale, prompt `64.39 tok/s`, 60/66 offloaded | Q4 pp512 `246.60`; clean active lane `28.44s`, `2.25 TPS`, prompt `330.42 tok/s`, full 66/66 offload with `-fit off` | pp512 +330%; wall recovered under 60s soft limit | Keep; RDNA4 Q4_K/Q5_K MMQ threshold defaults to `ne11<=1024`, env rollback `GGML_MMQ_RDNA4_Q4K_MAX_NE11=192`; GUI Q4 preset uses `spec=none` + `-fit off` | build_logs/agent-workload/e070-rocm-q4ks-defaultmmq-fitoff-clean-ctx12288-r1.diagnostics.md, build_logs/agent-workload/e070-rocm-q4ks-defaultmmq-mtp-fitoff-clean-ctx12288-r1.diagnostics.md, docs/research/experiments/E070_H30_rdna4_q4k_q5k_mmq_selector.md |
| 2026-05-19 | E075 | H31 Vulkan 32k GUI `wm32-wn32` root cause | 8.1791 Vulkan GUI baseline / 11.0606 ROCm GUI fresh control; current base retest 4.1109 | original `wm32-wn32` 12.6420 but corrupt; repaired `wm32-wn32` 2.2151; valid `wm128-wn32` 4.3572 | original speed was invalid undercoverage; repaired exact tile -46.1% vs current base; nearby valid tile +6.0% vs current base | Reject exact `wm32-wn32` for promotion/default; keep GUI at force-only and continue only with correctness-gated valid coopmat geometries | build_logs/agent-workload/e075-vulkan32k-gui-baseline-r1.diagnostics.md, build_logs/agent-workload/e075-vulkan32k-gui-wm32wn32-r3.diagnostics.md, build_logs/agent-workload/e075-vulkan32k-gui-wm32wn32-fixed-r1-e075shape.diagnostics.md, build_logs/agent-workload/e075-vulkan32k-gui-wm128wn32-r1-e075shape.diagnostics.md, docs/research/experiments/E075_vulkan_32k_gui_prefill_runtime_profile.md |
| 2026-05-20 | E076 | H31 Vulkan 32k valid follow-up | 9.8493 safe force-only Vulkan / 11.0606 ROCm fresh control | best no-code tie `b4096/ub1024` 9.8353; `f16/f16` KV 8.8361; post-guard base 9.8389 | best candidate -0.14%; post-guard base -0.11%; all valid variants/KV/shape gates below base | Reject no-code gates; keep safe force-only Vulkan and generalized coopmat variant guard; next work must be deeper Q3_K prefill profiling/code | build_logs/agent-workload/e076-vulkan32k-valid-base-r1.diagnostics.md, build_logs/agent-workload/e076-vulkan32k-shape-b4096ub1024-r1.diagnostics.md, build_logs/agent-workload/e076-vulkan32k-kvf16-r1.diagnostics.md, build_logs/agent-workload/e076-vulkan32k-postguard-base-r1.diagnostics.md, docs/research/experiments/E076_vulkan_32k_valid_prefill_followup.md |
| 2026-05-20 | E078 | H31 Vulkan 12k Q3_K route trace | 6.4679 Vulkan / 7.1936 ROCm same-lane controls | best code probe 6.4560 (`LOAD_VEC_A=4`); Q8_1/MMQ route 3.7979; other gates below base | best -0.18%; Q8_1 route -41.3%; active Q3_K `MUL_MAT` is 71.84% trace share | Reject and revert probes; continue on active `mul_mm.comp` Q3_K coopmat dequant path, not MMQ-only routes | build_logs/agent-workload/e078-vulkan12k-perflog-prefill-r1.server.log, build_logs/agent-workload/e078-vulkan12k-pipestats-q3all-r1.server.log, build_logs/agent-workload/e078-vulkan12k-q3loadvec4-r1.diagnostics.md, build_logs/agent-workload/e078-vulkan12k-coopmat-q3-q8mmq-r1.diagnostics.md, docs/research/experiments/E078_vulkan12k_q3k_prefill_route_trace.md |
| 2026-05-20 | E079 | H31 Vulkan Q3_K f16 dequant | 884.96 tok/s fixed pp7488 baseline | 872.01 tok/s f16-dequant candidate | -1.46% prompt gate; first workload TPS was invalid due prompt-token mismatch | Reject and revert shader probe; keep Vulkan CMake GLSL helper dependency fix | build_logs/agent-workload/e079-vulkan-baseline-forcedregen-pp7488.md, build_logs/agent-workload/e079-vulkan-q3-f16dequant-forcedregen-pp7488.md, docs/research/experiments/E079_vulkan12k_q3k_f16_dequant_probe.md |
| 2026-05-20 | E080 | H31 Vulkan Q3_K unsigned scale | 884.96 tok/s fixed pp7488 baseline | 881.07 tok/s unsigned-scale candidate | -0.44% prompt gate | Reject and revert; keep original `int8_t us` scale expression | build_logs/agent-workload/e080-vulkan-q3-unsigned-scale-pp7488.md, docs/research/experiments/E080_vulkan12k_q3k_unsigned_scale_probe.md |
| 2026-05-20 | E081 | H31 Vulkan Q3_K coopmat stride16 | 884.96 tok/s fixed pp7488 baseline | 802.36 tok/s Q3_K stride16 candidate | -9.33% prompt gate | Reject and revert; `BK/2+4` padding is important for active coopmat route | build_logs/agent-workload/e081-vulkan-q3-stride16-pp7488.md, docs/research/experiments/E081_vulkan12k_q3k_coopmat_stride16_probe.md |
| 2026-05-20 | E082 | H31 Vulkan Q3_K coopmat stride18 | 908.23 tok/s fixed pp7488 r3 baseline; ROCm pp7488 1097.66 | 922.62 tok/s stride18 r3; stats run 924.62 | +1.58% prompt gate; Vulkan still -15.9% vs ROCm pp7488 | Keep for continued testing; Q3_K stride18 lowers active pipeline to 118 VGPR / 20480 B LDS | build_logs/agent-workload/e082-vulkan-q3-stride18-pp7488-r3.md, build_logs/agent-workload/e082-vulkan-baseline-pp7488-r3.md, build_logs/agent-workload/e082-vulkan-q3-stride18-pipestats-pp7488.log, docs/research/experiments/E082_vulkan12k_q3k_coopmat_stride18_probe.md |
| 2026-05-20 | E083 | H31 Vulkan Q3_K coopmat stride19 | 922.62 tok/s E082 stride18 r3 | 633.65 tok/s stride19 r1 | -31.3% prompt gate | Reject and revert to stride18; odd stride is hostile to active coopmat path | build_logs/agent-workload/e083-vulkan-q3-stride19-pp7488.md, docs/research/experiments/E083_vulkan12k_q3k_coopmat_stride19_probe.md |
| 2026-05-20 | E084 | H31 Vulkan Q3_K coopmat stride22 | 922.62 tok/s E082 stride18 r3 | 894.36 tok/s stride22 r1 | -3.06% vs stride18 | Reject and revert to stride18; larger even stride does not help | build_logs/agent-workload/e084-vulkan-q3-stride22-pp7488.md, docs/research/experiments/E084_vulkan12k_q3k_coopmat_stride22_probe.md |
| 2026-05-20 | E085 | H31 Vulkan Q3_K stride18 tile scout | 922.62 tok/s E082 stride18 r3 | `wn32` 915.98; `wn16` 771.75; `wm128-wn32` 892.75 | all below stride18 base | Reject tile variants; continue source-level shader work with base stride18 | build_logs/agent-workload/e085-vulkan-q3-stride18-wn32-pp7488.md, build_logs/agent-workload/e085-vulkan-q3-stride18-wn16-pp7488.md, build_logs/agent-workload/e085-vulkan-q3-stride18-wm128wn32-pp7488.md, docs/research/experiments/E085_vulkan12k_q3k_stride18_tile_scout.md |
| 2026-05-20 | E086 | H31 Vulkan Q3_K correct LOAD_VEC_A=4 | 922.62 tok/s E082 stride18 r3; workload prompt 905.64 | 961.82 tok/s pp7488 r3; workload prompt 934.80 | +4.25% prompt gate; +3.22% workload prompt eval | Keep; corrected Q3_K loadvec4 writes two pairs per invocation and lowers active pipeline to 113 VGPR | build_logs/agent-workload/e086-vulkan-q3-correct-loadvec4-pp7488-r3.md, build_logs/agent-workload/e086-vulkan12k-q3-correct-loadvec4-r1.diagnostics.md, build_logs/agent-workload/e086-vulkan-q3-correct-loadvec4-pipeline-stats.log, docs/research/experiments/E086_vulkan12k_q3k_correct_loadvec4_probe.md |
| 2026-05-20 | E087 | H31 Vulkan Q3_K correct LOAD_VEC_A=8 | 961.82 tok/s E086 loadvec4 r3 | 947.44 tok/s loadvec8 r1 | -1.50% vs E086 r3 | Reject and revert to E086 loadvec4; 8-value load likely raises register/dequant pressure | build_logs/agent-workload/e087-vulkan-q3-correct-loadvec8-pp7488.md, docs/research/experiments/E087_vulkan12k_q3k_correct_loadvec8_probe.md |
| 2026-05-20 | E088 | H31 Vulkan Q3_K loadvec4 pair-scale helper | 961.82 tok/s E086 loadvec4 r3 | 959.89 tok/s pair-scale r1 | -0.20% vs E086 r3 | Reject and revert; compiler/simple helper already near optimum, paired helper adds complexity without gain | build_logs/agent-workload/e088-vulkan-q3-loadvec4-pairscale-pp7488.md, docs/research/experiments/E088_vulkan12k_q3k_loadvec4_pairscale_probe.md |
| 2026-05-20 | E089 | H31 Vulkan Q3_K loadvec4 stride20 recheck | 961.82 tok/s E086 stride18 r3 | 911.74 tok/s stride20 r1 | -5.21% vs E086 | Reject and revert; stride18 remains necessary after loadvec4 | build_logs/agent-workload/e089-vulkan-q3-loadvec4-stride20-pp7488.md, docs/research/experiments/E089_vulkan12k_q3k_loadvec4_stride20_recheck.md |
| 2026-05-20 | E090 | H31 Vulkan Q3_K loadvec4 packed32 pair | 961.82 tok/s E086 loadvec4 r3 | 951.79 tok/s packed32-pair r1 | -1.04% vs E086 | Reject and revert; packed32 shifts cost more than saved loads | build_logs/agent-workload/e090-vulkan-q3-loadvec4-packed32pair-pp7488.md, docs/research/experiments/E090_vulkan12k_q3k_loadvec4_packed32_pair_probe.md |
| 2026-05-20 | E091 | H31 Vulkan Q3_K E086 tile re-scout | 961.82 tok/s E086 pp7488 r3; workload 6.6277 / prompt 934.80 | `wn48` 972.31 tok/s pp7488 r3; workload 6.7981 / prompt 962.86 | +1.09% prompt gate; +2.57% workload aggregate vs E086 r1 | Downgraded by E093; `wn48` static layout invalid for BN=128, no promotion/profile until active-layout proof | build_logs/agent-workload/e091-vulkan-q3-e086-wn48-pp7488-r3.md, build_logs/agent-workload/e091-vulkan12k-q3-e086-wn48-r3.diagnostics.md, build_logs/agent-workload/e091-vulkan-q3-e086-wn48-pipeline-stats.log, docs/research/experiments/E091_vulkan12k_q3k_e086_tile_rescout.md |
| 2026-05-20 | E092 | H31 Vulkan Q3_K prebuild gate tooling | blind micro-probe loop | static gate computes +20.81% required local Q3_K speedup, flags dequant-reuse-only low ceiling, and marks `BK=64` as needs-resource-proof | workflow improvement, no TPS claim | Keep; run before new H31 shader/code probes to reject known bad analogues without builds | scripts/research/vulkan_q3k_prebuild_gate.py, build_logs/agent-workload/e092-vulkan-q3k-prebuild-gate-smoke.md, docs/research/experiments/E092_vulkan_q3k_prebuild_gate_tooling.md, docs/research/PERF_WORKSPACE.md, docs/research/HYPOTHESES.md |
| 2026-05-20 | E093 | H31 Vulkan warptile static scout | manual tile env probing | static scout flags `wn48`/`wn96` invalid and runtime `base-fallback`, marks `block128`/`wn64` same-as-base, and adds BK/K-loop proxy | workflow correction, no TPS claim | Keep; accepted H31 baseline reverts to E086 source-only unless tile variant passes static layout/resource validation | scripts/research/vulkan_warptile_static_scout.py, build_logs/agent-workload/e093-vulkan-warptile-static-scout.md, docs/research/experiments/E093_vulkan_warptile_static_scout.md |
| 2026-05-20 | E094 | Vulkan/ROCm 32k spec-none controls | Vulkan force-large `9.7504` / prompt `888.75`; ROCm `10.9702` / prompt `1149.81` | control-only, no candidate | Vulkan -11.12% aggregate, -22.70% prompt, +16.02% decode vs ROCm | Keep as control checkpoint; 32k gap remains prompt/prefill-side and does not change H31 direction | build_logs/agent-workload/vscode-vulkan32k-control-r1.diagnostics.md, build_logs/agent-workload/vscode-rocm32k-control-r1.diagnostics.md, docs/research/experiments/E094_vulkan_rocm_32k_specnone_controls.md |
| 2026-05-20 | E095 | Vulkan feature snapshot tooling | ad hoc glslc/vulkaninfo checks | `glslc` supports coopmat/coopmat2/int-dot/bfloat16; runtime has `VK_KHR_cooperative_matrix` but not `VK_NV_cooperative_matrix2` | workflow/device gate, no TPS claim | Keep; do not pursue NV coopmat2/mul_mm_cm2 as AMD RX 9070 XT route on this driver | scripts/research/vulkan_feature_snapshot.py, build_logs/agent-workload/e095-vulkan-feature-snapshot.md, docs/research/experiments/E095_vulkan_feature_snapshot_tooling.md |
| 2026-05-20 | E096 | SPIR-V opcode summary tooling | manual `spirv-dis` one-offs | cm1 Q3_K SPIR-V has KHR coopmat ops (`Load=2`, `MulAdd=1`, `Store=3`); plain Q3_K SPIR-V has no coopmat ops | workflow/shader fingerprint, no TPS claim | Keep; use before future shader-route claims to prove a real mechanism changed | scripts/research/spirv_op_summary.py, build_logs/agent-workload/e096-spirv-op-summary-q3k.md, docs/research/experiments/E096_spirv_opcode_summary_tooling.md |
| 2026-05-20 | E097 | corrected Vulkan warptile static model | wrong subgroup/coopmat constants | corrected model matches driver: subgroup `64`, coopmat `16x16x16`, base Q3 LDS `20480 B`; flags `wn48/wn96` invalid | workflow correction, no TPS claim | Keep; require this scout before new H31 tile/env probes | scripts/research/vulkan_warptile_static_scout.py, build_logs/agent-workload/e097-warptile-static-scout-corrected.md, docs/research/experiments/E097_vulkan_warptile_static_model_correction.md |
| 2026-05-20 | E098 | H31 Q3_K large-tile probes | base pp7488 `983.21` | `bn256` `947.12`; `bm256` `909.59`; `bn256-wn128` `921.84`; `bn256-wm128` `940.21` | all negative | Reject and remove runtime env variants; LDS/register pressure beats dequant proxy reduction | build_logs/agent-workload/e098-pipeline-stats-base-recheck-q3k-pp7488.txt, build_logs/agent-workload/e098-pipeline-stats-bn256-q3k-pp7488.txt, docs/research/experiments/E098_vulkan_q3k_bn256_large_tile_probe.md |
| 2026-05-20 | E099 | H31 Q8 route trace | active route `matmul_q3_k_f32_f16acc_aligned_l` | forced Q8 route `matmul_q3_k_q8_1_l`, pp256 `225.08`, `143 VGPR / 28672 B LDS` | strongly negative | Reject Q8_1/int-dot route; remove temporary force code, keep route trace diagnostic | build_logs/agent-workload/e099-force-intdot-q8-route-p256.txt, build_logs/agent-workload/e099-q3k-q8-pipeline-create-stats-p256.txt, docs/research/experiments/E099_vulkan_q8_route_trace_and_negative_control.md |
| 2026-05-20 | E100 | H31 32k controls + store/shape gates | Vulkan 32k `10.5230`, prompt `993.94`; ROCm `10.8879`, prompt `1132.44` | aligned-store workload `10.4974`; nearby shapes `10.06-10.30`; `ub1536` timeout | store/shape gates negative | Keep original store path and `b5120/ub1024`; prompt gap remains code-level | build_logs/agent-workload/e100-vulkan32k-store-baseline-r1.diagnostics.md, build_logs/agent-workload/e100-rocm32k-current-control-r1.diagnostics.md, docs/research/experiments/E100_vulkan_current_controls_store_and_shape_gates.md |
| 2026-05-20 | E101 | H31 Q3_K dequant microforms | current pp7488 around `961.82-983.48` | shift/mask `927.51`; scale-int `929.30` | negative | Reject arithmetic-only rewrites; LLPC prefers existing helper pattern | build_logs/agent-workload/e100-q3k-shiftmask-pp7488-r1.txt, build_logs/agent-workload/e101-q3k-scale-int-pp7488-r1.txt, docs/research/experiments/E101_vulkan_q3k_dequant_micro_antipatterns.md |
| 2026-05-20 | E102 | AMD auto-large matmul default | disabled auto-large pp7488 `708.19` | no-env auto-large pp7488 `983.48`; 32k no-env workload `10.46` | +38.9% vs disable control; same fast path as former force env | Keep; auto-enable fast large path on local eligible AMD proprietary coopmat device, with `GGML_VK_DISABLE_AMD_LARGE_MATMUL=1` rollback | build_logs/agent-workload/e102-vulkan-auto-large-noenv-pp7488-r1.txt, build_logs/agent-workload/e102-vulkan32k-auto-large-noenv-r1.diagnostics.md, docs/research/experiments/E102_vulkan_amd_auto_large_matmul_default.md |
| 2026-05-20 | E103 | H35 ROCm Q3_K route reuse trace | diagnostic-only | `2792` Q3_K rows, `349` unique keys, all keys repeated `8` times; `src0_convert_ms=3260.082 ms` | no TPS claim; unlimited fp16 cache would save `2852.549 ms` convert but need `42.002 GiB` | Keep default-off trace; proceed to bounded route probes, not unlimited cache | build_logs/agent-workload/e103-rocm-q3k-route-reuse-r1.server.log, docs/research/experiments/E103_rocm_q3k_route_reuse_trace.md |
| 2026-05-20 | E104 | H35 Q3_K persistent fp16 cache | 11.74 (`base-notrace-r1`) | 9.56 (`attn_gate` 2.88 GiB cache), 11.59 (480 MiB cache) | -18.6%; -1.3% | Reject and revert; cache removes conversion but worsens residency/prompt eval | build_logs/agent-workload/e104-rocm-q3k-*.csv, docs/research/experiments/E104_rocm_q3k_persistent_cache_probe.md |
| 2026-05-20 | E105 | H35 Q3_K MMQ route override | 11.74 (`base-notrace-r1`) | 11.54 (`attn_gate` all), 11.68 (`attn_gate` tail), 11.44 (all Q3_K tail) | -1.7%; -0.5%; -2.6% | Reject and revert; existing MMQ route is not the large-Q3_K prefill answer | build_logs/agent-workload/e105-rocm-q3k-*.csv, docs/research/experiments/E105_rocm_q3k_mmq_route_probe.md |
| 2026-05-20 | E106 | H35 ROCm Q3_K split refresh | 11.8464 (`control-r1`) | diagnostic split `11.2167`; Q3_K `2792` rows, `349` keys; Q3_K split `src0_convert_ms=3257.251`, `gemm_ms=6107.363` | no candidate TPS claim; trace overhead/regression expected | Keep H35 open but require pre-stage sync/event timing before pure local attribution | build_logs/agent-workload/e106-rocm-q3k-control-r1.csv, build_logs/agent-workload/e106-rocm-q3k-split-r1.server.log, docs/research/experiments/E106_rocm_q3k_split_refresh_gate.md |
| 2026-05-20 | E107 | H09 cold-first speculative coverage gate | 11.8464 (`E106 control-r1`) | 11.7838 (`ngram-mod 24/48/64`), 11.3471 (`ngram-mod 12/16/32`), 11.2810 (`ngram-simple n8/m16`) | -0.53%; -4.22%; -4.77%; effective acceptance max `0.004908` | Reject for cold-first q4-KV lane; require coverage/effective acceptance before speculative promotion | build_logs/agent-workload/e107-rocm-q3k-*.csv, build_logs/agent-workload/e107-rocm-q3k-*.server.log, docs/research/experiments/E107_q3k_rocm_ngram_mod_cold_gate.md |
| 2026-05-20 | E108 | GDN num-warps geometry probe | 11.7604 (`control-r1`) | 11.7408 (`GGML_GDN_NUM_WARPS=2`), 11.7258 (`=1`) | -0.17%; -0.29% | Reject and revert; require resource/occupancy proof before more GDN block-geometry probes | build_logs/agent-workload/e108-rocm-gdn-*.csv, docs/research/experiments/E108_rocm_gdn_num_warps_probe.md |
| 2026-05-20 | E109 | Vulkan exact 12k q4-KV route A/B | ROCm `11.76-11.85` control corridor | Vulkan full offload loaded, first task timed out, `0.0000 TPS` | not practical on this lane | Reject Vulkan as replacement route for exact `ctx=12288,b=6144,ub=2048,q4_0` cold-first profile | build_logs/agent-workload/e109-vulkan12k-q3k-q4kv-r1.diagnostics.md, docs/research/experiments/E109_vulkan_rocm_12k_q3k_q4kv_ab.md |
| 2026-05-20 | E110 | ROCm Q3_K `-fit off` gate | 11.7604 (`E108 control-r1`) | 11.7557 (`-fit off`) | tie/noise | Reject transfer of Q4_K `-fit off` lesson to Q3_K_S without fresh A/B | build_logs/agent-workload/e110-rocm-q3k-fitoff-r1.csv, docs/research/experiments/E110_rocm_q3k_fitoff_gate.md |
| 2026-05-20 | E111 | ROCm prompt-cache/checkpoint repeated-session route | 11.8464 cold-first (`E106 control-r1`) | 14.6132 r1; 17.7984 r3; after-first tasks about `20.00 TPS` | r3 +50.24% vs cold-first reference; after-first +68.8%; not a cold-first kernel claim | Keep as confirmed repeated/steady route; leave cache/checkpoints enabled for practical sessions, disable only for cold-first kernel claims | build_logs/agent-workload/e111-rocm-q3k-reuse-steady-r1.csv, build_logs/agent-workload/e111-rocm-q3k-reuse-steady-r3.csv, docs/research/experiments/E111_rocm_q3k_reuse_steady_gate.md |
| 2026-05-20 | E112 | ROCm prompt-cache + ngram stacked session route | 17.7984 (`E111 reuse r3`) | 18.7194 (`ngram-mod 24/48/64` reuse r3); after-first about `21.40 TPS` | +5.17% aggregate; after-first +7.00%; `102/126` draft tokens accepted in two bursts | Keep as opt-in stacked repeated/session route; not a cold-first default | build_logs/agent-workload/e112-rocm-q3k-reuse-ngram244864-r3.csv, build_logs/agent-workload/e112-rocm-q3k-reuse-ngram244864-r3.server.log, docs/research/experiments/E112_rocm_q3k_reuse_ngram_gate.md |
| 2026-05-21 | E113 | Driver 32.0.31007.5012 rebaseline + session ngram retune | cold `11.9858`; reuse `17.8934`; Vulkan pp7488 warmed `962.41` vs ROCm `1159.49` | reuse + `ngram-mod 12/16/32` `19.0148` / `19.5051`; after-first mean `23.17` / `23.90`; `ngram-simple` `15.3491` | new session best +6.27%/+9.00% vs reuse aggregate; after-first +14.7%/+18.3%; cold baseline +1.18% vs E106 | Keep post-driver baselines; prefer `ngram-mod 12/16/32` as opt-in repeated/session route; reject `ngram-simple` | build_logs/agent-workload/e113-driver5012-*.csv, build_logs/agent-workload/e113-driver5012-*.md, docs/research/experiments/E113_driver_update_rebaseline.md |
| 2026-05-21 | E114 | ROCm session ngram match scout | 19.5051 (`E113 12/16/32 best`) | 14.2479 (`ngram-mod 8/16/32`) | -26.96%; local acceptance `0.136029`, effective `0.004251`, decode `20.33 tok/s` | Reject; shorter match creates too many bad drafts, keep `12/16/32` | build_logs/agent-workload/e114-driver5012-rocm-reuse-ngram081632-r3.csv, build_logs/agent-workload/e114-driver5012-rocm-reuse-ngram081632-r3.server.log, docs/research/experiments/E114_rocm_session_ngram_match_scout.md |
| 2026-05-21 | E115 | ROCm post-driver prefill shape sweep | 11.9858 (`b6144/ub2048`) | best candidate 11.8144 (`b8192/ub2048`); others 11.46-11.77 | all negative | Reject no-code shape alternatives; keep `b6144/ub2048`, return to H35 route/kernel work | build_logs/agent-workload/e115-driver5012-cold-*.csv, docs/research/experiments/E115_rocm_driver5012_prefill_shape_sweep.md |
| 2026-05-21 | E116 | Decode-focused backend/KV gates | ROCm q4 29.1685 | Vulkan q4 39.8801 r3; Vulkan f16 40.2753 r3 | Vulkan f16 +38.08% vs ROCm q4 decode gate; q4->f16 Vulkan +0.99% | Keep Vulkan f16 as opt-in decode-heavy route after live-server sanity; reject ngram for decode-only | build_logs/agent-workload/e116-driver5012-decode-*.csv, docs/research/experiments/E116_driver5012_decode_route_gates.md |
| 2026-05-21 | E117 | ROCm prompt-heavy KV profile | q4 11.9858 | f16 11.9028; q8 11.6392 | f16 -0.69%; q8 -2.89% | Keep q4 KV for prompt-heavy ROCm default; f16 belongs only to decode/Vulkan route | build_logs/agent-workload/e117-driver5012-cold-rocm-*.csv, docs/research/experiments/E117_driver5012_prefill_kv_profile.md |
| 2026-05-21 | E118 | Real server output sanity for speed claims | E116 Vulkan f16 decode `40.2753` r3 | user live server check: normal thinking/answers; ROCm bounded-reasoning direct server answer `finish_reason=stop`, decode `29.52 tok/s` | correctness gate, no new speed claim | Keep E116 as real decode route; future breakthroughs require live-server corruption/symbol-spam smoke before promotion | build_logs/agent-workload/e118-realserver-rocm-q4-specnone-*.json, docs/research/experiments/E118_real_server_output_sanity.md |
| 2026-05-21 | E119 | Real-context 512-token decode-heavy session route | ROCm q4 `24.9524`; warm-only `25.82`; decode `28.4483` | Vulkan f16 `32.0298`; warm-only `33.89`; decode `39.4483` | +28.36% aggregate; +31.25% warm-only | Keep Vulkan f16 for long-answer/repeated-session route; keep ROCm q4 for cold prompt-heavy default | build_logs/agent-workload/e119-realctx512-*.csv, docs/research/experiments/E119_realctx512_vulkan_decode_session_route.md |
| 2026-05-21 | E120 | Vulkan real-context 512-token KV tie-breaker | Vulkan f16 `32.0298`; warm-only `33.89`; KV `768 MiB` | Vulkan q4 `32.1668`; warm-only `33.96`; decode `40.1350`; KV `216 MiB` | +0.43% aggregate and -552 MiB KV vs f16 | Prefer Vulkan q4 KV for long-answer/session route; f16 becomes diagnostic/tie route | build_logs/agent-workload/e120-realctx512-vulkan-q4-specnone-r3.csv, docs/research/experiments/E120_vulkan_realctx512_kv_tiebreaker.md |
| 2026-05-21 | E121 | Real-context 256-token backend boundary | ROCm q4 `22.3563`; warm-only `23.88`; decode `28.7067` | Vulkan q4 `26.6050`; warm-only `29.43`; decode `40.0600` | +19.00% aggregate; +23.24% warm-only | Use Vulkan q4 for medium/long repeated-session answers; boundary is below 256 tokens | build_logs/agent-workload/e121-realctx256-*.csv, docs/research/experiments/E121_realctx256_backend_boundary.md |
| 2026-05-21 | E122 | Real-context 128-token backend boundary | ROCm q4 `18.3480`; warm-only `20.55`; cold-only `15.11`; decode `28.8350` | Vulkan q4 `19.6365`; warm-only `23.15`; cold-only `15.06`; decode `40.2400` | +7.02% aggregate; +12.65% warm-only; cold-first tie | Repeated/session route uses Vulkan q4 at 128+ tokens; cold short prompt-heavy remains ROCm | build_logs/agent-workload/e122-realctx128-*.csv, docs/research/experiments/E122_realctx128_backend_boundary.md |
| 2026-05-21 | E123 | ROCm vbuffer chunk scout after driver 5012 | E113 cold `11.9858`; prompt `1272.84` | 128 MiB `11.8684`; 64 MiB `11.8013`; single-chunk `11.7784` | all negative; single-chunk only -1.73%, no huge cliff at 12k | Keep default chunking; allocator knob is not next prefill speed source | build_logs/agent-workload/e123-driver5012-rocm-cold-vbuf*.csv, docs/research/experiments/E123_driver5012_rocm_vbuffer_chunk_scout.md |
| 2026-05-21 | E124 | Vulkan session ngram stack probe | Vulkan q4 spec none `19.6365`; warm-only `23.15`; decode `40.2400` | Vulkan q4 ngram `14.3229`; warm-only `16.72`; decode `23.6333`; effective acceptance `0.004844` | -27.06% aggregate | Reject ngram on Vulkan; keep Vulkan q4 session route as `spec=none` | build_logs/agent-workload/e124-realctx128-vulkan-q4-ngram121632-r3.csv, docs/research/experiments/E124_vulkan_session_ngram_stack_probe.md |
| 2026-05-21 | E125 | Vulkan `-ngl 0` CPU fallback route | default `1.7703`; prompt `32.5033`; decode `2.3267` | `--no-mmap` `1.8815`; `--no-mmap+t6` `1.8931`; `--no-op-offload` `0.8900`; `ngl32` `3.46`; `ngl48` `6.03` | `--no-mmap` +6.28%; `--no-op-offload` -49.7%; partial offload scales with remaining CPU layers | Keep `--no-mmap` and op-offload for CPU fallback; reject no-op-offload/mlock/f16KV/ngram; next code route is Q3_K x86 vec-dot/repack | build_logs/agent-workload/e125-*.csv, docs/research/experiments/E125_vulkan_cpu0offload_route_map.md, docs/research/VULKAN_CPU_0OFFLOAD_ROUTE_MAP.md |
| 2026-05-21 | E126 | CPU Q3_K shuffle preload A/B | clean `1.8067`; decode `2.4833` | local shuffle preload `1.8611`; decode `2.4800` | aggregate +3.01% but decode unchanged/slightly lower | Do not promote as decode speedup; apparent win is prompt variance; keep H37 focused on structural Q3_K repack/interleaving | build_logs/agent-workload/e126-q3k-shuf-*.csv, docs/research/experiments/E126_cpu_q3k_shuffle_preload_ab.md |
| 2026-05-21 | E127 | CPU Q3_K prefetch probe | baseline64 `2.0716`; decode `2.42` | prefetch64 `2.0950`; decode `2.44` | +1.13% r1, inside noise | Reject and revert prefetch patch; hardware prefetch/dequant arithmetic likely dominate simple prefetch | build_logs/agent-workload/e127-q3k-prefetch-*.csv, docs/research/experiments/E127_cpu_q3k_prefetch_probe.md |
| 2026-05-21 | E128 | Vulkan 64k full-context rebaseline | Vulkan q4 `1.2896`, prompt `640.63`, decode `36.04`; ROCm q4 `1.5545`, prompt `799.09`, decode `22.83` | best Vulkan q4 `1.3406`, prompt `666.62`, decode `36.58` with `GGML_VK_ALLOW_GRAPHICS_QUEUE=1`, `--no-mmap`, `b8192/ub1024` | Vulkan best +3.95% vs Vulkan baseline, still -13.8% vs ROCm wall; perf trace `MUL_MAT q3_K` 47.79%, `FLASH_ATTN_EXT` 38.03% | Keep best Vulkan 64k route as opt-in; 64k blocker is prefill-side Q3_K + q4 FlashAttention, not decode/spec; reject q8 KV, FA scalar probe, FA-off, graph/fusion/async toggles | build_logs/agent-workload/e128-vulkan64k-c152k-b8192-ub1024-q4-graphicsq-nommap-confirm-none-noreuse-repo-summary.md, build_logs/agent-workload/e128-rocm64k-c152k-b2048-ub512-q4-none-noreuse-repo-summary.md, build_logs/agent-workload/e128-vulkan64k-c152k-b4096-ub1024-q4-perf1-ctx64k.server.log, docs/research/experiments/E128_vulkan64k_context_rebaseline.md |
| 2026-05-21 | E129 | Vulkan 64k FA coopmat1 tile probe | default `sg4/Bc64` prompt `670.70` | `sg2/Bc32` prompt `635.94`; `sg8/Bc128` prompt `515.29` | `sg2` -5.18%; `sg8` -23.17% | Reject and revert env-gated `GGML_VK_FA_CM1_SUBGROUPS` probe; default `Bc=64` remains best, so future FA work needs deeper mechanism than simple tile-size retune | build_logs/agent-workload/e129-vulkan64k-fa-cm1sg4-prefill1-repo-summary.md, build_logs/agent-workload/e129-vulkan64k-fa-cm1sg2-prefill1-repo-summary.md, build_logs/agent-workload/e129-vulkan64k-fa-cm1sg8-prefill1-repo-summary.md, docs/research/experiments/E129_vulkan64k_fa_cm1_tile_probe.md |
| 2026-05-21 | E130 | Vulkan 64k ubatch midpoint sweep | `b8192/ub1024` prompt `670.70` | `ub768` prompt `664.37`; `ub1280` prompt `661.06` | `ub768` -0.94%; `ub1280` -1.44% | Reject midpoint ubatch alternatives; keep `b8192/ub1024` as the H38 baseline and stop nearby shape sweeps unless code changes route behavior | build_logs/agent-workload/e130-vulkan64k-ub768-prefill1-repo-summary.md, build_logs/agent-workload/e130-vulkan64k-ub1280-prefill1-repo-summary.md, docs/research/experiments/E130_vulkan64k_ubatch_midpoint_sweep.md |
| 2026-05-21 | E131 | Vulkan 64k FA route trace and narrow gates | E128 best full run `1.3406`; E129 default screen prompt `670.70` | FA route trace: coopmat1 q4/q4 `Br=16,Bc=64,D_split=8,row_split=4`, main `N=1024,KV=1024..57344`, `split_k=1`, `use_mask_opt=1`; mask-opt disabled prompt `639.44`; f16acc full `1.3380`, prompt `666.86`, decode `36.16` | mask-opt disable about -4.3%; f16acc full -0.19% wall vs E128 best | Keep default-off `GGML_VK_FA_ROUTE_TRACE`; reject mask-opt disable and FA f16acc. Future FA work needs shader/resource analysis, not trivial mask/accumulation toggles | build_logs/agent-workload/e131-vulkan64k-fa-route-trace-c152k-b8192-ub1024-q4-ctx64k.server.log, build_logs/agent-workload/e131-vulkan64k-fa-disable-maskopt-c152k-b8192-ub1024-q4-screen-repo-summary.md, build_logs/agent-workload/e131-vulkan64k-fa-force-f16acc-c152k-b8192-ub1024-q4-confirm120-repo-summary.md, docs/research/experiments/E131_vulkan64k_fa_route_trace_and_gates.md |
| 2026-05-21 | E132 | Vulkan 64k FA resource + SHMEM gate | default main FA route prompt `669.77`; coopmat1 q4/q4 resources `98 VGPR`, `76 SGPR`, `26112 B LDS`, `0 scratch` | forced SHMEM staging fell back to scalar FA `Bc=32`, `192 VGPR`, `6144 B LDS`, prompt `520.18` | about -22.3% prompt vs default diagnostic | Reject/revert SHMEM staging; support gate/fallback proves this is not a valid coopmat1 route on current driver. Keep resource stats for future FA work | build_logs/agent-workload/e132-vulkan64k-fa-pipeline-stats-c152k-b8192-ub1024-q4-ctx64k.server.log, build_logs/agent-workload/e132-vulkan64k-fa-shmem-staging-c152k-b8192-ub1024-q4-screen-repo-summary.md, docs/research/experiments/E132_vulkan64k_fa_resource_and_shmem_gate.md |
| 2026-05-22 | E133 | Vulkan 64k perf shape summary | E128 perf log `MUL_MAT q3_K 42684.45 ms`, `FLASH_ATTN_EXT 33965.16 ms` | parser output: top Q3_K shapes `17408x1024x5120 20338.69 ms` and `5120x1024x17408 11289.87 ms`; top two are `74.1%` of parsed Q3_K time | diagnostic-only, no TPS delta | Keep `vulkan_perf_shape_summary.py`; require shape-level evidence for future Vulkan 64k Q3_K/FA claims | scripts/research/vulkan_perf_shape_summary.py, build_logs/agent-workload/e133-vulkan64k-perf-shape-summary.md, docs/research/experiments/E133_vulkan64k_perf_shape_summary.md |
| 2026-05-22 | E134 | Vulkan 64k complex route gate | E128 Vulkan best `1.3406 TPS`; ROCm same-lane target `1.5545 TPS`; required wall speedup `1.1596x` | route ceiling: FFN gate/up share `24.91%`, all Q3_K `52.28%`, FA `41.60%`, Q3_K+FA `93.87%`; required local speedups are `2.234x`, `1.357x`, `1.494x`, and `1.172x` respectively | diagnostic-only, no TPS delta | Stop isolated micro-probes; next H38 code branch should be route-level Q3_K large-prefill work with dense FFN graph/resource proof, plus FA long-KV redesign as the second route | scripts/research/vulkan_route_ceiling.py, build_logs/agent-workload/e134-vulkan64k-route-ceiling.md, docs/research/experiments/E134_vulkan64k_complex_route_gate.md |
| 2026-05-22 | E135 | Vulkan 64k dense FFN route trace | E134 required graph proof before FFN route work | real `llama-server` trace found `63 x q3_K SWIGLU` prefill candidates with `m=17408,n=1024,k=5120` in each active 64k graph; prompt eval `660.89 tok/s` diagnostic run | diagnostic-only, no TPS delta | Keep `GGML_VK_FFN_ROUTE_TRACE`; proceed only to resource-gated dense FFN Q3_K route design or Q3_K repack/layout if dual-A fusion is too expensive | build_logs/agent-workload/e134-vulkan64k-ffn-route-trace-ctx64k.server.log, docs/research/experiments/E135_vulkan64k_ffn_route_trace.md |
| 2026-05-22 | E136 | Vulkan 64k FFN route model | E135 graph proof; E134 FFN gate/up share `24.91%` and required `2.234x` local if alone | dual-A/same-B base model: `29696 B` LDS, accumulators `16 -> 32`, unchanged A proxy `2720.0 MiB`, removable proxy `1700.0 MiB`, local ceiling with A proxy `1.417x`, projected `1.4466 TPS` | diagnostic-only, no TPS delta | Do not make host-integrated FFN fusion the next solo implementation; target repeated A-dequant/layout or stack with FA long-KV | scripts/research/vulkan_ffn_route_model.py, build_logs/agent-workload/e136-vulkan64k-ffn-route-model.md, docs/research/experiments/E136_vulkan64k_ffn_route_model.md |
| 2026-05-22 | E137 | Vulkan Q3_K dual-N route gate | clean restored default pp7488 `974.92`, `113 VGPR`, `20480 B LDS`, `0 scratch` | temporary `niter2` compiled with `120 VGPR`, `20480 B LDS`, `0 scratch`, pp7488 `855.29`; temporary shared-source B guard also regressed default to `858.83` | reject before full 64k lane | Revert patch; do not pursue dual-N inside current `mul_mm.comp`. Future Q3_K route work must reduce A-side work without doubling accumulator footprint or perturbing the default shader fingerprint | build_logs/agent-workload/e137-vulkan-q3k-niter2-*.log, docs/research/experiments/E137_vulkan64k_q3k_niter2_gate.md |
| 2026-05-22 | E138 | Vulkan FA forced split-k gate | default full prompt screen `666.87 tok/s`, `split_k=1` on main chunks | forced `split_k=2` from `KV>=8192` routed as intended but prompt fell to `96.29 tok/s` | `-85.56%` prompt eval | Reject and revert split-k force. Existing FA split-k route adds temp writes, sync, and reduce dispatch per FA node; future FA long-KV work must avoid per-node sync/reduce or model that overhead first | build_logs/agent-workload/e138-vulkan64k-fa-splitk*.md, docs/research/experiments/E138_vulkan64k_fa_forced_splitk_gate.md |
| 2026-05-22 | E139 | Vulkan Q3_K predequant route gate | direct Q3_K pp7488 `969.61` | force all large Q3_K through `Q3_K -> fp16 prealloc_x -> f16 matmul`: `743.65`; only `m>=17000`: `832.27`; only `k>=17000`: `929.40`; f16 route resources `77 VGPR`, `44 SGPR`, `22528 B LDS`, `0 scratch` | `-23.30%`, `-14.16%`, `-4.15%` | Reject and revert existing per-node predequant fallback. Future Q3_K repack/layout must avoid fp16 temp, global write/read traffic, and `ggml_vk_sync_buffers()` per hot matmul | build_logs/agent-workload/e139-vulkan-q3k-predequant-*.log, docs/research/experiments/E139_vulkan64k_q3k_predequant_route_gate.md |
| 2026-05-22 | E140 | Vulkan Q3_K matmul split-K gate | direct Q3_K pp7488 `968.74`; hot reverse shape default unsplit | force split-K2 for `m=5120,n=1024,k=17408`: `966.21`; split-K4: `964.46`; route trace confirmed forced split on the hot reverse shape | `-0.26%`, `-0.44%` | Reject and revert existing matmul split-K for the hot reverse Q3_K shape. It is near-neutral but not positive; the shape already has enough workgroups, so split-K mostly adds partial-output traffic, sync, and reduce work | build_logs/agent-workload/e140-vulkan-q3k-splitk*.log, docs/research/experiments/E140_vulkan64k_q3k_matmul_splitk_gate.md |
| 2026-05-22 | E141 | Vulkan KV dtype route gate | q4/q4 pp7488 `970.03` | f16/f16 pp7488 `996.00`; q8/q8 pp7488 `940.03`; f16/f16 64k server failed memory fit (`16183 MiB` projected vs `15221 MiB` free) | f16 `+2.68%` pp only; q8 `-3.09%`; f16 no 64k fit | Reject f16/q8 KV as H38 primary route. q4/q4 remains required for 64k fit; future FA work should optimize the existing single-dispatch q4 coopmat1 shader rather than staging/caching f16 KV | build_logs/agent-workload/e141-vulkan-kv-*.log, build_logs/agent-workload/e141-vulkan64k-f16kv-*.log, docs/research/experiments/E141_vulkan64k_kv_dtype_route_gate.md |
| 2026-05-22 | E142 | Vulkan FA Br32/Bc32 route gate | default `Br16/Bc64` pp7488 `971.09`, `98 VGPR / 76 SGPR / 26112 B LDS` | `Br32/Bc32` f32acc `896.97`, `133 VGPR / 83 SGPR / 27136 B LDS`; f16acc companion `922.22`, `134 VGPR / 83 SGPR / 25088 B LDS` | -7.63%; f16acc companion -5.03% | Reject and revert larger-Br cm1 route. It stayed single-dispatch coopmat1 q4/q4, but extra row live state raised VGPR enough to dominate any KV reuse benefit | build_logs/agent-workload/e142-vulkan-fa-br32bc32-*.log, docs/research/experiments/E142_vulkan64k_fa_br32bc32_route_gate.md |
| 2026-05-22 | E143 | Vulkan Q3_K large-N warptile route gate | default pp7488 `974.19`, `113 VGPR / 45 SGPR / 20480 B LDS / 0 scratch` | `bn192-wn96` `760.78`, `139 VGPR / 25088 B LDS`; `bn192-wm128-wn96` `137.71`, `171 VGPR / 784 B scratch`; `bn256-wn128` `659.02`; `bn256-wm128` `660.97` | `-21.90%`, `-85.86%`, `-32.35%`, `-32.15%` | Reject and revert large-N warptile family. Static A-dequant/workgroup reduction was real, but current `mul_mm.comp` pays too much in VGPR/LDS/scratch and occupancy; future Q3_K route needs a different layout/topology, not larger N tiles | build_logs/agent-workload/e143-vulkan-q3k-*.log, build_logs/agent-workload/e143-vulkan-q3k-*-static-scout.md, docs/research/experiments/E143_vulkan64k_q3k_bn192wn96_route_gate.md |
| 2026-05-22 | E144 | Vulkan Q3_K BK16 route gate | default pp7488 `972.77`, `113 VGPR / 45 SGPR / 20480 B LDS / 0 scratch` | `bk16` `587.52`, `70 VGPR / 46 SGPR / 12288 B LDS / 0 scratch`; `bk64` static LDS `36864 B` exceeds device budget | `-39.60%` | Reject and revert BK-depth route. Lower LDS/VGPR did not help because doubled K-loop/barrier cadence dominates; future BK changes need a barrier/resource model, not resource stats alone | build_logs/agent-workload/e144-vulkan-q3k-bk16-*.log, build_logs/agent-workload/e144-vulkan-q3k-bk-depth-static-scout.md, docs/research/experiments/E144_vulkan64k_q3k_bk16_route_gate.md |
| 2026-05-22 | E145 | Vulkan FA D-split route gate | default `D_split=8` pp7488 `978.88`, `98 VGPR / 76 SGPR / 26112 B LDS / 0 scratch` | `D_split=4` `953.24`; `D_split=16` `951.54`; route trace confirmed same coopmat1 q4/q4 `Br16/Bc64,row_split=4` path | `-2.62%`, `-2.79%` | Reject and revert simple `D_split` retune. Lower/higher output-state split does not change reported resources and loses runtime, so future FA work needs shader-body or per-KV-tail redesign rather than another cm1 tuning parameter | build_logs/agent-workload/e145-vulkan-fa-dsplit*.log, docs/research/experiments/E145_vulkan64k_fa_dsplit_route_gate.md |
| 2026-05-22 | E146 | Vulkan Q3_K BM256 route gate | default pp7488 `972.84`, `113 VGPR / 45 SGPR / 20480 B LDS / 0 scratch` | `bm256` `916.62`, `94 VGPR / 45 SGPR / 31744 B LDS / 0 scratch`; static model halved workgroup/B-reload proxy but kept A-pair dequants flat | `-5.78%` | Reject and revert BM256. B/workgroup reduction is real but near-limit LDS likely hurts occupancy/residency; prebuild gate now blocks `bm256`/large-tile repeats unless they name a new topology/layout | build_logs/agent-workload/e146-vulkan-q3k-bm256-*.log, docs/research/experiments/E146_vulkan64k_q3k_bm256_route_gate.md, scripts/research/vulkan_q3k_prebuild_gate.py |
| 2026-05-22 | E147 | Vulkan Q3_K layout route gate | GGUF-backed memory and A-reuse model for Q3_K FFN/all-Q3 layouts | FFN persistent fp16 delta `+25.03 GiB`, int8 `+9.09 GiB`, signed-nibble `+1.12 GiB`; all-Q3 signed-nibble `+1.58 GiB`; current Q3_K SPIR-V is only modestly heavier than f16/Q4_K in static opcode counts | design gate, no TPS claim | Reject persistent fp16/int8 and single-accumulator sequential-N analytically. Defer signed-nibble Q3_K layout until stronger instruction/resource proof; next complex route should move to FA long-KV shader-body work or a Q3_K topology that removes A-pair count without fp16 temp, accumulator blowup, near-limit LDS, or extra reduce | build_logs/agent-workload/e147-*.md, docs/research/experiments/E147_vulkan64k_q3k_layout_route_gate.md, scripts/research/vulkan_q3k_layout_route_gate.py |
| 2026-05-22 | E148 | Vulkan FA analytic causal mask route | same-build no-stats baseline pp7488 `971.41`; E128 parsed FA `33965.16 ms` | analytic gate: `99.71%` FA time eligible, mask-opt prepass proxy `51072.00 MiB`; candidate pp7488 `972.21`, resource gate `84 VGPR / 65 SGPR / 26112 B LDS` for full chunks | `+0.08%`, noise/tie | Reject and revert runtime prototype. Mask-opt prepass/sync looked plausible but is not the limiter; future FA work must target the main q4 K/V dequant + softmax/PV loop or a more structural long-KV traversal | build_logs/agent-workload/e148-vulkan-fa-causal-mask-*.log, build_logs/agent-workload/e148-vulkan-fa-causal-mask-gate.md, docs/research/experiments/E148_vulkan64k_fa_analytic_causal_mask_route.md, scripts/research/vulkan_fa_causal_mask_gate.py |
| 2026-05-30 | D076 | FA Bc scaling (Bc=128/96, shmem_staging=1) | bigprompt b512/ub256 | 575.89 | 429.90-433.90 | reject | shmem overflow → scalar fallback | D076_P002_VULKAN_FA_BC_SCALING.md |
| 2026-05-30 | D077 | coopmat2-on-RDNA4 feasibility gate | analytical | - | - | gate-only | FA is memory-bound; wider matmul doesn't help; sparse FA / K-comp are next | D077_P002_COOPMAT2_RDNA4_FEASIBILITY.md |
| 2026-07-07 | E266 | ROCm MTP depth-8 decode profile | `25.6412` TPS / `26.29` decode tok/s (`spec=none`, r3) | `42.1258` TPS / `44.68` decode tok/s (`mtp n8`, r3) | `+64.28%` aggregate, `+69.95%` decode; acceptance `54.33%` | Keep code fixes; use `--spec-type mtp --spec-draft-n-max 8` as current ROCm two-GPU generation-heavy MTP profile; do not claim 130k/60k-prompt headline yet | `build_logs/agent-workload/mtp-temp0-postbuild-none-confirm3.*`, `build_logs/agent-workload/mtp-temp0-postbuild-n8-confirm3.*`, `docs/research/experiments/E266_rocm_mtp_depth8_decode_profile.md` |
| 2026-07-08 | E267 | ROCm MTP big-prompt gate | `2.1774` TPS / `537.93` prompt tok/s / `20.19` decode tok/s (`spec=none`, `56371` prompt tokens) | `1.5997` TPS / `386.54` prompt tok/s / `18.15` decode tok/s (`mtp n8`) | `-26.5%` aggregate, `-28.1%` prompt, `-10.1%` decode; acceptance `54.62%` | Reject MTP n8 as cold large-prompt default until MTP prefill/hook overhead is fixed; keep E266 only as generation-heavy profile | `build_logs/agent-workload/mtp-bigprompt-none-r1.*`, `build_logs/agent-workload/mtp-bigprompt-n8-r1.*`, `docs/research/experiments/E267_rocm_mtp_bigprompt_gate.md` |
| 2026-07-09 | E268 | ROCm MTP windowed NextN gate | short baseline `28.3266` TPS / `30.32` decode; dual layer baseline `24.3710` TPS / `25.06` decode | short MTP n8 `47.4238` TPS / `54.04` decode; dual layer MTP n8 `39.5312` TPS / `41.71` decode | short `+67.4%` wall, `+78.2%` decode; dual layer `+62.2%` wall, `+66.4%` decode, acceptance `57.89%`; repo32k prompt overhead reduced to `-5.3%`, decode `+61.8%` | Keep windowed target NextN gate with default `LLAMA_SPEC_PREFILL_WINDOW=8192`; GUI/default MTP profile uses `--spec-type draft-mtp --spec-draft-n-max 8` with `-dev ROCm1,ROCm0 -sm layer -ts 1,1`; `-sm none` is single-GPU diagnostics only | `build_logs/agent-workload/mtp-windowed-*.{csv,diagnostics.md,server.log}`, `build_logs/agent-workload/rocm-dual-layer-mtp-polish-mt256-*.{csv,diagnostics.md,server.log}`, `docs/research/experiments/E268_rocm_mtp_windowed_nextn_gate.md` |
| 2026-07-09 | E269 | ROCm dual split baseline host-stage copy | dual layer baseline `24.3710` TPS / `25.06` decode tok/s (`-dev ROCm1,ROCm0 -sm layer -ts 1,1`) | buffer-level host-staged copy r3 `25.6137` TPS / `26.26` decode tok/s; best placement scout `25.4359` TPS / `26.17` decode tok/s (`-dev ROCm0,ROCm1 -ts 1,3 -mg 1`) | kept code `+5.10%` aggregate, `+4.80%` decode vs dual baseline; direct peer-copy opt-in stopped after 1 empty token | Keep safe buffer-copy fallback; do not enable `GGML_ROCM_ENABLE_PEER_COPY=1` by default; remaining single-vs-dual gap is host-staged split/sync overhead | `build_logs/agent-workload/rocm-dual-split-bufferhostcopy-mt256-none-r3.*`, `build_logs/agent-workload/rocm-dual-split-peercopy-dev01-mg1-mt64-none-r1.*`, `docs/research/experiments/E269_rocm_dual_split_baseline_drop.md` |
| 2026-07-09 | E270 | ROCm dual split pinned host-stage gate | clean E269 control `25.8288` TPS / `26.60` decode tok/s | pinned host-stage candidate `25.7722` TPS / `26.49` decode tok/s | noise/slightly negative | Reject and revert pinned staging candidate; continue H55 through copy-path timing, scheduler-copy reduction, or peer-copy correctness diagnostics only | `build_logs/agent-workload/rocm-dual-split-clean-control-short-mt256-none-r1.*`, `build_logs/agent-workload/rocm-dual-split-pinnedstage-short-mt256-none-r1.*`, `docs/research/experiments/E270_rocm_dual_split_pinned_host_stage.md` |
| 2026-07-09 | E271 | Vulkan single/dual no-MTP smoke | ROCm split context from E269/E270; no Vulkan dual baseline existed | Newer driver: `Vulkan0` single completed at `8.2558` TPS / `9.15` decode tok/s, physical Vulkan1 context smoke put the device into Windows `ConfigManagerErrorCode=31` with WER `LiveKernelEvent P1=141`; rollback driver `32.0.23033.1002`: Vulkan1 9B smoke, Vulkan1 27B smoke, and true dual `Vulkan0/Vulkan1` 27B smoke all completed, both devices stayed `OK` | no long-run dual speed result yet; Vulkan0 single remains far below ROCm on short Q3 lane; Vulkan1 drop is strongly driver-version dependent | Keep rollback driver for Vulkan tests; allow Vulkan1/dual only through smoke-first validation; added `GGML_VK_INIT_TRACE=1` tracer plus Vulkan staging/link fixes | `build_logs/agent-workload/vulkan0-single-short-mt256-none-r1.*`, `build_logs/agent-workload/vulkan1-single-short-mt256-none-r1.server.log`, `build_logs/agent-workload/vulkan-dual-layer-short-mt256-none-r1.server.log`, `docs/research/experiments/E271_vulkan_single_dual_no_mtp_smoke.md` |
| 2026-07-09 | E272 | Vulkan dual layer 130k big-prompt baseline | single physical GPU0 `0.6667` TPS / `639.61` prompt tok/s / `8.29` decode tok/s; single physical GPU1 `0.5224` TPS / `506.70` prompt tok/s / `5.74` decode tok/s | dual layer `0.5543` TPS / `504.91` prompt tok/s / `17.45` decode tok/s | vs best single GPU0: wall `-16.9%`, prompt `-21.1%`, decode `+110.5%`; dual is stable but not faster for prompt-heavy lane | Use physical GPU0 single as Vulkan no-MTP 130k big-prompt baseline; GPU asymmetry is expected because B550 Gaming X V2 primary slot is CPU PCIe 4.0 x16 while second x16-sized slot is chipset PCIe 3.0 x2; dual layer remains a decode/residency diagnostic | `build_logs/agent-workload/vulkan-single-gpu0-130k-big-c152k-mt64-none-r1.*`, `build_logs/agent-workload/vulkan-single-gpu1-130k-big-c152k-mt64-none-r1.*`, `build_logs/agent-workload/vulkan-dual-layer-130k-big-c152k-mt64-none-r2.*`, `docs/research/experiments/E272_vulkan_dual_layer_130k_baseline.md` |
| 2026-07-09 | E273 | Dual backend 130k big-prompt delta | ROCm dual `0.4089` TPS / `370.05` prompt tok/s / `15.76` decode tok/s (`b512/ub128`, `-dev ROCm1,ROCm0 -sm layer -ts 1,1`) | Vulkan dual `0.5543` TPS / `504.91` prompt tok/s / `17.45` decode tok/s (`b512/ub256`, `-dev Vulkan0,Vulkan1 -sm layer -ts 1/1 --no-mmap`) | Vulkan dual vs ROCm dual: aggregate `+35.6%`, prompt `+36.4%`, decode `+10.7%`, wall time `-26.2%` | For no-MTP practical 130k big-prompt dual mode, Vulkan is currently faster; ROCm remains the MTP backend focus | `build_logs/agent-workload/rocm-dual-layer-130k-big-c152k-mt64-none-r1.*`, `build_logs/agent-workload/vulkan-dual-layer-130k-big-c152k-mt64-none-r2.*`, `docs/research/experiments/E273_dual_backend_130k_big_prompt_delta.md` |
| 2026-07-09 | E274 | Vulkan dual MTP NextN placement | same MTP GGUF `spec=none`: `1.2044` aggregate TPS / `1111.69` prompt tok/s / `27.76` decode tok/s; pre-fix MTP n1 was slower (`1.0129`, prompt `932.85`, decode `24.47`) | code default `n2` with NextN tensors on Vulkan0, Vulkan NextN PP disabled, and prefill window 512: `1.2481` aggregate TPS / `1143.43` prompt tok/s / `34.57` decode tok/s; smoke n2 decode `51.69` tok/s | long-prompt `+3.63%` aggregate, `+2.85%` prompt, `+24.53%` decode; smoke n2 `+19.0%` aggregate, `+36.2%` decode vs smoke none | Keep Vulkan MTP defaults and recommend `--spec-draft-n-max 2`; n3 is stable but slower and n4 still crashes server process without driver drop | `build_logs/agent-workload/vulkan-dual-mtpgguf-130k-big-c152k-mt64-n2-auto-default512-r1.*`, `build_logs/agent-workload/vulkan-dual-mtpgguf-smoke-n2-autonextn0-nopp-mt64-r1.*`, `docs/research/experiments/E274_vulkan_dual_mtp_nextn_placement.md` |
| 2026-07-11 | E275 | Exact MTP prefill boundary + ROCm multi-column verify route | fresh 12k ROCm none `17.16` aggregate / `25.23` decode; legacy MTP trace `22.08` decode with target N3 `94.44 ms`; 49k prompt used to enable MTP for a whole 6206-row final batch | exact 512-row tail; RDNA4 Q3_K N>=2 uses MMQ: clean n4 `20.57` aggregate / `35.58` decode; target N3 `65.12 ms`; 49k ROCm n4 `1233.79` prompt / `26.75` decode, Vulkan n2 `1407.52` / `34.06` | short decode `+41.0%`, aggregate `+19.9%`; 49k prompt tax reduced to about `-3%`, decode `+28.1%` ROCm / `+18.3%` Vulkan | Keep exact tail and RDNA4 Q3_K MMQ cutoff; recommend ROCm n4, Vulkan n2. Next 1.6x route is fused multi-column Q3_K verify, not scheduler toggles or deeper draft | `build_logs/agent-workload/e275-*`, `docs/research/experiments/E275_mtp_exact_prefill_window_boundary.md` |
| 2026-07-12 | D079 | P003 Vulkan Q3 2000 target/evidence gate | no-warmup long control `1276.93 prompt tok/s`; target needs `1.5663x` | Q3_K 46.6%, FA 46.4%; tensor F16 `540.18` vs layer `1809.02`; 127 fallback allreduces/ubatch | diagnostic-only; tensor reaches 29.9% of layer | Reject tensor split before q8 KV; keep trace instrumentation and continue combined Q3_K+FA body/dataflow work | `build_logs/agent-workload/d079-*`, `docs/research/major-topology/D079_P003_VULKAN_Q3_2000_TARGET_GATE.md` |
| 2026-07-12 | D080 | P003 Vulkan layer-stage balance | equal `-ts 1,1` cold `1276.93 prompt tok/s` | `-ts 5,6` cold r3 run 1 `1350.01`; r3 mean `1327.82` | cold `+5.72%`, zero errors | Keep `5,6` as P003 baseline; stop ratio sweeps and continue source/topology work | `build_logs/agent-workload/d080-*`, `docs/research/major-topology/D080_P003_VULKAN_LAYER_STAGE_BALANCE.md` |
| 2026-07-19 | D081 | P003 q8 FA two-query-tile gate | q8 FA 46.4% share; default `98 VGPR / 76 SGPR / 26112 B LDS`; exposed limit `32768 B` | direct `Br32/Bc64` exceeds LDS; compact `Br32/Bc32` compiles at `65 VGPR / 79 SGPR / 32256 B LDS / 0 scratch` | clean two-order center `1430.13 -> 1416.16 prompt tok/s` (`-0.98%`); deterministic outputs match | Reject and remove both prototypes. Nearby exact two-query tiling is closed; next FA mechanism must use sparsity/KV compression or a materially different dataflow | `build_logs/agent-workload/vulkan-mtp49k-fa-*.{jsonl,server.log}`, `docs/research/major-topology/D081_P003_VULKAN_Q8_FA_TWO_QUERY_TILE_GATE.md`, `docs/research/experiments/E347_vulkan49k_q3_fa_candidate_gates.md` |
| 2026-07-12 | D082 | P003 Vulkan Q3 BN512 12k gate | layer control `1821.13 prompt tok/s` | candidate `950.35`; over-LDS hot route not selected | rejected | Remove runtime prototype and keep static rejection record | `build_logs/agent-workload/d082-vulkan12k-bn512-resources-r1.*`, `docs/research/major-topology/D082_P003_VULKAN_Q3_BN512_12K_GATE.md` |
| 2026-07-12 | D083 | P003 Vulkan Q3 NITER2 12k gate | layer control `1821.13 prompt tok/s`, Q3 route `82 VGPR` | candidate `1131.21`, `106 VGPR`, zero scratch | rejected | Remove second-accumulator prototype; occupancy loss dominates reuse | `build_logs/agent-workload/d083-vulkan12k-q3-niter2-resources-r1.*`, `docs/research/major-topology/D083_P003_VULKAN_Q3_NITER2_12K_GATE.md` |
| 2026-07-13 | D084 | Native Vulkan tensor all-reduce | original tensor about `540 prompt tok/s`; layer `1826.47` | native FP32 `809.03`; BF16 `1032-1043`; coherent 16-token output | BF16 about `1.9x` original tensor, still `43%` below layer | Keep opt-in communicator; true peer/device-group collective required before reopening as default | `build_logs/agent-workload/p003-vulkan12k-tensor-*.{jsonl,server.log}`, `docs/research/major-topology/D084_P003_VULKAN_NATIVE_TENSOR_ALLREDUCE.md` |
| 2026-07-20 | D087 | P003 RDNA4 compact KV/Q5 FA dequant | q8_0 `4352 MiB`; q5_1 `3072 MiB`; original q5_1 long r3 `1368.02 prompt tok/s` | bit-exact packed Q5 high-bit reconstruction: q5_1 long r3 `1411.60`, cold first `1454.44`; 58 q5_0 + 56 q5_1 FA cases pass; paired BFCL-lite q8/q5 `8/8` each | `+3.19%` r3 mean; `-1280 MiB` KV vs q8; comparable cold q5_1 within `2.69%` of q8 | Keep Vulkan Q5 packed-bit shader path and q5_1 compact-KV opt-in; q8 remains maximum-quality reference; defer new Q6 KV type unless broader q5 quality fails | `build_logs/agent-workload/d087-vulkan-q5_1-{original,packedbits}-long43k-r3.*`, `build_logs/agent-workload/d087-{q8,q5_1-packedbits}-quality8-r1.bfcl_lite.*`, `docs/research/major-topology/D087_P003_VULKAN_RDNA4_COMPACT_KV_GATE.md` |
| 2026-07-20 | D089 | Q4_K_M primary baseline promotion | project guidance still named Q3_K_S despite viable Q4 49K/98K evidence | primary Q4 49K spec-none `1778.59/21.98`; MTP n3 `1731.71/39.58`, `6.2802` aggregate, `74.36%` acceptance | policy/preset promotion; no new TPS claim | Make Q4_K_M the primary project model and safe 49K ROCm lane; retain Q3 as secondary headroom/history; q8 remains primary Q4 KV | `Q4_K_M_RESULTS.md`, `docs/research/major-topology/D089_Q4_K_M_PRIMARY_BASELINE_PROMOTION.md` |
| 2026-07-20 | D090 | Q4_K_M ROCm prompt route gate | fresh idle control centers `1703.97/1714.78/1705.41 prompt tok/s`; both GPUs `15428 MiB` total | q8 chunk8192 `1666.32`; D256 float cols32 `1482.68`; Q4_K half2 scale `1545.62` | `-2.21%/-13.53%/-9.37%`; control spreads `1.63%/0.17%/1.92%` | Reject A/C/D; remove all temporary gates/tasks and rebuild production chunk4096/cols16/FP32 scale route | `build_logs/agent-workload/d090-idle-*`, `docs/research/major-topology/D090_Q4_K_M_ROCM_PROMPT_ROUTE_GATE.md` |
| 2026-07-20 | D091 | Q4_K_M ROCm 98K WDDM placement | GUI default order MTP n2 `947.46/29.71`, ROCm1 `free=0`, ROCm0 `free=4270 MiB` | correct `ROCm1,ROCm0` order: none `1483.41` prompt; MTP n2 `1426.54/33.37`, ROCm1 `free=1584 MiB`; healthy one-copy Shared `3.203 GiB` total / `2.582 GiB` one adapter | MTP prompt `+50.56%`, matches E338 within `0.66%`; scheduler sweep changed Shared `5.458 -> 3.203 GiB` with neutral/non-monotonic prompt `1477.30 -> 1485.27` | Keep balanced `ROCm1,ROCm0` at 98K; classify remaining Shared as WDDM backing, not active spill; 1700 requires a kernel/runtime win | `build_logs/agent-workload/d091-q4km-rocm98k-correct-order-*`, `build_logs/agent-workload/e338-rocm-dual-q4km-98k-big-q8-*-wddm.*`, `docs/research/major-topology/D091_Q4_K_M_ROCM98K_WDDM_PLACEMENT_GATE.md` |
| 2026-07-14 | E285 | ROCm/Vulkan kernel and VRAM-accounting gap | ROCm dual `1573.92` prompt / `25.92` decode; ROCm1 single `1048.28` / `29.64` | Vulkan dual `1732.36` / `36.31`; direct-F32 HIP probes regressed decode to `18.73/6.02` | Vulkan dual `+10.1%` prompt / `+40.1%` decode; PCI-exact mapping separates both identical GPUs | Keep PCI-exact WDDM mapping; reject direct-F32 prototype; continue prompt on Q3_K staging/rocBLAS; E289 follows the decode route | `build_logs/agent-workload/e285-*`, `docs/research/experiments/E285_rocm_vulkan_kernel_and_memory_gap.md` |
| 2026-07-14 | E286 | Windows HIP infinity-safe fast math | off: cold/warm prompt `1574.31/1796.66`, decode `26.09` | on: cold/warm prompt `1589.01/1810.74`, decode `26.72` | `+0.93%/+0.78%` prompt, `+2.42%` decode; short single-GPU lane neutral | Keep `GGML_HIP_FAST_MATH=ON`; Windows source-level application fixes upstream's `COMPILE_LANGUAGE:HIP` gap; continue Q3_K/rocBLAS route work | `build_logs/agent-workload/e286-*`, `docs/research/experiments/E286_rocm_windows_fast_math.md` |
| 2026-07-14 | E287 | ROCm src1 reuse and warmup | E286 warm prompt median `1807.17`, decode `26.72` | src1 reuse `1820.32/26.53`, about `+34 MiB/GPU`; normal warmup `1802.69/26.78` | src1 warm prompt `+0.73%`, decode slightly lower; normal warmup neutral | Keep src1 reuse opt-in; current warmup does not exercise the wide Q3_K-to-F16 rocBLAS route | `build_logs/agent-workload/e287-*`, `docs/research/experiments/E287_rocm_src1_reuse_and_warmup.md` |
| 2026-07-14 | E288 | Fresh upstream RDNA4 MMQ probe | local single `749.74/32.84` short and `1048.28/29.64` long prompt/decode | upstream `ec0dbef81`: `508.22/31.88` short and `924.67/29.34` long | upstream `-32.2%/-2.9%` short, `-11.8%/-1.0%` long | Do not port the full upstream MMQ refactor; evaluate isolated changes only with local A/B | `build_logs/agent-workload/e288-*`, `docs/research/experiments/E288_upstream_rdna4_mmq_probe.md` |
| 2026-07-14 | E289 | ROCm Q3_K packed subtract | single default `29.43` aggregate / `31.58` decode; dual n4 control `19.01` / `28.66` | packed subtract single `34.14/37.10`; dual MTP n4 `24.09/42.78`, acceptance `63.76%` | single `+16.0%` aggregate / `+17.5%` decode; MTP `+26.7%/+49.3%`, prompt `-2.3%` | Keep packed biased byte subtraction; `4096/4096` equivalence and focused Q3_K backend tests `11/11` pass | `build_logs/agent-workload/e289-*`, `docs/research/experiments/E289_rocm_q3k_packed_sub4.md` |
| 2026-07-14 | E290 | ROCm Q3_K cuBLAS row pipeline | E289 control cold/warm prompt `1598.66/1824.11` | active 6144-row pipeline `937.29/1017.36`, about `+364 MiB/GPU` runtime memory | warm prompt about `-44%`; decode effectively unchanged | Reject; chunking destroys large-GEMM efficiency and adds per-op synchronization | `build_logs/agent-workload/e290-*`, `docs/research/experiments/E290_rocm_q3k_cublas_pipeline_gate.md` |
| 2026-07-14 | E291 | ROCm long-context Q3_K decode and memory | E284 none `1338.10` prompt / `22.30` decode | packed none `1355.81/26.44`; MTP n3 `1343.57/32.34`, acceptance `48.70%` | none decode `+18.6%`; MTP vs current none `+22.3%` decode with `-0.9%` prompt | Keep packed fix; use n3 on this 31,997-prompt lane; budget roughly `0.4-1.0 GiB/GPU` extra HIP runtime state | `build_logs/agent-workload/e291-*`, `docs/research/experiments/E291_rocm_long_context_q3k_decode_and_memory.md` |
| 2026-07-15 | E315 | ROCm long-context MTP sparse history | 30k none `1787.94/25.21`; 41k none `1670.27/25.34` prompt/decode | sparse n3 `1721.97/42.02`, acceptance `75.86%` at 30k; `1597.23/35.92`, acceptance `68.55%` at 41k | prompt `-3.7%/-4.4%`; decode `+66.7%/+41.7%`; full history rejected at `-10.9%` prompt | Keep HIP KV-only sparse history (`4096/32768` plus recent 256), async device handoff, deferred prefill and staging preallocation; Vulkan defaults to host handoff | `build_logs/agent-workload/e318-*`, `build_logs/agent-workload/e319-*`, `build_logs/agent-workload/e320-*`, `build_logs/agent-workload/e321-*`, `docs/research/experiments/E315_rocm_long_context_mtp_sparse_history.md` |
| 2026-07-16 | E344 | ROCm RDNA4 type-specific Q4_K/Q5_K MMQ geometry | resident one-GPU Q4 proxy prompt `1126.11`, decode `28.7167`, aggregate `11.1575` | Q4/Q5 `mmq_y=128,nwarps=8`: prompt `1178.91`, decode `29.0533`, aggregate `11.5169` | prompt `+4.69%`, aggregate `+3.22%`, traced MMQ `-2.42%`; Q3 negative control stays `y64/w4` | Keep source-specific Q4_K/Q5_K geometry. Production Q4_K_M current 49K profile reaches `1778.59/21.975` prompt/decode; strict Q4/Q5 causal A/B remains the resident proxy | `build_logs/agent-workload/e339-*`, `build_logs/agent-workload/e340-*`, `build_logs/agent-workload/e341-*`, `build_logs/agent-workload/e342-*`, `build_logs/agent-workload/e343-*`, `build_logs/agent-workload/e353-*`, `docs/research/experiments/E344_rocm_q4q5_type_specific_mmq_geometry.md` |
| 2026-07-16 | E345 | ROCm RDNA4 Q6_K route and MMVQ small-k policy | pure-Q6 forced old `small_k=1`: prompt `3268.21`, decode `66.74`; production Q4_K_M long forced old: `1777.285/21.045`, aggregate `5.6159` | Q6 `small_k=0,nwarps=8`: pure-Q6 decode `68.51`; production long `1778.590/21.975`, aggregate `5.6829`; MTP n3 `1731.71/39.575`, aggregate `6.2802` | production decode `+4.42%` long and `+5.91%` short with neutral prompt; MTP vs new long baseline `+80.11%` decode and `+10.51%` aggregate | Keep Q6 one-row MMVQ and hipBLAS prompt route. Reject/revert Q5 eight-row small-k (`-2.88%`) and nwarps4 (`-1.48%`) | `build_logs/agent-workload/e345-*`, `build_logs/agent-workload/e346-*`, `build_logs/agent-workload/e347-*`, `build_logs/agent-workload/e348-*`, `build_logs/agent-workload/e349-*`, `build_logs/agent-workload/e350-*`, `build_logs/agent-workload/e351-*`, `build_logs/agent-workload/e352-*`, `build_logs/agent-workload/e353-*`, `build_logs/agent-workload/e354-*`, `build_logs/agent-workload/e355-*`, `build_logs/agent-workload/e356-*`, `build_logs/agent-workload/e357-*`, `docs/research/experiments/E345_rocm_q6_route_and_smallk.md` |
| 2026-07-19 | E347 | Vulkan 49K Q3/FA candidate gates | automatic low-tile `1483.00` prompt tok/s; D081 clean control center `1430.13` | split-K 3 `1453.43`; packed q3quad `1454.97`; FA `Br32/Bc32` center `1416.16` | prompt `-1.99%`, `-1.89%`, and `-0.98%` respectively; FA output/resource checks pass | Reject and remove all three prototypes. Keep current Q3 low-tile and q8 coopmat1 defaults; move to a non-nearby Q3 body or sparse/compressed attention mechanism | `build_logs/agent-workload/vulkan-mtp49k-{lowtile,q3packed,fa}*`, `docs/research/experiments/E347_vulkan49k_q3_fa_candidate_gates.md` |
| 2026-08-04 | D094-c2 | Vulkan Q4_K_M 131k concat-fast gate (T205) | gfxq r3 131k `1241.31` prompt tok/s; clean perf profile: MUL_MAT `47.0%`, FLASH_ATTN_EXT `39.4%`, SSM tail `~13%` (CONCAT `1.9%` at `5.4 us/call`) | dim-0 contiguous CONCAT fast shader (row-block linear copy): correct 32/32 backend tests + model smoke; A/B 12k `1605.06` vs `1602.36` (+0.17%); 131k cf r2 `1158.87` vs accepted gfxq `1241.31` | A/B neutral; the cycle-1 trace figure `435 us/call` was a trace-run artifact and is retracted | Keep fast shader as opt-in `GGML_VK_CONCAT_FAST=1`, off by default; T205 closed, next lever is FA cross-head KV reuse (T201) | `build_logs/agent-workload/d094-12k-cf-{fast,slow}-r1.*`, `build_logs/agent-workload/d094-131k-p60k-concatfast-r{1,2}.*`, `build_logs/agent-workload/d094-131k-p60k-cleanperf-r1.server.log`, `docs/research/major-topology/D094_Q4KM_VULKAN_PROMPT_SUPREMACY_PROGRAM.md` |
| 2026-08-04 | D094-c2b | Vulkan Q4_K_M FA T201/T202 cycle-2 gates | VKGC q8 FA: `102 VGPR / 69 SGPR / 26112 B LDS` -> 2 wg/CU; FA time linear in KV `1.4-1.5 us/1k`; `~16 TFLOPS` (8.5% of fp16 peak) | Bc32 (3 wg/CU) 12k `7.359s` vs `7.34s` control (neutral); dual QK^T accumulator over d-parity `7.684s` (`-4.5%`); T201 KV-reuse closed analytically (per-(subgroup,d) coopMatLoad, VGPR blowup) | occupancy and latency hypotheses both rejected; coopmat1 FA structure exhausted (D076/D077/D081/E142/E145/E148 + these gates) | Revert all probes; future FA win requires register-resident shared K-tile dataflow or non-coopmat FA (multi-day project, not a knob) | `build_logs/agent-workload/d094-12k-fa-bc32-nomaskopt-r1.csv`, `build_logs/agent-workload/d094-12k-fa-dualacc-r1.csv`, `build_logs/agent-workload/d094-12k-postfa-revert-r1.csv`, `docs/research/major-topology/D094_Q4KM_VULKAN_PROMPT_SUPREMACY_PROGRAM.md` |
| 2026-08-04 | D094-c3 | Vulkan Q4_K_M FA structure gates (fundamental) | debug build enumerates 9070 XT coopmat shapes: only `16x16x16` (f16/f32, f16/f16, int8, fp8, bf16); FA 16 TFLOPS/2GPU vs 55-65 f16-matmul; VKGC 102 VGPR / 26112 B LDS / 2 wg/CU | P^T-reuse V-phase (64->4 P loads, 4 PV accumulators) 12k `8.0385s` (-9%); single-accumulator P-reuse `7.8206s` (-6.5%); 64-dim K staging (4x fewer barriers) `7.8853s` (-7.5%); all 58/58 FA tests pass, all reverted, post-revert control `7.2553s` | P-reloads and barriers are NOT bottlenecks; coopmat1 FA structure fully closed (cycle-2 + cycle-3) | Gap vs matmul = N-accumulators/independent warps/256 threads, unattainable in softmax FA without VGPR/LDS blowup (D081 + Br64 analysis); scalar MMQ-style FA is the only remaining multi-week route | `build_logs/agent-workload/d094-12k-{pvreuse,pvreuse-lite,4dstaging,postc3-revert}-r1.csv`, `docs/research/major-topology/D094_Q4KM_VULKAN_PROMPT_SUPREMACY_PROGRAM.md` |
| 2026-08-10 | D096-H | Масштабная кривая P5 vs q8: 12K +14.0%, 49K +42.7%, 98K +45.5% prompt — выигрыш растёт с длиной контекста | spec=none, triage_diff, перемежающиеся прогоны: 12K (8601 ток): P5 1632.87/1634.45 (mean 1633.7) vs q8 1448.81/1416.16 (mean 1432.5); 49K (40668 ток): P5 1352.27/1378.68 (mean 1365.5) vs q8 968.12/945.87 (mean 957.0); 98K (58583 ток, timeout 300): P5 1244.97/1216.49 (mean 1230.7) vs q8 837.59/853.97 (mean 845.8) | ВСЕ пары в одну сторону. Масштаб: +14% → +43% → +45.5% (q8-путь платит preconvert q8->f16 на весь KV каждый слой + dequant; P5 raw f8 без preconvert масштабируется лучше). MTP (12K, n=2, 128 ток): P5 prompt 1483.1 (1577.9/1388.3) vs q8 1402.3 (+5.8%), decode 35.4 vs 32.5 (+8.9%), acc 104/296=35% vs 96/310=31%. Память (ctx 49152): KV f8 1536 MiB vs q8 1632 MiB (-96 MiB). q8 98K-путь: coopmat1 preconvert=1 (route trace), не деградация железа | P5 выигрывает у q8 на ВСЕХ лейнах, и выигрыш растёт с контекстом — на 98K почти +46%. Кандидат в default (при прохождении quality-гейта; MTP-гейт на 49K уже был +15.9% decode vs control-f8pre). Осталось: quality-гейт P5 vs q8 (длинная генерация) и решение о default | docs/research/D096_ROADMAP.md (масштабный checkpoint), docs/research/D096_VERSIONS.md (v149) | `d096-ab-p5-98k-r{1,2}`, `d096-ab-q8-98k-r{1,2}`, `d096-ab-q8-49k-r{1,2}`, `d096-ab-p5-mtp-r{1,2}`, `d096-ab-q8-mtp-r{1,2}` |
| 2026-08-10 | D096-M | **GUI: P5 без чекбоксов** — убраны fp8_p5_check (Server) и autotune_fp8_p5_check (Bench/Autotune); GGML_VK_FA_F8_P5=1 всегда для Vulkan (ядро игнорирует при не-f8 KV). Smoke-тест (gui_server_smoke.py): сервер поднят GUI-командой (f8_e4m3+flash-attn, env P5+large matmul+output Vulkan1), health OK, graceful stop. Скорость GUI-дефолтов (ctx 8192, b512/ub256, -dev Vulkan0,Vulkan1): prefill 2006 ток = 1215.5 pt/s, decode ~31 t/s | gui/server_backend_panels.py, gui/benchmark_tab.py | D096_VERSIONS v155 | `gui_server_smoke.py` |
| 2026-08-10 | D096-N | **Диагностика "сломанного качества" q8/fp8 — не баг квантования**: GUI-дефолт n_predict=128 (<gui/inference_tab.py>) не хватает thinking-модели (Qwen3.6 тратит 150-600+ токенов на reasoning; даже "391+2" = 188). Проверено: q8_0 KV — 393 ок + корректный Python-код; f8_e4m3+P5 — 393 ок, код при max_tokens=1500 (finish=stop, 986 ток, полный ответ), при 600 — finish=length c пустым content ("думала, не выдала"). Фикс: дефолт n_predict 128 -> 1024 | gui/inference_tab.py | D096_VERSIONS v156 | `kv_quality_diag.py`, `/tmp/fp8_long.log` |
| 2026-08-11 | D097 | **Vulkan FP8 98K MTP acceptance recovery** | Root cause: raw E4M3 logit MSE is 29.9x q8_0 because q8 is block-scaled; repeated N8 acceptance FP8 `140/230=60.87%` vs q8 `151/208=72.60%`. Final q8 A/B center `1422.71/41.96/5.4736`; FP8 N12 `1510.95/41.79/5.7618`, `152/206=73.79%`, 5376 MiB; q8-bridge M6 `1427.45/47.05/5.5687`, 90.61%, 4680 MiB | Accept context-scoped FP8+MTP N12 at ctx>=98304 (`+6.20%` prompt, decode parity, `+1.19pp` acceptance, +672 MiB vs q8). Keep q8/short FP8 N8 and env rollback; retain M6 bridge default-off | `common/common.cpp`, `src/llama-kv-cache.cpp`, D097 note, README/Q4/BENCHMARKS | `d097{,b,c}-98k-*`, `d097-auto-*`, `d097-smoke-*` |
| 2026-08-13 | D098-G5 | **ROCm native full FP8 default promotion PASS** | 49K MTP q8/FP8/q8: q8 center `1672.03/37.96/5.95`, acceptance `77/99=77.78%`; FP8 `1751.58/41.98/6.29`, `79/95=83.16%`. 98K/57.9K-token q8 center `1443.54/33.50/2.905`, `78/98=79.59%`; FP8 last12 `1482.86/35.82/2.99`, `78/96=81.25%`. Default smoke without native env traced `native_kq=1 native_v=1` for prefill/decode; focused matrix remains `6/6` | Promote the guarded HIP+rocWMMA RDNA4 D=256 F8/F8 route to backend default. 49K FP8 gains `+4.8%` prompt, `+10.6%` decode, `+5.7%` aggregate and `+5.38 pp` acceptance; 98K gains `+2.7%`, `+6.9%`, `+2.9%` and `+1.66 pp`. Roll back with `GGML_ROCM_FATTN_F8_NATIVE_KQ=0`; use `...NATIVE_V=0` for KQ-only bisect | `ggml-cuda/{fattn-common.cuh,fattn.cu,fattn-wmma-f16.cu,fp8.cuh}`, backend tests, D098 note | `d098-g5-{49k,98k}-mtp2-*`, `d098-g5-default-smoke-*` |
| 2026-08-13 | D098-G4b | **ROCm spill-free eight-wave full FP8 PASS** | Serialized packed-P/V-merge loops remove `196` spills and `788 B/thread` scratch. The selected eight-wave body uses `154-156 VGPR`, zero spills/scratch, `29568 B` LDS and passes reference/KQ/V prefill+decode `6/6`. Final same-binary 49K q8/FP8/q8: `1686.34/21.84/8.62`, `1769.37/22.97/9.05`, `1687.16/21.81/8.62` (prompt/decode/aggregate) | Accept the body: versus q8 center, full FP8 gains `+4.9%` prompt, `+5.2%` decode and `+5.0%` aggregate. G4 spec-none closes positive; D098-G5 subsequently authorizes backend-default promotion | `ggml-cuda/{fp8.cuh,fattn-wmma-f16.cu}`, D098 note | `d098-g4-w8-*`, `d098-g4-final-49k-*`; focused `test-backend-ops` 6/6 |
| 2026-08-13 | D098-G4 | **ROCm packed native P->E4M3 accepted inside default-off V gate** | gfx12 now converts two pre-scaled P values with one `__hip_cvt_float2_to_fp8x2`; persistent KV bytes retain the portable encoder. Focused reference/KQ/V FA prefill+decode passes `6/6`. Adjacent 12K f16/KQ/full: `1785.66/24.89`, `1831.48/23.80`, `1725.87/23.00`; 49K: `1694.16/23.34`, `1739.83/19.84`, `1468.24/18.55` | Keep the packed conversion: versus old full-native it improves decode `22.11 -> 23.00` at 12K and `17.14 -> 18.55` at 49K. Superseded for the speed decision by D098-G4b spill elimination and eight-wave results | `ggml-cuda/{fp8.cuh,fattn-wmma-f16.cu}`, D098 note | dual-ROCm 12K/49K `d098-g4-pcvt-*`; focused `test-backend-ops` 6/6 |
| 2026-08-11 | D098-G3b | **ROCm native FP8 P*V WMMA PASS (gfx1201)** | Full FP8 attention: raw F8 V cache read, P re-quantized to E4M3 with pre-scale 128 (softmax values fall below E4M3 subnormal floor) and fp32 VKQ accumulators; shared 29568 B under 32 KiB fence. `GGML_ROCM_FATTN_F8_NATIVE_V=1` prefill `KV512,N16` + decode `KV512,N1` pass `2/2` with documented `1e-3` allowance (E4M3-P contract, measured `~7e-4`); reference and native-KQ routes still `2/2` at strict `5e-4`; CPY `3/3`; no env -> all `NOT SUPPORTED` | G3 correctness-complete; next G4 server smoke + adjacent q8/F8 performance, then G5 MTP/98K acceptance. No speed claim yet | `ggml-cuda/{fattn-wmma-f16.cu,fattn-common.cuh,fattn.cu}`, `tests/test-backend-ops.cpp` | focused `test-backend-ops` FLASH_ATTN_EXT F8 6/6 on ROCm0 |
| 2026-08-11 | D098-G3a | **ROCm native FP8 KQ WMMA PASS (gfx1201)** | Q*K^T phase runs `fp8 x fp8 -> fp32` on `v_wmma_f32_16x16x16_fp8_fp8` (ISA-verified from vendored rocWMMA 7.1 TU; probe vgpr 47/sgpr 49). Q converted in-kernel to E4M3, K read raw from F8 cache, V stays f16 reference leg. `GGML_ROCM_FATTN_F8_NATIVE_KQ=1` masked prefill `KV512,N16` + decode `KV512,N1` pass `2/2` vs independent CPU E4M3 reference; G2 reference route still `2/2`; no env -> `NOT SUPPORTED` (fail-closed kept) | First native FP8 WMMA step landed; next G3b = native FP8 V phase with P re-quantization, then full G3 resource record and G4 speed gates | `ggml-cuda/{fattn-wmma-f16.cu,fattn-common.cuh,fattn.cu}` | focused `test-backend-ops` FLASH_ATTN_EXT F8 on ROCm0, gfx1201 ISA disassembly |
| 2026-08-11 | D098-G1/G2 | **ROCm FP8 foundation and reference FA correctness PASS** | HIP F32->E4M3, E4M3->F32 and 32-value boundary vector `3/3`; fixed stale CPU subnormal/exponent-carry encoder defect; default-off `GGML_ROCM_FATTN_F8_REFERENCE=1` converts FP8 K/V to f16 and passes Qwen3.6 D=256/GQA6 masked prefill `KV512,N16` plus decode `KV512,N1` against independent CPU E4M3 FA (`2/2`) | Keep FP8 FA fail-closed by default; G2 is layout/correctness proof only, not speed. Next gate is gfx1201 native FP8 rocWMMA G3 with ISA/resource proof | `ggml.c`, `ggml-cpu`, `ggml-cuda/{fp8,cpy,convert,fattn}`, backend tests, D098 note | focused `test-backend-ops` CPY and FLASH_ATTN_EXT on ROCm0 |
| 2026-08-11 | D095-refresh | **Full Vulkan Q4_K_M q8/FP8 documentation matrix** | 12K/49K/98K x none/MTP n2, b8192/ub1024, matched prompts; FP8 spec-none prompt `+7.1%/+10.4%/+12.6%`, aggregate `+3.0%/+6.8%/+9.3%`; MTP aggregate `+4.6%/+1.5%/+0.3%`; historical 98K FP8 N8 MTP acceptance `51.61%` vs q8 `68.87%` and decode `32.40` vs `37.79` | Promote FP8 for prompt-heavy and <=49K MTP profiles; D097 supersedes only the 98K FP8 MTP N8 policy. Audit corrected old 2026-08-07 Vulkan rows from documented q8 to actual q4_0 | `README.md`, `Q4_K_M_RESULTS.md`, `BENCHMARKS.md`, D095/D097 notes | `d095-refresh-vk-q4km-{12k,49k,98k}-{q8,f8}-{none,mtp2}-r1.*` |
| 2026-08-11 | D095-R9 | **K-only per-token general-scale E4M3 precision PASS** | B256 weighted logit MSE `0.003076 -> 0.002445` (`-20.52%`); worst task/layer ratio `0.8737`; K metadata 0.78125%, average K+V overhead 0.390625%; V remains raw P5 E4M3 | Gate authorizes only a separate default-off scale-sidecar design with full KV lifecycle and Q*K scale-load/score-multiply resource proof; no runtime or speed claim in the stable refresh binary | Close D095 R1-R9 prebuild program; benchmark current P5 + hybrid last-8 + MTP n2 | `d095-r9-konly-gse4m3-precision.{csv,md}`, D095 design note, D096 v163 |
| 2026-08-11 | D095-R8 | **General-scale E4M3 precision PASS, symmetric K/V runtime FAIL** | weighted logit MSE B16 `0.0016826834` (-45.30%), B32 `0.0019487026` (-36.66%), B64 `0.0021820721` (-29.07%); worst B16 pair ratio `0.5872` | V block scale varies inside P*V Bc reduction and cannot be factored after WMMA; per-D-block P rescale/requant or f16 V dequant removes P5 mechanism. No runtime code. R9 isolates factorable K-only B256 scale | retained precision scout, D095 note, D096_VERSIONS v162 | `build_logs/agent-workload/d095-r8-gse4m3-precision.{csv,md,log}` |
| 2026-08-11 | D095-R7 | **BFP8 precision PASS, runtime admission FAIL** | BFP8 P2/B32 weighted logit MSE `0.0002514458` (-91.83% vs raw E4M3), worst task/layer ratio `0.0939`, 1.03125 B/value; q8_0 remains 2.44x more accurate at 1.0625 B/value | No runtime prototype: D094 cycle 5 raw int8/scalar+coopmat was 22-25% slower (int32 accumulator/VGPR), cycle 6 preconvert improved 131K `54.1s -> 47.8s`; BFP8 repeats the closed route and adds a type. R8 tests general-scale E4M3 upper bound offline | retained precision scout, D095 note, D096_VERSIONS v161 | `build_logs/agent-workload/d095-r7-bfp8-precision.{csv,md,log}` |
| 2026-08-11 | D095-R6 | **Real-KV precision gate: block-scaled E4M3 аналитически закрыт** | diagnostic callback capture PASS на Qwen full-attention слоях 3/7/11, два prompt 8570/8551 токенов; weighted logit MSE raw E4M3 `0.0030764424`, block-32 `0.0030764146` (-0.0009%) при 1.03125 B/value; q8_0 `0.0001028896` (-96.66%) при 1.0625 B/value | Power-of-two scale не добавляет E4M3 mantissa и не атакует dominant error; новый block-E4M3 GGML type запрещён. Scout сохранён; R7 проверяет BFP8 int8+exponent offline до runtime-дизайна | `examples/kv-precision-scout`, `scripts/research/d095_kv_precision_scout.py`, D095 note, D096_VERSIONS v160 | `build_logs/agent-workload/d095-r6-kv-precision.{csv,md,log}` |
| 2026-08-11 | D095-R1-R5 | **FP8/MTP polish: дешёвые kernel/runtime пути закрыты, остаток уточнён** | R1 direct scalar f8 и R3 raw-f8 small-N coopmat1 активировались, но дали tie/−0.4% и удалены; placement first/interleaved, N=9/10/12 отклонены; robust two-task: N=8 `1605.79/55.49`, acc 159/186=85.5%, KV 2304 MiB vs f16/N16 `1627.67/58.81`, 163/182=89.6%, 3072 MiB; MTP depth n2 A/D `55.62/54.84`, n3 `45.13`, n4 `48.81` | N=8 и draft n=2 остаются default; реальный residual = −1.3% prefill/−5.6% decode при −25% KV; следующий gate R6 — block-scaled E4M3 precision. Сохранены только correctness fixes env N=0 и безопасный log string | `src/llama-kv-cache.cpp`; D095 design note; D096_VERSIONS v159 | `d095-r1-*`, `d095-r2-*`, `d095-r3-*`, `d095-r4-*`, `d095-r5-*` |
| 2026-08-10 | D096-Q | **Честный A/B fp8 vs f16 (12K-лейн, MTP n=2, одна сессия)**: f8-гибрид N=8: prefill 1618.7 / dec 51.7 (acc 75%) vs f16: 1673.5 / 58.1 (acc 90%). Зазор: prefill -3.3%, decode -11% (~8% = acceptance дравта, ~2-3% = f8-слои). spec=none: паритет (f8 30.4 vs f16 29.5). План долгого рана "fp8 > f16": D1-D7 в D096_ROADMAP (f8-dot декод, N-кривая, V-only гибрид, дравт-префилл f8) | — | D096_ROADMAP | BENCH_RUNS d096-ab-* |
| 2026-08-10 | D096-P | **Гибридный KV расширен на q8_0** (регрессия q8+MTP): llama-kv-cache.cpp разрешал LLAMA_VK_MTP_KV_LAST_F16 только для f8_e4m3 — q8+MTP коллапсил (acceptance 31%, decode 30.5). Теперь q8_0 (K=V) тоже поддерживается, дефолт N=8 в common.cpp ("MTP + quantized KV"). Проверено (GUI-конфигурация, 49K, mmproj, MTP n=2): acceptance 178/242=74% (было 31%), decode 51.7 t/s (было 30.5), ответ нормальный | src/llama-kv-cache.cpp, common/common.cpp | D096_VERSIONS v158 | `/tmp/q8hybrid.log` |
| 2026-08-10 | D096-K | **Гибридный KV стал дефолтом**: common.cpp — при draft-mtp + f8 KV автоматически LLAMA_VK_MTP_KV_LAST_F16=8 (лог "enabling hybrid KV cache"). Отключение: env=0. Свежий замер дефолта: 12K MTP n=2: dec 51.68, acc 80%, ptps 1602.8 (KV 8 f16 + 8 f8 слоёв = -25% vs f16-памяти (2304 vs 3072 MiB на 49K) при -4% скорости) | common/common.cpp:1577 | D096_VERSIONS v153 | `d096-dec-mtp-default-r1` |
| 2026-08-10 | D096-L | **Битовый E4M3-энкодер** (types.glsl f32_to_fp8_e4m3): убраны Frexp/Ldexp/FDiv из hot-пути (битовый exp_field = exp32-120, mantissa round-half-up + carry, clamp 240). 96.8% бит-в-бит эквивалентен старому; 3.2% — точнее (правильный carry вместо clamp). P5 49K: 1399.0 pt/s (vs вчера 1365.5 P5 / 1376.1 f16, вечерняя сессия); 12K: 1621.1. Quality: 391+2=393 корректно; длинный reasoning осмысленный | ggml/src/ggml-vulkan/vulkan-shaders/types.glsl | D096_VERSIONS v154 | `d096-enc-p5-49k-r1`, `d096-enc-p5-12k-r2` |
| 2026-08-10 | D096-K | MTP+fp8 решён: пер-слойный гибридный KV (LLAMA_VK_MTP_KV_LAST_F16=N) — последние N KV-слоёв в f16, остальные f8. Одна свежая сессия (12K, MTP n=2, 128 ток): N=0 dec 30.5/acc 27% (KV 1536 MiB); N=1: 41.0/52% (1632); N=4: 46.8/67% (1728); N=8: 48.3/75% (1824); N=16: 54.0/82% (3072 = f16-потолок, совпал с вчерашним f16 52.6/82%). LF8 = +58% к f8-P5, -8% к f16 при -41% памяти | src/llama-kv-cache.cpp (пер-слойный тип K/V, filter-aware последний N) | docs/research/D096_VERSIONS.md v152 | `d096-dec-mtp-{ctl,lastf16,l f4,lf8,lf16}-r1` |
| 2026-08-10 | D096-I | Decode-диагноз: fp8-ШАГ декода = f16 (28.6 vs 28.8 t/s, spec=none 256 ток); MTP-декод отстаёт из-за acceptance: f16 82% vs ЛЮБОЙ квантованный KV 27-56% | MTP n=2, 128 ток, 12K, соседние прогоны: f16 dec 52.60/acc 82% (79/96); P4 (V f16-preconv) dec 42.46/acc 56% (67/119); control (f16-математика, f8 KV) dec 38.28/acc 45% (60/133); P5 (V raw f8) dec 31.60-39.09/acc 27-45%; q8 dec 32.1-33.0/acc 31%. spec=none 256 ток: f16 28.82 vs P5 28.62 = паритет. Prefill 49K: f16 1376.1 vs P5 1365.5 = -0.8% (паритет); 12K: P5 1633.7 vs f16 ~1593 = +2.5% | ПРИЧИНА: nextn-draft чувствителен к качеству KV на входе — квантование KV (q8/f8, даже с f16-preconvert!) роняет acceptance 82%→27-56%; внутри fp8 V-качество тоже влияет (P4 V-f16 56% > P5 V-f8 27-45%). Это свойство квантованного KV + MTP, НЕ недонативность fp8: скорость шага паритет, prefill быстрее/паритет | Практика: интерактивный MTP-декод — f16 KV; prefill-тяжёлые задачи/память — f8 P5. Open: пер-слойный f16 KV для nextn (последний слой) может вернуть acceptance при f8-хранении | docs/research/D096_ROADMAP.md (decode-диагноз), docs/research/D096_VERSIONS.md (v151) | `d096-dec-{f16kv,p5,p4,ctl}-mtp-r1`, `d096-dec-{f16kv,p5}-none-r1`, `d096-dec-f16kv-49k-r1` |
| 2026-08-10 | D096-G | P5 (f8 KV) vs q8_0 KV (дефолт): **+14.0% prompt, KV память −96 MiB (−5.9%)** | Перемежающиеся прогоны (q8 r1, P5 r1, P5 r2, q8 r2), 12K конфиг (triage_diff, 8601 ток, ctx 49152, ub 256): P5 1632.87/1634.45 (mean 1633.7, разброс 0.05%), q8 1448.81/1416.16 (mean 1432.5) | Обе пары в одну сторону: +12.7%/+15.4% = **+14.0% mean**. Память (server.log): KV q8 = 1632 MiB (2×816), KV f8 = 1536 MiB (2×768) → −96 MiB; модель одинакова (Vulkan0 8207.6 + Vulkan1 7455.3 + Host 682.0 MiB). Decode на 16 токенах не показатель (q8 14.5/28.6 vs P5 27.9/27.8). Контекст: D095-D3 давал f8/q8 ПАРИТЕТ (1663 vs 1658, coopmat1+preconvert до P1-P5) — теперь P5 на 12K = +14% vs q8 | P5 против дефолтного q8-стека: быстрее +14% и экономнее по KV. Итоговая цепочка 12K: control-f8pre 1390 < q8 1432 < P4 1496 < P5 1634. Осталось: MTP A/B P5-vs-q8 + 98K масштаб, default-решение | docs/research/D096_ROADMAP.md (P5 A/B vs q8), docs/research/D096_VERSIONS.md (v148) | `d096-ab-p5-triage-r{1,2}`, `d096-ab-q8-triage-r{1,2}` |
| 2026-08-10 | D096-F | P5 на вчерашнем 12K-конфиге: mean 1667.9 vs вчерашний P4 1495.7 = **+11.5%** — прогресс подтверждён против вчерашних абсолютов | Повтор вчерашнего конфига для P5 (tasks quick, ctx 49152, ub 256, --no-reuse --no-mmap, triage_diff, 8601 токенов): P5 1671.49/1664.34 (mean 1667.9, разброс 0.4%); P4 сегодня 1487.83 (вчерашние условия воспроизведены: вчера 1498.32/1493.10 = mean 1495.7, отклонение -0.7% — день/андервольт не влияют); control вчера mean 1390.1 | P5 vs P4-вчера +11.5%, vs P4-сегодня (одна сессия) +12.3%, vs control-вчера +20.0%; decode 28.8 t/s (vs P4 27.8-28.4). review_bug-пара (8582 токенов): P5 mean 1658.8 vs P4 mean 1574.7 = +5.3%. Масштаб-эффект: 12K +12%, 49K +6% (на коротком префилле FA-доля выше) | P5 подтверждён на 12K против вчерашних абсолютов; стабилен (разброс 0.4%). Осталось: 98K масштаб + MTP A/B P5-vs-P4 на 49K, затем решение о default | docs/research/D096_ROADMAP.md (P5 12K checkpoint), docs/research/D096_VERSIONS.md (v147) | `d096-p5-q4-f8-quick12k-triage-r{1,2}`, `d096-p4-q4-f8-quick12k-triage-r1`, `d096-p5-q4-f8-quick12k-r{1,2}`, `d096-p4-q4-f8-quick12k-r{1,2}` |
| 2026-08-10 | D096-E | P5 vs P4 прямой A/B (undervolt, свежая сессия): P5 = P4 + **+6.0% prompt** — fp8 PV даёт реальный прогресс | Перемежающиеся прогоны (P5 r1, P4 r1, P5 r2, P4 r2), 49K lane, 147456 chars, spec=none, андервольт включён: P5 1352.27/1378.68 (mean 1365.5), P4 1264.41/1312.73 (mean 1288.6) | Обе пары в одну сторону: +6.9% (r1) / +5.0% (r2) = **+6.0% mean**; decode паритет (24.8 vs 24.6 t/s). РАССЛЕДОВАНИЕ (2026-08-10): вчерашние "49K" замеры (D096-B/C) фактически были 12K-масштабом — prompt_n=8601, ctx 49152, ub 256, tasks=quick (1 задача triage_diff), --no-reuse --no-mmap (проверено по d096-p4-*.jsonl/diagnostics). Сегодня: 40650 токенов, ctx 131072, ub 128, полный tasks. Сравнение абсолютов вчера-vs-сегодня некорректно (масштаб+ub+tasks), "загадка 1496" закрыта — это не андервольт и не бинарник. Относительный A/B P5-vs-P4 (сегодня, один лейн, перемежающийся) валиден | P5 — новый лучший путь (opt-in GGML_VK_FA_F8_P5): полный нативный fp8 (S + PV) быстрее P4 (fp8 S + f16 PV). Дальше: 12K/98K масштаб + MTP A/B P5-vs-P4, затем решение о default | docs/research/D096_ROADMAP.md (P5 A/B checkpoint), docs/research/D096_VERSIONS.md (v146) | `d096-ab-p5-f8pv-undervolt-r{1,2}`, `d096-ab-p4-f8-v16-undervolt-r{1,2}` |
| 2026-08-10 | D096-D | P5 (fp8 PV, raw f8 V, f32 acc): полный нативный fp8 путь — prompt +4.3..4.7%, MTP decode +15.9% vs control | P5 = P4 + fp8 P*V: PV-стадия переведена на fp8 coopmat (A=P fp8 из Psh8, B=V raw f8 из исходного кэша, acc f32); f16 V-preconvert НЕ нужен. SPIR-V transform `--pv-f8` (Psh8 bitcast-encoder, data_v retype, KMat/QMat holder-ретайп fp8 вместо bypass), audit fp8-p5 (S 1A+1B fp8; PV 1A fp8 + 2B fp8/f16-kvsh; 5 coop-типов) + spirv-val PASS; runtime FA_F8_P5 (env GGML_VK_FA_F8_P5), 7 bindings, v_stride=nev0 байты | 49K lane, spec=none, 147456 chars (соседние пары, одна сессия): P5 1338.06/1350.77 (mean 1344) vs control 1277.53/1295.15 (mean 1286) = +4.5% prompt, decode паритет (25.3 vs 25.5). MTP gate (draft-mtp n=2, 128 tok): P5 1349.04/1348.50, decode 39.69/39.72, acc 65/123=53%; control 1294.12/1286.47, decode 34.34/34.15, acc 55/143=38% = prompt +4.5%, decode +15.9%, acc +15pp (2/2). P4 сегодняшний замер (1248.94) НЕВАЛИДЕН для A/B: 8-й прогон подряд, тепловой дрейф (control r3 = 1258.67 подтвердил: 1295->1259 за 5 прогонов); P4-vs-P5 чистый A/B отложен. Качество: связные ответы (Paris/391/Eiffel), 0 HTTP 500, поведение идентично P4 (seed42 длинное thinking = артефакт модели) | P5 работает и стабильно быстрее control по обоим сценариям; не хуже P4 качеством, а скорость P5-vs-P4 требует чистого A/B (следующий шаг). Оптимизация: оба пути в этой сессии на ~7% ниже вчерашних абсолютов (фон/термика, не бинарник) | docs/research/D096_ROADMAP.md (P5 checkpoint), docs/research/D096_VERSIONS.md (v144) | `d096-p5-q4-f8pv-clean-r{1,2}`, `d096-p5-control-f8pre-clean-r{1,2,3}`, `d096-p5-q4-f8pv-mtp-r{1,2}`, `d096-p5-control-f8pre-mtp-r{1,2}`, `d096-p4-q4-f8-v16-session-r1` |
| 2026-08-10 | D096-C | P4 + MTP n=2: НОВЫЙ ЛУЧШИЙ ПУТЬ и под рабочим сценарием (prompt +4.3..5.0%, decode +8.4..11%) | Чистая пара на 49K lane (128 токенов, честный MTP-замер, 2 прогона): control (f8 preconvert K+V) prompt 1392/1409, decode 38/39, acc 45% (60/133 оба прогона); P4 (fused Q + V-only f16) prompt 1463/1455, decode 41/43, acc 56% (67/119 оба прогона) | Устойчиво 2/2: P4 быстрее control и по prefill, и по MTP decode. acceptance P4 выше (56% vs 45%) при меньшем draft_n (119 vs 133) — интерпретация ограничена коллапсным triage_diff @ temp0 (известный артефакт, D095: оба пути деградируют одинаково; fp8-путь не хуже control). draft_n стабильно различается (первый принятый токен другой из-за fp8 vs f16 префилла) | P4 подтверждён под рабочим MTP-сценарием — opt-in GGML_VK_FA_F8_P4; дальше: 12K/98K масштаб, затем решение о default | docs/research/D096_ROADMAP.md (P4 checkpoint), docs/research/D096_VERSIONS.md (v142-v143) | `d096-p4-{control,q4-f8}-mtp2-128-clean-r{1,2}.jsonl` + diagnostics |
| 2026-08-10 | D096-B | P1/P2/P3/P4: canonical-first generated fp8 S-stage — P4 V-only preconvert НОВЫЙ ЛУЧШИЙ ПУТЬ (+7.6% prompt vs control) | P1 direct-f8 raw K/V (data-path-only): 1320.25 pt/s; P2 (отдельный Q->E4M3 prepass + transform только S cooperative loads): 1267.29 pt/s; P3 (fused Q quantization/scale внутри FA workgroup, убран глобальный prepass): 1337.89 pt/s; P4 (fused Q + V-only f16 preconvert, K raw f8): 1498.32/1493.10 pt/s на чистой машине | Чистая сессия (тот же бинарник, 49K lane): control (f8 preconvert K+V) 1349.15/1428.94/1392.25 pt/s (mean 1390); P4 1498.32/1493.10 (mean 1496, разброс 0.2%) = +7.6% prompt, decode паритет (28.2 vs 28.0 t/s). Первый замер P4 (1157.78) выполнен при активной игре — невалиден, подтверждено чистым замером. Отклонены: P3v2 vec4 Q loads, P3v3 dont_unroll, P3v4 fixed scale 1024 (HTTP 500), P3v5 bitwise encoder | P4 — новый лучший корректный путь (opt-in GGML_VK_FA_F8_P4, не default); tile-local V f8 dequant был дороже отдельного V-preconvert pass. Дальше: проверить P4 на 12K/98K lanes + MTP | docs/research/D096_ROADMAP.md (Checkpoint P3/P4), docs/research/D096_VERSIONS.md (v138-v142) | `d096-p4-q4-f8-v16-clean-r{1,2}`, `d096-p4-control-preconvert-clean-r{1,2,3}`, `d096-p{1..3}*.diagnostics.md`, audit scripts `scripts/research/d096_fp8_fa_spirv_{audit,transform}.py` |
| 2026-08-07 | D096-A | NATIVE FP8 COOPMAT WORKS ON RDNA4 via SPIR-V asm! GLSL fp8-тип обойдён
| 2026-08-07 | D096-A | NATIVE FP8 COOPMAT WORKS ON RDNA4 via SPIR-V asm! GLSL fp8-тип обойдён | The GLSL blocker (no fp8 type in glslc/glslang) is BYPASSED with hand-written SPIR-V: `OpCapability Float8EXT` (4212) + `Float8CooperativeMatrixEXT` (4213) + `OpExtension "SPV_EXT_float8"` + `%fp8 = OpTypeFloat 8 Float8E4M3EXT` (FPEncoding 4214) + `OpTypeCooperativeMatrixKHR %fp8 %scope %16 %16 %use` + KHR load/muladd/store (pattern from flash_attn_f32_f16_f16_cm1.spv disasm: SPIR-V 1.5, VulkanMemoryModel, MemoryLayout=OpConstant int 0/1, Stride in elements). Driver property query confirms 16x16x16 fp8 entries (A=0x3BA247FA E4M3 / 0x3BA247FB E5M2, C/acc=f32 0x1); NO mixed fp8xf16 combos (both A and B must be fp8) | VERIFIED end-to-end on RX 9070 XT with standalone probe (examples/vk_fp8_probe/): compute pipeline created OK, dispatch C[16x16 f32] = A[16x16 fp8] x B[16x16 fp8] -> max|C_gpu-C_cpu| = 0 (EXACT, exit 0). Requirements: LocalSize >= subgroup size 64 (LocalSize 1 writes only 1 element). E5M2 also assembles/validates but AMD decodes E5M2 with BIAS 16 (empirical: 0x38->0.25, 0x40->1.0; standard bias 15 would give 0.5/2.0) - use E4M3 (bias 7, exact) for KV. Probe build: g++ -std=c++17 -O2 -I"$SDK/Include" probe.cpp /c/Windows/System32/vulkan-1.dll -o probe.exe; run: ./probe.exe fp8_mul64.spv (exit 0 = PASS) | NEXT (D096-C): port flash_attn_cm1 to fp8 SPIR-V asm: S-stage A=K fp8 direct (stride=k_stride) x B=Q f32->fp8 with block scale s_q (restores Q precision ~f16) -> f32 acc, unscale by s_q; V-stage start f16 (P f16 x V dequant-f16, minimal accuracy risk); integrate via spirv-as build step in vulkan-shaders-gen + route for K/V=f8_e4m3 (preconvert for f8 becomes optional); bench vs f16 coopmat+preconvert (target +10-20% FA, KV reads halved). See docs/research/D096_ROADMAP.md | examples/vk_fp8_probe/ (probe.cpp, fp8_mul*.spvasm), docs/research/D096_ROADMAP.md | D096-A probe logs: `max_err=0 PASS` (e4m3), bias-16 E5M2 finding |
| 2026-08-07 | D095-D3 | FP8 KV vs q8_0 KV A/B (12k lane, Qwen3.6-27B Q4_K_M, dual Vulkan): PARITY + prefill regression fixed (was -36%) | Root cause of the -36% prefill gap (1045 vs 1646 ptps): the D095 forced `shmem_staging=1` for f8 in get_fa_tuning_params_coopmat1 pushed coopmat1 shared memory to 50.3 KB > RDNA4 limit (32 KiB) -> `ggml_vk_flash_attn_coopmat_shmem_support` false -> path fell back to SCALAR FA (Br=16/Bc=32, confirmed via GGML_VK_FA_ROUTE_TRACE `path=scalar`). FIX: extended fa_preconvert (D094-c6 pattern) to F8_E4M3 - new dequant_f8_e4m3.comp shader (f8->f16, 4096 elem/wg, D_TYPE=float16_t) + pipeline_dequant[F8_E4M3] registration + k_type_eff=F16 -> pure-f16 coopmat1. Post-fix route trace: `path=coopmat1` Br=16 Bc=64 shmem_staging=0, output clean | r2 bench (same 12k lane, seed 42, temp 0, spec=none 16 tok): prefill f8 1663.6 vs q8 1657.8 ptps (PARITY, was 1045); decode f8 25.0 vs q8 25.8 tps (parity); KV memory f8 384 MiB vs q8 408 MiB = -6% ONLY (q8_0 block = 32x1B + 2B scale = 1.0625 B/elem; f8 = 1.0 B/elem; f16 = 2 B/elem = 768 MiB, so f8 is 2x vs f16, not vs q8_0). MTP n2 256 tok: acceptance f8 0.40 (113/282) == q8 0.40 (112/283); manual bench-repro: f8 0.446 vs q8 0.40. NOTE: BOTH f8 and q8 MTP degenerate into "system" repetition loops on the triage_diff agent task @ temp0/seed42 (model+prompt artifact, not KV-type; q8 preview identical pattern); f8 bench run additionally hit a 500 on the bench follow-up request (invalid UTF-8 byte in the degenerate output - sampling artifact, not reproducible with same prompt manually, strict-utf8 OK) | NEXT: (1) optional E5M2 KV variant; (2) fp8 KV is ADOPTED-AS-EQUAL to q8_0 (use f8 when E4M3 dynamic range is desired; q8_0 remains the default for no reason to switch - 6% memory is marginal); (3) native fp8 WMMA remains blocked by GLSL toolchain (no fp8 type in glslc/glslang); note MTP degenerate outputs on agent tasks @ temp0 are a bench/prompt artifact, do NOT re-blame KV | dequant_f8_e4m3.comp (new), vk_shaders.inc (pipeline_dequant[F8_E4M3]), vk_dispatch.inc (fa_preconvert += F8_E4M3, kv_type in dispatch), RESULTS_LOG D094-c6 pattern | `build_logs/agent-workload/d095-vk12k-{f8,q8}kv-{none,mtp2}-r{1,2}.jsonl`, `diag-f8-route{1,2}.log`, `diag-f8-mtp-route.log`, `diag-f8-none256.log`, `diag-q8-mtp256.log`, `diag-f8-mtp-repro.log` |
| 2026-08-07 | D095-D2 | FP8 KV GARBLED OUTPUT ROOT CAUSE + FIX: f32_to_fp8_e4m3 GLSL encoder uint-overflow | Values < 2^-6 (0.015625) fell into the normal-path branch: `uint exp_field = uint(e-1+7)` wrapped negative to 2^32-1, `min(...,14)` -> exp 14 -> decode ~240.0. Exact GLSL-mirror sweep (scripts/research/d095_f8_roundtrip_check.py): 0.29% of uniform [-2,2] K/V values became 240 (12M% rel err); earlier 12-byte dumps looked sane only by luck. exp_field==0 mantissa formula also inconsistent with subnormal decode (man/512). FA indexing for f8 (BLOCK_SIZE=1, k_stride in elements, k_offset=bytes) verified CORRECT in both shmem-staging and direct dequantize4 paths | FIXED: subnormal branch now covers [0, 2^-6): man=round(f*512) capped 7; normal path only for f >= 2^-6 (exp_field >= 1, no wrap). Roundtrip sweep after fix: 0 catastrophic (was 0.29%); remaining worst cases = subnormal underflow (abs err <= 0.001, benign). End-to-end verify on Qwen3.5-9B-Q6_K (build-vulkan, -ctk/-ctv f8_e4m3, -fa on, seed 42, temp 0): "The capital of France is" -> "Paris." 40 tokens clean; 200+ token Eiffel prompt -> "built in 1889 ... made of wrought iron" (f16 control parity); 0 server 500s; 0x77 (240) encodings in KF8/VF8 dumps = 0 | NEXT: (1) remove temporary D095 fprintf diagnostics (vk_dispatch.inc FADBG/KF8/VF8/DST, vk_shaders.inc LOAD_SHADERS/CREATE_FA, vk_pipeline.inc REQDS, ggml-backend.cpp NO_BACKEND) + rebuild; (2) FP8 KV quality/speed vs q8_0 KV on Qwen3.6-27B lanes; (3) optional E5M2 KV variant | types.glsl (f32_to_fp8_e4m3 fixed), scripts/research/d095_f8_roundtrip_check.py | `build_logs/agent-workload/diag-f8-fixed.log`, `diag-f16-control.log` |
| 2026-08-07 | D094-ca42 | D095-D1 BREAKTHROUGH: FP8 KV works end-to-end on Vulkan! Server starts with -ctk/-ctv f8_e4m3, KV created as f8_e4m3 (64 MiB vs 128 MiB f16 = 2x memory savings), SET_ROWS quantize path works (copy_to_quant SET_ROWS branch with f32_to_fp8_e4m3 shader func), FA pipeline selected with K/V=f8, decode ~70 tok/s on Qwen3.5-9B | BUG: generation output is GARBLED (quality broken) - roundtrip or FA dequant indexing issue | Files changed: types.glsl (block_f8_e4m3, fp8_e4m3_to_f32/f32_to_fp8_e4m3 GLSL), dequant_funcs.glsl (dequantize1/2/4 + get_dm), copy_to_quant.comp (quantize f8), vulkan-shaders-gen.cpp (type_names += f8_e4m3, cpy/set_rows/FA lists), vk_shaders.inc (cpy_f32_quant + SET_ROWS macro + CREATE_FA lines), vk_dispatch.inc (cpy switch), vk_backend_registry.inc (SET_ROWS + fa_kv_ok += F8_E4M3), common/arg.cpp (kv_cache_types += F8_E4M3), ggml.h/ggml.c (F8 types+traits+CPU converters), ggml-backend.cpp (temp D095 NO_BACKEND diag fprintf) | NEXT (debug): (1) CPU roundtrip test of fp8 converters (ggml.c), (2) FA dequant indexing for f8 (flash_attn_cm1: ib/iqs math for QUANT_K=1), (3) verify quality vs q8_0 KV | - |
| 2026-08-07 | D094-ca41 | D095-B1 CONFIRMED on RX 9070 XT: coopmat active, 36 shapes M=N=K=16. GPU driver supports FP8 coopmat A/B types: FLOAT8_E4M3 (1000491002) and FLOAT8_E5M2 (1000491003) with C/R=Float32, plus f16/f32/sint8 combos | BLOCKER FOUND: glslc shaderc v2026.2 and glslang 16.2.0 have NO fp8 GLSL types (GL_EXT_shader_explicit_arithmetic_types_float8 does not exist in GLSL; GLSL cannot declare coopmat with fp8 component). Native fp8 WMMA in shaders is impossible with current toolchain | PROPOSED PATH: (D1) fp8 KV STORAGE (E4M3, 1 byte) + on-the-fly dequant to f16 in existing coopmat-f16 FA shaders: gives 2x KV memory (bigger ctx), fp8 accuracy, FA speed ~= f16 coopmat (no 2x speedup); (D2) later: SPIR-V asm or future glslc fp8 for native WMMA f8; D1 unblocked by toolchain | NEXT: D1: (1) kv_cache_types += f8_e4m3, (2) quantize f16->f8 shader (manual uint8 encoding - no GLSL fp8 type needed for storage!), (3) FA f16 coopmat path dequants f8 KV on load, (4) bench accuracy+memory vs q8_0 | - |
| 2026-08-07 | D094-ca40 | D095 plan corrected: priority VULKAN then ROCm, CPU only as reference/fallback (user directive). Done so far (foundation, needed by ALL backends): F8_E4M3=44/F8_E5M2=45 added to free ggml_type slots while preserving the stable TQ1/TQ2/MXFP4/NVFP4/Q1 IDs; type_traits entries (blck 1, size 1, non-quantized, to/from_float), CPU fp8<->fp32 converters (backend-safe E4M3 subset: bias7, 3-bit mantissa, exponent 15 reserved, clamp 240; E5M2: bias15, 2-bit mantissa, clamp 57344); llama-server Vulkan rebuilt OK | Vulkan research: coopmat enabled for AMD only when arch==AMD_RDNA3 (vk_device_helpers.inc:66); RX 9070 XT (RDNA4/gfx1201) has dp4a so it DETECTS as RDNA3 -> coopmat ON (needs empirical confirm); ggml-vulkan has FA_COOPMAT1/FA_COOPMAT2 paths and GL_KHR_cooperative_matrix shaders (flash_attn_cm1.comp); upstream FP8 KV exists for CUDA/HIP only, NOT Vulkan - we build Vulkan fp8 ourselves | NEXT: (1) empirically confirm coopmat+fp8 types on 9070 XT (VkCooperativeMatrixPropertiesKHR query), (2) Vulkan quantize f8 shader, (3) FA fp8 coopmat K/V, (4) kv_cache_types fp8, (5) bench | - |
| 2026-08-07 | D094-ca39 | NEW BRANCH OPENED - FP8 KV cache research: upstream llama.cpp HAS GGML_TYPE_F8_E4M3/F8_E5M2 (added 2024) and FP8 KV cache (-ctk fp8_e4m3/fp8_e5m2) for CUDA/HIP (2025); OUR FORK HAS NONE: enum ggml_type ends at PQ2_0=48 (no F8), kv_cache_types={F32,F16,BF16,Q8_0,Q4_0,Q4_1,IQ4_NL,Q5_0,Q5_1} (common/arg.cpp:389), no F8 in mmq/mmvq kernels; only helper fp32<->fp8 code in ggml-cuda/common.cuh+quantize.cu (for MXFP4/NVFP4 weights, not KV) | Hardware: RDNA4 gfx1201 (RX 9070 XT) has native FP8 WMMA (2x FP16 throughput) - potential 2x FA speedup vs q8_0 KV; accuracy E4M3 (3-bit mantissa, wide range) vs Q8_0 (8-bit int, better for small values) - needs measurement | NEXT (proposal): (1) backport GGML_TYPE_F8_E4M3/F8_E5M2 into ggml core, (2) add to kv_cache_types + validation, (3) HIP mmvq/FA f8 kernels (native WMMA f8 on gfx1201), (4) optional Vulkan f8 (upstream has none), (5) benchmark vs q8_0 KV | - |
| 2026-08-07 | D094-ca37 | METHODOLOGY FIXED: --server-bin mode is the correct way (bench starts+terminates server, GPU clean, soft CTRL_BREAK teardown); --no-start left server alive with dirty GPU. ROCm 12k mtp3 v3: ptps 1458.61, dtps 44.27, TPS 15.32, acc 80.2% (vs table 1671.69/47.17/27.44/79.06% - ptps gap now 13% on longer prompt 7889 vs 6393 tok) | v1/v2 (no-start): ptps ~1057-1067 (-38% vs v3) - dirty GPU from previous server; v3 SERVER_CLEAN confirmed; bench terminates server gracefully; use LLAMA_BENCH_ALLOW_HARD_KILL=1 only if teardown hangs | NEXT: v3 series: ROCm 49k/98k, Vulkan 12k/49k/98k, then update Q4_K_M_RESULTS tables + BENCHMARKS with validated numbers | - |
| 2026-08-07 | D094-ca36 | BENCH METHODOLOGY FIX REQUIRED: fresh runs not comparable to Q4_K_M_RESULTS table - missing -fit off --no-warmup --seed 42 flags (GUI passes them), prompts differ (repo-snapshot 7889/30723/57530 vs table 6393/29561/59045), GPU-free check missing before each run | Fresh numbers (ROCm 12k none 1202/24/10.7; 12k mtp3 1066/44.7/12.4 acc 82.6%; 49k mtp3 1382/39/5.0 acc 71.7%; 98k mtp3 379.8/35.4/0.82 acc 73.1%; VK 12k mtp3 802/53.2/10.4 acc 69.1%) are flagged PRELIMINARY/INVALID for table comparison until rerun with exact legacy config: --spec-type draft-mtp --spec-draft-n-max 3 -fit off --no-warmup --cache-ram 0 --ctx-checkpoints 0 --seed 42 + same prompts + GPU-free precheck | NEXT: (1) verify GPU free (rocm-smi/powershell counters) before each server start, (2) restart with full legacy flags, (3) rerun 12k/49k/98k ROCm+VK, (4) update tables only with validated runs | - |
| 2026-08-07 | D094-ca35 | Q4_K_M table refresh (ROCm done, dual ROCm1,ROCm0 layer 1,1, MTP n3, q8 KV, no game): 12k: none 1202.13/24.09/10.73 (ptok 7889), mtp3 1066.95/44.71/12.42 acc 82.6%; 49k: mtp3 1382.12/39.01/5.00 acc 71.7% (ptok 30723); 98k: mtp3 379.8/35.44/0.82 acc 73.1% (ptok 57530); vs table: prompt lower (bg load + longer prompts 7889/30723/57530 vs 6393/29561/59045), decode/acceptance comparable | KEY LESSON: with --no-start, --server-extra spec args are NOT applied - server must be launched with --spec-type draft-mtp --spec-draft-n-max N itself (first mtp3 run had draft_n=0 until server restarted with spec flags) | NEXT: (1) Vulkan side: 12k/49k/98k (+131k optional) same lanes, (2) update Q4_K_M_RESULTS.md tables with fresh values + notes, (3) commit | - |
| 2026-08-06 | D094-ca34 | A/B DUAL-GPU (same as GUI: -dev Vulkan0,Vulkan1 / ROCm0,ROCm1 -sm layer -ts 1,1; 52k prompt): ROCm 80/93=86.0% (tps 0.29), Vulkan 78/97=80.4% (tps 0.60); both >> 53% target; ROCm slightly ahead on acceptance, Vulkan 2x faster wall completion under dual-GPU layer split | rocm-mtp-n2-dual.jsonl + vk-mtp-n2-dual.jsonl: ptok 52427 both; acceptance gap now small (5.6pp, previous 10k A/B: 5.8pp); prefill slow on both dual-GPU (layer split cross-GPU attention) - decode-only comparison would be fairer; single-GPU runs earlier: VK 86.0/80.4, ROCm aborted | NEXT: (1) optional decode-only (short prompt) dual A/B for tps comparison, (2) finalize summary | - |
| 2026-08-06 | D094-ca33 | ROOT CAUSE of slow manual A/B runs: llama-server without --device uses ALL GPUs (2x RX 9070 XT, layer split) - model layers spread across both, activations cross PCIe, prefill collapsed to ~120 tps (vs 1047 single-GPU); GUI presets include "Vulkan0 only" / single-GPU options, and GUI runs were single-GPU (hence fast) | server_backend_panels.py:54-60 VULKAN_DEVICE_CHOICES: All GPUs layer split (default), Vulkan0 only, Vulkan1 only, Vulkan1,Vulkan0, Vulkan0,Vulkan1 (MTP recommended). My manual servers used no --device -> all-GPU default. ROCm same story (multi-GPU HIP). | NEXT: (1) restart A/B with explicit single device (--device Vulkan0 / GPU0), (2) re-run Vulkan 52k + ROCm 52k for clean comparable numbers, (3) report | - |
| 2026-08-06 | D094-ca32 | FINAL ATTRIBUTION (double-check complete): prealloc_fa_k16/v16 + fa_preconvert are active ONLY for q8_0 KV prefill (inside if(fa_preconvert), k==q8_0) - user's f16 KV run (Q4_K_M kv=f16) is untouched by ALL my Vulkan changes: quantize_q8_1 (q8 A paths), mmq variant B (q8_0 mmq), vec (reverted), concat_fast (env-gated OFF), MMSPLIT/pre-quant (env). => the +7.8% f16 prompt-eval (1719.9 vs 1595.1) is GUI autotune sweep variance / system conditions, NOT code | Double-check delivered: (1) removed redundant rounds in quantize_q8_1 (verified bit-identical harness), (2) reverted f32-b gen + vec dm (no effect), (3) concat_fast confirmed env-gated (not active in GUI), (4) q8 KV lanes: prealloc+preconvert active -> those DO benefit q8_0 KV prefill (f16 staging ~32% FA time cut on q8_0 per comment); q8 speedup user saw = preconvert/prealloc + fixed quantize (faster mix path than 2x round) | NEXT: optional (1) enable GGML_VK_CONCAT_FAST in GUI/server env for extra gain (needs GUI env passthrough), (2) clean A/B of q8 KV preconvert on/off to quantify, (3) final report | - |
| 2026-08-06 | D094-ca31 | Round-cleanup verified: harness bit-identical (1.485e-02/7.387e-03/1.233e-01) - quantization/accuracy unchanged; tree rebuilt (SPV regen) | Cleanup safe; next: attribution A/B for f16 prompt-eval gain: need env gates for prealloc_fa_k16/v16 + fa_preconvert (currently always-on) and GGML_VK_CONCAT_FAST test; plan: (1) add env gates (GGML_VK_FA_PREALLOC=0, GGML_VK_FA_PRECONVERT=0), (2) measure prompt-eval f16 KV (Q4_K_M 49k) with: all-on (1719.9 baseline) vs prealloc-off vs preconvert-off vs concat_fast=1, (3) attribute the +7.8% | - |
| 2026-08-06 | D094-ca30 | DOUBLE-CHECK findings: (1) FIXED redundant double/triple round in quantize_q8_1 (mix already yields ints; removed round(vals)+round in pack32); (2) reverted f32-b gen experiment (no accuracy effect, f16-b cheaper); (3) reverted vec dm-order edit (no effect, cleaner); (4) KEY: concat_fast is ENV-GATED (GGML_VK_CONCAT_FAST) so it did NOT cause the +7.8% f16 gain; real active candidates: prealloc_fa_k16/v16 buffers + q8_0 KV fa_preconvert pre-dequant (cycle-6) + GUI autotune sweep variance | Active non-gated Vulkan changes: quantize_q8_1 d_inv/round (q8 paths only), mmq variant B (q8_0 mmq), prealloc_fa_k16/v16 (all FA), fa_preconvert q8_0 KV (q8 KV prefill), MMSPLIT traces (env). f16 prompt-eval gain needs controlled A/B to attribute | NEXT: (1) rebuild + harness re-verify (accuracy unchanged after round cleanup), (2) A/B: measure current tree f16 prompt-eval vs prealloc_fa disabled (env) vs concat_fast=1 enabled; (3) report attribution | - |
| 2026-08-06 | D094-ca29 | MEASUREMENTS (user GUI autotune, no game, Q4_K_M 27B, kv=f16, ctx49152): Vulkan 2026-08-06 22:03: prompt 1719.92 / decode 43.10 / TPS 6.1358 vs 2026-08-05 08:04 (pre-changes): 1595.06 / 42.09 / 5.7456 -> prompt +7.8%, decode +2.4%, TPS +6.8%; ROCm same run: 1679.20 / 32.33 / 5.7655 -> Vulkan now FASTER: prompt +2.4%, decode +33%, TPS +6.4% | BENCH_RUNS.csv rows: 20260806-220200 (vulkan), 20260806-220339 (rocm), 20260805-080259 (vulkan pre). kv=f16 lane -> f16 prompt-eval speedup confirmed; cause = concat_fast (dim-0 concat, all types) + no regression from accuracy fixes; decode +33% vs ROCm notable (MMQ path improvements + concat_fast) | NEXT: optional: quantify concat_fast share (env gate on/off A/B); q8 KV lane A/B for completeness; final report | - |
| 2026-08-06 | D094-ca28 | ANALYSIS: f16 prompt-eval speedup (1719 vs 1595, +7.8%) is NOT from q8 accuracy fixes (they touch only quantized-A paths: mul_mat_vec dm, mmq variant B, quantize_q8_1, gen q8_0 f32-b) - it comes from concat_fast.comp (new dim-0 contiguous CONCAT shader for f32/f16/i32, active for ALL types incl. f16 graphs; prompt-eval graphs concatenate embd/KV frequently) | Tree audit: files affecting f16 path: concat_fast (speed, all types); affecting q8 only: vec dm order, mmq variant B, q8_1 quantize d_inv/round, q8_0 f32-b gen (accuracy, ~neutral speed); ROCm-side: mmq pre-quant + dp4a (env-gated). q8 speedup user observed also explainable by concat_fast (shared with q8 graphs). | NEXT: measurements without game: (1) prompt-eval tps Vulkan vs ROCm, same model+prompt (f16 and q8 lanes), (2) compare vs history 1595 baseline, (3) report deltas; optionally A/B concat_fast on/off (env gate) to quantify its share | - |
| 2026-08-06 | D094-ca27 | GUI A/B verified possible: benchmark_tab supports backend combo (ROCm/Vulkan build), spec_mode mtp + draft-n spin, autotune profile Active 130K (quick/triage_diff, chars 24576 ~6-8k tok), bench history comparison | GUI runs agent_workload_bench.py with --server-bin <selected build>, spec extras (--spec-type draft-mtp --spec-draft-n-max N), device args per backend; autotune grid over batch/ubatch on ctx lane. Caveats: autotune profile chars 24576 (short prompt, not the 52k AB lane); game contention affects absolutes - compare runs made under same conditions | NEXT (user): GUI Benchmark tab -> model Qwen3.6-27B-Q3_K_S_mtp.gguf -> backend Vulkan/ROCm -> spec mtp n2 -> Run; compare in history tab | - |
| 2026-08-06 | D094-ca26 | A/B TEST (identical 13924-token prompt, game running in background): ROCm 74/106=69.8% (tps 0.84) vs Vulkan 71/111=64.0% (tps 1.41) - both >> 53% target; Vulkan -5.8pp acceptance but +68% faster decode under contention | Same server config both backends, same repo-snapshot 40k chars prompt, consecutive runs; game contention visible in low tps both sides; acceptance gap 69.8 vs 64.0 consistent with residual f32-dot vs int-dp4a numeric diff (1.5e-2 @ K=10240); Vulkan wall-completion faster (1.41 vs 0.84 tps) | NEXT: optional (1) int-acc restructure to close the 5.8pp gap, (2) speed benchmark with game off for clean ms/token numbers; goal (>=53%) met on all 3 runs (58.6/64.0/86.0) | - |
| 2026-08-06 | D094-ca25 | MTP ACCEPTANCE FINAL: Vulkan 52k prompt (repo-snapshot 224k chars): 80/93 drafts = 86.0% > ROCm 74.5% (56k, same config) >> target 53%. GOAL ACHIEVED | vk-mtp-n2-r1.jsonl: ptok 52427, draft_n 93, acc 80, wall 27.5s (decode), 0 errors; earlier 8k run: 68/116=58.6%. The full fix chain (d_inv, round, multiply order, variant-B dp4a, forced SPV regen, harness validation) recovered and EXCEEDED ROCm acceptance. 8k run also passed (58.6%). | NEXT: optional: strict A/B with identical 56k (56305) prompt length; finalize: docs digest, tree review (all env-gated), summary to user | - |
| 2026-08-06 | D094-ca24 | MTP ACCEPTANCE PASS: Vulkan q3k_mtp n2 triage_diff 8k prompt: 68/116 drafts accepted = 58.6% >= 53% target! (ROCm 131k reference: 74.5% on 102 drafts) | Run: build-vulkan llama-server ctx131072 b8192/ub1024 flash kv-q8 spec mtp n2 no-reuse, bench triage_diff repo-snapshot (8149 ptok), 53.2s wall, 0 errors; acceptance 0.586; NOTE: prompt 8k vs ROCm reference 56k - rerun with 56k (real-context-chars) for exact comparison; earlier state was 0.33 - improvements (dot order, variant B, SPV regen, d_inv/round fixes) recovered acceptance | NEXT: (1) rerun with 56k prompt (match d078: real-context-chars larger) for strict comparison vs ROCm 74.5%, (2) optional: int-acc restructure if 56k drops below 0.53, (3) finalize docs + tree state | - |
| 2026-08-06 | D094-ca23 | Launch recipe found: scripts/agent_workload_bench.py starts/attaches llama-server; MTP run = server with --spec-type draft-mtp --spec-draft-n-max 2 + bench --tasks/--ctx 131072 --batch 8192 --ubatch 1024 --kv q8_0 --flash-attn --no-reuse; acceptance extracted from jsonl | For Vulkan: start build-vulkan/bin/llama-server.exe with model (Q3_K_S 130k or MTP model), backend Vulkan0, same ctx/batch/kv args; then bench script with --server <url> or local start; compare acceptance vs ROCm 0.53 | NEXT: (1) start Vulkan llama-server (ctx 131072, b8192/ub1024, kv q8_0, flash, spec mtp n2, no-reuse) in background, (2) run agent_workload_bench.py against it, (3) extract acceptance from jsonl, compare vs 0.53, (4) if <0.53: int-acc restructure | - |
| 2026-08-06 | D094-ca22 | MTP acceptance run plan: replicate d078-rocm-131k-mtp-n2-r1 on Vulkan (ctx 131072, b8192/ub1024, kv q8_0, flash, spec-mode mtp, --spec-draft-n-max 2, no_reuse) - acceptance metric in jsonl; compare vs ROCm baseline (0.53 target) | Config from d078-rocm-131k-mtp-n2-r1.diagnostics.md; need exact llama-server command line (bench script or manual) - grep bench-models.sh for 131k/mtp/n2 recipe or use server + synthetic prompt; acceptance = accepted/total drafts from metrics in jsonl | NEXT: (1) find exact server command (grep scripts/bench-models.sh + diagnostics for server_extra/full cmd), (2) run on Vulkan backend, (3) extract acceptance, compare vs 0.53, (4) if <0.53: proceed with int-acc restructure (option 2 then 1) | - |
| 2026-08-06 | D094-ca21 | Constraint found: vec shader receives b ALREADY dequantized (B_TYPE f16/f32 from q8_1 staging) - raw q8_1 qs+d not available; exact CUDA dp4a (int x int) needs raw b -> restructure b flow (bind raw q8_1 + ds in vec kernel) OR approximate: int A qs x f32 b (partial benefit) | q8_1 staging in dispatch is dequantized to f16 before vec kernel (to_fp16_vk pipeline); CUDA mmvq keeps raw q8_1 + d8_1. Options: (1) bind raw q8_1 buffer + ds to vec shader (bigger change, exact); (2) per-8 int A acc with f32 b (small change, kills A-product rounding but keeps f32-b and per-8 grouping) - expected partial improvement; (3) accept 1.5e-2 (it did NOT change acceptance? NOT verified yet - run MTP acceptance with current state first!) | NEXT: (1) RUN MTP ACCEPTANCE with current tree (all fixes in, SPV rebuilt) - maybe 1.5e-2 in eh_proj is already within acceptance tolerance; (2) if fails: option 2 then 1; (3) done | - |
| 2026-08-06 | D094-ca20 | Int-acc implementation plan for vec q8_0: each tid handles 8 elems = 2x4 across 32-blocks; per-32 int accumulation needs cross-tid combine OR per-tid 8-elem int acc with d*ds applied per 8 (approximation) - choose per-8 int acc first (closer to CUDA), verify | mul_mat_vec.comp: tid -> col = i*BLOCK_SIZE + K_PER_ITER*tid (8 elems = 2 groups of 4); a 32-block spans 4 tids. Option A (quick): int acc per 8 elems: read A qs via data_a_packed32 (2 x int32), b via q8_1 int32 (if b quantized), dotPacked4x8EXT x2, then f32 dm*ds*sumi per 8 -> same per-8 grouping but exact int products (kills f32 product rounding, keeps group order diff vs CUDA). Option B (exact): shmem per-block int accumulators + one dequant per 32. Start with A: single branch in iter() guarded by integer_dot_product | NEXT: (1) implement option A in mul_mat_vec.comp (read data_a_packed32 for q8_0, b q8_1 qs int32, dotPacked4x8EXT x2, dm*ds*sumi), (2) rebuild + harness, (3) if ~0 -> done; if partial -> option B, (4) MTP acceptance | - |
| 2026-08-06 | D094-ca19 | ROOT CONFIRMED at accumulation level: CUDA vec_dot_q8_0_q8_1_impl = int dp4a accumulate (vdr=4 x 4 i8 -> int32 sumi) then ONE f32 d8_0*d8_1*sumi per 32-block; Vulkan vec = f32 per-element dot8 (float products/sums per 8 elems) -> different rounding per block, accumulates over K (1.5e-2 @ 10240, threshold 1920 = error magnitude crossing) | vecdotq.cuh:255-267: sumi = dp4a(v[i],u[i],sumi) x4; return d8_0*d8_1*sumi. Vulkan mul_mat_vec.comp: dot(bv0,v) in f32 (bv = f32/f16 b, v = qs as f32) -> f32 products + f32 adds, d applied after. FIX: restructure vec q8_0 branch to int dp4a per 32-block: read A qs as 4x int32 (packed i8), b q8_1 qs as 4x int32, dotPacked4x8EXT accumulate int32, then ONE f32 dm*ds*sumi per 32-block (CUDA order) - shader has integer_dot_product path (dot4 exists in mmq) | NEXT: (1) implement int-acc branch in mul_mat_vec.comp K_PER_ITER==8/QUANT_R==2 for q8_0 (guard by integer_dot_product macro), (2) rebuild+harness, (3) verify ~0 vs ROCm, (4) MTP acceptance | - |
| 2026-08-06 | D094-ca18 | KEY INSIGHT: pre-quant test (identical b q8_1 on both backends, n=2) diverged 4.7 while f32-b diverges 1.5e-2 - with IDENTICAL inputs the VEC kernels compute differently => the divergence is inside the vec kernels themselves (A q8_0 read/dequant or b-vs-A multiply order), not in b data | Pre-quant q8n2q1 (VK x4 vs ROCm 34B, same d/qs): 4.7 (b-quant error + kernel diff); f32-b: 1.5e-2 (kernel diff only); both n=2 vec path. So kernel-level difference persists with bit-identical A (weights) and B (x q8_1). Candidates left: (1) A q8_0 read in Vulkan (data_a_packed16 i16 pairs order vs CUDA get_int_b2) - tested? NO, only dot math; (2) f32 accumulation order of temp[j][n] += over K vs CUDA sum; (3) bv (b q8_1 dequant) vs CUDA d8_1*sumi structure | NEXT: (1) verify A q8_0 byte order in Vulkan shader vs CUDA (dump first A block bytes + compare int products); (2) align accumulation; (3) harness; (4) MTP acceptance | - |
| 2026-08-06 | D094-ca17 | f32-b experiment: NO change (7.4e-3/1.5e-2/1.2e-1 identical) - neither dm placement nor f16-b is the cause; remaining: b q8_1 data itself (Vulkan quantize_q8_1.comp vs CUDA quantize_mmq_q8_1 bit-exactness) or int-vs-f32 accumulation | Both cheap hypotheses excluded with forced SPV regen. The 1.5e-2 grows linearly with K and threshold 1920 - consistent with per-32-block b data mismatch (d or qs 1-ulp per block). My earlier d_inv/round fixes were for A (q8_0); b (q8_1) quantization d/qs may still differ from CUDA D4/DS4 | NEXT: (1) dump b q8_1 blocks from both backends (reuse pre-quant fast path + tensor_get of the quantized staging buffer, or run quantize-only via copy pipeline) and diff bit-exact; (2) if b data identical -> int dp4a restructure; (3) fix; (4) MTP acceptance | - |
| 2026-08-06 | D094-ca16 | FORCED REGEN DONE + iter-dm edit tested: results bit-identical (3.8e-6/7.4e-3/1.5e-2/1.2e-1) -> dm placement is NOT the cause (f32 rounding insensitive here); remaining candidates: f16 b (q8_1) vs CUDA f32 x + d8_1, and int32-vs-f32 accumulation structure | SPV dir removed + rebuilt; harness identical -> (dot8+dot8)*d vs dot8*d+dot8*d same f32 rounding for our magnitudes. The divergence must come from (a) b in f16 (B_TYPE=float16_t) losing precision vs CUDA f32 x, and/or (b) per-8-elem f32 dot vs per-32 int dp4a ordering | NEXT: (1) test f16-b hypothesis: in gen for q8_0 vec use B_TYPE=float (f32 b) + verify; (2) if still diverges: full int dp4a per-32 restructure; (3) harness; (4) MTP acceptance | - |
| 2026-08-06 | D094-ca15 | SPV dir confirmed stale (mul_mat_vec_q8_0_f16_f32.spv 19:00, pre-edit); forced regen = delete build-vulkan/ggml/src/ggml-vulkan/vulkan-shaders.spv/ and rebuild (custom command re-runs gen); ~5-10 min | Ninja deps don't track .comp/.glsl; rm -rf vulkan-shaders.spv dir -> next build regenerates all 2290 shaders; then re-run harness to see if iter-dm edit changes anything; ALL prior shader experiments (variant B mmq, f16_round removal) need re-verification after this | NEXT: (1) rm -rf vulkan-shaders.spv, rebuild vulkan target, (2) harness K=1920/10240 n=2 (vec) + n=64 (mmq), (3) iterate fix, (4) MTP acceptance | - |
| 2026-08-06 | D094-ca14 | Shader edit applied but SPV NOT regenerated (vulkan-shaders-gen reports Up-to-date despite touched gen.cpp + edited .comp) - need forced regen (delete SPV outputs or find ninja deps) before results are meaningful | Ninja custom command for vulkan-shaders-gen doesn't pick up .comp/.glsl changes in this build layout; prior shader edits (mul_mmq_funcs.glsl variant B, iter dm) may never have been tested! | NEXT: (1) find where generated SPV lives (build-vulkan/ggml/src/ggml-vulkan/vulkan-shaders/ or generated dir), delete + rerun gen manually (./build-vulkan/Release/vulkan-shaders-gen.exe with proper args from CMake), (2) re-run harness K=1920/10240 - if iter-dm edit changes numbers, iterate on it; (3) MTP acceptance | CAUTION: variant-B mmq results were measured WITHOUT regen - re-verify after forced regen |
| 2026-08-06 | D094-ca13 | Fix plan finalized: VEC q8_0 -> per-32-block int dp4a accumulation in iter() with d*ds per block (CUDA mmvq order); b side: keep f16 q8_1 b but apply ds (d8_1) per block like CUDA | gen:697-698 confirms f16 b variant is the mmvq path; full fix = restructure iter() K_PER_ITER==8/QUANT_R==2 branch: accumulate int32 dotPacked4x8 over the 8 elems + carry across 4 consecutive tids? NO - each tid owns 8 elems; the 32-block spans 4 tids -> need block-scoped int accumulator via shared mem or restructure: process 32 elems per tid (4xK_PER_ITER) with int acc + d*ds once per 32 -> requires data flow change (tid stride) in iter; SIMPLER: apply dm per 8-elem group (d after each dot8 instead of after dot8+dot8) AND apply ds (b scale) per group - two small edits in the #if K_PER_ITER == 8 branch; verify in harness: if 1.5e-2 -> <1e-3 good enough for acceptance | NEXT: (1) edit iter() q8_0 branch: rowtmp = dot(bv0,v)*dm.x + dot(bv1,v2)*dm.x (d per group) + ds per group, (2) rebuild+harness K=1920..10240, (3) if still >1e-3: int dp4a block-scoped restructure, (4) MTP acceptance | - |
| 2026-08-06 | D094-ca12 | b-side verified: Vulkan vec q8_0 uses B_TYPE=float16_t (q8_1 b dequantized to f16) vs CUDA mmvq f32 x with d8_1 - another rounding source; root cause chain complete | gen:697-698: mul_mat_vec_q8_0_f16_f32 -> b in f16; CUDA: f32 x (b) with per-block d8_1 in d8_0*d8_1*sumi. So VEC path has TWO rounding-order diffs vs CUDA: (1) A: d applied after 8-elem f32 dot (vs per-32 int sum); (2) B: f16 b values (vs f32 + d8_1 scale). Both accumulate over K -> 1.5e-2 at K=10240 | NEXT: restructure iter() q8_0: per-32-block dp4a-int accumulation with d*ds applied per block (CUDA order), b read as f32 (or f16 with d8_1 applied) - single shader edit; harness verify; MTP acceptance | - |
| 2026-08-06 | D094-ca11 | q8_0 dequant confirmed: dequantize4 returns qs only, get_dm=(d,0); Vulkan applies d once after 8-elem f32 sum; CUDA applies d per 32-block int sum - rounding-order divergence confirmed at the block level | dequant_funcs.glsl:112-121 (qs only) + 520-523 (dm=(d,0)); iter(): rowtmp=(dot8)*d in f32. CUDA mmvq vec_dot_q8_0_q8_1: per 32-block: f32 d8_0*d8_1*int_sum. Per-8-elem f32 dot then *d vs per-32-elem int sum then *d*ds -> different rounding; also b side: Vulkan consumes quantized q8_1 b (bv from data_b_v4) vs CUDA f32 x with d8_1 scale - verify b dequant too | NEXT: (1) verify b (q8_1) handling in vec path (data_b_v4 layout/scale) vs CUDA; (2) restructure iter q8_0 to per-32-block accumulation with d*ds applied like CUDA (int dp4a per block); (3) harness verify K=1920..10240; (4) MTP acceptance | - |
| 2026-08-06 | D094-ca11 | STRUCTURAL DIFF FOUND in vec q8_0 dequant: Vulkan rowtmp = (dot(bv0,v)+dot(bv1,v2)) * dm.x (d applied AFTER 8-elem f32 sum); CUDA mmvq: sum += d8_0*d8_1*sumi (d applied per 32-elem int block sum) - different f32 rounding per element, accumulates with K | mul_mat_vec.comp iter(): for q8_0 (QUANT_R=2, dm.y==0): two 4-elem dots summed in f32 then multiplied by dm.x once; CUDA vec_dot_q8_0_q8_1 (mmvq.cuh): per 32-elem block, dp4a int sum -> d8_0*d8_1*sumi in f32 per block, linear over K. Also dequantize4 returns q*d? (check dequant_funcs.glsl q8_0: if it pre-multiplies d inside v, then rowtmp *= dm.x is double-scale - verify!) | NEXT: (1) read dequant_funcs.glsl q8_0 (dequantize4/get_dm) to confirm whether d is inside v (double-scale bug?) or outside; (2) align: apply dm per 32-block like CUDA (restructure iter to accumulate int or f32 per block then d); (3) harness verify; (4) MTP acceptance | - |
| 2026-08-06 | D094-ca11 | Remainder logic: num_iters=ncols/2048+1, K<=2048 all in one lastiter=true pass through iter(); boundary must be inside iter()/dequant q8_0 (OOB handling or dequant order) vs CUDA mmvq tail | iter() processes K_PER_ITER=8 elems per tid with OOB checks when lastiter; q8_0 dequant via dequant_funcs (per-32 block d + qs); CUDA mmvq vec_dot_q8_0_q8_1 (mmvq.cuh) sums per 32-block d8_0*d8_1*sumi linearly with per-element tail handling | NEXT: (1) diff iter() q8_0 path + dequant_funcs.glsl q8_0 dmmv vs mmvq.cuh vec_dot_q8_0_q8_1 (exact order of dequant multiply, OOB masking, partial-block handling); (2) align; (3) harness verify K=1920..10240 n=2; (4) MTP acceptance | - |
| 2026-08-06 | D094-ca11 | DMMV dispatch: single launch over full K (groups_x=m, no k-split); boundary must be in shader remainder logic (mul_mat_vec.comp num_iters = ncols/(K_PER_ITER*BLOCK_SIZE) = /2048) | K=1920<2048 and K=1856<2048 both take the remainder path (num_iters=0), yet diverge between them -> remainder-path conditionals/OOB handling in iter() differ from CUDA mmvq tail handling (lastiter/OOB checks, dequant per 32-block with partial sums); CUDA mmvq q8_0 tail (k < ne00) processes remaining blocks linearly | NEXT: (1) read mul_mat_vec.comp iter() remainder branch + dequant q8_0 (dequant_funcs.glsl dmmv) vs CUDA vec_dot_q8_0_q8_1 (mmvq.cuh) tail loop; (2) align remainder accumulation; (3) harness verify; (4) MTP acceptance | - |
| 2026-08-06 | D094-ca11 | VEC q8_0 path = mul_mat_vec.comp with DATA_A_Q8_0 dequant (K_PER_ITER=8); boundary 1920 likely in its k-loop/grid - inspect next | mul_mat_vec.comp: K_PER_ITER=8 for quantized A; dequant per 32-elem block (dmmv); accumulation in FLOAT_TYPE; boundary K=1920 (=240 iters) vs 1856 (=232 iters) - need to inspect the main k-loop and dispatch grid for a 232/240-iter switch (unlikely in shader; more likely dispatch uses a different vec kernel/pipeline above a k threshold, or b-quant chunking differs) | NEXT: (1) read mul_mat_vec.comp main() k-loop + ggml_vk_mul_mat_vec_q_f16 dispatch (chunked b quant, k-split, bcast), (2) find the 232/240 boundary trigger, (3) align with CUDA mmvq, (4) harness verify, (5) MTP acceptance | - |
| 2026-08-06 | D094-ca11 | MMQ dp4a-force invalid at n=64 (3.4e38 - force path only for small N); MMQ divergence remains open (mma-vs-int32 hypothesis); PRIORITY: VEC path (n=2) = production shape | The n=2 VEC path is what MTP NextN uses (eh_proj q8_0 K=10240 n=2); its divergence (3.8e-6 -> 7.3e-3 at K=1920) is the acceptance killer. MMQ (n=64) diverges strongly but is not in the MTP production path for these shapes | NEXT (VEC first): (1) find the 1920-boundary in mul_mat_vec_q_f16 k-loop (chunk size, likely k-chunked in vec kernel ~1920 or 2048); (2) align chunk accumulation order with CUDA mmvq (k01 linear); (3) harness n=2 verify K=1920..10240; (4) MTP acceptance | - |
| 2026-08-06 | D094-ca5 | TWO DISTINCT DIVERGENCES: (1) MMQ path (n=64): 1.2e-1 at K=512, 6.3e-1 at K=10240 - huge even at small K -> mma-vs-int32 accumulation in MMQ kernels; (2) VEC path (n=2): 3.8e-6 at K<=1856, 7.3e-3 at K>=1920 - k-chunking boundary | MMQ (Vulkan mul_mmq) diverges at K=512 already (1.2e-1): CUDA MMQ on RDNA4 uses mfma with f16 accumulation inside tiles; my int32-sum emulation (variant B) is exact dp4a math - so MMQ needs genuine mfma semantics (f16 acc per 16-elem groups) = original variant A direction; VEC (mul_mat_vec) matches to 1856 then diverges at 1920 (chunk boundary in vec kernel) - separate fix: align vec k-loop chunking/sum order | NEXT: (1) MMQ: implement true f16 tile accumulation (per-16 groups with f16 adds, then f32 outer) in mul_mmq_funcs.glsl (restore variant A but with REAL f16 via float16_t in fp16 gen variant only, or bit-exact f16 add emulation); verify n=64 harness; (2) VEC: find 1920 boundary in mul_mat_vec_q_f16 k-loop (chunk size 1920?) and align; (3) MTP acceptance | - |
| 2026-08-06 | D094-ca4 | batched_mul_mat_vec: dst->ne[1]>1 && ne[1]<=mul_mat_vec_max_cols -> VEC; for MMQ verification use n > max_cols (harness n=64 test planned) | vk_dispatch.inc:1339: batched path takes ne11 up to mul_mat_vec_max_cols (find value ~16/32); AMD k<2048 -> mmvq=false (n=1) but n>1 -> mmvq true. NEXT: (1) find mul_mat_vec_max_cols value; (2) add harness tests n=64 (m=64, K=512/10240) -> MMQ on Vulkan, MMQ on ROCm; compare: MMQ path convergence will tell if the 1920/k_split issue is VEC-only or shared; (3) trace vec k-loop chunking for n=2 (boundary 1920) in mul_mat_vec_q_f16; (4) fix both paths; (5) MTP acceptance | - |
| 2026-08-06 | D094-ca4 | Vec-vs-MMQ selector found: vk_dispatch mul_mat dispatch: (ne11==1 || (batched_mul_mat_vec && !avoid)) && quantized -> mul_mat_vec_q_f16; else -> mul_mat_q_f16 (MMQ). Harness n=2 always takes VEC | To verify MMQ path need ne11 above the batched threshold (find batched_mul_mat_vec def ~790-830; likely ne11<=16 or 32): add harness tests n=32/n=64 (m=64, K=10240) - those run MMQ on Vulkan; compare vs ROCm MMQ; the MTP prod path (NextN n=2) uses VEC on Vulkan and MMVQ on CUDA - the real-graph 1.5e-2 diff is VEC-vs-MMVQ; both need alignment (VEC k-loop chunking at 1920 boundary + MMQ k_split reduction) | NEXT: (1) add n=32/64 MMQ tests, (2) trace vec k-loop chunking (mul_mat_vec_q_f16) for n=2 boundary 1920, (3) fix both paths, (4) MTP acceptance | - |
| 2026-08-06 | D094-ca2 | KEY: harness n=2 goes through mul_mat_vec_q_f16 (vec path), NOT mul_mat_q_f16 (trace at 616 empty) - all harness diffs are VEC-path diffs; MTP prod crash was in mmq path - two separate paths to verify | For ne11=2 Vulkan dispatches MMVQ (vec) not MMQ; so: threshold 1920 + k_split hypothesis applies to the VEC path (mul_mat_vec_q_f16 k-loop); the CUDA side for ne11=2 uses MMVQ too (q8_0: mmvq) - the 1.5e-2 real-graph diff may be vec-vs-vec. NEXT: (1) find vec-vs-mmq threshold in dispatch (ne11 cutoff) and run harness with n>=threshold (e.g. n=16) for MMQ verification; (2) trace k_split in mul_mat_vec_q_f16 (or vec k-loop chunking) for n=2: confirm 1920 boundary there; (3) fix accordingly (both paths), (4) MTP acceptance | - |
| 2026-08-06 | D094-ca1 | k_split SOURCE for mmq located: vk_dispatch.inc:616 split_k = ggml_vk_guess_split_k(ctx, ne01, ne11, ne10, disable_split_k, src0->type, pipeline) inside mul_mat_q_f16; pc1 k_split from it; split_k>1 -> split_k_buffer + matmul_split_k_reduce | Line 616 confirmed; next action: add MMSPLIT trace at 616 (ne01=m, ne11=n, ne10=k), run K=1856 vs 1920 to confirm 1 vs 2 chunks, then FIX: force split_k=1 for q8_0 (or all q types) when n<=some small threshold (match CUDA which has no split-k for mmq small-N) - env-gated toggle GGML_VK_MM_FORCE_NO_SPLIT or reuse disable_split_k; verify harness converges K=1920..10240; then MTP acceptance | - |
| 2026-08-06 | D094-ca0 | mmq does NOT go through ggml_vk_matmul (trace empty): k_split for mmq is set in mul_mat_q_f16 via vk_mat_mat_push_constants pc1 - trace there next | MMSPLIT trace in ggml_vk_matmul printed nothing for any harness K => mmq dispatch path is separate: ggml_vk_mul_mat_q_f16 builds pc1 {m,n,k,...,k_split,...} and calls ggml_vk_dispatch_pipeline directly with split_k_buffer when split_k>1 | NEXT: (1) grep k_split computation in mul_mat_q_f16 (dispatch ~600-700), add MMSPLIT trace at pc1 construction; (2) confirm 1 chunk @1856, 2 chunks @1920; (3) fix: force k_split=K (single chunk) for q8_0 mmq small-N to match CUDA linear accumulation (env-gated), harness verify; (4) MTP acceptance | - |
| 2026-08-06 | D094-c9z | ggml_vk_guess_split_k is NOT the mmq k_split source (trace empty); k_split for mmq comes from mul_mat_q_f16 push constants - find and trace it | MMSPLIT trace (inserted before first fn return) printed nothing for all harness K -> mmq k-splitting is computed elsewhere in mul_mat_q_f16 (k_split/ik in pc1 for the mmq pipeline; the shader uses start_k = ik*k_split, end_k = min(K,(ik+1)*k_split)) | NEXT: (1) locate k_split computation in mul_mat_q_f16 (around ggml_vk_mul_mat_q_f16 pipeline setup, k-split per workgroup), add trace there; (2) confirm K=1920 triggers 2 chunks and K=1856 stays 1; (3) fix: force single-chunk (k_split=K) for q8_0 mmq via toggle, or align chunk reduction order with CUDA; (4) harness + MTP acceptance | - |
| 2026-08-06 | D094-c9y | ROOT MECHANISM CONFIRMED: mmq split-k chunk reduction (k_split = ROUNDUP_POW2(CEIL_DIV(k,split_k),256), matmul_split_k_reduce pipeline) - threshold 1920 arises from 256-aligned chunk rounding; cross-chunk f32 reduction order differs from CUDA linear k01 | vk_dispatch.inc:182-196: k_split rounded to 256; for K=1920 with split_k=2: chunks 1024+896 with a separate reduce pass; CUDA mmq sums linearly over k01 -> different f32 rounding sequence -> drift appears exactly when 2nd chunk exists (K>1856). GGML_VK_MM_DISABLE_SPLIT_K toggle did NOT affect results - must verify it reaches this path (maybe split_k already 1 for n=2? but threshold exists -> need debug print of split_k/k_split) | NEXT: (1) print split_k/k_split for K=1856/1920 (debug env in ggml_vk_guess_split_k or dispatch), (2) if split_k=2: disable/reduce via toggle and confirm harness converges; if toggle ineffective - fix toggle placement; (3) then MTP acceptance | - |
| 2026-08-06 | D094-c9x | K-split mechanism located: mul_mmq.comp splits K across gridDim.x (start_k = ik*k_split, end_k=min(K,(ik+1)*k_split)) with per-chunk sums + cross-chunk reduction | For large K the shader runs multiple ik workgroups each accumulating partial sums over its k_split slice; results are combined (split-k reduce path in dispatch). Threshold K=1920 (15x128) means: for K<=1792 single ik chunk? or k_split differs: need to compute ik/k_split for m=64,n=2 and SM=64 (ggml_vk_guess_split_k) and see why 1920 triggers 2 chunks while 1856 stays 1 - likely k_split computed from total workgroups vs SM count; cross-chunk f32 reduction order differs from CUDA's single-linear k01 loop | NEXT: (1) print/compute k_split and ik for K=1856 vs 1920 (dispatch math), (2) if 2-chunk reduction: compare its order with CUDA (mmq CUDA has no split-k for this shape; stream-k only for ne11>=min) - the Vulkan split-k reduce for mmq is the divergence source, (3) options: disable split-k for mmq small-N (match CUDA single-pass) - but GGML_VK_MM_DISABLE_SPLIT_K did not change results -> investigate why (maybe the toggle affects FA/matmul not mmq, or split_k=1 already), (4) fix + MTP | - |
| 2026-08-06 | D094-c9w | EXACT THRESHOLD: K=1920 = 15x128 (1856 matches, 1920 diverges 7.4e-3) - 15th 128-chunk triggers the drift | K=1856 (14.5x128) 3.8e-6; K=1920 (15x128) 7.4e-3; K=1984/2048 similar. Boundary = 15 x 128-elem chunks. In Vulkan mmq: BK=32, BK_STEP=4 => 128 per block-loop iteration; 15 iterations = K=1920. In CUDA: MMQ_TILE_NE_K=128, k01 loop 15 iters. Something switches at the 15th chunk: candidates - smem buf_a capacity (BM*BK_STEP=64*4 blocks = 256 blocks = 8192 elems? no, that's much larger), gridDim.y limit, or k-loop unroll split in mul_mmq.comp (end_k handling), or the shader uses a different code path for k>1920 (e.g. 64-bit indexing / second dispatch) | NEXT: (1) grep 1920/15*128/16 in mmq dispatch+shader (mul_mmq.comp end_k, start_k, block loop bounds; vk_dispatch k-split logic), (2) identify the switch, (3) align, (4) harness, (5) MTP acceptance | - |
| 2026-08-06 | D094-c9v | Threshold narrowed: K=1792 matches (3.8e-6), K=2048 diverges (7.3e-3) - threshold in (1792, 2048] | K=1280/1536/1792 all 3.8e-6; K=2048 7.3e-3. 1792=14x128, 2048=16x128; 1920=15x128 untested. Next: test K=1856/1920/1984 to find exact boundary, then locate the boundary value in dispatch/shaders (k-tile limit, chunking at 15 or 16 tiles, or 2048-specific path) | NEXT: (1) K=1920+ bisect, (2) grep 2048/15*128/16*128 in mmq dispatch/gen for the trigger, (3) fix, (4) MTP acceptance | - |
| 2026-08-06 | D094-c9u | split_k excluded at K=2048 too (7.3e-3 unchanged); same mmq path for K<=1024 and K>1024; next: block-loop + A smem staging audit | K=2048 with GGML_VK_MM_DISABLE_SPLIT_K=1: identical 7.3e-3 -> split_k not the threshold cause; dot math is CUDA-exact (variant B); remaining structural difference: mul_mmq.comp block-loop (block += BK*BK_STEP = 128, A staged via buf_a BM*BK_STEP with block_a_to_shmem per BK=32) vs CUDA k01 loop per MMQ_TILE_NE_K=128 with ldmatrix A tiles - f32 sums accumulate in the same linear order in both, so the drift must originate inside per-128 processing: either A qs/d word order into smem (pack32 i16vec2) or the shmem tile reuse pattern across k_step (0..BK_STEP) vs CUDA fresh tiles | NEXT: (1) audit block_a_to_shmem/block_a_to_registers ordering for q8_0 vs CUDA get_int_b2/ldmatrix lane mapping - specifically whether Vulkan i16vec2 pack preserves per-32-block order across the 4 sub-blocks of a 128 chunk; (2) if order differs, repack A load; (3) verify harness; (4) MTP acceptance | - |
| 2026-08-06 | D094-c9t | Next check: split_k on K=2048 (previously only tested on K=10240); VK_LOG_DEBUG needs compile-time GGML_VULKAN_DEBUG | VK_LOG_DEBUG is compile-gated; quickest decisive test: run harness k2k (K=2048) with GGML_VK_MM_DISABLE_SPLIT_K=1 - if k2k converges to 3.8e-6, split_k (or its reduce path) is the threshold-triggered culprit (split_k engages when k large enough, ~K>1024 on this GPU); if unchanged -> same path, block-loop order audit next | NEXT: (1) k2k with MM_DISABLE_SPLIT_K, (2) if split_k: debug the mmq split_k reduce (mul_mat_split_k_reduce.comp or mmq chunk reduce) ordering vs CUDA, (3) fix, (4) MTP acceptance | - |
| 2026-08-06 | D094-c9s | Variant B (exact dp4a math, no f16 rounding) applied+rebuilt: results bit-identical to before (3.8e-6@512, 7.3e-3@2048, 1.5e-2@10240) - f16_round was identity for our data; divergence is NOT in mmq_dot_product math | Conclusion: dot math is now exactly CUDA's (int32 sum 32 elems + dm*ds*sumi f32); divergence must be in the K-loop structure itself: threshold K=1024 separates (a) single-kernel K coverage vs multi-chunk accumulation, or (b) dispatch picking a different path for K<=1024 vs K>1024 (mmq vs mmvq/other in should_use_mmvq / mul_mat dispatch: K<=1024 might use vec-style or 32-bit indexing path with different accumulation); also check smem staging width (buf_a BM*BK_STEP=64*4) vs K-chunk in mul_mat.comp (not mmq) | NEXT: (1) trace which Vulkan pipeline handles K=512 vs K=2048 (GGML_VK_FA_ROUTE_TRACE-like for mul_mat or VK_LOG_DEBUG); (2) if different paths -> align; (3) if same path -> inspect block-loop order (block += BK*BK_STEP) vs CUDA k01; (4) MTP acceptance | Variant B kept (cleaner); f16_round helper remains unused - remove later | `dump_vk18/rocm22.*.bin` |
| 2026-08-06 | D094-c9r | Accumulation grouping differs: Vulkan mmq BK=32 (K-loop per 32 elems, BK_STEP=4 -> 128 per shmem iter) vs CUDA k01 loop per MMQ_TILE_NE_K=128 - f32 accumulator order diverges beyond K=1024 | mul_mmq.comp: BK=32, BK_STEP=4 (128 elems per iter, 4x32 int32 q_sum then dequant); CUDA: k01 += VDR(8) inside 128-tile, sums accumulate per 32-elem dequant in linear K order - same math but different f32 rounding sequence per element -> per-element rounding accumulates to 1.5e-2 at K=10240 (matches harness drift 3.8e-6@512, 7.3e-3@2048) | Options: (A) change Vulkan BK_STEP/BK to 128 with per-32 dequant accumulation in exact CUDA order (mul_mmq.comp k-loop restructure - moderate); (B) emulate CUDA order in mmq_dot_product (per-32 dequant accumulate into f32, sequential over K - shader change); (C) accept ~1e-2-level numerical difference and instead improve MTP acceptance via draft-cache precision (f16 draft KV) - no kernel change | Recommendation: (B) is smallest change with harness-verifiable result; then MTP acceptance test | - |
| 2026-08-06 | D094-c9q | K-BISECTION: divergence starts between K=1024 (3.8e-6, match) and K=2048 (7.3e-3) - threshold = BK shmem chunk of Vulkan mmq | K=512/1024: VK==ROCm (3.8e-6); K=2048: 7.3e-3; K=4096: 7.6e-3; K=10240: 1.5e-2. The K=1024 boundary matches the Vulkan mmq BK chunk (block loop accumulation): single-chunk K fits in one shmem tile pass; multi-chunk accumulates partial sums in f32 across chunk iterations in an order that differs from CUDA's per-128 k01 loop -> drift starts at the 2nd chunk | NEXT: (1) find BK for q8_0 in gen (mul_mmq BK value) and confirm chunk loop; (2) align accumulation: accumulate each 32-elem dequant into the SAME f32 accumulator in the same linear order as CUDA (verify Vulkan chunk loop order vs k01), or change Vulkan BK to 1024 for all K; (3) harness verify; (4) MTP acceptance | Infra complete | `dump_vk16/rocm22.*.bin` |
| 2026-08-06 | D094-c9p | Byte order excluded (pack32 i16vec2 == dp4a LE lanes); next: K-bisection + per-block sum compare | Analysis: Vulkan q8_0 A load pack32(i16vec2) produces same int32 lane order as CUDA dp4a (LE, a0 first) - byte order is NOT the cause; with identical q8_1 x and identical A bytes the 4.7 gap must come from block-level dequant grouping/summation: Vulkan mmq accumulates int32 over 8 iqs (32 elems) then one f32 dequant per dot call vs CUDA per-32 or per-16 dequant; OR dm storage (f16 in VK vs f32 in CUDA x_df) changes rounding at block level | NEXT: (1) harness K-bisection (K=512 passes at 3.8e-6; test K=1024/2048/4096/8192 to find where divergence starts); (2) dump per-block int32 sums + dequant from both kernels for one row (K=128) via temporary debug prints; (3) exact fix; (4) MTP acceptance | Infra complete | - |
| 2026-08-06 | D094-c9o | Order fix alone does NOT close the gap (4.7 with identical q8_1 x): remaining diff is in q8_0 A handling - byte order of i8 in int32 loads (pack32 i16vec2 vs dp4a int) or dm dequant | VK-x4 vs ROCm-34B with bit-identical q8_1 x (same d, same qs): maxdiff still 4.700 - so x path is fully excluded; the divergence is in how q8_0 A is loaded/dequantized/accumulated: candidates: (1) i8 byte order in Vulkan pack32(i16vec2(data_a_packed16...)) vs CUDA get_int_b2/ldmatrix int32 lanes; (2) dm f16 storage vs f32 in CUDA x_df; (3) block sum grouping (32 vs 128) in A-load | NEXT: bisect with tiny K (32/64/128) single-block harness cases + dump per-block int32 sums from both kernels (or print q8_0 A block bytes read by each kernel); then exact fix; then MTP acceptance | All infra env-gated; harness 7 tests; fixes: d_inv, round, order, f16_round helper | `dump_vk15/rocm21.*.bin` |
| 2026-08-06 | D094-c9n | MULTIPLY-ORDER FIX APPLIED (dm*ds*sumi like CUDA d8_0*d8_1*sumi); verification blocked: Vulkan rejects Q8_0-typed b (transfer assert F32/F16/Q8_1) - need per-backend q1 tests (VK: Q8_1 x4; ROCm: Q8_0) | mmq.cuh vec_dot_q8_0_q8_1_impl: return d8_0*d8_1*sumi (d*ds first); Vulkan mmq_dot_product was sumi*dm*ds -> different f32 rounding per block, accumulates with K (4.7 in harness, 1.5e-2 real graph). Fixed order in mul_mmq_funcs.glsl; harness must run VK q1 with Q8_1/x4 and ROCm q1 with Q8_0/34B separately then compare | NEXT: split q1 tests per backend (or env-flag), rebuild VK, compare VK-x4 vs ROCm-q8_0-pre with same q8_1 values: if ~0 -> ROOT CAUSE FOUND -> MTP acceptance test; also apply same order fix to mul_mat_vecq (N=1 path, 4e-1) | - |
| 2026-08-06 | D094-c9m | FINAL VERDICT: with IDENTICAL q8_1 x data, VK-x4 vs ROCm-q8_0-pre differ by 4.7 - the divergence is in the MMQ math itself (q8_0 A dequant/accumulation), NOT in x-quantization | Pre-quant experiment complete: ROCm accepts Q8_0-typed pre-quantized src1 (34B blocks, fast path with correct nb1/34 stride, no crash, finite values: ROCm q1 vs ROCm f32-b = 2.9e-2 expected x-quant error); VK x4 pre-quant works (finite); SAME q8_1 x on both backends -> outputs differ 4.7 (12% on ~38) => kernel math differs: q8_0 A dequant (dm), block sum order, or d/ds handling in mul_mmq.comp vs mmq.cuh | NEXT: (a) diff mmq_dot_product q8_0 math vs vec_dot_q8_0_q8_1_impl step by step (dm type f16 vs f32, d*ds multiply order, per-32 vs per-16 grouping, int32 vs f16 accumulate); (b) bisect with tiny harness cases (K=32/64/128, single block) until first differing element; (c) fix + MTP acceptance | Infra complete (env-gated); harness 7 tests | `dump_rocm20.*.bin` |
| 2026-08-06 | D094-c9l | nb1 override triggers nbytes assert; next: use GGML_TYPE_Q8_0 for the pre-quantized b tensor (nb=34B native) + accept Q8_0 src1 in the mmq.cu fast path | Setting b->nb[1]=34B on a Q8_1 tensor breaks ggml_nbytes vs tensor_set size check (backend.cpp:348). Clean solution: create b as Q8_0 (34B/blk native), pack q8_0-style (d f16 + 32 qs), extend fast-path condition to src1->type == Q8_1 || Q8_0 (skip GPU quantize; row stride nb1/34), then mmq consumes it exactly like its own quantized src1 | NEXT (2 small edits + run): (1) harness: type_b=GGML_TYPE_Q8_0 for the q1 test, drop nb override; (2) mmq.cu fast-path accept Q8_0; rebuild ROCm, run, compare VK-x4 vs ROCm -> verdict quantize vs accumulation; then fix + MTP acceptance | - |
| 2026-08-06 | D094-c9k | 4.7e8 root cause: fast-path passes F32 s11 (row stride) for Q8_1 src1 - load_tiles reads rows at wrong offsets | load_tiles_q8_0 strides rows by i*stride where stride = s11 (src1 row stride in q8_0 blocks); ggml Q8_1 tensor has nb1=36*ne00/32 (block_q8_1), our pack used q8_0-style 34B; fast-path must compute s11 from src1->nb[1]/2 (element units) and s12 accordingly; also the tensor nb1 must match the pack (use block_q8_1 36B layout in harness, not 34B) | NEXT (1 edit + run): fix s11/s12 in the mmq.cu pre-quant fast path (use src1->nb[1]/2, ne10_padded alignment), pack src1 as block_q8_1 (36B: d f16 + 32 qs) - then ROCm pre-quant should produce finite correct values; compare vs VK-x4 -> verdict quantize vs accumulation; then fix + MTP acceptance | - |
| 2026-08-06 | D094-c9j | block_q8_1_mmq confirmed: union{d4[4] f32|ds4[4]|d2s6[8]} FIRST (16B) then qs[128] - my pack-3 is structurally right; 4.7e8 must come from load_tiles_q8_0 x_df/d-index math (mmq.cuh:860+) | mmq.cuh:29-44: block_q8_1_mmq = union (d4 f32 x4 = 16B) + qs[4*QK8_1] (128B) = 144B; quantize_mmq_q8_1 D4 writes d4[iqs/32] into the union and qs after - matches harness pack-3; remaining suspect: how load_tiles_q8_0 indexes d into x_df (txs.dm float offset) and qs via q8_0-style 34B blocks (get_int_b2, kbx stride) - either d4-f32 union is consumed via mma-style path (x_df at 2*MMQ_TILE_NE_K) or dp4a path differs | NEXT: read load_tiles_q8_0 d-load lines (mmq.cuh 860-900) + vec_dot x_df indexing, derive exact pack; or skip manual pack: feed src1 through a tiny pre-pass that copies the backend-quantized buffer (graph with MUL_MAT only, then dump via tensor_get from the quantized staging) | - |
| 2026-08-06 | D094-c9i | load_tiles_q8_0 reads src1 x as block_q8_0-compatible (d f16 + 32 qs per block, per-row stride) - block_q8_1 pack was right, 4.7e8 comes from d-tile offsets (x_df at txs.dm) | mmq.cuh:810 load_tiles_q8_0: x (src1) is read as block_q8_0 (d f16 + qs i8), rows strided by i*stride; x_tile: x_qs at start, x_df floats at x_qs+txs.qs (dp4a) or +2*MMQ_TILE_NE_K (mfma); my block_q8_1 pack (d f16 + qs) matches block_q8_0 layout; huge values => d slots misread (x_df offset or stride mismatch in the pre-quant fast path s11/s12) | NEXT: fix s11/s12 for pre-quant src1 (row stride = 36B in block units, i*stride with stride=s01-style), or bypass mmq tile loading by matching block_q8_0 exactly (d f16 first, qs, 34B blocks like q8_0 with d as f16); then compare VK-x4 vs ROCm-D4 -> verdict; then fix + MTP | - |
| 2026-08-06 | D094-c9h | D4-mmq pack (d4[4] f32 + qs[128]) still huge (4.7e8); need load_tiles_q8_0 dp4a branch reading | Both block_q8_1 (f16-d) and block_q8_1_mmq-D4 (f32-d4 first) packs produce 4.7e8 on ROCm -> src1 x tile layout expected by mul_mat_q_load_tiles<Q8_0,use_dp4a> differs from both (likely: x_qs int[256+mmq_y] at tile start, x_df float at txs.dm offset, source strides per MMQ_TILE_Y_K=132 ints - i.e. per-row interleave with d slots between qs rows, not block-contiguous) | NEXT: read load_tiles_q8_0 dp4a branch (mmq.cuh ~3589-3612) + quantize_mmq_q8_1 D4 writer row layout, derive exact per-row memory pattern, repack; then compare VK-x4 vs ROCm-D4 -> quantize vs accumulation verdict; then fix + MTP | - |
| 2026-08-06 | D094-c9g | ROCm D4 no longer NaN (block_q8_1 f16-d layout works) but values huge (4.7e8) - src1 tile layout still mismatched; VK x4 path fully works | Standard block_q8_1 (d f16 + 32 qs) is consumed by CUDA dp4a load_tiles without crash; output magnitude wrong -> x_df/x_qs offsets in the tile differ from my pack (txs: qs=mmq_y*256+mmq_y ints, dm=mmq_y*8+mmq_y/16 floats; MMQ_TILE_Y_K=132 ints/row) | NEXT: read load_tiles_q8_0 dp4a branch (mmq.cuh ~3589-3612) + quantize_mmq_q8_1 D4 writer (quantize.cu:272-370) to derive the EXACT src1 memory layout mmq expects (likely block_q8_1_mmq with d f32 array interleaved per 32-block row of MMQ_TILE_Y_K=132 ints); repack; then compare VK-x4 vs ROCm-D4 with identical q8_1 x -> quantize vs accumulation verdict; then fix + MTP acceptance | Infra complete: both backends accept pre-Q8_1; VK x4 works | `dump_rocm16.*.bin`, `dump_vk13.*.bin` |
| 2026-08-06 | D094-c9f | VK x4 pre-quant works; ROCm D4 still NaN - need exact x-tile layout from load_tiles q8_0 dp4a | My D4 pack (d f32 + qs per 32-block) is not what mmq expects: vec_dot_q8_0_q8_1_dp4a reads x (src1 q8_1) from x_tile laid out by mul_mat_q_load_tiles<Q8_0, use_dp4a> (x_qs int* + x_df float* at txs.qs offset); MMQ_TILE_Y_K=132 ints per row; block size 144B - my pack mismatches tile layout | NEXT: read mul_mat_q_load_tiles Q8_0 dp4a branch (mmq.cuh ~3589) and mmq_get_dp4a_tile_x_sizes(Q8_0) (mmvq.cuh:362) to derive exact byte layout, repack D4 variant, re-run ROCm; then compare VK-x4 vs ROCm-D4 with identical q8_1 x -> quantize vs accumulation verdict | - |
| 2026-08-06 | D094-c9e | Vulkan x4 pre-quant WORKS (NaN fixed: ds[4] f16vec2 comes BEFORE qs in block_q8_1_x4_packed128); ROCm D4 crash pending | types.glsl block_q8_1_x4_packed128 = { f16vec2 ds[4]; ivec4 qs[8]; } - ds first; harness now packs ds(16B)+qs(128B); VK q8n2q1 produces finite output (vs f32-b differs 4.7, expected - q8_1 x is coarser) | NEXT: fix ROCm D4 crash (layout/stride in pre-quant fast path), then compare VK-x4 vs ROCm-D4 with identical q8_1 x: match -> backend x-quant is the divergence; mismatch -> accumulation order; then fix + MTP acceptance | - |
| 2026-08-06 | D094-c9d | D4 pre-quant on ROCm still crashes (isolated run); harness infra complete, format debug pending | Reordered harness so q8n2q1d4 runs first: ROCm still fails before writing the file (no hipFree error shown with tail -1; likely mmq kernel mis-read of D4 layout or stride issue in the pre-quant fast path). Vulkan x4 pre-quant path runs but yields NaN earlier (x4 ds placement mismatch or pack order) | NEXT session: (1) debug Vulkan x4 NaN - print/cmp first q8_1 block bytes vs quantize_q8_1.comp expectations; (2) debug ROCm D4 crash - verify block_q8_1_mmq D4 layout bytes (d f32 at block start, qs after) and stride math in the fast path; (3) once both produce outputs, compare; (4) fix divergence; (5) MTP acceptance | Infra complete and env-gated; harness has 6 tests | `dump_rocm14.*.bin` |
| 2026-08-06 | D094-c9c | Exp-2 infra complete: pre-Q8_1 accepted by both backends; CUDA pre-quant path fixed (no pool_alloc hijack, s12/s13 casts); D4-layout variant added; runs crash on x4-layout input in CUDA D4 path (expected - NaN d) | All plumbing works: Vulkan consumes pre-q8_1 (x4 layout), CUDA consumes pre-q8_1 (D4 layout) with dedicated fast-path returning before GPU quantize; remaining: run q8n2q1d4 test alone on ROCm (first test in sequence crashes the process -> reorder or isolate), then compare outputs: identical q8_1 x on both backends -> if match, backend x-quantize is the divergence; if mismatch, accumulation order | NEXT: (1) isolate D4 test on ROCm, (2) compare, (3) fix, (4) MTP acceptance | Infra env-gated | `dump_rocm13.*.bin` |
| 2026-08-06 | D094-c9b | Experiment-2 infrastructure done: pre-Q8_1 src1 accepted by both backends; format mismatch (Vulkan x4 vs CUDA D4) causes NaN/crash - need per-backend layout in harness | Patches: CUDA mmq.cu accepts Q8_1 src1 (skip GPU quantize), runtime_compute.inc routes Q8_1 to mmq; Vulkan dispatch qy_needs_dequant=false for Q8_1 (mmq + vec paths); harness CPU-quantizes x (32-elem amax/d, half-away round) into block_q8_1_mmq 128-elem layout; VK runs but NaN (x4 layout expects ds after qs in its own order?), ROCm crashes (D4 layout stores d as f32 array in x_df, not half2 tail) -> per-backend q8_1 memory layouts differ (Vulkan quantize_q8_1_x4 vs CUDA quantize_mmq_q8_1 D4) | NEXT: dump/compare the two layouts in harness (write both variants; feed each backend its own layout), then compare outputs with identical q8_1 x data: match -> backend x-quantize is the divergence; mismatch -> accumulation order | Infra (env-gated patches) in tree; harness extended | `dump_vk12/rocm12.*.bin` |
| 2026-08-06 | D094-c9a | Experiment-2 plan: bypass backend x-quantization (src1=Q8_1 pre-quantized on CPU) | ggml_can_mul_mat has no type restriction but backends reject raw Q8_1 src1: CUDA ggml_cuda_mul_mat_q asserts src1==F32 (mmq.cu:184), Vulkan mul_mat_q_f16 hits GGML_ASSERT(!qy_needs_dequant) for non-f16 src1 -> need small dispatch patches to accept pre-quantized Q8_1 (skip quantize step), then harness feeds CPU-quantized x (CUDA D4 semantics, 32-elem amax/d) as b to both backends: if outputs match -> backend x-quantization is the culprit (bit-level diff in q8_1 data); if still diverge -> accumulation order; next: also dump q8_1 d/qs from each backend via the same patched path | - |
| 2026-08-06 | D094-c8z | MFMA HYPOTHESIS REFUTED by experiment: ROCm dp4a == ROCm mma bit-identical (0.000e+00) | Forced dp4a on ROCm for Q8_0 (GGML_CUDA_FORCE_DP4A, edits in mmq.cuh: relaxed asserts 3658/3810, launch_mul_mat_q routes Q8_0 through mul_mat_q<...,true>, if constexpr gating to avoid instantiating dp4a for other types): harness shows ROCm-dp4a vs ROCm-mma maxdiff 0.000e+00 on ALL shapes (q8n1/q8n2/q8n2f16/q8c) while ROCm-dp4a vs Vulkan stays 1.485e-2/4.057e-1/3.8e-6 - so mma-vs-dp4a is NOT the divergence source; the difference must be in the q8_1 x data or dm/ds values (1-ulp f16 level per block, growing with K) or accumulation order inside Vulkan kernels | NEXT: dump intermediate q8_1 x (quantized), dm, ds from both backends in the harness (add a quantize-only run that writes q8_1 buffers to files) and compare bit-exactly; that pinpoints the first differing byte; then align | Force-DP4A experiment infra kept in tree (env-gated, no perf impact when off) | `dump_rocm_dp4a.*.bin` |
| 2026-08-06 | D094-c8y | DP4A-force edit list finalized (3 edits in mmq.cuh, ready to apply) | mul_mat_q_case structure: Q3_K small-N dp4a uses dedicated launch_mul_mat_q_smalln_dp4a (tiles 4/8); all other types incl Q8_0 use launch_mul_mat_q (mma on RDNA4). To force dp4a for Q8_0: (1) mmq.cuh:3658 static_assert -> allow Q8_0 when env GGML_CUDA_FORCE_DP4A; (2) launch_mul_mat_q: pass use_dp4a=true to mul_mat_q<type,mmq_x,need_check,use_dp4a> when env set && type==Q8_0 (dp4a load_tiles + vec_dot_q8_0_q8_1_dp4a already exist); (3) in mul_mat_q_case add env check to route Q8_0 through dp4a variant. Then rebuild ROCm, run harness: ROCm-dp4a == Vulkan? -> mma confirmed; then exact mfma tile emulation in Vulkan (16x16 K=16 f16 acc per tile) | - |
| 2026-08-06 | D094-c8x | DP4A-force plan located: mul_mat_q<type,mmq_x,need_check,use_dp4a> instantiation | mmq.cuh: mul_mat_q kernel template instantiates with use_dp4a (true for Q3_K only via dispatch); load_tiles_q8_0 dp4a layout exists (mmq_get_dp4a_tile_x_sizes Q8_0); to verify mma-vs-dp4a hypothesis on ROCm: (1) relax static_assert (mmq.cuh:3658) to allow Q8_0 under env GGML_CUDA_FORCE_DP4A, (2) in mmq.cu mul_mat_q_case<Q8_0> pass use_dp4a from env, rebuild ROCm, run harness: if ROCm-dp4a output == Vulkan output -> mma confirmed as the divergence source; then decide: exact mfma tile emulation (16x16 K=16 f16-acc) in Vulkan or accept path difference | - |
| 2026-08-06 | D094-c8w | Variant A implemented (mfma f16-accum emulation) - results IDENTICAL to dp4a (1.485e-2); emulation does not shift output | Fixed build blocker: float16_t rejected by glslc in the fp32 gen variant (undefined matmul_q8_0_q8_1_fp32 symbols) -> replaced with bit-level f16_round() helper (10-bit mantissa RNE) that compiles everywhere; clean rebuild OK; harness q8n1/q8n2/q8n2f16 bit-identical to dp4a version -> either ROCm does not use mma for this shape after all, or mfma semantics differ from our model (tile 16x16 K=16 with per-tile f16 acc, not per-32) | NEXT: (1) verify actual ROCm kernel via HIP kernel trace (HIP_VISIBLE_DEVICES + profiler or ROCM_ENABLE_PROFILE) or by forcing dp4a on ROCm (compare outputs); (2) if mma confirmed: emulate exact tile structure (16x16, K=16, f16 acc within tile, f32 sum of tiles); (3) MTP acceptance test | All fixes in tree; f16_round helper added; harness ready | `dump_vk10/rocm6.*.bin` |
| 2026-08-06 | D094-c8v | Variant A (MFMA emulation) implemented in mul_mmq q8_0; build blocked by stale shader archive state | mul_mmq_funcs.glsl q8_0: mmq_dot_product now computes 2x16-elem groups with f16 accumulation (c0+c1) then f32 d*ds dequant - mirrors CUDA vec_dot_q8_0_q8_1_mma (mfma f16 tiles); gen run manually produced header with matmul_q8_0_q8_1_fp32 (2 hits); nm shows symbols present in ggml-vulkan.a (3 hits) but ld still reports undefined -> stale/ordering state of the build (archive rebuilt 11:44, obj 11:38); the SPV dir was accidentally removed and re-generated manually; ninja does not track manual regen | NEXT: (1) clean rebuild of ggml-vulkan (rm -rf build-vulkan/ggml/src/ggml-vulkan && rebuild, or full reconfigure) - guarantees consistent header/obj/archive; (2) run harness q8n1/q8n2 vs ROCm - if mfma-emulation closes the 1.5e-2/4e-1 gap, run MTP acceptance test (target >= 0.53) | - |
| 2026-08-06 | D094-c8u | ROOT CAUSE CONFIRMED: ROCm q8_0 MMQ always uses MFMA (f16 math); Vulkan uses DP4A (int32) - fundamental numeric path difference | mmq.cuh:3658: static_assert(!use_dp4a || type == GGML_TYPE_Q3_K) - the dp4a route is Q3_K-only; for q8_0 mmq_select_vec_dot() always returns vec_dot_q8_0_q8_1_mma on AMD_MFMA/WMMA hardware (RDNA4) = f16 matrix math; Vulkan mul_mmq q8_0 is dp4a int32 + f32 dequant. Different arithmetic -> different eh_proj outputs (1.5e-2 at K=10240, 4e-1 in vec path) -> different NextN draft proposals -> acceptance 0.33 vs 0.53. All other hypotheses (x-quant, d_inv, round, split_k, grouping, BK) now closed | Options: (A) port MFMA-like f16 semantics into Vulkan mul_mmq q8_0 (wmma/coopmat or f16x2 accumulate) - large work; (B) force dp4a on ROCm for q8_0 (env/assert change) - would make ROCm match Vulkan (0.33 acceptance - not the goal); (C) accept path difference; (D) tune acceptance via draft-cache precision instead | Recommendation: (A) is the real fix if parity is wanted; measure mfma-vs-dp4a accuracy impact first via option B experiment | - |
| 2026-08-06 | D094-c8t | VDR_Q8_0_MMQ=8 (32-elem dequant) matches original Vulkan; reverted 16-group edit; last suspect: CUDA mma variant for q8_0 | vecdotq.cuh: VDR_Q8_0_Q8_1_MMQ=8 -> CUDA dequants per 32 elements exactly like stock Vulkan mul_mmq (8 iqs) -> reverted my 16-elem experiment (it was wrong); mmq.cuh instantiates vec_dot_q8_0_q8_1_mma (D4) alongside dp4a and dispatch picks per cc/shape - on RDNA4 the mma (f16 math) path may be selected, explaining residual 1.5e-2 vs Vulkan dp4a; also mmq.cu has RDNA4 stream-k gate (ne11 >= rdna4_stream_k_min_ne11) | NEXT: determine which vec_dot variant CUDA actually runs for q8_0 on RDNA4 (m=320,n=2,k=10240): if mma -> that is the source; options: (a) mirror f16-mma semantics in Vulkan mul_mmq q8_0, (b) force dp4a on ROCm for comparison, (c) accept path-level difference and optimize acceptance via draft-cache precision instead | All fixes/toggles in tree; 16-group edit reverted | - |
| 2026-08-06 | D094-c8s | x4 hypothesis REFUTED: quantize_q8_1 x4 also uses 32-elem sub-blocks (amax/d per 8 threads) - identical math to CUDA D4 | Read quantize_q8_1.comp: QBLOCK_X4 packs 4x 32-elem blocks; amax/d computed per 8 threads (=32 elems) in both variants; d_inv+round fixes already applied; q8_1 x data should now be bit-identical to CUDA -> mismatch is NOT in x-quantization at all | Remaining: (a) CUDA kernel selection for RDNA4 q8_0 mmq (dp4a vs mma path in mmq.cuh dispatch; stream_k only for ne11>=rdna4_stream_k_min_ne11, not our ne11=2); (b) order-of-accumulation differences inside the chosen kernels; the harness (dump_nextn) is the fast verifier for any hypothesis | NEXT: audit mmq.cuh dispatch for RDNA4 q8_0 (which vec_dot variant instantiates for m=320,n=2,k=10240), mirror it in Vulkan mul_mmq, verify with harness, then MTP acceptance | All fixes/toggles in tree | - |
| 2026-08-06 | D094-c8r | PRIME SUSPECT: Vulkan always uses q8_1 x4 quantize (128-elem blocks) vs CUDA mmq 32-elem blocks | dispatch ggml_vk_get_quantize_pipeline always returns pipeline_quantize_q8_1_x4 (QBLOCK_X4, 128-elem blocks, amax/d per 128 with 4x ds); gen also emits plain quantize_q8_1 (32-elem blocks, = CUDA D4 layout) but it is never selected for mmq/vecq; CUDA mmq q8_0 uses quantize_mmq_q8_1 D4 (32-elem amax/d); different q8_1 x data -> different int sums -> drift grows with K (512: 3.8e-6, 10240: 1.5e-2 mmq / 4.057e-1 vec) | NEXT: verify by switching mmq/vecq quantization to the 32-elem variant (either select plain quantize_q8_1 + adapt kernels, or make x4 shader compute amax/d per 32 sub-block inside 128) and re-run harness; if q8n1/q8n2 converge to ROCm, run MTP acceptance test | All prior fixes in tree | `dump_vk8/rocm6.*.bin` |
| 2026-08-06 | D094-c8p | dot4==dp4a confirmed (same int semantics); N=1 vec-path bug is separate (4e-1, big-K); mmq N=2 residual 1.5e-2 | dotPacked4x8EXT is the VK integer-dot-product intrinsic = CUDA dp4a, identical int32 semantics; mul_q8_1 (vecq dequant) computes in f32 - not the N=1 bug; the N=1 q8_0 K=10240 error 4.057e-1 lives deeper in mul_mat_vecq path (large-K handling: split/acc/staging in vec dispatch), N=2 MMQ residual 1.5e-2 is the last open item (K-order or environment-dependent rounding); both are below the eh_proj feed to the NextN head and explain the acceptance gap | NEXT: (1) audit mul_mat_vecq.comp / vec dispatch for large-K q8_0 (fix 4e-1); (2) for MMQ 1.5e-2: try forcing BK=128 alignment or accept as residual and run MTP acceptance test with current fixes to measure improvement; (3) MTP acceptance test (target >= 0.53) | All diagnostics in tree | `dump_vk8/rocm6.*.bin` |
| 2026-08-06 | D094-c8o | 16-elem dequant grouping excluded; last suspect: K-chunk order (BK) in mmq | mul_mmq_funcs.glsl q8_0 split into 2x4-iqs dequant groups (CUDA VDR=4 semantics): harness unchanged (q8n2 1.485e-2, q8n2f16 1.901e-2) -> grouping not the cause; confirmed ROCm MMQ q8_0 runs dp4a (no mmq_mma for MMQ in this fork); both backends dp4a with int32 sums and f32 d*ds dequant - remaining structural difference: K-chunk order (Vulkan BK vs CUDA MMQ_TILE_NE_K=128) determines f32 accumulation order over K -> drift grows with K (512: 3.8e-6, 10240: 1.5e-2) | NEXT: check/align BK (mul_mmq pipeline BK param vs 128) or emulate CUDA k01 order; then N=1 vec-path (4e-1, mul_mat_vecq q8_0) separate bug; then MTP acceptance test | All diagnostics in tree: GGML_VK_MM_DISABLE_SPLIT_K, quantize_q8_1 d_inv+round, 16-group dequant (keep: closer to CUDA semantics) | `dump_vk8/rocm6.*.bin` |
| 2026-08-06 | D094-c8n | split_k excluded; mismatch isolated to mul_mat q8_0 numerics (K-dependent, both f32-b and f16-b paths) | GGML_VK_MM_DISABLE_SPLIT_K=1 harness: identical results (q8n2 1.485e-2, q8n2f16 1.901e-2) -> split_k reduction is not the cause; excluded so far: q8_1 x-quant (b=f16 test), d_inv, rounding, split_k; error scales with K (512: 3.8e-6, 10240: 1.5e-2) and appears in BOTH mmq (f32-b) and dequant (f16-b) paths -> it is inside q8_0 A dequant/accumulation of the Vulkan mul_mat shaders (mul_mmq_funcs.glsl / dequant_mul_mat_mat.comp) vs CUDA (mmq.cuh / dequant.cuh); suspect: f16 intermediates in Vulkan dequant vs f32 in CUDA, or different block-level f32 sum order with f16 d/ds | NEXT SESSION: side-by-side audit of q8_0 dequant math: mul_mmq_funcs.glsl vs mmq.cuh vec_dot_q8_0_q8_1 (dp4a vs mfma path selection on RDNA4 - check which CUDA path actually runs: mmq vs mmq_mfma), and dequant_mul_mat_mat.comp vs dequant.cuh; align numerics; re-run harness to byte-match; then N=1 vec-path bug (4e-1) and MTP acceptance test | Harness + all fixes in tree; GGML_VK_MM_DISABLE_SPLIT_K toggle kept for diagnostics | `dump_vk7/rocm6.*.bin` |
| 2026-08-06 | D094-c8m | q8_1 x-quantization EXCLUDED: mismatch is in q8_0 dequant/numerics of the Vulkan mul_mat path | Harness with b pre-quantized to f16 (no q8_1 quantization of x on either backend): q8n2f16 VK-vs-ROCm maxdiff 1.901e-2 (STILL DIVERGES, slightly larger than f32-b case 1.485e-2) -> the divergence is NOT in quantize_q8_1; it is in how q8_0 A is dequantized/accumulated in Vulkan mul_mat vs CUDA (f16 intermediates in Vulkan shaders vs f32 in CUDA dequant) | Next: compare mul_mat_mat.comp / mul_mmq_funcs.glsl q8_0 dequant (f16 vs f32 intermediate math) against CUDA dequant_mul_mat / mmq.cuh; align to f32; re-run harness; then MTP acceptance test | concat_fast gate + fa-buffer init fixes kept; quantize_q8_1 d_inv/round fixes kept (CUDA semantics, harmless) | `dump_vk6/rocm6.*.bin` |
| 2026-08-06 | D094-c8l | Fixed Vulkan crash (concat_fast pipeline + fa-buffer init); MMQ q8_0 mismatch is NOT in quantize_q8_1 | Crash after reboot: "Requested buffer size exceeds" on EVERY op (even ADD) - two bugs: (1) concat_fast.comp (untracked fork shader) pipelines created unconditionally at init corrupted descriptor/alloc state -> now gated behind GGML_VK_CONCAT_FAST env; (2) prealloc_size_fa_k16/v16 were never initialized in ggml_vk_init (new without {} -> garbage sizes) -> added explicit init. Both verified: clean stash crashes, gated build passes ADD 3/3 | d_inv (127.0/amax vs 1.0/(amax/127)) and roundf-vs-round (half-away vs half-even) fixes in quantize_q8_1.comp did NOT change harness output (q8n2 still 1.485e-2, q8n1 4.057e-1, q8c 3.8e-6) - SPV regeneration confirmed; mismatch is deeper in the MMQ q8_0 path (mul_mmq.comp) or the N=1 vec path | Next: dump intermediate q8_1 x + dm/ds in harness (or compare mul_mmq.comp vs mmq.cuh tile logic); fix N=1 vec-path 4e-1 separately | Harness + fixes in tree: vk_shaders.inc gate, vk_device.inc init, quantize_q8_1.comp d_inv+round (keep: matches CUDA semantics, harmless) | `dump_vk5.*.bin` |
| 2026-08-05 | D094-c8k | ROOT CAUSE FOUND: Vulkan MMQ q8_0 diverges from ROCm on eh_proj shapes (K=10240) | New ggml harness (examples/dump_nextn, same random data, dump outputs): q8n1 (N=1, K=10240): VK-vs-CPU maxdiff 4.2e-1 (PATHOLOGICAL) vs ROCm-vs-CPU 1.5e-2; q8n2 (N=2, K=10240): VK and ROCm both ~1.5e-2 from CPU but differ from each other by 1.5e-2; q8c (K=512): both 7.7e-3 identical - error grows with K | Two distinct issues: (1) N=1 large-K q8_0 mul_mat_vec path on Vulkan is wrong (4e-1); (2) N>=2 MMQ path: VK vs ROCm differ at 1.5e-2 level on K=10240 - prime suspect is the q8_1 quantization of x (rounding/ds precision in mul_mmq.comp vs mmq.cu quantize) - explains draft divergence: eh_proj is the only K=10240 q8_0 op and feeds the NextN head | FIX PLAN (next session): compare q8_1 x-quantization (Vulkan mul_mmq.comp vs CUDA mmq.cuh quantize_q8_1); align rounding/ds; also investigate N=1 vec-path bug; then re-run harness until byte-match, then MTP acceptance test | Harness: examples/dump_nextn (build: cmake --build build-vulkan/build-rocm-full --target llama-dump-nextn; run: <backend> <outfile>, outputs .q8n2/.q8n1/.q8c.bin) | `dump_{vk,rocm,cpu}.*.bin` |
| 2026-08-05 | D094-c8j | Legacy path FOUND: MTP device handoff is HIP-only default (Vulkan host round-trip); acceptance unaffected | Trace LLAMA_MTP_DEVICE_HANDOFF_TRACE: ROCm uses device handoff (18 rows, src=ROCm1 dst=ROCm1 same_device=1), Vulkan 0 rows (h_nextn via host D2H+H2D every MTP step); with LLAMA_MTP_DEVICE_HANDOFF=1 Vulkan enables handoff (19 rows) BUT acceptance stays 0.33019 (35/106) and text stays "- HUMAN Files" - handoff is a performance-only asymmetry, not the acceptance cause | Legacy path to fix for perf: default device_handoff = HIP-only in common/speculative.cpp (LLAMA_MTP_DEVICE_HANDOFF); Vulkan should enable it too (D2D beats D2H+H2D in the MTP loop; lazy alloc fallback works); acceptance gap must be chased with a tensor-dump harness (h_nextn/intermediates) | MTP defaults unchanged; handoff perf test pending | `c8_vk_handoff1_text.txt` |
| 2026-08-05 | D094-c8i | Upstream research: no direct match; next suspects = NextN h-handoff path + PR-25823 rotation family | Live upstream review: no issue/PR matching q8_0 MTP acceptance divergence; closest: PR #25823 (quantized draft KV + Hadamard rotation injection bug, acceptance 0-2%) and #25491/#25494 (Vulkan cm1 repeated q8 dequant, perf-only, byte-identical outputs); upstream MTP uses host h_nextn transfer (PR #22673) while this fork has local HIP device-handoff (LLAMA_MTP_ASYNC_DEVICE_HANDOFF HIP=true/Vulkan=false, LLAMA_MTP_DEVICE_HANDOFF_TRACE available); separate draft cache flags exist upstream (-ctkd/-ctvd); draft cache f16 confirmed in our runs | Next: run both backends with LLAMA_MTP_DEVICE_HANDOFF_TRACE=1 - verify whether device handoff is used on ROCm but not Vulkan (row-views, src/dst backends, same_device); if asymmetric - that is the legacy path to align; else compare h_nextn host buffers between backends | OPEN | - |
| 2026-08-05 | D094-c8h | MUL_MAT harness dead-end: test-backend-ops init fills zeros (ERR=0) - need dedicated backend-vs-backend harness | Added diagnostic MUL_MAT test (q8_0, m=320, n=2, k=10240 = eh_proj shape) + always-print ERR: VK reports ERR=0.000000000 vs CPU (test data initialized to zeros, useless for numerics); test edits reverted, tree clean | Next step: small standalone harness (examples/dump_mul_mat.cpp or tests/): same random q8_0 data, run ggml_mul_mat on Vulkan and ROCm backends, dump outputs, compare directly; also dump MTP-block intermediates (mtp_eh_proj, mtp_Qcur) via the same harness | OPEN - harness is the missing tool; without it the q8_0 MMQ or MTP-block numeric diff cannot be measured | MTP defaults unchanged | - |
| 2026-08-05 | D094-c8g | NextN staging path excluded for MTP ctx; gap remains in NextN graph numerics | LLAMA_MTP_PREALLOC_DEVICE_STAGING/WINDOW/SPARSE_CHUNK (ROCm defaults true/256/4096 vs Vulkan false/0) do NOT change VK output (same text, same acceptance) because the prealloc branch requires ctx_type != LLAMA_CONTEXT_TYPE_MTP and is skipped for the draft context on BOTH backends; NextN graph ops located in src/models/qwen35.cpp (MTP block: concat h+tok_embd -> eh_proj(q8_0) -> attn -> head) and llama-context nextn_tensor_row_view (host-side row views, backend-neutral) | Remaining: numeric comparison of the eh_proj mul_mat (q8_0, K=10240, N=2) and MTP-block intermediates between backends; needs a small tensor-dump harness (ggml graph on both backends) - instrument in next session | MTP defaults unchanged | - |
| 2026-08-05 | D094-c8f | NextN gap: VK first shift depends on n_draft - split_k excluded, MIXED op next | VK n=1 first token "- A.(Unreal/Engine", VK n=2 first token "- HUMAN Files" (DIFFERENT first tokens between n settings); ROCm n=1 == ROCm n=2 ("launch-level Vulkan prompt recovery") -> on Vulkan the FIRST NextN shift output changes with n_draft; split_k disabled test: acceptance 0.266 (WORSE than 0.330 with split_k) -> split_k reduce path is not the culprit; mask indexing in cm1 is row-major [N][KV] and correct; rope uses pos[i2] identically in Vulkan rope_funcs.glsl and CUDA rope.cu; MMQ q8_0 paths identical | Remaining candidate: the NextN MIXED operation (mixes adjacent hidden states i and i-1) - the only graph op that can couple batch rows; if its Vulkan implementation indexes shifts differently than CUDA, row 1 changes with n_draft; check next: mixed op shader vs cuda kernel, then acceptance test | MTP defaults unchanged | `c8_vk_n2_nosplit_text.txt` |
| 2026-08-05 | D094-c8d | MTP n-draft scaling isolates shifted-position handling | Same fixed prompt, seed 42, q8 KV: with n-draft=1 acceptance is IDENTICAL on both backends (0.67568 = 25/37 exactly) but generated texts still differ from token 1 (draft head outputs differ, quality same); with n-draft=2 VK drops to 0.330 vs ROCm 0.533 -> the gap scales with number of shifts | Implication: single-shift NextN is numerically equivalent in quality; divergence grows with 2nd+ shifted positions (repeated rope, diagonal mask rows for N>=2, draft KV readback with new positions); prefill/N=1 decode remain byte-identical (c8b); local MMQ/rope shaders are stock upstream (no fork deltas) | OPEN - top suspects for next session: (1) mask rows for N>=2 in cm1 vs wmma, (2) repeated rope on shifted positions (Vulkan rope.comp vs CUDA rope.cu), (3) draft KV indexing with shifted positions; instrument: run n-draft=1 vs 2 with masked/rope variants, or dump NextN graph tensors | MTP defaults unchanged | `c8_{vk,rocm}_n1_text.txt` |
| 2026-08-05 | D094-c8c | MTP full matrix on fixed prompt - gap is in the NextN draft head, not in KV or FA | Same 15k-token prompt, seed 42, MTP n=2, both backends x both KV types: VK q8 acc 0.330, VK f16 acc 0.448, ROCm q8 acc 0.533, ROCm f16 acc 0.595; generated texts: VK q8 unique ("HUMAN Files"), VK f16 "prompt supremacy", ROCm q8==ROCm f16 "prompt recovery" (identical opening) | Conclusions: (1) prefill + N=1 decode numerics are byte-identical (perplexity, 9.7M uint16, 0 diff) so FA/preconvert/q8-KV are NOT the cause; (2) even with f16 KV the texts differ -> the divergence lives in the NextN draft head path itself; (3) on ROCm, q8 vs f16 texts are identical and acceptance close (0.53 vs 0.60) - the q8 preconvert does not shift NextN there; on Vulkan, q8 drops acceptance by 0.12 vs f16; (4) only NextN-specific graph elements vs the normal path: eh_proj (q8_0 mul_mat), shifted positions/rope, shared head | OPEN - top candidate: eh_proj q8_0 mul_mat route on Vulkan vs ROCm (mul_mmq vs dequant path selection, or fp16 handling in the chosen shader for this shape K=5120,N=~256); next: log/verify which mul_mat path each backend picks for eh_proj, then compare outputs numerically | MTP defaults unchanged; q8+preconvert remains best for spec=none | `c8_{vk,rocm}_{q8,f16}_text.txt`, `c8_prompt.txt` |
| 2026-08-05 | D094-c8b | MTP acceptance gap - clean A/B isolates NextN path | Fixed-prompt A/B (same 15k-token prompt, seed 42, MTP n=2, q8 KV): Vulkan acc 0.330 vs ROCm acc 0.533; generated texts diverge from token 1; BUT llama-perplexity logits (N=1 decode) are BYTE-IDENTICAL between backends (0 diffs in 9.7M uint16 values, first 64 tokens); ROCm refs 0.755-0.880 were measured on DIFFERENT repo snapshots (prompts) so were not comparable | The divergence is isolated to the NextN/draft path (N=256 shifted positions), NOT prefill/decode numerics (identical); NextN head weights are q8_0 (eh_proj) + f32 norms; candidates: (a) cm1 softmax/m-staging vs ROCm chunked-wmma partial summation order, (b) f16 intermediates in cm1 shader for N=256, (c) rope/position handling in NextN graph | OPEN - next step: dump+compare NextN intermediate tensors on both backends (needs trace tooling) or audit cm1 shader f16 paths for the N=256 shape | MTP defaults unchanged (f16 KV); q8+preconvert best for spec=none | `c8_vk_mtp_text.txt`, `c8_rocm_mtp_text.txt`, `c8_prompt.txt` (15k toks), `d094-c8-rocm-mtp-q8-49k.csv` |
| 2026-08-05 | D094-c8 | Vulkan MTP q8 acceptance gap vs ROCm - OPEN | User report + data confirm: ROCm q8-MTP has no penalty (acceptance 0.755-0.880), Vulkan q8-MTP acceptance only 0.397; draft KV cache is f16 in BOTH backends; rot (Hadamard) is backend-independent (graph mul_mat_aux); f32acc, rot-off, preconvert toggles all measured | Same lane matrix: Vulkan mtp q8 acc 0.397 vs ROCm autotune 0804 (49k, n=2, q8) acc 0.880; ROCm acceptance degrades with KV length (12k: 0.755 -> 30k: 0.484 in e357/e283) but still ~2x above Vulkan at equal 49k conditions; hybrid K=q8/V=f16 unsupported by Vulkan cm1 (mixed-type pipelines don't exist; ROCm wmma supports them natively); FA routes on Vulkan are all f16+preconvert with f32acc, so FA numeric path itself matches ROCm | OPEN: candidates - (1) NextN mask/positions handling in Vulkan graph, (2) V staged as f16 (11-bit) vs ROCm q8-direct f32 dequant in-kernel for N<256, (3) numeric precision in Vulkan fp16 ops elsewhere in decode graph; next step: direct logits comparison ROCm vs Vulkan on identical prompt+KV, or mixed-type cm1 pipelines | MTP default stays f16 KV until root cause found; q8+preconvert remains best for spec=none | `d094-c7-49k-*`, `d094-c6-guirepro-*`, ROCm refs `e357`, `e283`, `gui-autotune-...-20260804-075107` |
| 2026-08-05 | D094-c7 | Vulkan MTP on q8_0 KV: why draft decoding stalls | GUI autotune (ctx=49k, spec=draft-mtp n=2) picks f16 KV over q8_0+preconvert (5.41 vs 4.57 agg tps); repro'd both lanes + spec=none + rot-k control | mtp q8: 1296 pps / 29.4 dps / acc **0.397**; mtp f16: 1500 pps / 39.7 dps / acc 0.735; none q8: 1412 pps / 26.4 dps; none f16: 1655 pps / 26.0 dps; rot-off q8-mtp: acc 0.342 | MTP speedup: q8 +11% decode vs f16 +53% - acceptance is capped by q8 KV precision (8-bit noise in target logits), not by the FA path; `attn_rot_k` (local Hadamard rotation) already helps +16% (0.342->0.397) but cannot close the gap; preconvert does not apply to decode (N==1) | RECOMMENDED DEFAULT: spec=none -> q8_0+preconvert (fastest lane, half KV memory); spec=mtp -> f16 KV (GUI autotune already picks this correctly) | Remaining MTP-q8 options (future work): q6_k K-cache for higher 8-bit precision, or accept f16 KV for MTP profiles | `d094-c7-49k-{mtp-q8,mtp-f16,none-q8,none-f16,mtp-q8-norot}.csv`, `d094-c6-guirepro-{q8,f16}.csv` |
| 2026-08-05 | D094-c6 | Vulkan FA q8_0 pre-dequant staging (ROCm-style): convert q8_0 K/V -> f16 in a separate pass outside the FA kernel, coopmat1 runs the pure-f16 path | Ported ggml-cuda's f16_extra_data approach: `dequant_q8_0` (already f16-out) dispatched into preallocated K16/V16 buffers in `ggml_vk_flash_attn`; effective types drive pipeline selection (`pipeline_flash_attn_f32_f16[k_type_eff]`, FaTypeK=F16); decode (N==1) keeps q8_0 for smaller KV reads; toggle `GGML_VK_FA_NO_PRECONVERT`; prealloc buffers with need_sync | 131k clean sequential A/B: control `54.1s` vs preconvert `47.8s` = **-11.7%**; f16 lane same session `52.5s` -> q8+preconvert is now the fastest lane while keeping q8 memory (2176 vs 4352 MiB) and q8 decode; 3/3 FA backends pass, 0 FAIL | ADOPTED: closes the D094 q8_0 gap; remaining ~0s vs f16 (even faster due to q8 decode); memory unchanged vs plain q8 (temp f16 buffers are transient, ~66 MiB on 131k) | f16-KV lane superseded as speed option; q8_0 is now the recommended KV config for both speed and memory | `d094-131k-c6b-{ctl,preconv,f16}.csv`, `d094-131k-c6-{preconv-r3,ctl-r1,f16kv-r1}.csv` |
| 2026-08-04 | D094-c5 | Vulkan Q4_K_M int8-coopmat FA (QK^T in int8, no K dequant) | Full int8 path implemented in `flash_attn_cm1.comp` under `COOPMAT_INT8`: K staged as raw int8 (no dequantize4), Q quantized to int8 (global row amax - `subgroupClusteredMax` returns 0 on RDNA4, worked around with `subgroupMax` accumulation), s8 x s8 -> s32 coopmat, S dequant with row scales. Accuracy: 338/338 q8_0 FA backend tests pass (ERR < 0.0005) | 131k clean-lane A/B: control `53.9s`/`56.5s` vs int8 `65.1/67.2/70.4s` = **~22-25% slower**; 12k: `8.49s` vs `7.86s` | REJECTED: int32 accumulator (16x16 = 64 VGPR/lane vs 32 f16) likely drops occupancy 2->1 wg/CU, outweighing the removed K-dequant (~32% FA); also int8 WMMA is not faster than f16 on RDNA4. All int8 changes reverted; post-revert control `56.5s` | f16-KV lane remains the only FA speedup (40.6s, +14%); q8_0 KV has no faster FA path on RDNA4 (scalar-MMQ D094-c4 and int8-coopmat both rejected) | `build_logs/agent-workload/d094-131k-{int8-r1..r3,ctl-r2,postint8-revert-r1}.csv`, `d094-12k-{int8,int8-on}-r1.csv` |
| 2026-08-04 | D094-c4 | Vulkan Q4_K_M FA structure: real cost split found (131k) | 131k skip-diag on coopmat1: empty j-loop `32.4s` (-36% wall); skip dequant `44.4s` (-12.7%); skip muladd `46.2s` (-9%); skip coopMatLoad `49.6s` (-2.4%) vs `50.8s` control. FA on 12k is host/dispatch-bound (empty-j only -8%; all 12k A/B from cycles 2-3 were masked by this) | dequant-staging = ~32% of FA, muladds = ~23%, coopMatLoad = ~6%, rest (mask/softmax/barriers) = ~39% on 131k | **f16 KV cache (no dequant staging at all): 131k `41.67/39.96/40.07s` runs=3 (avg `40.57s` ~1416 tok/s) vs q8_0 `50.8s` 1241 tok/s = +14% wall, beats 1321.7 goal** | f16 KV is a separate lane (more VRAM: ~945MB vs 500MB @131k); scalar/MMQ FA path confirmed slower on 131k (66.6s w/ staging+Br16) - coopmat1 stays | `build_logs/agent-workload/d094-131k-f16kv-r{1,3}.csv`, `d094-131k-cm1-{skipmul,skiploads,skipdeq,emptyj}-diag-r1.csv`, `d094-131k-fa-scalar-*-r1.csv` |
