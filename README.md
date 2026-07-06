# Income — прогноз дохода клиента банка (WMAE)

Воспроизводимый пайплайн. **Вся логика — в `src/income/`**, `Snakefile` только
вызывает функции из `income.pipeline` (single source of truth).

Два документа, которые стоит прочитать первыми:
- **`reports/DESCRIPTION.md`** — связный рассказ: что делали, как устроен
  чемпион и почему каждый механизм работает (основа презентации);
- **`reports/RESULTS.md`** — журнал с цифрами: LB-калибровка, все живые и
  похороненные ветки.

## Быстрый старт (новому участнику)

```bash
uv sync                                # окружение (GPU: XGBoost-CUDA из коробки)
ln -s ../reference/train.csv data/raw/train.csv        # + test.csv,
ln -s ../reference/test.csv  data/raw/test.csv         #   sample_submission.csv,
ln -s ../reference/feature_description.csv data/raw/   #   (read-only исходники)
snakemake -n                           # план
snakemake --cores 8                    # ~15 мин GPU -> submissions/cascade_v4.csv
```

Проверка: собранный `cascade_v4.csv` должен совпасть с закоммиченным
(LB 75,689.50) с точностью до GPU-недетерминизма (доли процента строк).

## Чемпион — cascade_v4 (LB 75,689.50)

```
ŷ = 0.7 · ArenaCascade + 0.3 · labelshift-xgb

ArenaCascade = каскад, движущийся по арена-фичам:
  фичи:   255 (сырые + домен + позиция) + 22 канальных (arena.py: оценки
          5 каналов улик + покрытия + рассогласованность, leak-free inner-OOT)
  gate:   P(доход ≥ 150к | x), XGB, температурная калибровка на last-month
          холдауте + prior-shift Saerens по BBSE (label_shift.py)
  expert: XGB на богатых (+ контекст 100–150к с весом ×0.3)
  base:   XGB на остальных;  микс: p·expert + (1−p)·base
  веса:   label-shift corrected (training_weights) — тест богаче трейна
labelshift-xgb = одиночный XGB на тех же фичах с теми же training_weights
```

Ключевые факты под капотом (подробно в RESULTS.md):
- **Label shift — фундамент задачи**: тест богаче трейна (BBSE: ≥300к
  3.66%→4.63%). Конфиги выбираем ТОЛЬКО по **shifted WMAE**
  (`label_shift.shifted_weights`) — plain CV лидерборд не предсказывает;
  перенос shifted→LB ≈ 0.3.
- ~4% клиентов (≥300к) несут >50% метрики; 55% из них не имеют ни одной
  сильной улики в данных — информационный предел (см. журнал).
- Валидация: строгий OOT forward-chaining по месяцам, парные сравнения.

## Метрика
`WMAE = Σ wᵢ|yᵢ − ŷᵢ| / Σ wᵢ` (меньше — лучше) — `income.metric.wmae`.
Обучение с `sample_weight=w` даёт w-взвешенную условную медиану = оптимум
метрики per-client (доказано и проверено, см. RESULTS.md).

## Данные (важные особенности)
- `sep=';'`, **смешанные десятичные разделители** → читать str, `,`→`.`,
  `to_numeric(errors='coerce')`; `'None'/'nan'/''` → NaN (всё в `io.py`).
- `feature_description.csv` — CP1251. Порядок колонок train/test разный —
  выравнивание по имени.
- `dt`: train Jan–Jun 2024, test Jul–Nov 2024, без пересечения.
- Сабмит: `id;predict`, `sep=';'`, `decimal=','`.
- Семантика неочевидных колонок (см. журнал): `incomeValue` — телеком-оценка
  дохода; `uniV5` — внешний скоринг; `dp_ils_ipk...` — пенсионные баллы
  (кап 10 ⇔ официалка ≥185к/мес); `label_*_share_r1` — гео-доли доходов.

## Структура
```
src/income/
  io.py                загрузчик (все квирки файлов) + parquet-кэш
  metric.py            WMAE + эмпирика веса
  config.py            пути и конфиг
  validation.py        OOT forward-chaining фолды по dt
  features.py          домен-фичи + arm_d (отбор фич чемпиона) + позиция (ЕТК)
  label_shift.py       BBSE; shifted_weights (компас) / training_weights / ratios
  fastlab.py           быстрый цикл: кэш компонентов (fit once, sweep post-hoc),
                       tree_curve, fast_folds — скрин-итерация ≈ 2 мин
  arena.py             канальные виды данных + ArenaFeatures/ArenaCascade (ЧЕМПИОН)
  pipeline.py          стадии Snakemake + конфиг чемпиона (BLEND_A, ARENA_KW, ...)
  models/              base (OOT-харнесс) · xgb · cascade · calibration · moe
configs/default.yaml   пути / особенности данных / схема валидации
Snakefile              submit-путь (быстрый) + validate-путь (5-фолдовые OOF)
reports/RESULTS.md     ЖУРНАЛ: калибровка LB, все ветки живые и мёртвые
experiments/results.csv  лог всех прогонов
submissions/           закоммичены оба скоренных сабмита (v4 чемпион, v2 бэкап)
```

## Скорость итерации (если продолжаете тюнить)
- Скрининг: `fastlab.fast_folds(folds, 2)` + `reg_params=dict(n_estimators=1000,
  max_bin=64)` + `parallel=True` ≈ 2 мин/кандидат; финалисты — на 5 фолдах.
- Post-hoc ручки (температура, prior, веса бленда) — миллисекунды на кэше
  компонентов (`fastlab.block_components_oot` + `mix_wmae`), без рефитов.
- `snakemake validate --cores 8` — честная 5-фолдовая валидация обеих рук.

## Работа в PyCharm
Открыть `JaneStreet/` как проект; interpreter = `.venv/bin/python`;
пакет `income` установлен editable (`uv sync`).
