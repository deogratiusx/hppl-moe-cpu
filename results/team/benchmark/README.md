# Источники измерителя для результатов Mac и Ryzen

Начните с [сводки](../README.md) и [проверки кода](../../../VERIFICATION.md). Для пересчёта опубликованных файлов веса не нужны. Из корня репозитория запустите следующие команды с NumPy и Matplotlib.

```bash
python results/team/analyze.py results/team
python results/team/analyze_patterns.py results/team
```

[compare_replay.py](compare_replay.py) содержит точный измеритель, SHA‑256 которого записан в обеих выгрузках. [check_routing_patterns.py](check_routing_patterns.py) проверяет общий и разные префиксы. Эти программы использовались на исходном коммите C `1a39ff9e56375be188eac11900ecf7ba53c51f78`. Для запуска этого архива нужен его чистый checkout. Скопируйте содержимое этой папки в отдельную папку измерителя, извлеките туда `a_cache.py` из `9ad7d67` и `b_group.py` из `db27820`. Снабдите checkout стандартным кэшем слоя 0 MedGemma 2 согласно [инструкции модели](../../../MEDGEMMA.md).

Для пятислойного прогона нужен исходный набор replay. Он состоит из `routes.csv`, `vectors.bin`, `scales.npz`, `fixtures.json`, `PLAN.md` и матриц с манифестами в `banks/<слой>/`. Файлы входных трасс и матриц хранятся отдельно. [Манифест фиксированных входов](trace-hashes.json) позволяет сверить их с использованными. [Для быстрого публичного запуска](../../../README.md) достаточно команды tiny, которая работает на синтетических весах. Доступ к весам требуется для свежего теста MedGemma.

Из корня исходного checkout C на Mac задайте `bench_dir` и `trace_root` абсолютными путями.

```bash
export PYTHONPATH="$bench_dir:$PWD:$PWD/results/C/jit:$PWD/results/C/neon"
python -u "$bench_dir/compare_replay.py" "$trace_root" runs/replay-repeat
python -u "$bench_dir/check_routing_patterns.py" runs/pattern-repeat
```

В Windows PowerShell используйте тот же checkout и тот же порядок каталогов в `PYTHONPATH`, разделённых `;`. [Адаптер питания](run_benchmark.py) вызывает Windows API. В каждом запуске выбирайте новый выходной каталог.
