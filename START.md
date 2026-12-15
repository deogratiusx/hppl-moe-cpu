# Первый коммит в проекте MedGemma 2

Работаем втроём в [общем репозитории](https://github.com/deogratiusx/hppl-moe-cpu). **Форк не нужен.** У каждого своя ветка. Отправьте Ивану в общий чат свой логин GitHub или ссылку на профиль и примите приглашение в репозиторий. Скачать код можно сразу. Для `git push` понадобится принятый доступ.

| Кто | Ветка | Задание | Что коммитить |
|---|---|---|---|
| Надя · A | [`study/cache`](https://github.com/deogratiusx/hppl-moe-cpu/tree/study/cache) | [Кэширование](tasks/A.md) | `a_cache.py`, `test_a.py`, `results/A/` |
| Савва · B | [`study/group`](https://github.com/deogratiusx/hppl-moe-cpu/tree/study/group) | [Группировка](tasks/B.md) | `b_group.py`, `test_b.py`, `results/B/` |
| Иван · C | [`study/threads`](https://github.com/deogratiusx/hppl-moe-cpu/tree/study/threads) | [Потоки CPU](tasks/C.md) | `c_parallel.py`, `test_c.py`, `results/C/` |

## 1. Скачайте проект и переключитесь на свою ветку

Откройте терминал в папке для проектов. Если репозиторий уже скачан, откройте его папку и выполните только `git fetch origin` вместо двух команд ниже.

```bash
git clone https://github.com/deogratiusx/hppl-moe-cpu.git
cd hppl-moe-cpu
```

Выполните **только свою** команду. Все три ветки уже созданы.

| Надя | Савва | Иван |
|---|---|---|
| `git switch study/cache` | `git switch study/group` | `git switch study/threads` |

```bash
git branch --show-current
git pull --ff-only
```

Первая команда должна показать вашу ветку. Вторая подтягивает её последние изменения. Перед следующим сеансом работы снова проверьте ветку и выполните `git pull --ff-only`, когда все свои изменения уже сохранены в коммитах.

## 2. Проверьте запуск без скачивания весов

В macOS или Linux с Python 3.11–3.13 выполните команды ниже.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python bench.py --mode tiny --repeat 2 --out runs/smoke
```

В Windows PowerShell используйте `py -m venv .venv`, затем `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` и `.\.venv\Scripts\python.exe bench.py --mode tiny --repeat 2 --out runs/smoke`.

Появился файл `runs/smoke/DONE` — проверка прошла. Для повторного запуска укажите новое имя папки, например `runs/smoke2`. Для старта не нужны GPU, доступ к MedGemma или токен Hugging Face.

Откройте задание из таблицы. Если работаете с агентом, откройте в нём папку репозитория и передайте ему сообщение.

> Прочитай AGENTS.md и PROTOCOL.md. Определи мою роль по текущей ветке, открой её задание и помоги выполнить его по шагам. Начни с проверки tiny. Объясняй алгоритм, тесты и замеры так, чтобы я мог самостоятельно защитить работу. Работай только в моей ветке.

## 3. Сохраните изменения и отправьте на GitHub

`git status` показывает изменённые файлы. Через `git add` выберите только готовые файлы своей роли. Для первого коммита с реализацией используйте одну строку из таблицы.

| Надя | Савва | Иван |
|---|---|---|
| `git add a_cache.py` | `git add b_group.py` | `git add c_parallel.py` |

```bash
git status
git diff --cached
git commit -m "Add first implementation"
git push -u origin HEAD
```

`git commit` сохраняет выбранные изменения локально, `git push` публикует их в текущей ветке. Перед отправкой проверьте, что `git status` показывает вашу ветку. Из просмотра длинного diff можно выйти клавишей `q`. Не публикуйте токены, веса, `.venv/` или `cache/`.

Для следующих изменений повторяйте `git add` с именами нужных файлов, `git commit -m "Описание изменений"` и `git push`. Например, когда у Нади будут готовы тесты и отчёт, их можно добавить командой `git add test_a.py results/A/`.

## 4. Передайте результат на проверку

На GitHub откройте [Pull requests](https://github.com/deogratiusx/hppl-moe-cpu/pulls) → **New pull request**. Выберите `base: main` и `compare: ваша ветка`. Нажмите **Create pull request**, добавьте команды запуска, выводы и прогноз для MedGemma 2. Скиньте ссылку в чат. Новые коммиты в этой ветке попадут в тот же PR.

Иван объединит три работы и запустит [финальный эксперимент](PROTOCOL.md) на одном CPU. В `main` напрямую не отправляем. Если `push` вернул `403`, проверьте, что приняли приглашение именно тем аккаунтом, который используется в Git. При ошибке `non-fast-forward` не используйте `--force`, отправьте текст ошибки в чат.
