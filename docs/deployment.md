# Развёртывание BlindSpot на ВМ Yandex Compute Cloud

## Подготовка владельцем облака

Для Linux x86-64 с systemd нужны Docker Engine 28+ (именованные тома с `volume-subpath`), Compose 2.24.4+ с `up --wait` и `!reset`, nginx, OpenSSL, Python 3.13 с venv и доверенные корневые сертификаты. В примере используются каталоги Debian/Ubuntu. Ориентир ТЗ для проверки нагрузки — 8 vCPU, 16 ГиБ RAM и 100 ГБ свободного места на SSD. Фактические ресурсы и свободное место проверьте на своей ВМ. [Публикация портов Docker](https://docs.docker.com/engine/network/port-publishing/) · [Именованные тома](https://docs.docker.com/engine/storage/volumes/)

1. Смонтируйте постоянный диск с данными в `/srv/blindspot` и запишите его UUID в `/etc/fstab`. Проверьте `findmnt --mountpoint /srv/blindspot`. Создайте `/srv/blindspot/studies` с владельцем `10001:10001`, режимом `0700`. Служба проверяет точку монтирования при старте. Держите резервную копию отдельно от диска.
2. Привяжите к ВМ сервисный аккаунт с ролью `ai.languageModels.user` в используемом каталоге Yandex Cloud. Включите доступ к токену аккаунта в параметрах метаданных ВМ через совместимый с Google Compute Engine API. Разрешите DNS и исходящий HTTPS к `ai.api.cloud.yandex.net` с хоста диспетчера. Убедитесь, что часы синхронизированы. Короткоживущий IAM-токен получает процесс диспетчера. [Привязка сервисного аккаунта](https://yandex.cloud/ru/docs/compute/operations/vm-connect/auth-inside-vm) · [API генерации](https://aistudio.yandex.ru/ru/docs/ai-studio/text-generation/api-ref/TextGeneration/completion)
3. Настройте DNS домена на адрес ВМ и сертификат с полной цепочкой и закрытым ключом для него в `/etc/blindspot/tls/{fullchain,privkey}.pem`. Назначьте владельцу сертификата продление с `nginx -t && systemctl reload nginx`. Ограничьте чтение ключа пользователем root.
4. В группе безопасности ВМ откройте TCP 443 для пользователей и SSH только с административных адресов. В облачной конфигурации у контроллера нет сети и опубликованных TCP-портов. nginx на хосте обращается к FastAPI через Unix-сокет в /run/blindspot-api. Закройте внешний доступ к Docker API. Во время сборки машине нужен доступ к реестрам образов и Python-пакетов либо локальное зеркало.

## Установка

Поместите отправленный коммит в `/opt/blindspot`. Каталог и скрипты должны принадлежать администратору. Доступ к Docker-сокету равносилен административному доступу. Следующие команды выполняет администратор ВМ.

```sh
cd /opt/blindspot
python3.13 -m venv .venv
.venv/bin/pip install --require-hashes --only-binary=:all: -r requirements.lock
install -d -m 0750 -o root -g 10001 /etc/blindspot/accounts
install -d -m 0700 -o 10001 -g 10001 /srv/blindspot/studies
docker compose -p blindspot-vm -f compose.yaml -f deploy/compose.vm.yaml build controller
```

Для облачного поиска создайте по одному JSON-профилю на модель в `/etc/blindspot/yandex.d/`. Каталог доступен контроллеру только для чтения. Диспетчер повторно проверяет модель, тариф и лимиты перед обращением в AI Studio. Данные авторизации в профили не записываются. При работе без облачного поиска достаточно создать пустой каталог.

Пример для Qwen 3.6 35B через [Chat Completions](https://aistudio.yandex.ru/ru/docs/ai-studio/api/Chat-Completions/createChatCompletion). Задайте `FOLDER_ID`, ставки `INPUT_RATE` и `OUTPUT_RATE` за 1000 токенов в рублях, предел расходов `BUDGET_RUB` на исследование. Проверьте [размер контекста и тарифы](../examples/README.md#добавление-qwen-36-35b).

```sh
install -d -m 0755 /etc/blindspot/yandex.d
.venv/bin/python scripts/configure_model.py --api chat \
  --model-uri "gpt://${FOLDER_ID}/qwen3.6-35b-a3b" \
  --context-tokens 262144 --max-tokens 8192 \
  --input-rub-per-1k "${INPUT_RATE}" --output-rub-per-1k "${OUTPUT_RATE}" \
  --money-limit "${BUDGET_RUB}" --max-calls 50 --retries 0 \
  --output /etc/blindspot/yandex.d/qwen.json
```

Для другой модели укажите её параметры и отдельное имя файла. Новые профили видны при следующем открытии формы «Новое исследование». Чтобы сохранить возможность запуска прежних исследований, оставьте прежние профили с точными тарифами и версиями. Диспетчер также поддерживает одиночный файл `/etc/blindspot/yandex.json` для ранее подготовленных C1. Если меняете путь `BLINDSPOT_MODEL_CONFIG`, синхронно измените источник тома `/run/blindspot/models` в Compose на соседний каталог с расширением `.d`.

Новый предел ответа действует при выборе профиля и при повторе с обновлёнными настройками. Чтобы по просьбе владельца увеличить его для конкретного незавершённого поиска, в корне операторского профиля задайте `"output_limits": {"<UUID исследования>": 8192}`. Число должно совпадать с `language.max_tokens`, остальные параметры модели должны совпадать с исходными. Контроллер учитывает новый предел при резервировании каждого следующего запроса и записывает его в журнал. Исходный регламент, история, число запросов и бюджет остаются прежними.

Для каждого пользователя создайте отдельный логин из ASCII-букв, цифр, дефиса и подчёркивания (первый символ — буква или цифра, до 64 символов). Команды для логина `alice` выпускают случайный пароль. При повторном выполнении предыдущий пароль теряет силу. Передайте пользователю пароль из файла через защищённый канал и сохраните его в менеджере паролей. API получает только SHA-256 высокоэнтропийного пароля и сверяет его при каждом запросе. Для отзыва доступа удалите файл хеша этого пользователя. Повторное использование имени возвращает доступ ко всем исследованиям, созданным под ним.

```sh
umask 077
openssl rand -hex 32 > /root/alice.password
tr -d '\n' < /root/alice.password | sha256sum | cut -d' ' -f1 > /etc/blindspot/accounts/alice
chown root:10001 /etc/blindspot/accounts/alice
chmod 0640 /etc/blindspot/accounts/alice
```

Замените `blindspot.example.org` в копии конфигурации nginx на ваш домен. В unit-файле группа доступа к каталогу Unix-сокета — `www-data`; процесс nginx должен входить в эту группу. Затем запустите службы. Базовый `compose.yaml` используется отдельно только для локальных учебных испытаний. Для облачной установки используйте обе конфигурации с именем проекта `blindspot-vm`, как в systemd.

```sh
install -m 0644 deploy/nginx.conf /etc/nginx/conf.d/blindspot.conf
# Отредактируйте server_name в /etc/nginx/conf.d/blindspot.conf.
nginx -t
install -m 0644 deploy/*.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now docker blindspot.service blindspot-dispatcher.service nginx
systemctl reload nginx
systemctl status blindspot.service blindspot-dispatcher.service
```

## Работа и проверка

Откройте `https://ваш-домен/`, войдите через диалог браузера, загрузите ONNX, данные, паспорт, облачный C1 и C2. Проверка FastAPI привязана к владельцу при создании исследования. При входе без учётных данных сайт и API возвращают 401. Другой пользователь получает пустой список либо свои исследования и 404 для чужого UUID, включая команды, прогнозы и O1–O3. `/healthz` возвращает только статус 204. При переносе существующей базы старые версии без владельца скрыты в облачном режиме. После сверки UUID и принадлежности администратор назначает владельца один раз.

```sh
cd /opt/blindspot
export COMPOSE_FILE=compose.yaml:deploy/compose.vm.yaml
docker compose -p blindspot-vm exec -T controller python -m blindspot.access "${STUDY_UUID}" alice
```

Постоянный диспетчер одновременно обслуживает один базовый расчёт и один поиск по разным исследованиям. Внутри каждой очереди задачи выполняются последовательно. Ожидание не расходует [бюджет времени](inputs.md). После публикации базового расчёта поиск по этому исследованию ждёт завершения записи индекса. Режим `--once` выполняет одно задание и выходит. Обновляйте контроллер и скрипты диспетчера вместе, когда нет активных заданий.

Для проверки изоляции на подготовленной версии выполните команду ниже. Ожидаются интерфейс `lo`, входы F1 только для чтения и значения `false` для видимости F2, БД и Docker-сокета. В рабочий контейнер не монтируются файлы пользователей, настройки диспетчера или домашние каталоги. Контейнер ONNX работает на ВМ без сети. Обращения к AI Studio выполняет хостовый диспетчер.

```sh
.venv/bin/python scripts/search_worker.py "${STUDY_UUID}" --project blindspot-vm
journalctl -u blindspot-dispatcher.service
```

Проверку через реальный домен, выдачу IAM, выбор доступной версии модели, тариф, оплачиваемый раунд, содержимое O2 и повтор O3 выполняет владелец целевой ВМ. Для проверки разграничения войдите во втором профиле браузера под другим логином и откройте скопированные URL деталей и выгрузок. После перезагрузки ВМ проверьте запуск обеих служб, вход в ранее созданное исследование и совпадение хешей материалов во вложенном манифесте O3.

## Резервная копия и восстановление

По завершении активных операций остановите диспетчер и API. Убедитесь, что для этой установки не осталось поисковых контейнеров и вручную запущенных CLI. Снимок в новом каталоге на отдельном диске включает все файлы исследований и основной SQLite с владельцами. `snapshot.py` использует SQLite backup API для каждой базы, проверяет её целостность и сверяет файлы с SHA-256. Файл хешей входа, настройки модели и сертификаты резервирует отдельно администратор.

```sh
systemctl stop blindspot-dispatcher.service blindspot.service
docker ps --filter name=blindspot-search-
python3 deploy/snapshot.py backup /backup/blindspot-2026-12-09
systemctl start blindspot.service blindspot-dispatcher.service
```

Для восстановления на чистой ВМ подготовьте те же версии кода, ПО, учётные записи, конфигурацию и смонтированный диск. Остановите службы, проверьте снимок, восстановите его в новый каталог. Путь `/srv/blindspot/studies` при копировании должен отсутствовать. Если в нём уже есть материалы, перенесите их в отдельный резервный каталог при остановленных службах.

```sh
python3 deploy/snapshot.py verify /backup/blindspot-2026-12-09
cp -a /backup/blindspot-2026-12-09/studies /srv/blindspot/studies
chown -R 10001:10001 /srv/blindspot/studies
chmod 0700 /srv/blindspot/studies
systemctl start blindspot.service blindspot-dispatcher.service
```

Войдите под прежним владельцем, откройте исследование, проверьте O2, сравните вложенный `manifest.json` и измерения в O3 с сохранённым эталоном. При проверке восстановленной копии держите платный поиск выключенным.
