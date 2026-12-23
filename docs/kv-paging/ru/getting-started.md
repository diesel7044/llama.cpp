<div align="right">

[English](../getting-started.md) | **Русский**

</div>

# Начало работы

## 1. Сборка

Можно использовать любой бэкенд, который поддерживает llama.cpp. Функции разрабатывались и измерялись с Vulkan:

```bash
git clone https://github.com/diesel7044/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build -j --target llama-server llama-mtmd-cli
```

Для CUDA используйте `-DGGML_CUDA=ON`, для Metal на macOS ничего дополнительного не нужно, для CPU только не указывайте флаги бэкенда. Полные инструкции по сборке llama.cpp находятся в [docs/build.md](../../build.md).

## 2. Запуск llama-server с временным модулем зрения

Три переменные окружения включают эти функции:

```bash
export LLAMA_KV_PAGING=1                 # one KV buffer per layer: small blocks that can be released one by one
export MTMD_TRANSIENT_VISION=1           # do not keep the projector in memory
export LLAMA_KV_SPILL_DIR=/var/tmp/kv    # local disk for spilled KV blocks (optional, see below)
mkdir -p "$LLAMA_KV_SPILL_DIR"

./build/bin/llama-server \
    -m  model.gguf \
    --mmproj mmproj.gguf \
    -ngl 999 -fa on \
    -ctk q4_0 -ctv q4_0 \
    -np 1 -c 204800 \
    --host 127.0.0.1 --port 8080
```

При запуске лог показывает, что проектор не находится в памяти:

```
mtmd_helper_transient_init: transient vision: projector 711.94 MiB + margin 512.00 MiB on Vulkan0, spill dir: /var/tmp/kv
srv    load_model: transient vision: no resident projector, 'mmproj.gguf' is loaded only to encode (1223.94 MiB with margin)
```

Без `LLAMA_KV_SPILL_DIR` можно освободить только неиспользуемую часть KV-кэша. Этого достаточно, пока контекст не заполнен; при почти полном контексте загрузка проектора завершается ошибкой, и запрос получает ошибку (сессия и сервер остаются рабочими). Разместите каталог выгрузки на быстром локальном диске (NVMe). Файл выгрузки удаляется из каталога сразу после открытия, поэтому он никогда не остаётся на диске - даже после сбоя.

## 3. Отправка изображений

Для клиентов ничего не меняется. Используйте совместимый с OpenAI эндпоинт как обычно:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is written on this screen?"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 -w0 screen.png)"'"}}
  ]}]
}'
```

Все изображения одного запроса кодируются при одной загрузке проектора. Запросы только с текстом никогда не загружают проектор.

## 4. Чтение логов

Для каждого запроса с изображениями сервер выводит одну выгрузку, загрузку проектора и одну загрузку обратно:

```
transient_page_out: need 922.81 MiB: ret 0, resident 1469.34 -> 442.18 MiB, on disk 974.78 MiB, 11 compact, 9 spilled, 2173.1 ms
mtmd_helper_transient_acquire: projector loaded in 3285.4 ms (available before the load 1398.94 MiB, need 1223.94 MiB)
page_in: resident 442.18 -> 1469.34 MiB in 2199.5 ms
```

- `resident A -> B`: память устройства под буферами контекста до и после.
- `compact`: блоки, оставшиеся на устройстве без неиспользуемого хвоста.
- `spilled`: блоки, записанные в файл выгрузки.
- `on disk`: байтов в файле выгрузки.

Следующий запрос затем обрабатывается из кэша: в `timings` значение `cache_n` остаётся близким к длине предыдущего промпта, а `prompt_n` покрывает только новое сообщение.

## 5. Проверьте на своей машине

```bash
# unit tests on tiny random models (a few MB, no downloads)
cmake --build build -j --target test-llama-archs test-memory-paging test-transient-vision
tools/kv-paging/run-tests.sh build Vulkan0 CPU

# end-to-end: long text + two pictures in a three-turn chat with your model
tools/kv-paging/e2e.sh model.gguf mmproj.gguf 65536 60000
```

См. [Тестирование](testing.md), чтобы узнать, что проверяют тесты, и [Конфигурацию](configuration.md) для выбора размера контекста.
