<div align="right">

[English](../api.md) | **Русский**

</div>

> **Translation needed:** the English version of this page now also covers elastic KV (`LLAMA_KV_ELASTIC`). This Russian page does not include those changes yet; see the [English page](../api.md).

# C API

Два уровня: пейджер в `libllama` (`include/llama.h`) и вспомогательный модуль временного зрения в `libmtmd` (`tools/mtmd/mtmd-helper.h`). Приложениям, которым нужны изображения без резидентного проектора, следует использовать вспомогательный модуль; пейджер можно применять и напрямую, например чтобы на время освободить память для других нужд.

## libllama: выгрузка памяти контекста

```c
struct llama_memory_page_params {
    size_t       bytes_needed;     // device bytes to release; 0: the unused tails only; SIZE_MAX: all that is possible
    const char * spill_dir;        // local directory for spilled blocks; NULL or "": never spill
    bool         spill_all;        // test only: spill every block, even when the tail release is enough
    int32_t      debug_fail_after; // test only: fail after this many block operations; -1: never
};

struct llama_memory_page_stats {
    size_t  bytes_resident_before; // device bytes of the memory buffers before the call
    size_t  bytes_resident_after;  // device bytes of the memory buffers after the call
    size_t  bytes_live;            // bytes with live data in all blocks
    size_t  bytes_spilled;         // bytes on disk after the call
    int32_t n_units;               // blocks
    int32_t n_compact;             // blocks kept on the device without their unused tail
    int32_t n_spilled;             // blocks on disk
    double  t_ms;                  // time of the call
};

struct llama_memory_page_params llama_memory_page_default_params(void);

int32_t llama_memory_page_out(struct llama_context * ctx,
                              const struct llama_memory_page_params * params,
                              struct llama_memory_page_stats * stats);   // stats may be NULL

int32_t llama_memory_page_in (struct llama_context * ctx,
                              struct llama_memory_page_stats * stats);   // stats may be NULL

bool    llama_memory_is_paged(const struct llama_context * ctx);
```

### `llama_memory_page_out`

Освобождает память устройства, занятую контекстом, без потери её содержимого. Порядок описан в разделе [Как это работает](how-it-works.md#порядок-выгрузки).

| Возврат | Значение |
|---|---|
| `0` | Успех. Освобождено не менее `bytes_needed` байтов (или все неиспользуемые хвосты для `0`). |
| `1` | `bytes_needed` не удалось освободить (каталог выгрузки не задан и хвостов недостаточно либо запрошено больше всех активных данных). Ничего не изменено. |
| `-1` | Ошибка. Все изменения этого вызова откачены. |
| `-2` | Ошибка с неполным откатом. Данные в безопасности, память остаётся выгруженной: вызовите `llama_memory_page_in`. |

Повторный вызов в выгруженном состоянии освобождает больше.

### `llama_memory_page_in`

Восстанавливает каждый освобождённый блок. Возвращает `0` при успехе, `-1` при ошибке; блоки, которые не удалось восстановить, остаются выгруженными вместе со своими данными, вызов можно повторить.

### `llama_memory_is_paged`

`true`, пока освобождён хоть один блок. Пока значение `true`, `llama_decode`, `llama_encode` и функции сохранения/загрузки состояния завершаются ошибкой, не изменяя состояние.

### Буферы по слоям

Задайте `LLAMA_KV_PAGING=1` в окружении до создания первого контекста. Тогда каждый слой KV получает собственный буфер, блоки становятся маленькими, а освобождение хвоста не требует две копии всего активного кэша.

### Пример: освобождение памяти для других задач

```c
llama_memory_page_params pp = llama_memory_page_default_params();
pp.bytes_needed = 800u*1024*1024;      // 800 MiB
pp.spill_dir    = "/var/tmp/kv";

llama_memory_page_stats st;
if (llama_memory_page_out(ctx, &pp, &st) == 0) {
    printf("resident %zu -> %zu bytes, %zu on disk\n",
           st.bytes_resident_before, st.bytes_resident_after, st.bytes_spilled);

    run_something_that_needs_800_mib();

    if (llama_memory_page_in(ctx, NULL) != 0) {
        // the data is safe; retry later, decoding is refused until it succeeds
    }
}
// llama_decode() continues from the same position: nothing is processed again
```

## libmtmd: временный проектор зрения

```c
struct mtmd_helper_transient_params {
    const char *               mmproj_path;
    struct mtmd_context_params mparams;      // of the full context
    const char *               spill_dir;    // NULL or "": the unused KV tail only
    size_t                     margin_bytes; // kept free on top of the projector estimate (default 512 MiB)

    // optional: the memory a new allocation on dev can use; NULL: mtmd_helper_memory_available(dev)
    size_t (*mem_available)(ggml_backend_dev_t dev, void * user_data);
    void *                     mem_available_user_data;
};

struct mtmd_helper_transient_params mtmd_helper_transient_params_default(void);

mtmd_helper_transient * mtmd_helper_transient_init(const struct llama_model * model,
                                                   struct llama_context * lctx,
                                                   const struct mtmd_helper_transient_params * params);
void          mtmd_helper_transient_free   (mtmd_helper_transient * tv);
mtmd_context *mtmd_helper_transient_acquire(mtmd_helper_transient * tv);
int32_t       mtmd_helper_transient_release(mtmd_helper_transient * tv);
size_t        mtmd_helper_transient_bytes_needed(const mtmd_helper_transient * tv);
size_t        mtmd_helper_memory_available(ggml_backend_dev_t dev);

// a projector context that tokenizes and preprocesses but holds no weights
mtmd_context *mtmd_init_from_file_meta(const char * mmproj_fname, const struct llama_model * text_model,
                                       const struct mtmd_context_params ctx_params);
bool          mtmd_is_meta(const mtmd_context * ctx);
```

| Функция | Что она делает |
|---|---|
| `mtmd_helper_transient_init` | Измеряет параметры проектора, ничего не выделяя. Возвращает `NULL` при ошибке. |
| `mtmd_helper_transient_acquire` | Выгружает память контекста настолько, насколько нужно, и загружает проектор. Возвращает полный контекст, принадлежащий вспомогательному модулю до освобождения, либо `NULL` с восстановленной памятью (даже после полной выгрузки памяти недостаточно либо произошла ошибка загрузки). |
| `mtmd_helper_transient_release` | Освобождает проектор и восстанавливает память. Возвращает `0` либо `-1`, если память не удалось восстановить: она остаётся выгруженной, данные в безопасности, а декодирование завершается ошибкой до тех пор, пока последующее освобождение не пройдёт успешно. |
| `mtmd_helper_transient_free` | Сначала освобождает проектор, если это нужно. |
| `mtmd_helper_transient_bytes_needed` | Оценка для проектора плюс запас. |
| `mtmd_helper_memory_available` | Свободная память, о которой сообщает устройство, а в Linux не более `MemAvailable`. `dev == NULL`: только память хоста. |

Не потокобезопасно: захват, кодирование, копирование эмбеддингов и освобождение должны выполняться в том же потоке, который декодирует с `lctx`, без декодирования, сохранения или загрузки состояния между ними.

### Пример

```c
// tokenize with a metadata-only context: same file, same mparams as the full context
mtmd_context * meta = mtmd_init_from_file_meta(mmproj_path, model, mparams);
mtmd_tokenize(meta, chunks, &text, bitmaps, n_bitmaps);

mtmd_helper_transient_params tp = mtmd_helper_transient_params_default();
tp.mmproj_path = mmproj_path;
tp.mparams     = mparams;
tp.spill_dir   = "/var/tmp/kv";
mtmd_helper_transient * tv = mtmd_helper_transient_init(model, lctx, &tp);

// for each image chunk:
mtmd_context * full = mtmd_helper_transient_acquire(tv);   // the context memory is paged out here
if (full) {
    mtmd_encode_chunk(full, image_chunk);
    copy_embeddings(mtmd_get_output_embd(full));           // to host memory, before the release
}
mtmd_helper_transient_release(tv);                         // projector freed, memory restored

// decode the embeddings into the restored context with the metadata-only context
mtmd_helper_decode_image_chunk(meta, lctx, image_chunk, embeddings, n_past, seq_id, n_batch, &n_past, NULL, NULL);
```

Полный рабочий пример - в `tools/mtmd/mtmd-cli.cpp` и `tools/server/server-context.cpp`.
