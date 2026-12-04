#include <stdio.h>
#include <string.h>
#include <stdatomic.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "esp_log.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "camera.h"
#include "wifi.h"
#include "tcp_client.h"

static const char *TAG = "MAIN";

#define SLOT_COUNT 2
#define SLOT_CAP   (192 * 1024)   // set from measured max JPEG size + headroom

typedef struct { uint8_t *buf; size_t len; } slot_t;

static slot_t slots[SLOT_COUNT];
static QueueHandle_t free_q;   // indices of empty slots
static QueueHandle_t ready_q;  // indices of filled slots (newest wins)

static atomic_uint cap_ok, cap_fail, cap_oversize;
static atomic_uint drop_stale, drop_new;
static atomic_uint sent_ok, send_fail, sent_bytes, send_us, send_max_us, copy_us;
static atomic_uint max_jpeg_interval, max_jpeg_alltime;

static void atomic_max(atomic_uint *a, unsigned v)
{
    unsigned cur = atomic_load(a);
    while (v > cur && !atomic_compare_exchange_weak(a, &cur, v)) { }
}

static void log_psram(const char *where)
{
    ESP_LOGI(TAG, "PSRAM %s: free %u, largest block %u", where,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
             (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
}

static atomic_uint cap_corrupt;

static bool jpeg_complete(const uint8_t *b, size_t n)
{
    if (n < 4 || b[0] != 0xFF || b[1] != 0xD8) return false;
    while (n > 2 && b[n - 1] == 0x00) n--;      // ignore zero padding
    return b[n - 2] == 0xFF && b[n - 1] == 0xD9;
}

static void capture_task(void *arg)
{
    while (1) {
        camera_fb_t *fb = camera_capture();
        if (!fb) {
            atomic_fetch_add(&cap_fail, 1);
            vTaskDelay(1);
            continue;
        }
        atomic_fetch_add(&cap_ok, 1);
        atomic_max(&max_jpeg_interval, (unsigned)fb->len);
        atomic_max(&max_jpeg_alltime, (unsigned)fb->len);

        if (!jpeg_complete(fb->buf, fb->len)) {
            atomic_fetch_add(&cap_corrupt, 1);
            camera_return_frame(fb);
            continue;
        }
        
        if (fb->len > SLOT_CAP) {
            atomic_fetch_add(&cap_oversize, 1);
            camera_return_frame(fb);
            continue;
        }

        int idx;
        bool got = (xQueueReceive(free_q, &idx, 0) == pdTRUE);
        if (!got && xQueueReceive(ready_q, &idx, 0) == pdTRUE) {
            atomic_fetch_add(&drop_stale, 1);       // evict stale frame, reuse its slot
            got = true;
        }
        if (!got) got = (xQueueReceive(free_q, &idx, 0) == pdTRUE); // sender freed one meanwhile
        if (!got) {
            atomic_fetch_add(&drop_new, 1);          // defensive: should be rare
            camera_return_frame(fb);
            continue;
        }

        int64_t c0 = esp_timer_get_time();
        memcpy(slots[idx].buf, fb->buf, fb->len);
        slots[idx].len = fb->len;
        atomic_fetch_add(&copy_us, (unsigned)(esp_timer_get_time() - c0));
        camera_return_frame(fb);                     // camera buffer held only for the copy

        xQueueSend(ready_q, &idx, 0);                // capacity == SLOT_COUNT, can't be full
    }
}

static void send_task(void *arg)
{
    int sock = -1;
    while (1) {
        if (sock < 0) {
            sock = tcp_client_connect();             // may block; stats task keeps reporting
            if (sock < 0) { vTaskDelay(pdMS_TO_TICKS(1000)); continue; }
        }

        int idx;
        if (xQueueReceive(ready_q, &idx, pdMS_TO_TICKS(1000)) != pdTRUE) continue;

        size_t len = slots[idx].len;
        int64_t s = esp_timer_get_time();
        esp_err_t err = tcp_client_send_frame(sock, slots[idx].buf, len);
        unsigned dt = (unsigned)(esp_timer_get_time() - s);
        xQueueSend(free_q, &idx, 0);

        if (err != ESP_OK) {
            atomic_fetch_add(&send_fail, 1);
            tcp_client_close(sock);
            sock = -1;
            vTaskDelay(pdMS_TO_TICKS(500));
            continue;
        }
        atomic_fetch_add(&sent_ok, 1);
        atomic_fetch_add(&sent_bytes, (unsigned)len);
        atomic_fetch_add(&send_us, dt);
        atomic_max(&send_max_us, dt);
    }
}

static void stats_task(void *arg)
{
    int64_t t0 = esp_timer_get_time();
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(5000));
        int64_t now = esp_timer_get_time();
        float secs = (now - t0) / 1e6f;
        t0 = now;

        unsigned ok = atomic_exchange(&cap_ok, 0),  cf = atomic_exchange(&cap_fail, 0);
        unsigned os = atomic_exchange(&cap_oversize, 0);
        unsigned corrupt = atomic_exchange(&cap_corrupt, 0);
        unsigned mi = atomic_exchange(&max_jpeg_interval, 0);
        unsigned ma = atomic_load(&max_jpeg_alltime);
        unsigned ds = atomic_exchange(&drop_stale, 0), dn = atomic_exchange(&drop_new, 0);
        unsigned so = atomic_exchange(&sent_ok, 0),  sf = atomic_exchange(&send_fail, 0);
        unsigned sb = atomic_exchange(&sent_bytes, 0), su = atomic_exchange(&send_us, 0);
        unsigned sm = atomic_exchange(&send_max_us, 0), cu = atomic_exchange(&copy_us, 0);
        tcp_stats_t ts;
        tcp_client_take_stats(&ts);

        ESP_LOGI(TAG,
            "cap %.1f fps (fail %u, invalid JPEG drops %u, oversize %u) | "
            "sent %.1f fps (send fail %u) | "
            "avg %u KB | send avg %u ms max %u ms | copy avg %u us | %.2f Mbit/s | "
            "max JPEG interval %u KB | all-time %u KB of %u KB slot (%.0f%%) | "
            "drop stale %u new %u",
            ok / secs, cf, corrupt, os, so / secs, sf,
            so ? sb / so / 1024 : 0, so ? su / so / 1000 : 0, sm / 1000,
            ok ? cu / ok : 0, sb * 8 / secs / 1e6f,
            mi / 1024, ma / 1024, (unsigned)(SLOT_CAP / 1024),
            100.0f * ma / SLOT_CAP, ds, dn);

        ESP_LOGI(TAG,
            "tcp waits %u (%u ms of %.1f s), timeouts %u, late %u, "
            "connect %u tries / %u fails",
            ts.waits, ts.wait_ms, secs, ts.timeouts, ts.late_frames,
            ts.connect_attempts, ts.connect_fails);
    }
}

void app_main(void)
{
    if (heap_caps_get_total_size(MALLOC_CAP_SPIRAM) == 0) {
        ESP_LOGE(TAG, "PSRAM unavailable");
        return;
    }
    if (wifi_init() != ESP_OK)   { ESP_LOGE(TAG, "Wi-Fi init failed");   return; }
    if (camera_init() != ESP_OK) { ESP_LOGE(TAG, "Camera init failed"); return; }
    log_psram("after camera init");

    free_q  = xQueueCreate(SLOT_COUNT, sizeof(int));
    ready_q = xQueueCreate(SLOT_COUNT, sizeof(int));
    if (!free_q || !ready_q) { ESP_LOGE(TAG, "Queue creation failed"); return; }

    for (int i = 0; i < SLOT_COUNT; i++) {
        slots[i].buf = heap_caps_malloc(SLOT_CAP, MALLOC_CAP_SPIRAM);
        if (!slots[i].buf) { ESP_LOGE(TAG, "Slot %d alloc failed", i); return; }
        xQueueSend(free_q, &i, 0);
    }
    log_psram("after slot allocation");

    if (xTaskCreate(send_task,    "send",    6144, NULL, 5, NULL) != pdPASS ||
        xTaskCreate(capture_task, "capture", 4096, NULL, 5, NULL) != pdPASS ||
        xTaskCreate(stats_task,   "stats",   3072, NULL, 3, NULL) != pdPASS) {
        ESP_LOGE(TAG, "Task creation failed");
        return;
    }
}