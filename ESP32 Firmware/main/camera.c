#include "camera.h"

#include "esp_log.h"
#include "esp_heap_caps.h"

static const char *TAG = "CAMERA";

#define XSTR(x) #x
#define STR(x)  XSTR(x)

// ---- Experiment knobs: change these one at a time ----
#define CAM_FRAME_SIZE   FRAMESIZE_VGA      // QVGA (ok)-> VGA (small stutter in frame rate)-> SVGA (consistent stutter) -> XGA (<10 fps)
#define CAM_JPEG_QUALITY 16                // 0-63, HIGHER = more compression = smaller frames
#define CAM_FB_COUNT     3
#define CAM_XCLK_HZ      20000000
// ------------------------------------------------------

static const camera_config_t camera_config = {
    .pin_pwdn = 32,
    .pin_reset = -1,
    .pin_xclk = 0,
    .pin_sccb_sda = 26,
    .pin_sccb_scl = 27,

    .pin_d7 = 35,
    .pin_d6 = 34,
    .pin_d5 = 39,
    .pin_d4 = 36,
    .pin_d3 = 21,
    .pin_d2 = 19,
    .pin_d1 = 18,
    .pin_d0 = 5,

    .pin_vsync = 25,
    .pin_href = 23,
    .pin_pclk = 22,

    .xclk_freq_hz = CAM_XCLK_HZ,

    .ledc_timer = LEDC_TIMER_0,
    .ledc_channel = LEDC_CHANNEL_0,

    .pixel_format = PIXFORMAT_JPEG,
    .frame_size = CAM_FRAME_SIZE,
    .jpeg_quality = CAM_JPEG_QUALITY,

    .fb_count = CAM_FB_COUNT,
    .fb_location = CAMERA_FB_IN_PSRAM,
    .grab_mode = CAMERA_GRAB_LATEST,
    .jpeg_buffer_size = 192 * 1024
};

static void log_psram(const char *where)
{
    ESP_LOGI(TAG, "PSRAM %s: free %u, largest block %u",
             where,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
             (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
}

esp_err_t camera_init(void)
{
    ESP_LOGI(TAG, "Requested: %s quality=%d fb_count=%d xclk=%d Hz",
             STR(CAM_FRAME_SIZE), CAM_JPEG_QUALITY, CAM_FB_COUNT, CAM_XCLK_HZ);
    log_psram("before camera init");

    esp_err_t err = esp_camera_init(&camera_config);

    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Camera initialization failed: 0x%x", err);
        log_psram("after failed camera init");
        return err;
    }

    log_psram("after camera init");

    sensor_t *sensor = esp_camera_sensor_get();

    if (sensor == NULL) {
        ESP_LOGE(TAG, "Failed to get camera sensor");

        esp_err_t derr = esp_camera_deinit();
        if (derr != ESP_OK) {
            ESP_LOGE(TAG, "Camera deinit also failed: 0x%x", derr);
        }

        return ESP_FAIL;
    }

    ESP_LOGI(TAG, "Camera initialized successfully");
    ESP_LOGI(TAG, "Sensor PID: 0x%04X, reported framesize=%d quality=%d",
             sensor->id.PID, sensor->status.framesize, sensor->status.quality);

    return ESP_OK;
}

camera_fb_t *camera_capture(void)
{
    camera_fb_t *frame = esp_camera_fb_get();

    if (frame == NULL) {
        ESP_LOGE(TAG, "Failed to capture frame");
        return NULL;
    }

    return frame;
}

void camera_return_frame(camera_fb_t *frame)
{
    if (frame != NULL) {
        esp_camera_fb_return(frame);
    }
}

esp_err_t camera_deinit(void)
{
    ESP_LOGI(TAG, "Deinitializing camera...");
    return esp_camera_deinit();
}