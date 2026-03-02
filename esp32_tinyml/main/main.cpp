#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/uart.h"
#include "esp_log.h"
#include "tinyml_inference.h"

#define UART_NUM UART_NUM_0
#define BUF_SIZE 256
static const char* TAG = "MAIN";

// Simple split string helper
static int parse_floats(char* str, float* out_arr, int max_vals) {
    int count = 0;
    char* token = strtok(str, ",");
    while (token != NULL && count < max_vals) {
        out_arr[count++] = atof(token);
        token = strtok(NULL, ",");
    }
    return count;
}

extern "C" void app_main(void) {
    ESP_LOGI(TAG, "Starting HexaReach TinyML ESP32 Engine...");

    // 1. Init UART
    uart_config_t uart_config = {
        .baud_rate = 115200,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM, BUF_SIZE * 2, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(UART_NUM, &uart_config));

    // 2. Init TFLite Micro
    if (!tinyml_init()) {
        ESP_LOGE(TAG, "TFLM Initialization failed! Halting.");
        while(1) vTaskDelay(100);
    }

    ESP_LOGI(TAG, "Ready for Serial Commands. Format: POSE,x,y,z,r,p,y\\n");

    uint8_t* data = (uint8_t*) malloc(BUF_SIZE);
    char line_buf[BUF_SIZE];
    int line_len = 0;

    // 3. Main Loop
    while (1) {
        // Read data from UART
        int length = uart_read_bytes(UART_NUM, data, BUF_SIZE - 1, 20 / portTICK_PERIOD_MS);
        
        if (length > 0) {
            for (int i = 0; i < length; i++) {
                char c = (char)data[i];
                if (c == '\n' || c == '\r') {
                    if (line_len > 0) {
                        line_buf[line_len] = '\0';
                        
                        // Parse command
                        if (strncmp(line_buf, "POSE,", 5) == 0) {
                            float pose[6] = {0};
                            int num_floats = parse_floats(line_buf + 5, pose, 6);
                            
                            if (num_floats == 6) {
                                float joints[6] = {0};
                                
                                // Run inference
                                if (tinyml_predict(pose, joints)) {
                                    // Send response
                                    char resp[128];
                                    snprintf(resp, sizeof(resp), "JOINTS,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", 
                                             joints[0], joints[1], joints[2], joints[3], joints[4], joints[5]);
                                    uart_write_bytes(UART_NUM, (const char*)resp, strlen(resp));
                                } else {
                                    const char* err = "ERROR,inference_failed\n";
                                    uart_write_bytes(UART_NUM, err, strlen(err));
                                }
                            } else {
                                const char* err = "ERROR,invalid_pose_format\n";
                                uart_write_bytes(UART_NUM, err, strlen(err));
                            }
                        }
                        
                        line_len = 0;
                    }
                } else {
                    if (line_len < BUF_SIZE - 1) {
                        line_buf[line_len++] = c;
                    }
                }
            }
        }
    }
}
