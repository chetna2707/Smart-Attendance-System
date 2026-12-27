#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// ================= Wi-Fi Configuration =================
const char* ssid = "***";
const char* password = "***";
// =======================================================

// LCD Configuration on Software I2C (GPIO 14 & 15)
#define I2C_SDA 14
#define I2C_SCL 15
LiquidCrystal_I2C lcd(0x27, 16, 2);

// Hardware Feedback Pin Mapping
#define LED_RECOGNIZED  13  // White LED 1 (Recognized)
#define LED_UNKNOWN     12  // White LED 2 (Unknown) - Pulls LOW at boot via resistor
#define BUZZER_PIN       2  // Active Buzzer

// AI-Thinker GC2145 / OV2640 Pin Mapping
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

WebServer server(80);

void updateLcd(String line1, String line2) {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print(line1.substring(0, 16));
  lcd.setCursor(0, 1);
  lcd.print(line2.substring(0, 16));
}

void triggerFeedback(String status) {
  if (status.indexOf("Present") >= 0 || status.indexOf("Marked") >= 0) {
    // Recognized: White LED 1 ON + Single Short Beep
    digitalWrite(LED_RECOGNIZED, HIGH);
    digitalWrite(BUZZER_PIN, HIGH);
    delay(150);
    digitalWrite(BUZZER_PIN, LOW);
    delay(1000);
    digitalWrite(LED_RECOGNIZED, LOW);
  } 
  else if (status.indexOf("Unknown") >= 0 || status.indexOf("Denied") >= 0) {
    // Unknown: White LED 2 ON + Double Beep
    digitalWrite(LED_UNKNOWN, HIGH);
    digitalWrite(BUZZER_PIN, HIGH);
    delay(120);
    digitalWrite(BUZZER_PIN, LOW);
    delay(80);
    digitalWrite(BUZZER_PIN, HIGH);
    delay(120);
    digitalWrite(BUZZER_PIN, LOW);
    delay(1000);
    digitalWrite(LED_UNKNOWN, LOW);
  }
}

void handleCapture() {
  camera_fb_t * fb = esp_camera_fb_get();
  if (!fb) {
    server.send(500, "text/plain", "Camera capture failed");
    return;
  }
  server.sendHeader("Content-Disposition", "inline; filename=capture.raw");
  server.send_P(200, "application/octet-stream", (const char *)fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

void handleDisplay() {
  if (server.hasArg("l1") && server.hasArg("l2")) {
    String line1 = server.arg("l1");
    String line2 = server.arg("l2");
    
    updateLcd(line1, line2);
    server.send(200, "text/plain", "OK");
    
    // Execute LED and buzzer feedback sequentially
    triggerFeedback(line2);
  } else {
    server.send(400, "text/plain", "Missing parameters");
  }
}

void setup() {
  delay(1000); // Boot stabilization delay
  Serial.begin(115200);

  // Configure Output Pins
  pinMode(LED_RECOGNIZED, OUTPUT);
  pinMode(LED_UNKNOWN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);

  digitalWrite(LED_RECOGNIZED, LOW);
  digitalWrite(LED_UNKNOWN, LOW);
  digitalWrite(BUZZER_PIN, LOW);

  // Initialize Software I2C & LCD
  Wire.begin(I2C_SDA, I2C_SCL);
  lcd.init();
  lcd.backlight();
  updateLcd("SYSTEM BOOTING", "CONNECTING WIFI");

  // Camera Configuration (Optimized for DRAM without PSRAM reliance)
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  
  // 10 MHz Clock & 160x120 QQVGA Resolution to ensure malloc success
  config.xclk_freq_hz = 10000000;
  config.pixel_format = PIXFORMAT_RGB565;
  config.frame_size   = FRAMESIZE_QQVGA; 
  config.fb_location  = CAMERA_FB_IN_DRAM;
  config.fb_count     = 1;
  config.grab_mode    = CAMERA_GRAB_LATEST;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed with error 0x%x\n", err);
    updateLcd("CAMERA ERROR", "REBOOT DEVICE");
    return;
  }
  Serial.println("Camera initialized successfully!");

  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nWiFi Connected!");
  Serial.print("IP: ");
  Serial.println(WiFi.localIP());

  updateLcd("SYSTEM READY", WiFi.localIP().toString());

  // Define Server Endpoints
  server.on("/capture", HTTP_GET, handleCapture);
  server.on("/display", handleDisplay);
  server.begin();
}

void loop() {
  server.handleClient();
}