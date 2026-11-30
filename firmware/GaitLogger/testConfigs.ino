/*
  Lab 06: raw six-axis gait IMU acquisition

  Board: Seeed Studio XIAO MG24 Sense
  IMU:   LSM6DS3TR-C

  Experimental rule:
  This sketch acquires and transmits raw measurements only. Filtering, window
  energy, thresholding, and gait-event detection belong in analyze.py so every
  candidate processing configuration can be tested on the same recording.

  Serial commands (send with a newline):
    START,LEFT_SHANK   assign this board to the left shank and begin streaming
    START,RIGHT_SHANK  assign this board to the right shank and begin streaming
    STOP         stop streaming and report acquisition statistics
    STATUS       report the current acquisition state

  Data rows:
    sample_index,timestamp_us,elapsed_us,sensor_role,
    ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps

  Required library:
    Seeed Arduino LSM6DS3
*/

#include <LSM6DS3.h>
#include <Wire.h>

#include <stdint.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Acquisition settings: change experimental hardware settings only here.
// These settings must also be recorded in the README for every data set.
// ---------------------------------------------------------------------------
namespace AcquisitionConfig {
constexpr unsigned long SERIAL_BAUD = 230400;
constexpr uint8_t IMU_I2C_ADDRESS = 0x6A;
constexpr uint8_t IMU_POWER_PIN = PD5;

constexpr uint16_t IMU_OUTPUT_RATE_HZ = 104;
constexpr uint32_t SAMPLE_PERIOD_US = 1000000UL / IMU_OUTPUT_RATE_HZ;
constexpr uint8_t ACCEL_RANGE_G = 4;
constexpr uint16_t GYRO_RANGE_DPS = 500;

constexpr uint16_t IMU_POWER_UP_MS = 100;
constexpr uint16_t SERIAL_WAIT_MS = 3000;
constexpr uint8_t OUTPUT_DECIMAL_PLACES = 5;
constexpr size_t COMMAND_BUFFER_SIZE = 32;
}  // namespace AcquisitionConfig

LSM6DS3 imu(I2C_MODE, AcquisitionConfig::IMU_I2C_ADDRESS);

enum class SensorRole : uint8_t {
  UNASSIGNED,
  LEFT_SHANK,
  RIGHT_SHANK
};

char commandBuffer[AcquisitionConfig::COMMAND_BUFFER_SIZE];
size_t commandLength = 0;

SensorRole sensorRole = SensorRole::UNASSIGNED;
bool streaming = false;

uint32_t sampleIndex = 0;
uint32_t streamStartUs = 0;
uint32_t nextSampleUs = 0;
uint32_t skippedScheduleSlots = 0;

// Return a stable text label for serial output and CSV data.
const char* roleLabel(const SensorRole role) {
  switch (role) {
    case SensorRole::LEFT_SHANK:
      return "LEFT_SHANK";
    case SensorRole::RIGHT_SHANK:
      return "RIGHT_SHANK";
    default:
      return "UNASSIGNED";
  }
}

// Print the CSV schema whenever a new recording begins.
void printCsvHeader() {
  Serial.println(
      "sample_index,timestamp_us,elapsed_us,sensor_role,"
      "ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps");
}

// Print the exact acquisition settings as a comment line for the recorder.
void printAcquisitionConfig() {
  Serial.print("# CONFIG,imu_odr_hz=");
  Serial.print(AcquisitionConfig::IMU_OUTPUT_RATE_HZ);
  Serial.print(",sample_period_us=");
  Serial.print(AcquisitionConfig::SAMPLE_PERIOD_US);
  Serial.print(",accel_range_g=+/-");
  Serial.print(AcquisitionConfig::ACCEL_RANGE_G);
  Serial.print(",gyro_range_dps=+/-");
  Serial.print(AcquisitionConfig::GYRO_RANGE_DPS);
  Serial.print(",serial_baud=");
  Serial.println(AcquisitionConfig::SERIAL_BAUD);
}

// Start a fresh recording without requiring different firmware for each leg.
void startStreaming(const SensorRole requestedRole) {
  sensorRole = requestedRole;
  sampleIndex = 0;
  skippedScheduleSlots = 0;

  streamStartUs = micros();
  nextSampleUs = streamStartUs;
  streaming = true;

  Serial.print("# STARTED,");
  Serial.println(roleLabel(sensorRole));
  printAcquisitionConfig();
  printCsvHeader();
}

// Stop acquisition and report whether the serial loop missed scheduled slots.
void stopStreaming() {
  streaming = false;

  Serial.print("# STOPPED,role=");
  Serial.print(roleLabel(sensorRole));
  Serial.print(",samples=");
  Serial.print(sampleIndex);
  Serial.print(",skipped_schedule_slots=");
  Serial.println(skippedScheduleSlots);
}

// STATUS is useful for checking a board before beginning a walking trial.
void printStatus() {
  Serial.print("# STATUS,streaming=");
  Serial.print(streaming ? 1 : 0);
  Serial.print(",role=");
  Serial.print(roleLabel(sensorRole));
  Serial.print(",samples=");
  Serial.print(sampleIndex);
  Serial.print(",skipped_schedule_slots=");
  Serial.println(skippedScheduleSlots);
  printAcquisitionConfig();
}

// Interpret one complete newline-terminated serial command.
void processCommand() {
  commandBuffer[commandLength] = '\0';

  if (strcmp(commandBuffer, "START,LEFT_SHANK") == 0 ||
      strcmp(commandBuffer, "START,LEFT") == 0) {
    startStreaming(SensorRole::LEFT_SHANK);
  } else if (strcmp(commandBuffer, "START,RIGHT_SHANK") == 0 ||
             strcmp(commandBuffer, "START,RIGHT") == 0) {
    startStreaming(SensorRole::RIGHT_SHANK);
  } else if (strcmp(commandBuffer, "STOP") == 0) {
    stopStreaming();
  } else if (strcmp(commandBuffer, "STATUS") == 0) {
    printStatus();
  } else if (commandLength > 0) {
    Serial.println(
        "# ERROR,use START,<ROLE>; STOP; or STATUS");
  }

  commandLength = 0;
}

// Assemble commands without blocking the sampling loop while waiting for input.
void readSerialCommands() {
  while (Serial.available() > 0) {
    const char incoming = static_cast<char>(Serial.read());

    if (incoming == '\n' || incoming == '\r') {
      if (commandLength > 0) {
        processCommand();
      }
    } else if (commandLength < AcquisitionConfig::COMMAND_BUFFER_SIZE - 1) {
      commandBuffer[commandLength++] = incoming;
    } else {
      commandLength = 0;
      Serial.println("# ERROR,command too long");
    }
  }
}

// Configure the sensor before begin() so the library applies known settings.
void configureImu() {
  imu.settings.accelEnabled = 1;
  imu.settings.accelRange = AcquisitionConfig::ACCEL_RANGE_G;
  imu.settings.accelSampleRate = AcquisitionConfig::IMU_OUTPUT_RATE_HZ;
  imu.settings.accelBandWidth = 50;
  imu.settings.accelFifoEnabled = 0;

  imu.settings.gyroEnabled = 1;
  imu.settings.gyroRange = AcquisitionConfig::GYRO_RANGE_DPS;
  imu.settings.gyroSampleRate = AcquisitionConfig::IMU_OUTPUT_RATE_HZ;
  imu.settings.gyroFifoEnabled = 0;

  imu.settings.tempEnabled = 0;
  imu.settings.timestampEnabled = 0;
}

// Sample all six channels and transmit one machine-readable CSV row.
void captureAndPrintSample(const uint32_t timestampUs) {
  const float ax = imu.readFloatAccelX();
  const float ay = imu.readFloatAccelY();
  const float az = imu.readFloatAccelZ();
  const float gx = imu.readFloatGyroX();
  const float gy = imu.readFloatGyroY();
  const float gz = imu.readFloatGyroZ();

  const uint32_t elapsedUs = timestampUs - streamStartUs;

  Serial.print(sampleIndex);
  Serial.print(',');
  Serial.print(timestampUs);
  Serial.print(',');
  Serial.print(elapsedUs);
  Serial.print(',');
  Serial.print(roleLabel(sensorRole));
  Serial.print(',');
  Serial.print(ax, AcquisitionConfig::OUTPUT_DECIMAL_PLACES);
  Serial.print(',');
  Serial.print(ay, AcquisitionConfig::OUTPUT_DECIMAL_PLACES);
  Serial.print(',');
  Serial.print(az, AcquisitionConfig::OUTPUT_DECIMAL_PLACES);
  Serial.print(',');
  Serial.print(gx, AcquisitionConfig::OUTPUT_DECIMAL_PLACES);
  Serial.print(',');
  Serial.print(gy, AcquisitionConfig::OUTPUT_DECIMAL_PLACES);
  Serial.print(',');
  Serial.println(gz, AcquisitionConfig::OUTPUT_DECIMAL_PLACES);

  ++sampleIndex;
}

void setup() {
  // The XIAO MG24 Sense supplies the onboard IMU through PD5.
  pinMode(AcquisitionConfig::IMU_POWER_PIN, OUTPUT);
  digitalWrite(AcquisitionConfig::IMU_POWER_PIN, HIGH);
  delay(AcquisitionConfig::IMU_POWER_UP_MS);

  Serial.begin(AcquisitionConfig::SERIAL_BAUD);
  const uint32_t serialWaitStartMs = millis();
  while (!Serial &&
         millis() - serialWaitStartMs < AcquisitionConfig::SERIAL_WAIT_MS) {
    // Wait briefly for USB serial, then continue even when no host is attached.
  }

  configureImu();
  if (imu.begin() != 0) {
    Serial.println("# ERROR,IMU initialization failed");
    while (true) {
      delay(1000);
    }
  }

  // The library initializes Wire in imu.begin(); increase I2C speed afterward.
  Wire.setClock(400000);

  Serial.println("# READY,XIAO MG24 Sense,LSM6DS3TR-C");
  printAcquisitionConfig();
  Serial.println(
      "# COMMANDS,START,LEFT_SHANK | START,RIGHT_SHANK | STOP | STATUS");
}

void loop() {
  readSerialCommands();

  if (!streaming) {
    return;
  }

  const uint32_t nowUs = micros();

  // Signed subtraction keeps this comparison safe when micros() wraps around.
  if (static_cast<int32_t>(nowUs - nextSampleUs) < 0) {
    return;
  }

  // Do not produce rapid duplicate samples when serial output causes a delay.
  // Instead, count missed schedule slots and advance to the next future slot.
  const uint32_t latenessUs = nowUs - nextSampleUs;
  const uint32_t elapsedSlots =
      1UL + (latenessUs / AcquisitionConfig::SAMPLE_PERIOD_US);
  if (elapsedSlots > 1) {
    skippedScheduleSlots += elapsedSlots - 1;
  }
  nextSampleUs += elapsedSlots * AcquisitionConfig::SAMPLE_PERIOD_US;

  captureAndPrintSample(nowUs);
}
