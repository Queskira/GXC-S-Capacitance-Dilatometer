/*
 * FDC2214 1 Hz Dual-Channel Logger for GXC-S Dilatometer (Arduino UNO)
 *
 * Wiring (4-Channel FDC EVM black board -> Arduino UNO):
 *   VCC  -> UNO 3.3V   (NEVER connect to 5V! Board has no onboard 3.3V LDO)
 *   GND  -> UNO GND
 *   SD   -> UNO GND    (LOW = active)
 *   ADDR -> UNO GND    (I2C address = 0x2A)
 *   INTB -> NC (open)
 *   SDA  -> UNO SDA (or A4)  [internal 5V pull-ups disabled in setup()]
 *   SCL  -> UNO SCL (or A5)  [relies on FDC2214 board's 10k pull-ups to 3.3V]
 *
 * Sensor side (True Differential Mode):
 *   CH0 2-pin socket pin 1 -> short twisted wire -> fixed plate (phi30, insulated from micrometer)
 *   CH0 2-pin socket pin 2 -> short twisted wire -> moving plate (phi40, insulated from rod & furnace via mica)
 *   CH1 2-pin socket -> OPEN (unplugged, onboard LC + chip thermal drift differential reference)
 *   NOTE: Check with multimeter that BOTH plates are insulated from copper rod / furnace body / GND!
 *
 * Output @ 115200 baud, 1 Hz CSV:
 *   t_ms,data_ch0,data_ch1,f0_MHz,f1_MHz,c0_pF,c1_pF
 */

#include <Wire.h>

// FDC2214 I2C addresses (ADDR=GND -> 0x2A, ADDR=VCC -> 0x2B)
static uint8_t FDC_ADDR = 0x2A;

// Register map (TI FDC2214 Datasheet)
static const uint8_t REG_DATA_CH0        = 0x00;
static const uint8_t REG_DATA_LSB_CH0    = 0x01;
static const uint8_t REG_DATA_CH1        = 0x02;
static const uint8_t REG_DATA_LSB_CH1    = 0x03;
static const uint8_t REG_RCOUNT_CH0      = 0x08;
static const uint8_t REG_RCOUNT_CH1      = 0x09;
static const uint8_t REG_SETTLECOUNT_CH0 = 0x10;
static const uint8_t REG_SETTLECOUNT_CH1 = 0x11;
static const uint8_t REG_CLOCK_DIV_CH0   = 0x14;
static const uint8_t REG_CLOCK_DIV_CH1   = 0x15;
static const uint8_t REG_STATUS          = 0x18;
static const uint8_t REG_ERROR_CONFIG    = 0x19;
static const uint8_t REG_CONFIG          = 0x1A;
static const uint8_t REG_MUX_CONFIG      = 0x1B;
static const uint8_t REG_DRIVE_CH0       = 0x1E;
static const uint8_t REG_DRIVE_CH1       = 0x1F;
static const uint8_t REG_MFG_ID          = 0x7E;
static const uint8_t REG_DEV_ID          = 0x7F;

// Verified hardware constants from 4-Channel FDC EVM photo
static const double F_REF_HZ   = 40.0e6;     // UITX 40.000A external oscillator
static const double FIN_DIV    = 1.0;        // CHx_FIN_SEL = b01 (differential, 0.01-8.75 MHz)
static const double L_TANK_H   = 18.0e-6;    // 180J = 18 uH inductor
static const double TWO_POW_28 = 268435456.0;
static const double PI_VAL     = 3.141592653589793;

static const unsigned long REPORT_INTERVAL_MS = 1000UL;

static bool writeReg16(uint8_t reg, uint16_t val) {
  Wire.beginTransmission(FDC_ADDR);
  Wire.write(reg);
  Wire.write((uint8_t)(val >> 8));
  Wire.write((uint8_t)(val & 0xFF));
  return Wire.endTransmission() == 0;
}

static bool readReg16(uint8_t reg, uint16_t &out) {
  Wire.beginTransmission(FDC_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  if (Wire.requestFrom(FDC_ADDR, (uint8_t)2) != 2) {
    return false;
  }
  uint8_t msb = Wire.read();
  uint8_t lsb = Wire.read();
  out = ((uint16_t)msb << 8) | (uint16_t)lsb;
  return true;
}

static bool readChannel28(uint8_t regMsb, uint8_t regLsb, uint32_t &out) {
  uint16_t msb = 0, lsb = 0;
  // Always read MSB before LSB to latch the 28-bit sample coherently
  if (!readReg16(regMsb, msb)) return false;
  if (!readReg16(regLsb, lsb)) return false;
  out = (((uint32_t)(msb & 0x0FFF)) << 16) | (uint32_t)lsb;
  return true;
}

static bool detectFdc() {
  uint8_t addrs[2] = {0x2A, 0x2B};
  for (int i = 0; i < 2; i++) {
    FDC_ADDR = addrs[i];
    uint16_t mfg = 0, dev = 0;
    if (readReg16(REG_MFG_ID, mfg) && readReg16(REG_DEV_ID, dev)) {
      if (mfg == 0x5449 && (dev == 0x3055 || dev == 0x3054)) {
        Serial.print(F("# FDC2214 OK addr=0x"));
        Serial.print(FDC_ADDR, HEX);
        Serial.print(F(" MFG=0x"));
        Serial.print(mfg, HEX);
        Serial.print(F(" DEV=0x"));
        Serial.println(dev, HEX);
        return true;
      }
    }
  }
  return false;
}

static bool configureFdc() {
  // 1. Put into sleep mode before writing configuration registers
  if (!writeReg16(REG_CONFIG, 0x3E01)) return false;
  delay(10);

  // 2. Maximum conversion count for lowest noise (~26 ms/channel @ 40 MHz)
  if (!writeReg16(REG_RCOUNT_CH0, 0xFFFF)) return false;
  if (!writeReg16(REG_RCOUNT_CH1, 0xFFFF)) return false;

  // 3. Generous settling time when multiplexing CH0 <-> CH1
  if (!writeReg16(REG_SETTLECOUNT_CH0, 0x0400)) return false;
  if (!writeReg16(REG_SETTLECOUNT_CH1, 0x0400)) return false;

  // 4. True differential mode: CHx_FIN_SEL = b01 (div 1, 0.01-8.75 MHz), CHx_FREF_DIVIDER = 1
  if (!writeReg16(REG_CLOCK_DIV_CH0, 0x1001)) return false;
  if (!writeReg16(REG_CLOCK_DIV_CH1, 0x1001)) return false;

  // 5. Manual drive current (IDRIVE = 17, ~0.5 mA for 18 uH + 33 pF tank)
  if (!writeReg16(REG_DRIVE_CH0, 0x8800)) return false;
  if (!writeReg16(REG_DRIVE_CH1, 0x8800)) return false;

  // 6. Disable error interrupt pins
  if (!writeReg16(REG_ERROR_CONFIG, 0x0000)) return false;

  // 7. Auto-scan CH0 & CH1 continuously, 10 MHz deglitch filter
  if (!writeReg16(REG_MUX_CONFIG, 0x820D)) return false;

  // 8. Active mode: external 40 MHz clock (REF_CLK_SRC=1), manual IDRIVE (AUTO_AMP_DIS=1)
  if (!writeReg16(REG_CONFIG, 0x1E01)) return false;
  delay(50);
  return true;
}

static double dataToFreqMHz(double dataVal) {
  if (dataVal <= 0.0) return 0.0;
  double f_hz = FIN_DIV * F_REF_HZ * (dataVal / TWO_POW_28);
  return f_hz * 1e-6;
}

static double freqMHzToCapPF(double f_MHz) {
  if (f_MHz <= 0.01) return 0.0;
  double f_hz = f_MHz * 1e6;
  double w = 2.0 * PI_VAL * f_hz;
  double c_farad = 1.0 / (w * w * L_TANK_H);
  return c_farad * 1e12;
}

void setup() {
  Serial.begin(115200);
  while (!Serial) {
    ; // Wait for serial port
  }
  delay(200);

  Wire.begin();
  // CRITICAL: Disable ATmega328P internal 5V pull-ups on SDA(A4)/SCL(A5).
  // The FDC2214 module already has onboard 10 kOhm pull-ups to 3.3V.
  digitalWrite(SDA, LOW);
  digitalWrite(SCL, LOW);
  Wire.setClock(100000);

  Serial.println(F("# GXC-S FDC2214 Logger booting..."));

  while (!detectFdc()) {
    Serial.println(F("# ERROR: FDC2214 not found! Check VCC=3.3V, GND, SD=GND, ADDR=GND, SDA/SCL."));
    delay(2000);
  }

  if (!configureFdc()) {
    Serial.println(F("# ERROR: Failed to write FDC2214 config registers!"));
    while (true) {
      delay(1000);
    }
  }

  Serial.println(F("# Config OK: 40 MHz ext clock, differential (FIN_SEL=1), autoscan CH0+CH1"));
  Serial.println(F("t_ms,data_ch0,data_ch1,f0_MHz,f1_MHz,c0_pF,c1_pF"));
}

void loop() {
  static unsigned long lastReportMs = 0;
  static double sum0 = 0.0;
  static double sum1 = 0.0;
  static uint16_t n0 = 0;
  static uint16_t n1 = 0;

  uint16_t status = 0;
  if (readReg16(REG_STATUS, status)) {
    // Bit 3: UNREADCONV0, Bit 2: UNREADCONV1
    if (status & 0x0008) {
      uint32_t d0 = 0;
      if (readChannel28(REG_DATA_CH0, REG_DATA_LSB_CH0, d0) && d0 > 0) {
        sum0 += (double)d0;
        n0++;
      }
    }
    if (status & 0x0004) {
      uint32_t d1 = 0;
      if (readChannel28(REG_DATA_CH1, REG_DATA_LSB_CH1, d1) && d1 > 0) {
        sum1 += (double)d1;
        n1++;
      }
    }
  }

  unsigned long nowMs = millis();
  if (nowMs - lastReportMs >= REPORT_INTERVAL_MS) {
    lastReportMs = nowMs;

    double avg0 = (n0 > 0) ? (sum0 / (double)n0) : 0.0;
    double avg1 = (n1 > 0) ? (sum1 / (double)n1) : 0.0;
    sum0 = 0.0;
    sum1 = 0.0;
    n0 = 0;
    n1 = 0;

    double f0 = dataToFreqMHz(avg0);
    double f1 = dataToFreqMHz(avg1);
    double c0 = freqMHzToCapPF(f0);
    double c1 = freqMHzToCapPF(f1);

    Serial.print(nowMs);
    Serial.print(',');
    Serial.print((uint32_t)(avg0 + 0.5));
    Serial.print(',');
    Serial.print((uint32_t)(avg1 + 0.5));
    Serial.print(',');
    Serial.print(f0, 6);
    Serial.print(',');
    Serial.print(f1, 6);
    Serial.print(',');
    Serial.print(c0, 5);
    Serial.print(',');
    Serial.println(c1, 5);
  }

  delay(5);
}
