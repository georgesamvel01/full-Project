# hardware.py
import time
try:
    import RPi.GPIO as GPIO
    import spidev
    RPI_AVAILABLE = True
except Exception:
    RPI_AVAILABLE = False

from config import BUZZER_PIN, MQ2_ADC_CHANNEL

class HardwareInterface:
    def __init__(self):
        self.spi = None
        if RPI_AVAILABLE:
            # setup GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(BUZZER_PIN, GPIO.OUT)
            # open SPI
            self.spi = spidev.SpiDev()
            self.spi.open(0, 0)  # bus 0, device 0
            self.spi.max_speed_hz = 1350000

    def read_adc(self, channel):
        """
        Read MCP3008 ADC channel 0-7. Returns 0-1023.
        """
        if not RPI_AVAILABLE:
            return 0
        if channel < 0 or channel > 7:
            return -1
        r = self.spi.xfer2([1, (8+channel) << 4, 0])
        value = ((r[1] & 3) << 8) + r[2]
        return value

    def buzz(self, duration=1.0):
        if not RPI_AVAILABLE:
            print("[SIM] Buzz for", duration, "sec")
            return
        GPIO.output(BUZZER_PIN, GPIO.HIGH)
        time.sleep(duration)
        GPIO.output(BUZZER_PIN, GPIO.LOW)

    def cleanup(self):
        if RPI_AVAILABLE:
            self.spi.close()
            GPIO.cleanup()
