// Camera settings over USB (UVC 1.1 control requests), which macOS does not offer for other makers' cameras.
#ifndef ALETHES_UVC_H
#define ALETHES_UVC_H
#include <stdint.h>

typedef struct uvc_camera uvc_camera;

typedef enum {
    UVC_AUTO_EXPOSURE,   // 1 manual, 2 auto, 4 shutter first, 8 aperture first
    UVC_EXPOSURE,        // in 100 microseconds, or on some cameras in single ones
    UVC_GAIN,
    UVC_WHITE_AUTO,      // 0 or 1
    UVC_WHITE,           // kelvin, or on some cameras a scale of their own
    UVC_MAINS,           // 0 off, 1 50 Hz, 2 60 Hz
    UVC_BACKLIGHT,
    UVC_SHARPNESS,
    UVC_BRIGHTNESS,
    UVC_CONTRAST,
    UVC_SATURATION,
    UVC_GAMMA,
    UVC_CONTROLS
} uvc_control;

typedef enum { UVC_NOW = 0x81, UVC_MIN = 0x82, UVC_MAX = 0x83, UVC_STEP = 0x84, UVC_DEFAULT = 0x87 } uvc_which;

// `location`, `vendor` and `product` are in AVCaptureDevice.uniqueID: "0x" location vendor product, in hex. NULL if there is none.
uvc_camera *uvc_open(uint32_t location, uint16_t vendor, uint16_t product);
void uvc_close(uvc_camera *);
// 0 when it worked, else an IOKit error, or 1 when the camera does not have the setting
int uvc_get(uvc_camera *, uvc_control, uvc_which, int32_t *value);
int uvc_set(uvc_camera *, uvc_control, int32_t value);
const char *uvc_name(uvc_control);
#endif
