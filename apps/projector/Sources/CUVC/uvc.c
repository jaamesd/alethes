#include "uvc.h"
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOCFPlugIn.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/usb/IOUSBLib.h>
#include <stdlib.h>

struct uvc_camera {
    IOUSBInterfaceInterface190 **control;
    uint8_t number, terminal, processing;
};

// unit: 1 camera terminal, 2 processing unit
static const struct { const char *name; uint8_t unit, selector, size, is_signed; } controls[UVC_CONTROLS] = {
    [UVC_AUTO_EXPOSURE] = {"auto exposure", 1, 0x02, 1, 0}, [UVC_EXPOSURE] = {"exposure", 1, 0x04, 4, 0},
    [UVC_GAIN] = {"gain", 2, 0x04, 2, 0},                   [UVC_WHITE_AUTO] = {"auto white", 2, 0x0B, 1, 0},
    [UVC_WHITE] = {"white", 2, 0x0A, 2, 0},                 [UVC_MAINS] = {"mains", 2, 0x05, 1, 0},
    [UVC_BACKLIGHT] = {"backlight", 2, 0x01, 2, 0},         [UVC_SHARPNESS] = {"sharpness", 2, 0x08, 2, 0},
    [UVC_BRIGHTNESS] = {"brightness", 2, 0x02, 2, 1},       [UVC_CONTRAST] = {"contrast", 2, 0x03, 2, 0},
    [UVC_SATURATION] = {"saturation", 2, 0x07, 2, 0},       [UVC_GAMMA] = {"gamma", 2, 0x09, 2, 0},
};

const char *uvc_name(uvc_control c) { return c < UVC_CONTROLS ? controls[c].name : ""; }

static void *plugin(io_service_t service, CFUUIDRef type, CFUUIDRef wanted) {
    IOCFPlugInInterface **p = NULL;
    SInt32 score;
    void *out = NULL;
    if (IOCreatePlugInInterfaceForService(service, type, kIOCFPlugInInterfaceID, &p, &score) || !p) return NULL;
    (*p)->QueryInterface(p, CFUUIDGetUUIDBytes(wanted), (LPVOID *)&out);
    IODestroyPlugInInterface(p);
    return out;
}

static void units(IOUSBDeviceInterface **device, uvc_camera *c) {
    IOUSBConfigurationDescriptorPtr conf = NULL;
    if ((*device)->GetConfigurationDescriptorPtr(device, 0, &conf) || !conf) return;
    const uint8_t *p = (const uint8_t *)conf, *end = p + USBToHostWord(conf->wTotalLength);
    int inside = 0;
    for (; p + 2 <= end && p[0] >= 2 && p + p[0] <= end; p += p[0]) {
        if (p[1] == 4 && p[0] >= 9) inside = p[5] == 14 && p[6] == 1;
        if (!inside || p[1] != 0x24) continue;
        if (p[2] == 2 && p[0] >= 8 && (p[4] | p[5] << 8) == 0x0201 && !c->terminal) c->terminal = p[3];
        if (p[2] == 5 && p[0] >= 8 && !c->processing) c->processing = p[3];
    }
}

uvc_camera *uvc_open(uint32_t location, uint16_t vendor, uint16_t product) {
    io_iterator_t all = 0;
    io_service_t s;
    uvc_camera *found = NULL;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUSBHostDevice"), &all)) return NULL;
    while (!found && (s = IOIteratorNext(all))) {
        IOUSBDeviceInterface **d = plugin(s, kIOUSBDeviceUserClientTypeID, kIOUSBDeviceInterfaceID);
        IOObjectRelease(s);
        if (!d) continue;
        UInt32 at = 0;
        UInt16 v = 0, p = 0;
        (*d)->GetLocationID(d, &at);
        (*d)->GetDeviceVendor(d, &v);
        (*d)->GetDeviceProduct(d, &p);
        if (at == location && v == vendor && p == product) {
            IOUSBFindInterfaceRequest want = {14, 1, kIOUSBFindInterfaceDontCare, kIOUSBFindInterfaceDontCare};
            io_iterator_t it = 0;
            io_service_t i;
            if (!(*d)->CreateInterfaceIterator(d, &want, &it) && (i = IOIteratorNext(it))) {
                IOUSBInterfaceInterface190 **q = plugin(i, kIOUSBInterfaceUserClientTypeID, kIOUSBInterfaceInterfaceID190);
                IOObjectRelease(i);
                if (q) {
                    found = calloc(1, sizeof *found);
                    found->control = q;
                    (*q)->GetInterfaceNumber(q, &found->number);
                    units(d, found);
                }
            }
            if (it) IOObjectRelease(it);
        }
        (*d)->Release(d);
    }
    IOObjectRelease(all);
    return found;
}

void uvc_close(uvc_camera *c) {
    if (!c) return;
    (*c->control)->Release(c->control);
    free(c);
}

static int ask(uvc_camera *c, uvc_control k, uint8_t request, void *data, uint16_t size) {
    uint8_t unit = controls[k].unit == 1 ? c->terminal : c->processing;
    if (!unit) return 1;
    IOUSBDevRequest r = {
        .bmRequestType = request & 0x80 ? 0xA1 : 0x21, .bRequest = request, .wValue = (UInt16)(controls[k].selector << 8),
        .wIndex = (UInt16)(unit << 8 | c->number), .wLength = size, .pData = data,
    };
    return (*c->control)->ControlRequest(c->control, 0, &r);
}

int uvc_get(uvc_camera *c, uvc_control k, uvc_which which, int32_t *value) {
    uint8_t b[4] = {0}, able = 0;
    int e = ask(c, k, 0x86, &able, 1);
    if (e) return e;
    if (!(able & 1)) return 1;
    if ((e = ask(c, k, which, b, controls[k].size))) return e;
    uint32_t v = b[0] | b[1] << 8 | b[2] << 16 | (uint32_t)b[3] << 24;
    *value = controls[k].is_signed ? (int16_t)v : (int32_t)v;
    return 0;
}

int uvc_set(uvc_camera *c, uvc_control k, int32_t value) {
    uint8_t b[4] = {value, value >> 8, value >> 16, value >> 24}, able = 0;
    int e = ask(c, k, 0x86, &able, 1);
    if (e) return e;
    if (!(able & 2)) return 1;
    return ask(c, k, 0x01, b, controls[k].size);
}
