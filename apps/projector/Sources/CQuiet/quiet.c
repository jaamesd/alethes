#include "quiet.h"
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/thread_status.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

static mach_port_t port;

static void where(int n, uintptr_t pc) {
    Dl_info d;
    if (pc && dladdr((void *)pc, &d) && d.dli_sname) dprintf(1, "  %d %s + %lu\n", n, d.dli_sname, (unsigned long)(pc - (uintptr_t)d.dli_saddr));
    else dprintf(1, "  %d %p\n", n, (void *)pc);
}

static void *watch(void *unused) {
    struct { mach_msg_header_t head; mach_msg_body_t body; mach_msg_port_descriptor_t thread, task; NDR_record_t ndr; exception_type_t kind; char rest[512]; } m;
    if (mach_msg(&m.head, MACH_RCV_MSG, 0, sizeof m, port, MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) != KERN_SUCCESS) return NULL;
    dprintf(1, "\nCRASHED, exception %d\n", m.kind);
#if defined(__arm64__)
    arm_thread_state64_t s;
    mach_msg_type_number_t n = ARM_THREAD_STATE64_COUNT;
    if (thread_get_state(m.thread.name, ARM_THREAD_STATE64, (thread_state_t)&s, &n) == KERN_SUCCESS) {
        where(0, arm_thread_state64_get_pc(s));
        uintptr_t f = arm_thread_state64_get_fp(s);
        for (int i = 1; i < 16 && f; i++) {
            uintptr_t two[2];
            vm_size_t got = 0;
            if (vm_read_overwrite(mach_task_self(), f, sizeof two, (vm_address_t)two, &got) != KERN_SUCCESS || two[0] <= f) break;
            where(i, two[1] & 0x0000007fffffffffULL);
            f = two[0];
        }
    }
#endif
    _exit(75);
}

static void aborted(int n) {
    static const char said[] = "\nCRASHED, aborted\n";
    write(1, said, sizeof said - 1);
    _exit(76);
}

void quiet_crashes(void) {
    pthread_t t;
    if (mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &port) != KERN_SUCCESS) return;
    mach_port_insert_right(mach_task_self(), port, port, MACH_MSG_TYPE_MAKE_SEND);
    pthread_create(&t, NULL, watch, NULL);
    pthread_detach(t);
    task_set_exception_ports(mach_task_self(), EXC_MASK_BAD_ACCESS | EXC_MASK_BAD_INSTRUCTION | EXC_MASK_ARITHMETIC | EXC_MASK_BREAKPOINT, port,
                             EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES, THREAD_STATE_NONE);
    signal(SIGABRT, aborted);
}
