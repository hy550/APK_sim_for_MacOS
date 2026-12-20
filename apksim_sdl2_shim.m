/*
 * Zero-GPU IOSurface CALayer presenter (V3: supports Unity direct-to-IOSurface 1-CB/frame
 * presentation, hardware CALayer Y-flip, zero-GPU tiny overlay sublayer, Flinger fallback
 * IOSurface pool, and CPU fallback) + 60/30 FPS auto-throttling + Performance-core QoS
 * shim for Google apksim (droidsim) on macOS Apple Silicon.
 *
 * Linked with -Wl,-reexport_library,<apksim>/libSDL2-2.0.0.dylib and loaded via DROIDSIM_SDL2_LIB.
 */

#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <arm_neon.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/event.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

#define SDL_WINDOW_HIDDEN           0x00000008U
#define SDL_WINDOW_MINIMIZED        0x00000040U
#define SDL_WINDOWEVENT_TYPE        0x00000200U
#define SDL_KEYDOWN_TYPE            0x00000300U
#define SDL_MOUSEBUTTONDOWN_TYPE    0x00000401U
#define SDL_WE_SHOWN                1
#define SDL_WE_HIDDEN               2
#define SDL_WE_EXPOSED              3
#define SDL_WE_MINIMIZED            7
#define SDL_WE_RESTORED             9
#define SDL_RENDERER_ACCELERATED    0x00000002U
#define SDL_RENDERER_PRESENTVSYNC   0x00000004U
#define SDL_PIXELFORMAT_ARGB8888    0x16362004U
#define SDL_PIXELFORMAT_ABGR8888    0x16762004U
#define SDL_SYSWM_COCOA             4

typedef struct {
    uint8_t major, minor, patch;
} SDL_version_t;

typedef struct {
    SDL_version_t version;
    int subsystem;
    void *cocoa_window;
    uint8_t pad[64];
} SDL_SysWMinfo_t;

typedef struct {
    uint32_t format;
    int w;
    int h;
    int refresh_rate;
    void *driverdata;
} SDL_DisplayMode_t;

typedef struct {
    uint32_t type;
    uint32_t timestamp;
    uint32_t windowID;
    uint8_t event;
    uint8_t pad1, pad2, pad3;
    int32_t data1, data2;
} SDL_WindowEvent_t;

typedef struct {
    const char *name;
    uint32_t flags;
    uint32_t num_texture_formats;
    uint32_t texture_formats[16];
    int max_texture_width;
    int max_texture_height;
} SDL_RendererInfo_t;

typedef struct {
    int x, y, w, h;
} SDL_Rect_t;

#define IOSURF_MAGIC  0x494F5352U
#define IOTEX_MAGIC   0x494F5458U
#define FLINGER_SLOTS 3
#define UNITY_SLOTS   4

#define PRESENT_SRC_NONE    0
#define PRESENT_SRC_FLINGER 1
#define PRESENT_SRC_UNITY   2

typedef struct IoTex {
    uint32_t magic;
    uint32_t format;
    int w;
    int h;
    IOSurfaceRef surfs[2];
    int front;
    int pending;
    int has_frame;
} IoTex;

typedef struct IoRenderer {
    uint32_t magic;
    void *sdl_window;
    __unsafe_unretained NSWindow *ns_window;
    __unsafe_unretained CALayer *root_layer;
    CALayer *content_layer;
    CALayer *overlay_layer;
    int logical_w;
    int logical_h;
    int cur_flipped;
    IoTex *last_tex;
} IoRenderer;

typedef void (*sdl_get_ver_fn)(SDL_version_t *);
typedef int (*sdl_get_wminfo_fn)(void *, SDL_SysWMinfo_t *);
typedef void (*sdl_get_winsize_fn)(void *, int *, int *);
typedef void *(*sdl_create_win_fn)(const char *, int, int, int, int, uint32_t);
typedef void (*sdl_destroy_win_fn)(void *);
typedef uint32_t (*sdl_get_flags_fn)(void *);
typedef void *(*sdl_create_ren_fn)(void *, int, uint32_t);
typedef void (*sdl_destroy_ren_fn)(void *);
typedef int (*sdl_get_ren_info_fn)(void *, SDL_RendererInfo_t *);
typedef int (*sdl_get_ren_out_fn)(void *, int *, int *);
typedef int (*sdl_set_logsize_fn)(void *, int, int);
typedef int (*sdl_set_drawcol_fn)(void *, uint8_t, uint8_t, uint8_t, uint8_t);
typedef int (*sdl_ren_clear_fn)(void *);
typedef void *(*sdl_create_tex_fn)(void *, uint32_t, int, int, int);
typedef void (*sdl_destroy_tex_fn)(void *);
typedef int (*sdl_update_tex_fn)(void *, const SDL_Rect_t *, const void *, int);
typedef int (*sdl_ren_copy_fn)(void *, void *, const SDL_Rect_t *, const SDL_Rect_t *);
typedef void (*sdl_present_fn)(void *);
typedef int (*sdl_display_mode_fn)(int, SDL_DisplayMode_t *);
typedef int (*sdl_poll_ev_fn)(void *);
typedef int (*sdl_wait_ev_fn)(void *);
typedef int (*sdl_wait_ev_to_fn)(void *, int);

static sdl_get_ver_fn real_get_ver = NULL;
static sdl_get_wminfo_fn real_get_wminfo = NULL;
static sdl_get_winsize_fn real_get_winsize = NULL;
static sdl_create_win_fn real_create_win = NULL;
static sdl_destroy_win_fn real_destroy_win = NULL;
static sdl_get_flags_fn real_get_flags = NULL;
static sdl_create_ren_fn real_create_ren = NULL;
static sdl_destroy_ren_fn real_destroy_ren = NULL;
static sdl_get_ren_info_fn real_get_ren_info = NULL;
static sdl_get_ren_out_fn real_get_ren_out = NULL;
static sdl_set_logsize_fn real_set_logsize = NULL;
static sdl_set_drawcol_fn real_set_drawcol = NULL;
static sdl_ren_clear_fn real_ren_clear = NULL;
static sdl_create_tex_fn real_create_tex = NULL;
static sdl_destroy_tex_fn real_destroy_tex = NULL;
static sdl_update_tex_fn real_update_tex = NULL;
static sdl_ren_copy_fn real_ren_copy = NULL;
static sdl_present_fn real_present = NULL;
static sdl_display_mode_fn real_get_desktop_mode = NULL;
static sdl_display_mode_fn real_get_current_mode = NULL;
static sdl_poll_ev_fn real_poll_ev = NULL;
static sdl_wait_ev_fn real_wait_ev = NULL;
static sdl_wait_ev_to_fn real_wait_ev_to = NULL;

static pthread_mutex_t sdl_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t app_nap_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t calayer_mu = PTHREAD_MUTEX_INITIALIZER;
static id<NSObject> g_app_nap_token = nil;
static IoRenderer *g_active_io_ren = NULL;
static uint64_t sdl_last_ns = 0;
static _Atomic(void *) g_window = NULL;
static _Atomic int g_minimized = 0;
static _Atomic int g_idle_fps = 0;
static _Atomic int g_io_renderer_active = 0;
static __thread int tls_pinned = 0;
static __thread int tls_kq = -1;

/* Shared IOSurface pools for V3 (Unity direct 1-CB/frame + Flinger fallback) */
static pthread_mutex_t direct_mu = PTHREAD_MUTEX_INITIALIZER;
static IOSurfaceRef g_flinger_surfs[FLINGER_SLOTS] = {NULL, NULL, NULL};
static int g_flinger_w = 0, g_flinger_h = 0;
static uint32_t g_flinger_gen = 0;
static int g_flinger_next = 0;
static int g_flinger_presented = -1;

static IOSurfaceRef g_unity_surfs[UNITY_SLOTS] = {NULL, NULL, NULL, NULL};
static int g_unity_w = 0, g_unity_h = 0;
static uint32_t g_unity_gen = 0;
static _Atomic int g_unity_presented = -1;
static _Atomic int g_fastcap_unity_slot = -1;
static _Atomic int g_fastcap_started = 0;
static char g_fastcap_sock_path[512] = {0};

static int g_present_src = PRESENT_SRC_NONE;
static int g_present_slot = -1;
static uint32_t g_present_gen = 0;
static int g_present_flipped = 0;
static int g_present_has_frame = 0;
static int g_v3_pure_unity_streak = 0;
static int g_direct_committed_slot = -1;
static uint32_t g_direct_committed_gen = 0;
static uint64_t g_imm_anchor_ns = 0;
static _Atomic int g_direct_active = 0;
static _Atomic int g_logged_unity_direct = 0;
static _Atomic int g_logged_flinger_direct = 0;
static _Atomic uint64_t g_unity_pub_count = 0;
static _Atomic uint64_t g_present_count = 0;

/* Lock-free frametime telemetry ring (zero runtime overhead; queried via fastcap.sock) */
#define FT_RING_N 2048
#define FT_RING_MASK (FT_RING_N - 1)
static uint32_t g_uft_us[FT_RING_N];
static uint32_t g_pft_us[FT_RING_N];
static uint32_t g_pwork_us[FT_RING_N];
static uint32_t g_uflush_us[FT_RING_N];
static uint32_t g_usync_us[FT_RING_N];
static uint32_t g_uswap_dt_us[FT_RING_N];
static _Atomic uint32_t g_uft_head = 0;
static _Atomic uint32_t g_pft_head = 0;
static _Atomic uint32_t g_uswap_head = 0;
static _Atomic uint64_t g_uft_last_ns = 0;
static _Atomic uint64_t g_pft_last_ns = 0;
static _Atomic uint64_t g_uswap_last_ns = 0;

/* Tiny CPU overlay sublayer state (e.g. 30x30 YSDK floating icon, 0.000 ms GPU in apksim) */
static IOSurfaceRef g_ov_surf = NULL;
static int g_ov_w = 0, g_ov_h = 0;
static int g_ov_visible = 0;
static float g_ov_x0 = 0, g_ov_y0 = 0, g_ov_x1 = 0, g_ov_y1 = 0;
static float g_ov_u0 = 0, g_ov_v0 = 0, g_ov_u1 = 1, g_ov_v1 = 1;
static uint32_t g_ov_ver = 0;
static uint32_t g_ov_applied_ver = 0;

/* Optional env-gated Metal CommandBuffer profiler (APKSIM_MTL_PROF=1 only, zero overhead when off) */
static pthread_mutex_t prof_mu = PTHREAD_MUTEX_INITIALIZER;
typedef struct {
    char tname[32];
    uint64_t cbs;
    uint64_t rpasses;
    uint64_t blits;
    double gpu_ms;
    double kern_ms;
} ProfBucket;
static ProfBucket g_prof[8];
static int g_prof_n = 0;
static uint64_t g_prof_last_ns = 0;

static void (*orig_cb_commit)(id, SEL) = NULL;
static id (*orig_cb_rce)(id, SEL, id) = NULL;
static id (*orig_cb_bce)(id, SEL) = NULL;
static char kProfRceKey, kProfBceKey;

static ProfBucket *prof_bucket(const char *name) {
    for (int i = 0; i < g_prof_n; i++) {
        if (strcmp(g_prof[i].tname, name) == 0) return &g_prof[i];
    }
    if (g_prof_n < 8) {
        ProfBucket *b = &g_prof[g_prof_n++];
        memset(b, 0, sizeof(*b));
        strncpy(b->tname, name, sizeof(b->tname) - 1);
        return b;
    }
    return &g_prof[7];
}

static id hooked_cb_rce(id self, SEL _cmd, id desc) {
    NSNumber *n = objc_getAssociatedObject(self, &kProfRceKey);
    objc_setAssociatedObject(self, &kProfRceKey, @(n.intValue + 1), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return orig_cb_rce(self, _cmd, desc);
}

static id hooked_cb_bce(id self, SEL _cmd) {
    NSNumber *n = objc_getAssociatedObject(self, &kProfBceKey);
    objc_setAssociatedObject(self, &kProfBceKey, @(n.intValue + 1), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return orig_cb_bce(self, _cmd);
}

static void hooked_cb_commit(id self, SEL _cmd) {
    char tname[32] = {0};
    pthread_getname_np(pthread_self(), tname, sizeof(tname));
    if (!tname[0]) strcpy(tname, "Flinger");
    int rp = [objc_getAssociatedObject(self, &kProfRceKey) intValue];
    int bl = [objc_getAssociatedObject(self, &kProfBceKey) intValue];
    NSString *tn = [NSString stringWithUTF8String:tname];
    [(id<MTLCommandBuffer>)self addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        double gms = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : 0.0;
        double kms = (cb.kernelEndTime > cb.kernelStartTime) ? (cb.kernelEndTime - cb.kernelStartTime) * 1000.0 : 0.0;
        struct timespec ts; clock_gettime(CLOCK_UPTIME_RAW, &ts);
        uint64_t now = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
        pthread_mutex_lock(&prof_mu);
        ProfBucket *b = prof_bucket([tn UTF8String]);
        b->cbs++; b->rpasses += (uint64_t)rp; b->blits += (uint64_t)bl;
        b->gpu_ms += gms; b->kern_ms += kms;
        if (g_prof_last_ns == 0) g_prof_last_ns = now;
        if (now - g_prof_last_ns >= 3000000000ULL) {
            double sec = (double)(now - g_prof_last_ns) / 1e9;
            fprintf(stderr, "[mtl-prof %.2fs]\n", sec);
            for (int i = 0; i < g_prof_n; i++) {
                ProfBucket *x = &g_prof[i];
                if (x->cbs == 0) continue;
                fprintf(stderr, "  %-22s cbs=%4llu (%.1f/s) rpass/cb=%.1f blit/cb=%.1f gpu=%.2fms (%.3fms/cb, %.2f%% GPU) kern=%.3fms/cb\n",
                        x->tname, x->cbs, x->cbs / sec, (double)x->rpasses / x->cbs, (double)x->blits / x->cbs,
                        x->gpu_ms, x->gpu_ms / x->cbs, x->gpu_ms / (sec * 10.0), x->kern_ms / x->cbs);
                x->cbs = 0; x->rpasses = 0; x->blits = 0; x->gpu_ms = 0; x->kern_ms = 0;
            }
            g_prof_last_ns = now;
        }
        pthread_mutex_unlock(&prof_mu);
    }];
    orig_cb_commit(self, _cmd);
}

static void on_fork_child_reset_crash_signals(void) {
    /*
     * In a multithreaded macOS apksim_engine process, SDK diagnostics (e.g. Bugly
     * Runtime.exec -> UNIXProcess.forkAndExec) call fork(). If the forked child
     * hits SIGSEGV before execve(), inheriting libunity.so's SIGSEGV handler spins
     * forever inside libunwindstack at 100% of a Super core (+10~14 W!).
     * Resetting fatal crash signals to SIG_DFL is 100% POSIX async-signal-safe,
     * has zero impact on any successful fork()+execve() (execve resets handlers
     * anyway), and guarantees a crashing forked child terminates immediately.
     */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = SIG_DFL;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGABRT, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
    sigaction(SIGTRAP, &sa, NULL);
    sigaction(SIGPIPE, &sa, NULL);
}

static void ensure_sigpipe_ignored(void) {
    /*
     * Google apksim embeds host ART (libart.dylib) which installs a fatal
     * HandleUnexpectedSignalLinux handler for SIGPIPE during Runtime::Init.
     * Unlike real Android (where Zygote sets SIGPIPE to SIG_IGN), any write to
     * a peer-closed socket/pipe in a host thread (e.g. control.sock/IPC) without
     * SO_NOSIGPIPE aborts the entire apksim_engine process with Fatal signal 13.
     * Overriding SIGPIPE to SIG_IGN after ART init restores standard POSIX EPIPE
     * semantics across all host threads.
     */
    struct sigaction cur;
    if (sigaction(SIGPIPE, NULL, &cur) == 0 &&
        (cur.sa_flags & SA_SIGINFO) == 0 &&
        cur.sa_handler == SIG_IGN) {
        return;
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = SIG_IGN;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGPIPE, &sa, NULL) == 0) {
        fprintf(stderr, "[apksim-opt] SIGPIPE set to SIG_IGN (preventing fatal ART SIGPIPE abort)\n");
    }
}

__attribute__((constructor))
static void install_fork_child_guard(void) {
    pthread_atfork(NULL, NULL, on_fork_child_reset_crash_signals);
}

__attribute__((constructor))
static void maybe_init_mtl_prof(void) {
    const char *env = getenv("APKSIM_MTL_PROF");
    if (!env || env[0] != '1') return;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        Class cls = object_getClass(cb);
        Method m1 = class_getInstanceMethod(cls, @selector(commit));
        Method m2 = class_getInstanceMethod(cls, @selector(renderCommandEncoderWithDescriptor:));
        Method m3 = class_getInstanceMethod(cls, @selector(blitCommandEncoder));
        if (m1) { orig_cb_commit = (void(*)(id,SEL))method_getImplementation(m1); method_setImplementation(m1, (IMP)hooked_cb_commit); }
        if (m2) { orig_cb_rce = (id(*)(id,SEL,id))method_getImplementation(m2); method_setImplementation(m2, (IMP)hooked_cb_rce); }
        if (m3) { orig_cb_bce = (id(*)(id,SEL))method_getImplementation(m3); method_setImplementation(m3, (IMP)hooked_cb_bce); }
        fprintf(stderr, "[mtl-prof] hooked %s\n", class_getName(cls));
    }
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int parse_fps_env(const char *name, int fallback) {
    const char *env = getenv(name);
    if (env && env[0]) {
        int v = (int)strtol(env, NULL, 10);
        if (v >= 1 && v <= 240) return v;
    }
    return fallback;
}

static int get_max_fps_int(void) {
    static int cached = 0;
    if (!cached) cached = parse_fps_env("APKSIM_MAX_FPS", 60);
    return cached;
}

static int get_minimized_fps_int(void) {
    static int cached = 0;
    if (!cached) {
        int max_fps = get_max_fps_int();
        int min_fps = parse_fps_env("APKSIM_MINIMIZED_FPS", 15);
        cached = (min_fps < max_fps) ? min_fps : max_fps;
    }
    return cached;
}

static int get_idle_fps_default(void) {
    static int cached = 0;
    if (!cached) {
        int max_fps = get_max_fps_int();
        int idle_fps = parse_fps_env("APKSIM_IDLE_FPS", 5);
        cached = (idle_fps < max_fps) ? idle_fps : max_fps;
    }
    return cached;
}

static int compute_effective_fps(int is_min, int idle_fps) {
    int base = is_min ? get_minimized_fps_int() : get_max_fps_int();
    if (idle_fps > 0 && idle_fps < base) return idle_fps;
    return base;
}

static void sync_app_nap_activity(void) {
    int is_min = atomic_load_explicit(&g_minimized, memory_order_relaxed);
    int idle_fps = atomic_load_explicit(&g_idle_fps, memory_order_relaxed);
    int want_active = (!is_min && idle_fps == 0) ? 1 : 0;
    pthread_mutex_lock(&app_nap_mu);
    if (want_active && g_app_nap_token == nil) {
        @autoreleasepool {
            /* Include NSActivityLatencyCritical while visible & active so macOS does not
               clamp non-frontmost visible windows to PRI 20T (which throttles 60 FPS -> 16.5 FPS).
               Released immediately upon minimize or ALAS idle so App Nap saves full power. */
            NSActivityOptions opts = NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical;
            g_app_nap_token = [[NSProcessInfo processInfo]
                beginActivityWithOptions:opts
                                  reason:@"apksim visible 60 FPS frame pacing"];
        }
        fprintf(stderr, "[apksim-opt] App Nap + background throttle disabled (visible active -> stable 60 FPS)\n");
    } else if (!want_active && g_app_nap_token != nil) {
        @autoreleasepool {
            [[NSProcessInfo processInfo] endActivity:g_app_nap_token];
            g_app_nap_token = nil;
        }
        fprintf(stderr, "[apksim-opt] App Nap allowed (minimized/idle -> ultra-low power)\n");
    }
    pthread_mutex_unlock(&app_nap_mu);
}

static void set_idle_fps(int fps, const char *reason) {
    int max_fps = get_max_fps_int();
    if (fps < 0) fps = 0;
    if (fps > max_fps) fps = max_fps;
    int prev = atomic_exchange_explicit(&g_idle_fps, fps, memory_order_acq_rel);
    if (prev != fps) {
        if (fps == 0 || (prev > 0 && fps > prev)) {
            pthread_mutex_lock(&sdl_mu);
            sdl_last_ns = 0;
            pthread_mutex_unlock(&sdl_mu);
        }
        sync_app_nap_activity();
        int is_min = atomic_load_explicit(&g_minimized, memory_order_relaxed);
        int eff = compute_effective_fps(is_min, fps);
        if (fps > 0) {
            fprintf(stderr, "[apksim-opt] idle FPS override (%s) -> %d FPS (effective %d FPS)\n",
                    reason, fps, eff);
        } else {
            fprintf(stderr, "[apksim-opt] idle FPS cleared (%s) -> restoring %d FPS\n",
                    reason, eff);
        }
    }
}

static int iosurface_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("APKSIM_SDL_IOSURFACE");
        cached = (!env || env[0] != '0') ? 1 : 0;
    }
    return cached;
}

static int perf_cores_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("APKSIM_PREFER_PERF_CORES");
        cached = (!env || env[0] != '0') ? 1 : 0;
    }
    return cached;
}

static void pin_current_thread_perf_cores(void) {
    if (tls_pinned || !perf_cores_enabled()) return;
    tls_pinned = 1;
    char name[64] = {0};
    pthread_getname_np(pthread_self(), name, sizeof(name));
    /* Per-thread QOS_CLASS_BACKGROUND schedules 100% on Apple Silicon Performance cores
       (0% Super cores, ~30x lower power) without process-wide timer coalescing! */
    pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
    fprintf(stderr, "[apksim-opt] pinned thread '%s' -> QOS_CLASS_BACKGROUND (Performance cores)\n",
            name[0] ? name : "main");
}

static void sync_main_thread_qos(int minimized) {
    if (!perf_cores_enabled()) return;
    static int last_min = -1;
    if (!pthread_main_np() || last_min == minimized) return;
    last_min = minimized;
    pthread_set_qos_class_self_np(minimized ? QOS_CLASS_BACKGROUND : QOS_CLASS_USER_INTERACTIVE, 0);
}

static void precise_sleep_ns(uint64_t ns, int allow_coalesce) {
    (void)allow_coalesce;
    if (ns == 0) return;
    if (tls_kq < 0) tls_kq = kqueue();
    if (tls_kq >= 0) {
        struct kevent64_s kev;
        /* Always use NOTE_CRITICAL: under QOS_CLASS_BACKGROUND, XNU adds a +200ms
           background coalescing penalty to non-critical EVFILT_TIMERs, which turns
           15 FPS (66.7ms) into 3.8 FPS (266.7ms). At 15/5 FPS, NOTE_CRITICAL adds
           only 15/5 wakeups/s while guaranteeing exact frame pacing. */
        EV_SET64(&kev, 1, EVFILT_TIMER, EV_ADD | EV_ONESHOT,
                 NOTE_NSECONDS | NOTE_CRITICAL, (int64_t)ns, 0, 0, 0);
        if (kevent64(tls_kq, &kev, 1, &kev, 1, 0, NULL) >= 0) return;
    }
    struct timespec req = {(time_t)(ns / 1000000000ULL), (long)(ns % 1000000000ULL)}, rem;
    while (nanosleep(&req, &rem) == -1) req = rem;
}

/* ========================================================================= */
/* P0: Zero-copy IOSurface fast screenshot server (fastcap.sock)             */
/* Eliminates droidsim-ctl's 589ms/frame CPU zlib PNG encoding (~33% CPU!)   */
/* ========================================================================= */

static int write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, buf + off, len - off, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

static void put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)(v);
}

static void bgra_row_to_rgb_neon(const uint8_t *src, uint8_t *dst, int w) {
    int x = 0;
#ifdef __aarch64__
    for (; x + 16 <= w; x += 16) {
        uint8x16x4_t bgra = vld4q_u8(src + (size_t)x * 4);
        uint8x16x3_t rgb;
        rgb.val[0] = bgra.val[2];
        rgb.val[1] = bgra.val[1];
        rgb.val[2] = bgra.val[0];
        vst3q_u8(dst + (size_t)x * 3, rgb);
    }
#endif
    for (; x < w; x++) {
        dst[x * 3 + 0] = src[x * 4 + 2];
        dst[x * 3 + 1] = src[x * 4 + 1];
        dst[x * 3 + 2] = src[x * 4 + 0];
    }
}

static void bgra_row_to_rgba_neon(const uint8_t *src, uint8_t *dst, int w) {
    int x = 0;
#ifdef __aarch64__
    for (; x + 16 <= w; x += 16) {
        uint8x16x4_t bgra = vld4q_u8(src + (size_t)x * 4);
        uint8x16x4_t rgba;
        rgba.val[0] = bgra.val[2];
        rgba.val[1] = bgra.val[1];
        rgba.val[2] = bgra.val[0];
        rgba.val[3] = vdupq_n_u8(255);
        vst4q_u8(dst + (size_t)x * 4, rgba);
    }
#endif
    for (; x < w; x++) {
        dst[x * 4 + 0] = src[x * 4 + 2];
        dst[x * 4 + 1] = src[x * 4 + 1];
        dst[x * 4 + 2] = src[x * 4 + 0];
        dst[x * 4 + 3] = 255;
    }
}

static void handle_fastcap_client(int cfd) {
    int one = 1;
    setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    struct timeval tv = {2, 0};
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    char cmd[64] = {0};
    ssize_t rn = recv(cfd, cmd, sizeof(cmd) - 1, 0);
    if (rn <= 0) return;

    /* P4: Adaptive idle FPS control over fastcap.sock (IDLE [fps], ACTIVE, STATUS) */
    if (strncmp(cmd, "IDLE", 4) == 0) {
        int req_fps = get_idle_fps_default();
        const char *p = cmd + 4;
        while (*p == ' ' || *p == '\t') p++;
        if (*p >= '0' && *p <= '9') {
            req_fps = (int)strtol(p, NULL, 10);
        }
        set_idle_fps(req_fps, "fastcap.sock");
        int eff = compute_effective_fps(atomic_load_explicit(&g_minimized, memory_order_relaxed),
                                        atomic_load_explicit(&g_idle_fps, memory_order_relaxed));
        char resp[48];
        int n = snprintf(resp, sizeof(resp), "OK %d\n", eff);
        if (n > 0) write_all_fd(cfd, (const uint8_t *)resp, (size_t)n);
        return;
    }
    if (strncmp(cmd, "ACTIVE", 6) == 0) {
        set_idle_fps(0, "fastcap.sock");
        int eff = compute_effective_fps(atomic_load_explicit(&g_minimized, memory_order_relaxed),
                                        atomic_load_explicit(&g_idle_fps, memory_order_relaxed));
        char resp[48];
        int n = snprintf(resp, sizeof(resp), "OK %d\n", eff);
        if (n > 0) write_all_fd(cfd, (const uint8_t *)resp, (size_t)n);
        return;
    }
    if (strncmp(cmd, "MINIMIZE", 8) == 0) {
        if (atomic_load_explicit(&g_minimized, memory_order_relaxed)) {
            write_all_fd(cfd, (const uint8_t *)"OK already\n", 11);
            return;
        }
        @autoreleasepool {
            dispatch_async(dispatch_get_main_queue(), ^{
                @autoreleasepool {
                    NSWindow *win = nil;
                    pthread_mutex_lock(&calayer_mu);
                    if (g_active_io_ren) win = g_active_io_ren->ns_window;
                    pthread_mutex_unlock(&calayer_mu);
                    if (!win) {
                        for (NSWindow *w in [[NSApplication sharedApplication] windows]) {
                            if ([w isVisible] && ![w isMiniaturized]) {
                                win = w;
                                break;
                            }
                        }
                    }
                    if (win && ![win isMiniaturized]) {
                        [win miniaturize:nil];
                    } else if (!win) {
                        [[NSApplication sharedApplication] hide:nil];
                    }
                }
            });
        }
        write_all_fd(cfd, (const uint8_t *)"OK\n", 3);
        return;
    }
    if (strncmp(cmd, "HIDE", 4) == 0) {
        if (atomic_load_explicit(&g_minimized, memory_order_relaxed)) {
            write_all_fd(cfd, (const uint8_t *)"OK already\n", 11);
            return;
        }
        @autoreleasepool {
            dispatch_async(dispatch_get_main_queue(), ^{
                @autoreleasepool {
                    [[NSApplication sharedApplication] hide:nil];
                }
            });
        }
        write_all_fd(cfd, (const uint8_t *)"OK\n", 3);
        return;
    }
    if (strncmp(cmd, "RESTORE", 7) == 0) {
        @autoreleasepool {
            dispatch_async(dispatch_get_main_queue(), ^{
                @autoreleasepool {
                    if ([[NSApplication sharedApplication] isHidden]) {
                        [[NSApplication sharedApplication] unhideWithoutActivation];
                    }
                    NSWindow *win = nil;
                    pthread_mutex_lock(&calayer_mu);
                    if (g_active_io_ren) win = g_active_io_ren->ns_window;
                    pthread_mutex_unlock(&calayer_mu);
                    if (!win) {
                        for (NSWindow *w in [[NSApplication sharedApplication] windows]) {
                            if ([w isMiniaturized]) {
                                win = w;
                                break;
                            }
                        }
                    }
                    if (win && [win isMiniaturized]) {
                        [win deminiaturize:nil];
                    }
                }
            });
        }
        write_all_fd(cfd, (const uint8_t *)"OK\n", 3);
        return;
    }
    if (strncmp(cmd, "STATUS", 6) == 0) {
        int is_min = atomic_load_explicit(&g_minimized, memory_order_relaxed);
        int idle_fps = atomic_load_explicit(&g_idle_fps, memory_order_relaxed);
        int eff = compute_effective_fps(is_min, idle_fps);
        uint64_t uf = atomic_load_explicit(&g_unity_pub_count, memory_order_relaxed);
        uint64_t pf = atomic_load_explicit(&g_present_count, memory_order_relaxed);
        char resp[192];
        int n = snprintf(resp, sizeof(resp), "fps=%d max=%d min=%d idle=%d minimized=%d uframes=%llu pframes=%llu\n",
                         eff, get_max_fps_int(), get_minimized_fps_int(), idle_fps, is_min,
                         (unsigned long long)uf, (unsigned long long)pf);
        if (n > 0) write_all_fd(cfd, (const uint8_t *)resp, (size_t)n);
        return;
    }
    if (strncmp(cmd, "RESET_FT", 8) == 0) {
        atomic_store_explicit(&g_uft_head, 0, memory_order_release);
        atomic_store_explicit(&g_pft_head, 0, memory_order_release);
        atomic_store_explicit(&g_uswap_head, 0, memory_order_release);
        atomic_store_explicit(&g_uft_last_ns, 0, memory_order_release);
        atomic_store_explicit(&g_pft_last_ns, 0, memory_order_release);
        atomic_store_explicit(&g_uswap_last_ns, 0, memory_order_release);
        write_all_fd(cfd, (const uint8_t *)"OK\n", 3);
        return;
    }
    if (strncmp(cmd, "FRAMETIMES", 10) == 0) {
        uint32_t uh = atomic_load_explicit(&g_uft_head, memory_order_acquire);
        uint32_t ph = atomic_load_explicit(&g_pft_head, memory_order_acquire);
        uint32_t sh = atomic_load_explicit(&g_uswap_head, memory_order_acquire);
        uint32_t un = (uh < FT_RING_N) ? uh : FT_RING_N;
        uint32_t pn = (ph < FT_RING_N) ? ph : FT_RING_N;
        uint32_t sn = (sh < FT_RING_N) ? sh : FT_RING_N;
        uint32_t us = uh - un, ps = ph - pn, ss = sh - sn;
        size_t cap = 65536;
        char *buf = (char *)malloc(cap);
        if (buf) {
            size_t pos = 0;
            pos += (size_t)snprintf(buf + pos, cap - pos, "u:");
            for (uint32_t i = 0; i < un && pos + 16 < cap; i++)
                pos += (size_t)snprintf(buf + pos, cap - pos, i ? ",%u" : "%u", g_uft_us[(us + i) & FT_RING_MASK]);
            pos += (size_t)snprintf(buf + pos, cap - pos, "\np:");
            for (uint32_t i = 0; i < pn && pos + 16 < cap; i++)
                pos += (size_t)snprintf(buf + pos, cap - pos, i ? ",%u" : "%u", g_pft_us[(ps + i) & FT_RING_MASK]);
            pos += (size_t)snprintf(buf + pos, cap - pos, "\nw:");
            for (uint32_t i = 0; i < pn && pos + 16 < cap; i++)
                pos += (size_t)snprintf(buf + pos, cap - pos, i ? ",%u" : "%u", g_pwork_us[(ps + i) & FT_RING_MASK]);
            pos += (size_t)snprintf(buf + pos, cap - pos, "\nsdt:");
            for (uint32_t i = 0; i < sn && pos + 16 < cap; i++)
                pos += (size_t)snprintf(buf + pos, cap - pos, i ? ",%u" : "%u", g_uswap_dt_us[(ss + i) & FT_RING_MASK]);
            pos += (size_t)snprintf(buf + pos, cap - pos, "\nfl:");
            for (uint32_t i = 0; i < sn && pos + 16 < cap; i++)
                pos += (size_t)snprintf(buf + pos, cap - pos, i ? ",%u" : "%u", g_uflush_us[(ss + i) & FT_RING_MASK]);
            pos += (size_t)snprintf(buf + pos, cap - pos, "\nsy:");
            for (uint32_t i = 0; i < sn && pos + 16 < cap; i++)
                pos += (size_t)snprintf(buf + pos, cap - pos, i ? ",%u" : "%u", g_usync_us[(ss + i) & FT_RING_MASK]);
            pos += (size_t)snprintf(buf + pos, cap - pos, "\n");
            write_all_fd(cfd, (const uint8_t *)buf, pos);
            free(buf);
        }
        return;
    }

    int want_png0 = (strncmp(cmd, "PNG0", 4) == 0);
    int want_rgba = (strncmp(cmd, "RGBA", 4) == 0);
    if (!want_png0 && !want_rgba) return;

    IOSurfaceRef surf = NULL;
    int w = 0, h = 0, flipped = 0, pinned_u = -1;

    pthread_mutex_lock(&direct_mu);
    if (atomic_load_explicit(&g_direct_active, memory_order_acquire)) {
        if (g_present_src == PRESENT_SRC_UNITY &&
            g_present_gen == g_unity_gen &&
            g_present_slot >= 0 && g_present_slot < UNITY_SLOTS &&
            g_unity_surfs[g_present_slot]) {
            surf = g_unity_surfs[g_present_slot];
            w = g_unity_w;
            h = g_unity_h;
            flipped = g_present_flipped;
            pinned_u = g_present_slot;
            atomic_store_explicit(&g_fastcap_unity_slot, pinned_u, memory_order_release);
            CFRetain(surf);
        } else if (g_present_src == PRESENT_SRC_FLINGER &&
                   g_present_gen == g_flinger_gen &&
                   g_present_slot >= 0 && g_present_slot < FLINGER_SLOTS &&
                   g_flinger_surfs[g_present_slot]) {
            surf = g_flinger_surfs[g_present_slot];
            w = g_flinger_w;
            h = g_flinger_h;
            flipped = g_present_flipped;
            CFRetain(surf);
        }
    }
    pthread_mutex_unlock(&direct_mu);

    if (!surf || w <= 0 || h <= 0) {
        uint32_t zero = 0;
        write_all_fd(cfd, (const uint8_t *)&zero, 4);
        if (surf) CFRelease(surf);
        return;
    }

    static uint8_t *s_raw = NULL;
    static size_t s_raw_cap = 0;
    static uint8_t *s_out = NULL;
    static size_t s_out_cap = 0;

    IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL);
    const uint8_t *base = (const uint8_t *)IOSurfaceGetBaseAddress(surf);
    size_t bpr = IOSurfaceGetBytesPerRow(surf);

    if (want_rgba) {
        size_t pix_len = (size_t)w * (size_t)h * 4ULL;
        size_t total_len = 16ULL + pix_len;
        if (s_out_cap < total_len) {
            uint8_t *nb = (uint8_t *)realloc(s_out, total_len);
            if (nb) { s_out = nb; s_out_cap = total_len; }
        }
        if (s_out && s_out_cap >= total_len && base) {
            uint32_t hdr[4] = {(uint32_t)w, (uint32_t)h, 1U, 0U};
            memcpy(s_out, hdr, 16);
            uint8_t *dst = s_out + 16;
            for (int y = 0; y < h; y++) {
                int sy = flipped ? (h - 1 - y) : y;
                bgra_row_to_rgba_neon(base + (size_t)sy * bpr, dst + (size_t)y * (size_t)w * 4ULL, w);
            }
            IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
            if (pinned_u >= 0) atomic_store_explicit(&g_fastcap_unity_slot, -1, memory_order_release);
            CFRelease(surf);

            uint32_t len32 = (uint32_t)total_len;
            if (write_all_fd(cfd, (const uint8_t *)&len32, 4) == 0) {
                write_all_fd(cfd, s_out, total_len);
            }
            return;
        }
    } else {
        /* PNG0: 100% standard RFC-2083 24-bit RGB PNG with zlib level=0 (store-only, ~1.5 ms CPU!) */
        size_t stride = 1ULL + (size_t)w * 3ULL;
        size_t raw_len = stride * (size_t)h;
        if (s_raw_cap < raw_len) {
            uint8_t *nb = (uint8_t *)realloc(s_raw, raw_len);
            if (nb) { s_raw = nb; s_raw_cap = raw_len; }
        }
        uLongf z_bound = compressBound((uLong)raw_len);
        size_t png_cap = 8 + 25 + 12 + (size_t)z_bound + 12;
        if (s_out_cap < png_cap) {
            uint8_t *nb = (uint8_t *)realloc(s_out, png_cap);
            if (nb) { s_out = nb; s_out_cap = png_cap; }
        }
        if (s_raw && s_raw_cap >= raw_len && s_out && s_out_cap >= png_cap && base) {
            for (int y = 0; y < h; y++) {
                int sy = flipped ? (h - 1 - y) : y;
                uint8_t *row = s_raw + (size_t)y * stride;
                row[0] = 0; /* PNG filter: None */
                bgra_row_to_rgb_neon(base + (size_t)sy * bpr, row + 1, w);
            }
            IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
            if (pinned_u >= 0) atomic_store_explicit(&g_fastcap_unity_slot, -1, memory_order_release);
            CFRelease(surf);

            static const uint8_t png_sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
            uint8_t *p = s_out;
            memcpy(p, png_sig, 8); p += 8;

            /* IHDR chunk */
            put_be32(p, 13); p += 4;
            uint8_t *ihdr_start = p;
            memcpy(p, "IHDR", 4); p += 4;
            put_be32(p, (uint32_t)w); p += 4;
            put_be32(p, (uint32_t)h); p += 4;
            p[0] = 8; /* bit depth */
            p[1] = 2; /* color type: truecolor RGB */
            p[2] = 0; p[3] = 0; p[4] = 0;
            p += 5;
            uLong crc = crc32(0L, Z_NULL, 0);
            crc = crc32(crc, ihdr_start, 17);
            put_be32(p, (uint32_t)crc); p += 4;

            /* IDAT chunk (zlib level=0 store-only) */
            uint8_t *idat_len_p = p; p += 4;
            uint8_t *idat_start = p;
            memcpy(p, "IDAT", 4); p += 4;
            uLongf z_len = z_bound;
            if (compress2(p, &z_len, s_raw, (uLong)raw_len, Z_NO_COMPRESSION) == Z_OK) {
                put_be32(idat_len_p, (uint32_t)z_len);
                p += z_len;
                crc = crc32(0L, Z_NULL, 0);
                crc = crc32(crc, idat_start, (uInt)(4 + z_len));
                put_be32(p, (uint32_t)crc); p += 4;

                /* IEND chunk */
                static const uint8_t iend[12] = {0,0,0,0, 'I','E','N','D', 0xAE,0x42,0x60,0x82};
                memcpy(p, iend, 12); p += 12;

                size_t png_len = (size_t)(p - s_out);
                uint32_t len32 = (uint32_t)png_len;
                if (write_all_fd(cfd, (const uint8_t *)&len32, 4) == 0) {
                    write_all_fd(cfd, s_out, png_len);
                }
                return;
            }
            uint32_t zero = 0;
            write_all_fd(cfd, (const uint8_t *)&zero, 4);
            return;
        }
    }

    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
    if (pinned_u >= 0) atomic_store_explicit(&g_fastcap_unity_slot, -1, memory_order_release);
    CFRelease(surf);
    uint32_t zero = 0;
    write_all_fd(cfd, (const uint8_t *)&zero, 4);
}

static void fastcap_cleanup_atexit(void) {
    if (g_fastcap_sock_path[0]) {
        unlink(g_fastcap_sock_path);
    }
}

static void *fastcap_server_main(void *arg) {
    (void)arg;
    pthread_setname_np("apksim-fastcap");
    if (perf_cores_enabled()) {
        /* Lowest intra-class Perf-core priority so fastcap never preempts UnityMain/GfxWorker */
        pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, -15);
    }
    int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0) return NULL;

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(g_fastcap_sock_path) >= sizeof(addr.sun_path)) {
        close(sfd);
        return NULL;
    }
    strncpy(addr.sun_path, g_fastcap_sock_path, sizeof(addr.sun_path) - 1);
    unlink(g_fastcap_sock_path);
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(sfd, 8) != 0) {
        close(sfd);
        return NULL;
    }
    atexit(fastcap_cleanup_atexit);
    ensure_sigpipe_ignored();
    fprintf(stderr, "[apksim-opt] zero-copy IOSurface fastcap server listening on %s\n", g_fastcap_sock_path);

    for (;;) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        handle_fastcap_client(cfd);
        close(cfd);
    }
    close(sfd);
    return NULL;
}

static void maybe_start_fastcap_server(void) {
    if (atomic_exchange_explicit(&g_fastcap_started, 1, memory_order_acq_rel)) return;
    const char *env = getenv("APKSIM_FASTCAP_SOCK");
    if (env && env[0]) {
        snprintf(g_fastcap_sock_path, sizeof(g_fastcap_sock_path), "%s", env);
    } else {
        const char *home = getenv("HOME");
        if (!home || !home[0]) return;
        const char *pkg = getenv("APKSIM_PKG");
        if (!pkg || !pkg[0]) pkg = "com.tencent.tmgp.bilibili.blhx";
        snprintf(g_fastcap_sock_path, sizeof(g_fastcap_sock_path), "%s/.apksim/run/%s/fastcap.sock", home, pkg);
    }
    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_create(&th, &attr, fastcap_server_main, NULL);
    pthread_attr_destroy(&attr);
}

static IOSurfaceRef make_bgra_iosurface(int w, int h) {
    size_t bpr = ((size_t)w * 4 + 63) & ~(size_t)63;
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(w),
        (id)kIOSurfaceHeight: @(h),
        (id)kIOSurfaceBytesPerElement: @(4),
        (id)kIOSurfaceBytesPerRow: @(bpr),
        (id)kIOSurfaceAllocSize: @(bpr * (size_t)h),
        (id)kIOSurfacePixelFormat: @(0x42475241U), /* 'BGRA' */
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (surf) {
        IOSurfaceSetValue(surf, CFSTR("IOSurfaceColorSpace"), kCGColorSpaceSRGB);
    }
    return surf;
}

static void init_sdl(void) {
    if (real_present) return;
    const char *path = getenv("APKSIM_REAL_SDL2");
    if (!path || !path[0]) path = REAL_LIB_PATH;
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (!h) return;
    real_get_ver = (sdl_get_ver_fn)dlsym(h, "SDL_GetVersion");
    real_get_wminfo = (sdl_get_wminfo_fn)dlsym(h, "SDL_GetWindowWMInfo");
    real_get_winsize = (sdl_get_winsize_fn)dlsym(h, "SDL_GetWindowSize");
    real_create_win = (sdl_create_win_fn)dlsym(h, "SDL_CreateWindow");
    real_destroy_win = (sdl_destroy_win_fn)dlsym(h, "SDL_DestroyWindow");
    real_get_flags = (sdl_get_flags_fn)dlsym(h, "SDL_GetWindowFlags");
    real_create_ren = (sdl_create_ren_fn)dlsym(h, "SDL_CreateRenderer");
    real_destroy_ren = (sdl_destroy_ren_fn)dlsym(h, "SDL_DestroyRenderer");
    real_get_ren_info = (sdl_get_ren_info_fn)dlsym(h, "SDL_GetRendererInfo");
    real_get_ren_out = (sdl_get_ren_out_fn)dlsym(h, "SDL_GetRendererOutputSize");
    real_set_logsize = (sdl_set_logsize_fn)dlsym(h, "SDL_RenderSetLogicalSize");
    real_set_drawcol = (sdl_set_drawcol_fn)dlsym(h, "SDL_SetRenderDrawColor");
    real_ren_clear = (sdl_ren_clear_fn)dlsym(h, "SDL_RenderClear");
    real_create_tex = (sdl_create_tex_fn)dlsym(h, "SDL_CreateTexture");
    real_destroy_tex = (sdl_destroy_tex_fn)dlsym(h, "SDL_DestroyTexture");
    real_update_tex = (sdl_update_tex_fn)dlsym(h, "SDL_UpdateTexture");
    real_ren_copy = (sdl_ren_copy_fn)dlsym(h, "SDL_RenderCopy");
    real_present = (sdl_present_fn)dlsym(h, "SDL_RenderPresent");
    real_get_desktop_mode = (sdl_display_mode_fn)dlsym(h, "SDL_GetDesktopDisplayMode");
    real_get_current_mode = (sdl_display_mode_fn)dlsym(h, "SDL_GetCurrentDisplayMode");
    real_poll_ev = (sdl_poll_ev_fn)dlsym(h, "SDL_PollEvent");
    real_wait_ev = (sdl_wait_ev_fn)dlsym(h, "SDL_WaitEvent");
    real_wait_ev_to = (sdl_wait_ev_to_fn)dlsym(h, "SDL_WaitEventTimeout");
}

static void update_minimized_state(int minimized, const char *reason) {
    int prev = atomic_exchange_explicit(&g_minimized, minimized ? 1 : 0, memory_order_relaxed);
    sync_main_thread_qos(minimized ? 1 : 0);
    if (prev != (minimized ? 1 : 0)) {
        if (minimized) {
            pthread_mutex_lock(&direct_mu);
            g_direct_committed_slot = -1;
            g_imm_anchor_ns = 0;
            pthread_mutex_unlock(&direct_mu);
        }
        if (!minimized && atomic_load_explicit(&g_idle_fps, memory_order_relaxed) > 0) {
            /* User restored the window: immediately clear idle cap for full 60 FPS */
            set_idle_fps(0, reason);
        }
        sync_app_nap_activity();
        int eff = compute_effective_fps(minimized ? 1 : 0,
                                        atomic_load_explicit(&g_idle_fps, memory_order_relaxed));
        if (minimized) {
            fprintf(stderr, "[apksim-opt] window minimized (%s) -> auto-throttling to %d FPS\n",
                    reason, eff);
        } else {
            fprintf(stderr, "[apksim-opt] window restored (%s) -> restoring %d FPS\n",
                    reason, eff);
        }
    }
}

static void sync_flags_from_window(const char *reason) {
    void *win = atomic_load_explicit(&g_window, memory_order_relaxed);
    if (!win || !real_get_flags) return;
    uint32_t flags = real_get_flags(win);
    int is_min = (flags & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN)) != 0;
    update_minimized_state(is_min, reason);
}

static void inspect_sdl_event(const void *ev_ptr) {
    if (!ev_ptr) return;
    const SDL_WindowEvent_t *we = (const SDL_WindowEvent_t *)ev_ptr;
    if (we->type == SDL_MOUSEBUTTONDOWN_TYPE || we->type == SDL_KEYDOWN_TYPE) {
        if (atomic_load_explicit(&g_idle_fps, memory_order_relaxed) > 0) {
            set_idle_fps(0, "user_input");
        }
        return;
    }
    if (we->type != SDL_WINDOWEVENT_TYPE) return;
    if (we->event == SDL_WE_MINIMIZED) {
        update_minimized_state(1, "SDL_WINDOWEVENT_MINIMIZED");
    } else if (we->event == SDL_WE_HIDDEN) {
        update_minimized_state(1, "SDL_WINDOWEVENT_HIDDEN");
    } else if (we->event == SDL_WE_RESTORED) {
        update_minimized_state(0, "SDL_WINDOWEVENT_RESTORED");
    } else if (we->event == SDL_WE_SHOWN || we->event == SDL_WE_EXPOSED) {
        sync_flags_from_window("SDL_WINDOWEVENT_SHOWN");
    }
}

static int is_io_ren(const void *p) {
    return p && ((const IoRenderer *)p)->magic == IOSURF_MAGIC;
}

static int is_io_tex(const void *p) {
    return p && ((const IoTex *)p)->magic == IOTEX_MAGIC;
}

/* ========================================================================= */
/* Process-wide exported IPC queried by gpu_shim/libGLESv2.dylib             */
/* ========================================================================= */

__attribute__((visibility("default")))
int apksim_is_window_minimized(void) {
    return atomic_load_explicit(&g_minimized, memory_order_relaxed);
}

__attribute__((visibility("default")))
int apksim_is_throttled(void) {
    return atomic_load_explicit(&g_minimized, memory_order_relaxed) ||
           (atomic_load_explicit(&g_idle_fps, memory_order_relaxed) > 0);
}

__attribute__((visibility("default")))
uint64_t apksim_target_period_ns(void) {
    int is_min = atomic_load_explicit(&g_minimized, memory_order_relaxed);
    int idle_fps = atomic_load_explicit(&g_idle_fps, memory_order_relaxed);
    int fps = compute_effective_fps(is_min, idle_fps);
    return 1000000000ULL / (uint64_t)fps;
}

/* Unity 4-slot direct IOSurface ring (enables 1 single Metal CommandBuffer per frame!) */
__attribute__((visibility("default")))
int apksim_sdl2_get_unity_iosurfaces(int w, int h, void **out_surfs, int max_slots, uint32_t *out_gen) {
    if (w <= 0 || h <= 0 || !out_surfs || max_slots < UNITY_SLOTS || !out_gen) return 0;
    if (!atomic_load_explicit(&g_io_renderer_active, memory_order_acquire)) return 0;

    pthread_mutex_lock(&direct_mu);
    if (g_unity_w != w || g_unity_h != h || !g_unity_surfs[0]) {
        @autoreleasepool {
            IOSurfaceRef news[UNITY_SLOTS];
            int ok = 1;
            for (int i = 0; i < UNITY_SLOTS; i++) {
                news[i] = make_bgra_iosurface(w, h);
                if (!news[i]) ok = 0;
            }
            if (!ok) {
                for (int i = 0; i < UNITY_SLOTS; i++) {
                    if (news[i]) CFRelease(news[i]);
                }
                pthread_mutex_unlock(&direct_mu);
                return 0;
            }
            for (int i = 0; i < UNITY_SLOTS; i++) {
                if (g_unity_surfs[i]) CFRelease(g_unity_surfs[i]);
                g_unity_surfs[i] = news[i];
            }
            g_unity_w = w;
            g_unity_h = h;
            g_unity_gen++;
            atomic_store_explicit(&g_unity_presented, -1, memory_order_release);
        }
    }
    for (int i = 0; i < UNITY_SLOTS; i++) {
        out_surfs[i] = (void *)g_unity_surfs[i];
    }
    *out_gen = g_unity_gen;
    pthread_mutex_unlock(&direct_mu);
    return UNITY_SLOTS;
}

__attribute__((visibility("default")))
int apksim_sdl2_unity_presented_slot(void) {
    return atomic_load_explicit(&g_unity_presented, memory_order_acquire);
}

__attribute__((visibility("default")))
int apksim_sdl2_fastcap_unity_slot(void) {
    return atomic_load_explicit(&g_fastcap_unity_slot, memory_order_acquire);
}

__attribute__((visibility("default")))
void apksim_sdl2_record_unity_swap(uint32_t flush_us, uint32_t sync_us) {
    uint64_t t = now_ns();
    uint64_t prev = atomic_exchange_explicit(&g_uswap_last_ns, t, memory_order_relaxed);
    if (prev != 0 && t > prev) {
        uint32_t idx = atomic_fetch_add_explicit(&g_uswap_head, 1, memory_order_relaxed);
        g_uswap_dt_us[idx & FT_RING_MASK] = (uint32_t)((t - prev) / 1000ULL);
        g_uflush_us[idx & FT_RING_MASK] = flush_us;
        g_usync_us[idx & FT_RING_MASK] = sync_us;
    }
}

static void record_present_ft_locked(uint64_t pres_start_ns) {
    uint64_t t_done = now_ns();
    uint64_t prev = atomic_exchange_explicit(&g_pft_last_ns, t_done, memory_order_relaxed);
    if (prev != 0 && t_done > prev) {
        uint32_t idx = atomic_fetch_add_explicit(&g_pft_head, 1, memory_order_relaxed);
        g_pft_us[idx & FT_RING_MASK] = (uint32_t)((t_done - prev) / 1000ULL);
        g_pwork_us[idx & FT_RING_MASK] = (uint32_t)((t_done - pres_start_ns) / 1000ULL);
    }
}

__attribute__((visibility("default")))
void apksim_sdl2_notify_flinger_fallback(void) {
    pthread_mutex_lock(&direct_mu);
    g_v3_pure_unity_streak = 0;
    g_direct_committed_slot = -1;
    g_imm_anchor_ns = 0;
    pthread_mutex_unlock(&direct_mu);
}

__attribute__((visibility("default")))
int apksim_sdl2_present_unity_immediate(int slot, uint32_t gen) {
    if (apksim_is_window_minimized()) return 0;
    IOSurfaceRef to_show = NULL;
    pthread_mutex_lock(&direct_mu);
    if (g_active_io_ren && g_v3_pure_unity_streak >= 2 &&
        gen == g_unity_gen && slot >= 0 && slot < UNITY_SLOTS && g_unity_surfs[slot]) {
        to_show = g_unity_surfs[slot];
        CFRetain(to_show);
        g_present_src = PRESENT_SRC_UNITY;
        g_present_slot = slot;
        g_present_gen = gen;
        g_present_flipped = 1;
        g_present_has_frame = 0;
        g_direct_committed_slot = slot;
        g_direct_committed_gen = gen;
        atomic_store_explicit(&g_unity_presented, slot, memory_order_release);
        atomic_store_explicit(&g_direct_active, 1, memory_order_release);
    }
    pthread_mutex_unlock(&direct_mu);
    if (!to_show) return 0;

    /* Fixed-phase micro-pacer (visible 60 FPS only): eliminates 12.8ms/20.6ms sawtooth
       judder by holding early-finishing frames <=5ms until the 16.67ms phase anchor,
       never delaying late frames. Zero extra CPU/GPU/power (shifts existing idle wait). */
    if (!apksim_is_throttled()) {
        uint64_t period = apksim_target_period_ns();
        uint64_t t_now = now_ns();
        if (g_imm_anchor_ns == 0 || t_now > g_imm_anchor_ns + period * 2) {
            g_imm_anchor_ns = t_now;
        } else {
            uint64_t target = g_imm_anchor_ns + period;
            if (t_now < target) {
                uint64_t wait_ns = target - t_now;
                if (wait_ns > 3000000ULL) {
                    /* Too far ahead of phase: gently pull anchor earlier instead of over-sleeping */
                    wait_ns = 3000000ULL;
                    g_imm_anchor_ns = t_now + wait_ns;
                } else {
                    g_imm_anchor_ns = target;
                }
                precise_sleep_ns(wait_ns, 0);
            } else {
                uint64_t late_ns = t_now - target;
                if (late_ns > 4000000ULL) {
                    g_imm_anchor_ns = t_now;
                } else {
                    g_imm_anchor_ns = target + (late_ns >> 2);
                }
            }
        }
    } else {
        g_imm_anchor_ns = 0;
    }

    uint64_t pres_start_ns = now_ns();
    int committed = 0;
    pthread_mutex_lock(&calayer_mu);
    IoRenderer *r = g_active_io_ren;
    if (r && r->content_layer) {
        @autoreleasepool {
            [CATransaction begin];
            [CATransaction setDisableActions:YES];
            if (r->cur_flipped != 1) {
                r->cur_flipped = 1;
                r->content_layer.transform = CATransform3DMakeScale(1.0, -1.0, 1.0);
            }
            r->content_layer.contents = (__bridge id)to_show;
            [CATransaction commit];
            [CATransaction flush];
        }
        record_present_ft_locked(pres_start_ns);
        committed = 1;
    }
    pthread_mutex_unlock(&calayer_mu);
    CFRelease(to_show);

    if (committed) {
        atomic_fetch_add_explicit(&g_unity_pub_count, 1, memory_order_relaxed);
        uint64_t t = now_ns();
        uint64_t prev = atomic_exchange_explicit(&g_uft_last_ns, t, memory_order_relaxed);
        if (prev != 0 && t > prev) {
            uint32_t idx = atomic_fetch_add_explicit(&g_uft_head, 1, memory_order_relaxed);
            g_uft_us[idx & FT_RING_MASK] = (uint32_t)((t - prev) / 1000ULL);
        }
    }
    return committed;
}

__attribute__((visibility("default")))
void apksim_sdl2_publish_unity_iosurface(int slot, uint32_t gen) {
    pthread_mutex_lock(&direct_mu);
    if (gen == g_unity_gen && slot >= 0 && slot < UNITY_SLOTS && g_unity_surfs[slot]) {
        if (g_v3_pure_unity_streak < 100) g_v3_pure_unity_streak++;
        if (!apksim_is_window_minimized() &&
            g_v3_pure_unity_streak >= 2 &&
            g_direct_committed_slot >= 0 && g_direct_committed_gen == gen) {
            /* Unity already presented the latest frame directly to CALayer; never
               overwrite it with an older Flinger-buffered frame. */
        } else {
            g_present_src = PRESENT_SRC_UNITY;
            g_present_slot = slot;
            g_present_gen = gen;
            g_present_flipped = 1;
            g_present_has_frame = 1;
            atomic_fetch_add_explicit(&g_unity_pub_count, 1, memory_order_relaxed);
            uint64_t t = now_ns();
            uint64_t prev = atomic_exchange_explicit(&g_uft_last_ns, t, memory_order_relaxed);
            if (prev != 0 && t > prev) {
                uint32_t idx = atomic_fetch_add_explicit(&g_uft_head, 1, memory_order_relaxed);
                g_uft_us[idx & FT_RING_MASK] = (uint32_t)((t - prev) / 1000ULL);
            }
        }
        atomic_store_explicit(&g_direct_active, 1, memory_order_release);
        if (!atomic_exchange_explicit(&g_logged_unity_direct, 1, memory_order_relaxed)) {
            fprintf(stderr, "[apksim-opt] V3 1-CB/frame Unity -> IOSurface -> CALayer zero-GPU Flinger active (%dx%d)\n",
                    g_unity_w, g_unity_h);
        }
    }
    pthread_mutex_unlock(&direct_mu);
}

/* Tiny CPU overlay sublayer (e.g. 30x30 YSDK floating icon, uploaded only on content change) */
__attribute__((visibility("default")))
void apksim_sdl2_update_small_overlay_pixels(const void *pixels, int w, int h, int is_bgra) {
    if (!pixels || w <= 0 || h <= 0 || w > 128 || h > 128) return;
    pthread_mutex_lock(&direct_mu);
    if (!g_ov_surf || g_ov_w != w || g_ov_h != h) {
        @autoreleasepool {
            if (g_ov_surf) CFRelease(g_ov_surf);
            g_ov_surf = make_bgra_iosurface(w, h);
            g_ov_w = g_ov_surf ? w : 0;
            g_ov_h = g_ov_surf ? h : 0;
        }
    }
    if (g_ov_surf) {
        IOSurfaceLock(g_ov_surf, 0, NULL);
        uint8_t *dst = (uint8_t *)IOSurfaceGetBaseAddress(g_ov_surf);
        size_t dst_bpr = IOSurfaceGetBytesPerRow(g_ov_surf);
        const uint8_t *src = (const uint8_t *)pixels;
        for (int y = 0; y < h; y++) {
            const uint32_t *srow = (const uint32_t *)(src + (size_t)y * (size_t)w * 4);
            uint32_t *drow = (uint32_t *)(dst + (size_t)y * dst_bpr);
            if (is_bgra) {
                memcpy(drow, srow, (size_t)w * 4);
            } else {
                for (int x = 0; x < w; x++) {
                    uint32_t p = srow[x];
                    drow[x] = (p & 0xFF00FF00U) | ((p & 0x00FF0000U) >> 16) | ((p & 0x000000FFU) << 16);
                }
            }
        }
        IOSurfaceUnlock(g_ov_surf, 0, NULL);
        g_ov_ver++;
    }
    pthread_mutex_unlock(&direct_mu);
}

__attribute__((visibility("default")))
void apksim_sdl2_set_small_overlay_rect(int visible, float x0, float y0, float x1, float y1,
                                        float u0, float v0, float u1, float v1) {
    pthread_mutex_lock(&direct_mu);
    if (g_ov_visible != visible ||
        (visible && (g_ov_x0 != x0 || g_ov_y0 != y0 || g_ov_x1 != x1 || g_ov_y1 != y1 ||
                     g_ov_u0 != u0 || g_ov_v0 != v0 || g_ov_u1 != u1 || g_ov_v1 != v1))) {
        g_ov_visible = visible;
        g_ov_x0 = x0; g_ov_y0 = y0; g_ov_x1 = x1; g_ov_y1 = y1;
        g_ov_u0 = u0; g_ov_v0 = v0; g_ov_u1 = u1; g_ov_v1 = v1;
        g_ov_ver++;
    }
    pthread_mutex_unlock(&direct_mu);
}

/* Flinger 3-slot direct IOSurface fallback pool (for Android WebView / Dialog / Toast frames) */
__attribute__((visibility("default")))
void *apksim_sdl2_acquire_direct_iosurface(int w, int h, int *out_slot, uint32_t *out_gen) {
    if (w <= 0 || h <= 0 || !out_slot || !out_gen) return NULL;
    if (!atomic_load_explicit(&g_io_renderer_active, memory_order_acquire)) return NULL;

    pthread_mutex_lock(&direct_mu);
    if (g_flinger_w != w || g_flinger_h != h || !g_flinger_surfs[0]) {
        @autoreleasepool {
            IOSurfaceRef news[FLINGER_SLOTS];
            int ok = 1;
            for (int i = 0; i < FLINGER_SLOTS; i++) {
                news[i] = make_bgra_iosurface(w, h);
                if (!news[i]) ok = 0;
            }
            if (!ok) {
                for (int i = 0; i < FLINGER_SLOTS; i++) {
                    if (news[i]) CFRelease(news[i]);
                }
                pthread_mutex_unlock(&direct_mu);
                return NULL;
            }
            for (int i = 0; i < FLINGER_SLOTS; i++) {
                if (g_flinger_surfs[i]) CFRelease(g_flinger_surfs[i]);
                g_flinger_surfs[i] = news[i];
            }
            g_flinger_w = w;
            g_flinger_h = h;
            g_flinger_gen++;
            g_flinger_next = 0;
            g_flinger_presented = -1;
        }
    }

    int ready_flinger = (g_present_src == PRESENT_SRC_FLINGER) ? g_present_slot : -1;
    int slot = -1;
    for (int tries = 0; tries < FLINGER_SLOTS; tries++) {
        int cand = (g_flinger_next + tries) % FLINGER_SLOTS;
        if (cand != g_flinger_presented && cand != ready_flinger) {
            slot = cand;
            break;
        }
    }
    if (slot < 0) slot = (g_flinger_presented + 1) % FLINGER_SLOTS;
    g_flinger_next = (slot + 1) % FLINGER_SLOTS;

    IOSurfaceRef surf = g_flinger_surfs[slot];
    *out_slot = slot;
    *out_gen = g_flinger_gen;
    pthread_mutex_unlock(&direct_mu);
    return (void *)surf;
}

__attribute__((visibility("default")))
void apksim_sdl2_publish_direct_iosurface(int slot, uint32_t gen) {
    pthread_mutex_lock(&direct_mu);
    if (gen == g_flinger_gen && slot >= 0 && slot < FLINGER_SLOTS && g_flinger_surfs[slot]) {
        g_present_src = PRESENT_SRC_FLINGER;
        g_present_slot = slot;
        g_present_gen = gen;
        g_present_flipped = 0;
        g_present_has_frame = 1;
        g_v3_pure_unity_streak = 0;
        g_direct_committed_slot = -1;
        if (g_ov_visible) {
            g_ov_visible = 0;
            g_ov_ver++;
        }
        atomic_store_explicit(&g_direct_active, 1, memory_order_release);
        if (!atomic_exchange_explicit(&g_logged_flinger_direct, 1, memory_order_relaxed)) {
            fprintf(stderr, "[apksim-opt] zero-copy ANGLE Metal -> IOSurface -> CALayer active (%dx%d)\n",
                    g_flinger_w, g_flinger_h);
        }
    }
    pthread_mutex_unlock(&direct_mu);
}

/* ========================================================================= */
/* SDL2 exports                                                              */
/* ========================================================================= */

__attribute__((visibility("default")))
void *SDL_CreateWindow(const char *title, int x, int y, int w, int h, uint32_t flags) {
    init_sdl();
    ensure_sigpipe_ignored();
    void *win = real_create_win ? real_create_win(title, x, y, w, h, flags) : NULL;
    if (win) {
        atomic_store_explicit(&g_window, win, memory_order_relaxed);
        sync_flags_from_window("SDL_CreateWindow");
    }
    return win;
}

__attribute__((visibility("default")))
void SDL_DestroyWindow(void *window) {
    init_sdl();
    void *expected = window;
    atomic_compare_exchange_strong(&g_window, &expected, NULL);
    if (real_destroy_win) real_destroy_win(window);
}

__attribute__((visibility("default")))
void *SDL_CreateRenderer(void *window, int index, uint32_t flags) {
    init_sdl();
    ensure_sigpipe_ignored();
    if (window) atomic_store_explicit(&g_window, window, memory_order_relaxed);

    if (iosurface_enabled() && window && real_get_ver && real_get_wminfo) {
        SDL_SysWMinfo_t info;
        memset(&info, 0, sizeof(info));
        real_get_ver(&info.version);
        if (real_get_wminfo(window, &info) && info.subsystem == SDL_SYSWM_COCOA && info.cocoa_window) {
            @autoreleasepool {
                NSWindow *nswin = (__bridge NSWindow *)info.cocoa_window;
                NSView *view = [nswin contentView];
                if (view) {
                    [view setWantsLayer:YES];
                    CALayer *root = [view layer];
                    if (root) {
                        root.opaque = YES;
                        CALayer *content = [CALayer layer];
                        content.frame = root.bounds;
                        content.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
                        content.contentsGravity = kCAGravityResize;
                        content.magnificationFilter = kCAFilterLinear;
                        content.minificationFilter = kCAFilterLinear;
                        content.opaque = YES;
                        [root addSublayer:content];

                        CALayer *overlay = [CALayer layer];
                        overlay.contentsGravity = kCAGravityResize;
                        overlay.magnificationFilter = kCAFilterLinear;
                        overlay.minificationFilter = kCAFilterLinear;
                        overlay.opaque = NO;
                        overlay.hidden = YES;
                        [root addSublayer:overlay];

                        IoRenderer *r = (IoRenderer *)calloc(1, sizeof(IoRenderer));
                        r->magic = IOSURF_MAGIC;
                        r->sdl_window = window;
                        r->ns_window = nswin;
                        r->root_layer = root;
                        r->content_layer = content;
                        r->overlay_layer = overlay;
                        if (real_get_winsize) real_get_winsize(window, &r->logical_w, &r->logical_h);
                        pthread_mutex_lock(&direct_mu);
                        pthread_mutex_lock(&calayer_mu);
                        g_active_io_ren = r;
                        pthread_mutex_unlock(&calayer_mu);
                        pthread_mutex_unlock(&direct_mu);
                        atomic_store_explicit(&g_io_renderer_active, 1, memory_order_release);
                        sync_app_nap_activity();
                        maybe_start_fastcap_server();
                        fprintf(stderr, "[apksim-opt] SDL2 zero-GPU IOSurface CALayer presenter active (%dx%d)\n",
                                r->logical_w, r->logical_h);
                        return r;
                    }
                }
            }
        }
    }
    return real_create_ren ? real_create_ren(window, index, flags) : NULL;
}

__attribute__((visibility("default")))
void SDL_DestroyRenderer(void *renderer) {
    init_sdl();
    if (is_io_ren(renderer)) {
        atomic_store_explicit(&g_io_renderer_active, 0, memory_order_release);
        atomic_store_explicit(&g_direct_active, 0, memory_order_release);
        IoRenderer *r = (IoRenderer *)renderer;
        pthread_mutex_lock(&direct_mu);
        pthread_mutex_lock(&calayer_mu);
        if (g_active_io_ren == r) g_active_io_ren = NULL;
        g_v3_pure_unity_streak = 0;
        g_direct_committed_slot = -1;
        @autoreleasepool {
            [r->content_layer removeFromSuperlayer];
            [r->overlay_layer removeFromSuperlayer];
            r->content_layer = nil;
            r->overlay_layer = nil;
        }
        pthread_mutex_unlock(&calayer_mu);
        pthread_mutex_unlock(&direct_mu);
        r->magic = 0;
        free(r);
        return;
    }
    if (real_destroy_ren) real_destroy_ren(renderer);
}

__attribute__((visibility("default")))
int SDL_GetRendererInfo(void *renderer, SDL_RendererInfo_t *info) {
    init_sdl();
    if (is_io_ren(renderer) && info) {
        memset(info, 0, sizeof(*info));
        info->name = "iosurface";
        info->flags = SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC;
        info->num_texture_formats = 2;
        info->texture_formats[0] = SDL_PIXELFORMAT_ARGB8888;
        info->texture_formats[1] = SDL_PIXELFORMAT_ABGR8888;
        info->max_texture_width = 16384;
        info->max_texture_height = 16384;
        return 0;
    }
    return real_get_ren_info ? real_get_ren_info(renderer, info) : -1;
}

__attribute__((visibility("default")))
int SDL_GetRendererOutputSize(void *renderer, int *w, int *h) {
    init_sdl();
    if (is_io_ren(renderer)) {
        IoRenderer *r = (IoRenderer *)renderer;
        int ww = r->logical_w, hh = r->logical_h;
        if (real_get_winsize && r->sdl_window) real_get_winsize(r->sdl_window, &ww, &hh);
        if (w) *w = ww;
        if (h) *h = hh;
        return 0;
    }
    return real_get_ren_out ? real_get_ren_out(renderer, w, h) : -1;
}

__attribute__((visibility("default")))
int SDL_RenderSetLogicalSize(void *renderer, int w, int h) {
    init_sdl();
    if (is_io_ren(renderer)) {
        IoRenderer *r = (IoRenderer *)renderer;
        r->logical_w = w;
        r->logical_h = h;
        return 0;
    }
    return real_set_logsize ? real_set_logsize(renderer, w, h) : -1;
}

__attribute__((visibility("default")))
int SDL_SetRenderDrawColor(void *renderer, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    init_sdl();
    if (is_io_ren(renderer)) return 0;
    return real_set_drawcol ? real_set_drawcol(renderer, r, g, b, a) : -1;
}

__attribute__((visibility("default")))
int SDL_RenderClear(void *renderer) {
    init_sdl();
    if (is_io_ren(renderer)) return 0;
    if (apksim_is_window_minimized()) return 0;
    return real_ren_clear ? real_ren_clear(renderer) : -1;
}

__attribute__((visibility("default")))
void *SDL_CreateTexture(void *renderer, uint32_t format, int access, int w, int h) {
    init_sdl();
    if (is_io_ren(renderer)) {
        @autoreleasepool {
            IoTex *t = (IoTex *)calloc(1, sizeof(IoTex));
            t->magic = IOTEX_MAGIC;
            t->format = format;
            t->w = w;
            t->h = h;
            t->surfs[0] = make_bgra_iosurface(w, h);
            t->surfs[1] = make_bgra_iosurface(w, h);
            if (!t->surfs[0] || !t->surfs[1]) {
                if (t->surfs[0]) CFRelease(t->surfs[0]);
                if (t->surfs[1]) CFRelease(t->surfs[1]);
                free(t);
                return NULL;
            }
            return t;
        }
    }
    return real_create_tex ? real_create_tex(renderer, format, access, w, h) : NULL;
}

__attribute__((visibility("default")))
void SDL_DestroyTexture(void *texture) {
    init_sdl();
    if (is_io_tex(texture)) {
        IoTex *t = (IoTex *)texture;
        t->magic = 0;
        if (t->surfs[0]) CFRelease(t->surfs[0]);
        if (t->surfs[1]) CFRelease(t->surfs[1]);
        free(t);
        return;
    }
    if (real_destroy_tex) real_destroy_tex(texture);
}

__attribute__((visibility("default")))
int SDL_UpdateTexture(void *texture, const SDL_Rect_t *rect, const void *pixels, int pitch) {
    init_sdl();
    if (apksim_is_window_minimized()) return 0;
    if (is_io_tex(texture)) {
        /* When zero-copy ANGLE Metal -> IOSurface is active, skip CPU pixel copy completely */
        if (atomic_load_explicit(&g_direct_active, memory_order_acquire)) return 0;
        if (!pixels) return 0;
        IoTex *t = (IoTex *)texture;
        int idx = 1 - t->front;
        IOSurfaceRef s = t->surfs[idx];
        IOSurfaceLock(s, 0, NULL);
        uint8_t *dst = (uint8_t *)IOSurfaceGetBaseAddress(s);
        size_t dst_bpr = IOSurfaceGetBytesPerRow(s);
        const uint8_t *src = (const uint8_t *)pixels;
        int x0 = rect ? rect->x : 0;
        int y0 = rect ? rect->y : 0;
        int rw = rect ? rect->w : t->w;
        int rh = rect ? rect->h : t->h;
        if (x0 < 0) { rw += x0; x0 = 0; }
        if (y0 < 0) { rh += y0; y0 = 0; }
        if (x0 + rw > t->w) rw = t->w - x0;
        if (y0 + rh > t->h) rh = t->h - y0;
        if (rw > 0 && rh > 0) {
            if (t->format == SDL_PIXELFORMAT_ABGR8888) {
                for (int y = 0; y < rh; y++) {
                    const uint32_t *srow = (const uint32_t *)(src + (size_t)y * (size_t)pitch);
                    uint32_t *drow = (uint32_t *)(dst + (size_t)(y0 + y) * dst_bpr) + x0;
                    for (int x = 0; x < rw; x++) {
                        uint32_t p = srow[x];
                        drow[x] = (p & 0xFF00FF00U) | ((p & 0x00FF0000U) >> 16) | ((p & 0x000000FFU) << 16);
                    }
                }
            } else {
                size_t row_bytes = (size_t)rw * 4;
                if (x0 == 0 && (size_t)pitch == dst_bpr && row_bytes == dst_bpr) {
                    memcpy(dst + (size_t)y0 * dst_bpr, src, row_bytes * (size_t)rh);
                } else {
                    for (int y = 0; y < rh; y++) {
                        memcpy(dst + (size_t)(y0 + y) * dst_bpr + (size_t)x0 * 4,
                               src + (size_t)y * (size_t)pitch, row_bytes);
                    }
                }
            }
        }
        IOSurfaceUnlock(s, 0, NULL);
        t->pending = idx;
        t->has_frame = 1;
        return 0;
    }
    return real_update_tex ? real_update_tex(texture, rect, pixels, pitch) : -1;
}

__attribute__((visibility("default")))
int SDL_RenderCopy(void *renderer, void *texture, const SDL_Rect_t *srcrect, const SDL_Rect_t *dstrect) {
    init_sdl();
    if (is_io_ren(renderer)) {
        if (is_io_tex(texture)) {
            ((IoRenderer *)renderer)->last_tex = (IoTex *)texture;
        }
        return 0;
    }
    if (apksim_is_window_minimized()) return 0;
    return real_ren_copy ? real_ren_copy(renderer, texture, srcrect, dstrect) : -1;
}

__attribute__((visibility("default")))
void SDL_RenderPresent(void *renderer) {
    init_sdl();
    sync_flags_from_window("SDL_RenderPresent");
    int is_min = apksim_is_window_minimized();
    if (pthread_main_np()) {
        sync_main_thread_qos(is_min);
    } else {
        pin_current_thread_perf_cores();
    }
    uint64_t pres_idx = atomic_fetch_add_explicit(&g_present_count, 1, memory_order_relaxed) + 1;

    uint64_t pres_start_ns = now_ns();
    if (is_io_ren(renderer)) {
        if (!is_min) {
            IoRenderer *r = (IoRenderer *)renderer;
            if (r->content_layer) {
                IOSurfaceRef to_show = NULL;
                int flipped = 0;
                int ov_update = 0, ov_vis = 0;
                IOSurfaceRef ov_surf = NULL;
                float ox0 = 0, oy0 = 0, ox1 = 0, oy1 = 0, ou0 = 0, ov0 = 0, ou1 = 1, ov1 = 1;

                if (atomic_load_explicit(&g_direct_active, memory_order_acquire)) {
                    pthread_mutex_lock(&direct_mu);
                    if (g_present_has_frame) {
                        if (g_present_src == PRESENT_SRC_UNITY &&
                            g_present_gen == g_unity_gen &&
                            g_present_slot >= 0 && g_present_slot < UNITY_SLOTS) {
                            atomic_store_explicit(&g_unity_presented, g_present_slot, memory_order_release);
                            to_show = g_unity_surfs[g_present_slot];
                            flipped = g_present_flipped;
                        } else if (g_present_src == PRESENT_SRC_FLINGER &&
                                   g_present_gen == g_flinger_gen &&
                                   g_present_slot >= 0 && g_present_slot < FLINGER_SLOTS) {
                            g_flinger_presented = g_present_slot;
                            to_show = g_flinger_surfs[g_present_slot];
                            flipped = g_present_flipped;
                        }
                        if (to_show) CFRetain(to_show);
                        g_present_has_frame = 0;
                    }
                    if (g_ov_applied_ver != g_ov_ver) {
                        g_ov_applied_ver = g_ov_ver;
                        ov_update = 1;
                        ov_vis = g_ov_visible;
                        if (ov_vis && g_ov_surf) {
                            ov_surf = g_ov_surf;
                            CFRetain(ov_surf);
                            ox0 = g_ov_x0; oy0 = g_ov_y0; ox1 = g_ov_x1; oy1 = g_ov_y1;
                            ou0 = g_ov_u0; ov0 = g_ov_v0; ou1 = g_ov_u1; ov1 = g_ov_v1;
                        }
                    }
                    pthread_mutex_unlock(&direct_mu);
                } else {
                    IoTex *t = r->last_tex;
                    if (t && t->has_frame) {
                        t->front = t->pending;
                        t->has_frame = 0;
                        to_show = t->surfs[t->front];
                        if (to_show) CFRetain(to_show);
                    }
                }

                if (to_show || ov_update) {
                    pthread_mutex_lock(&calayer_mu);
                    @autoreleasepool {
                        [CATransaction begin];
                        [CATransaction setDisableActions:YES];
                        if (to_show) {
                            if (r->cur_flipped != flipped) {
                                r->cur_flipped = flipped;
                                r->content_layer.transform = flipped
                                    ? CATransform3DMakeScale(1.0, -1.0, 1.0)
                                    : CATransform3DIdentity;
                            }
                            r->content_layer.contents = (__bridge id)to_show;
                        }
                        if (ov_update && r->overlay_layer) {
                            if (ov_vis && ov_surf) {
                                CGRect b = r->root_layer.bounds;
                                CGFloat fx = (CGFloat)ox0 * b.size.width;
                                CGFloat fw = (CGFloat)(ox1 - ox0) * b.size.width;
                                CGFloat fh = (CGFloat)(oy1 - oy0) * b.size.height;
                                CGFloat fy = (CGFloat)(1.0f - oy1) * b.size.height;
                                r->overlay_layer.frame = CGRectMake(fx, fy, fw, fh);
                                r->overlay_layer.contentsRect = CGRectMake(
                                    (CGFloat)ou0, (CGFloat)ov0,
                                    (CGFloat)(ou1 - ou0), (CGFloat)(ov1 - ov0));
                                r->overlay_layer.contents = (__bridge id)ov_surf;
                                r->overlay_layer.hidden = NO;
                            } else {
                                r->overlay_layer.hidden = YES;
                            }
                        }
                        [CATransaction commit];
                        [CATransaction flush];
                    }
                    if (to_show) {
                        record_present_ft_locked(pres_start_ns);
                    }
                    pthread_mutex_unlock(&calayer_mu);
                    if (to_show) CFRelease(to_show);
                    if (ov_surf) CFRelease(ov_surf);
                }
            }
        } else {
            /* Minimized: record Flinger/Present heartbeat cadence for telemetry */
            record_present_ft_locked(pres_start_ns);
        }
    } else if (!is_min && real_present) {
        real_present(renderer);
        record_present_ft_locked(pres_start_ns);
    }

    /* Fixed-phase FPS ceiling (60 Hz visible / 15 Hz minimized / 5 Hz ALAS idle wait).
       After the initial 48-frame droidsim-presenter VSync calibration, give visible 60 FPS
       a 2.2ms headroom below 16.67ms so SDL_RenderPresent never beats against Flinger's
       60.000 Hz clock (which caused periodic 33-36ms double-frame drops -> 29 FPS 1% low). */
    int is_throttled = apksim_is_throttled();
    uint64_t period = apksim_target_period_ns();
    uint64_t cap_period;
    if (is_throttled) {
        cap_period = (period > 1000000ULL) ? (period - 1000000ULL) : period;
    } else if (pres_idx <= 48) {
        cap_period = period;
    } else {
        cap_period = (period > 2200000ULL) ? (period - 2200000ULL) : period;
    }
    uint64_t t = now_ns();
    uint64_t to_sleep = 0;

    pthread_mutex_lock(&sdl_mu);
    if (sdl_last_ns != 0 && t < sdl_last_ns + cap_period) {
        to_sleep = (sdl_last_ns + cap_period) - t;
        if (to_sleep > cap_period) to_sleep = cap_period;
    }
    pthread_mutex_unlock(&sdl_mu);

    if (to_sleep > 0) precise_sleep_ns(to_sleep, is_throttled);

    uint64_t t2 = now_ns();
    pthread_mutex_lock(&sdl_mu);
    if (sdl_last_ns == 0 || t2 > sdl_last_ns + cap_period * 2) {
        sdl_last_ns = t2;
    } else if (!is_throttled && pres_idx > 48) {
        /* Anchor to actual Flinger delivery timestamp so steady-state never drifts */
        sdl_last_ns = t2;
    } else {
        sdl_last_ns += cap_period;
    }
    pthread_mutex_unlock(&sdl_mu);
}

__attribute__((visibility("default")))
int SDL_PollEvent(void *event) {
    init_sdl();
    sync_main_thread_qos(apksim_is_window_minimized());
    int rc = real_poll_ev ? real_poll_ev(event) : 0;
    if (rc > 0) inspect_sdl_event(event);
    return rc;
}

__attribute__((visibility("default")))
int SDL_WaitEvent(void *event) {
    init_sdl();
    sync_main_thread_qos(apksim_is_window_minimized());
    int rc = real_wait_ev ? real_wait_ev(event) : 0;
    if (rc > 0) inspect_sdl_event(event);
    return rc;
}

__attribute__((visibility("default")))
int SDL_WaitEventTimeout(void *event, int timeout) {
    init_sdl();
    sync_main_thread_qos(apksim_is_window_minimized());
    int rc = real_wait_ev_to ? real_wait_ev_to(event, timeout) : 0;
    if (rc > 0) inspect_sdl_event(event);
    return rc;
}

__attribute__((visibility("default")))
int SDL_GetDesktopDisplayMode(int displayIndex, SDL_DisplayMode_t *mode) {
    init_sdl();
    int rc = real_get_desktop_mode ? real_get_desktop_mode(displayIndex, mode) : -1;
    if (rc == 0 && mode && mode->refresh_rate > get_max_fps_int()) {
        mode->refresh_rate = get_max_fps_int();
    }
    return rc;
}

__attribute__((visibility("default")))
int SDL_GetCurrentDisplayMode(int displayIndex, SDL_DisplayMode_t *mode) {
    init_sdl();
    int rc = real_get_current_mode ? real_get_current_mode(displayIndex, mode) : -1;
    if (rc == 0 && mode && mode->refresh_rate > get_max_fps_int()) {
        mode->refresh_rate = get_max_fps_int();
    }
    return rc;
}
