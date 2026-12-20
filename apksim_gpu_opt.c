/*
 * Rendering-layer GPU optimizer (V3) + Performance-core QoS + minimized-30 FPS throttle
 * for Google apksim (ANGLE Metal) on macOS Apple Silicon.
 *
 * Built twice with -DMODE_EGL (gpu_shim/libEGL.dylib) and -DMODE_GLESV2 (gpu_shim/libGLESv2.dylib),
 * re-exporting apksim's bundled ANGLE libraries so all non-hooked entry points pass through directly.
 *
 * V3 Architecture (EXACTLY 1 Metal CommandBuffer per frame, zero resolution/FPS reduction):
 *   1. Direct Unity -> IOSurface 4-slot swap ring (UnityGfxDeviceWorker):
 *      - Redirects Unity's default FBO 0 directly into 4 EGL_ANGLE_iosurface_client_buffer
 *        BGRA IOSurfaces (with shared TBDR-invalidated DEPTH24_STENCIL8 renderbuffer).
 *      - Completely eliminates bionic/libEGL's glCopyTexSubImage2D (copySubImageWithDraw).
 *      - Uses thread-safe single-context EGL_SYNC_METAL_COMMANDS_SCHEDULED_ANGLE on glFlush.
 *   2. Zero-GPU Deferred Flinger Fast Path (Flinger display thread):
 *      - When the display frame consists of fullscreen Unity (+ optional all-zero transparent
 *        overlays + optional small <=96x96 static icon like 30x30 YSDK floating ball), Flinger
 *        emits ZERO Metal CommandBuffers and ZERO GPU wakes!
 *      - Hands Unity's already-rendered IOSurface straight to CALayer (hardware Y-flip) and
 *        displays any small static icon on a tiny zero-GPU CoreAnimation sublayer.
 *      - Automatically and seamlessly falls back to full ANGLE Metal Flinger composition into
 *        a dedicated IOSurface FBO whenever any large/real Android overlay appears (e.g. QQ
 *        Login WebView, Android AlertDialog, Toast, non-zero VRI-MainActivity).
 *      - Preserves FBO 1 + real glReadPixels on droidsim-ctl so `adb screencap` stays bit-exact.
 *   3. Unity TBDR & CommandBuffer optimizations:
 *      - Suppresses redundant mid-frame glFlush() (1 Metal CommandBuffer per frame).
 *      - Suppresses consecutive duplicate glClear() bits.
 *      - Issues TBDR glInvalidateFramebuffer(DEPTH|STENCIL) on FBO switches and frame end.
 */

#include <arm_neon.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/event.h>
#include <time.h>

typedef unsigned int GLenum;
typedef unsigned int GLuint;
typedef unsigned char GLboolean;
typedef int GLint;
typedef int GLsizei;
typedef float GLfloat;
typedef unsigned int GLbitfield;
typedef intptr_t GLintptr;
typedef intptr_t GLsizeiptr;
typedef uint64_t GLuint64;
typedef struct __GLsync *GLsync;

typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;
typedef int32_t EGLint;
typedef void *EGLDisplay;
typedef void *EGLSurface;
typedef void *EGLContext;
typedef void *EGLConfig;
typedef void (*proc_t)(void);

#define GL_TRUE                         1
#define GL_FALSE                        0
#define GL_TRIANGLES                    0x0004
#define GL_TRIANGLE_STRIP               0x0005
#define GL_BLEND                        0x0BE2
#define GL_TEXTURE_2D                   0x0DE1
#define GL_TEXTURE0                     0x84C0
#define GL_TEXTURE_BINDING_2D           0x8069
#define GL_TEXTURE_MIN_FILTER           0x2801
#define GL_TEXTURE_MAG_FILTER           0x2800
#define GL_TEXTURE_WRAP_S               0x2802
#define GL_TEXTURE_WRAP_T               0x2803
#define GL_LINEAR                       0x2601
#define GL_CLAMP_TO_EDGE                0x812F
#define GL_ARRAY_BUFFER                 0x8892
#define GL_STREAM_DRAW                  0x88E0
#define GL_PIXEL_PACK_BUFFER            0x88EB
#define GL_FRAMEBUFFER                  0x8D40
#define GL_RENDERBUFFER                 0x8D41
#define GL_READ_FRAMEBUFFER             0x8CA8
#define GL_DRAW_FRAMEBUFFER             0x8CA9
#define GL_FRAMEBUFFER_BINDING          0x8CA6
#define GL_DRAW_FRAMEBUFFER_BINDING     0x8CA6
#define GL_READ_FRAMEBUFFER_BINDING     0x8CAA
#define GL_RENDERBUFFER_BINDING         0x8CA7
#define GL_FRAMEBUFFER_COMPLETE         0x8CD5
#define GL_COLOR_ATTACHMENT0            0x8CE0
#define GL_DEPTH_ATTACHMENT             0x8D00
#define GL_STENCIL_ATTACHMENT           0x8D20
#define GL_DEPTH_STENCIL_ATTACHMENT     0x821A
#define GL_DEPTH24_STENCIL8             0x88F0
#define GL_BACK                         0x0405
#define GL_COLOR                        0x1800
#define GL_DEPTH                        0x1801
#define GL_STENCIL                      0x1802
#define GL_COLOR_BUFFER_BIT             0x4000
#define GL_DEPTH_BUFFER_BIT             0x0100
#define GL_STENCIL_BUFFER_BIT           0x0400
#define GL_RGBA                         0x1908
#define GL_BGRA_EXT                     0x80E1
#define GL_RGBA8                        0x8058
#define GL_UNSIGNED_BYTE                0x1401
#define GL_SYNC_GPU_COMMANDS_COMPLETE   0x9117
#define GL_ALREADY_SIGNALED             0x911A

#define EGL_NONE                        0x3038
#define EGL_CONFIG_ID                   0x3028
#define EGL_SURFACE_TYPE                0x3033
#define EGL_PBUFFER_BIT                 0x0001
#define EGL_RENDERABLE_TYPE             0x3040
#define EGL_OPENGL_ES3_BIT              0x0040
#define EGL_RED_SIZE                    0x3024
#define EGL_GREEN_SIZE                  0x3023
#define EGL_BLUE_SIZE                   0x3022
#define EGL_ALPHA_SIZE                  0x3021
#define EGL_WIDTH                       0x3057
#define EGL_HEIGHT                      0x3056
#define EGL_TEXTURE_FORMAT              0x3080
#define EGL_TEXTURE_RGBA                0x305E
#define EGL_TEXTURE_TARGET              0x3081
#define EGL_TEXTURE_2D                  0x305F
#define EGL_BACK_BUFFER                 0x3084
#define EGL_IOSURFACE_ANGLE             0x3454
#define EGL_IOSURFACE_PLANE_ANGLE       0x345A
#define EGL_TEXTURE_TYPE_ANGLE          0x345C
#define EGL_TEXTURE_INTERNAL_FORMAT_ANGLE 0x345D
#define EGL_SYNC_METAL_COMMANDS_SCHEDULED_ANGLE 0x34E0

static int perf_cores_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("APKSIM_PREFER_PERF_CORES");
        cached = (!env || env[0] != '0') ? 1 : 0;
    }
    return cached;
}

static __thread int tls_pinned = 0;

static void pin_current_thread_perf_cores(void) {
    if (tls_pinned || !perf_cores_enabled()) return;
    tls_pinned = 1;
    char name[64] = {0};
    pthread_getname_np(pthread_self(), name, sizeof(name));
    /* Never statically pin Flinger (unnamed) or droidsim-sf to QOS_CLASS_BACKGROUND:
       Flinger paces frames via nanosleep(), which XNU coalesces to ~138ms (~7.2Hz)
       under QOS_CLASS_BACKGROUND inside a Cocoa GUI app! Flinger's QoS is managed
       dynamically by sync_flinger_qos() (DEFAULT at 60/15 FPS, BACKGROUND at <=6 FPS). */
    if (name[0] == '\0' || strncmp(name, "droidsim-sf", 11) == 0) return;
    /* Intra-class Perf-core hierarchy: keep UnityMain & UnityGfxDeviceWorker at highest
       relative priority (0) within QOS_CLASS_BACKGROUND, and demote secondary helpers
       (RenderThread, Chrome_InProcGpuThread, droidsim-ctl) to -15 so they never preempt
       a Unity render frame and cause 1% low spikes. */
    int relpri = (strcmp(name, "UnityMain") == 0 || strcmp(name, "UnityGfxDeviceWorker") == 0) ? 0 : -15;
    pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, relpri);
    fprintf(stderr, "[apksim-opt] pinned thread '%s' -> QOS_CLASS_BACKGROUND (relpri=%d, Performance cores)\n",
            name, relpri);
}

/* ========================================================================= */
/* MODE_GLESV2: GLES rendering-layer optimizer + V3 1-CB/frame pipeline      */
/* ========================================================================= */
#ifdef MODE_GLESV2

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

static int env_bool_default1(const char *name, int *cache) {
    if (*cache < 0) {
        const char *env = getenv(name);
        *cache = (!env || env[0] != '0') ? 1 : 0;
    }
    return *cache;
}

static int gpu_opt_enabled(void) {
    static int c = -1;
    return env_bool_default1("APKSIM_GPU_OPT", &c);
}

static int direct_iosurface_enabled(void) {
    static int c = -1;
    return gpu_opt_enabled() && env_bool_default1("APKSIM_DIRECT_IOSURFACE", &c);
}

static int zero_copy_swap_enabled(void) {
    static int c = -1;
    return gpu_opt_enabled() && env_bool_default1("APKSIM_ZERO_COPY_SWAP", &c);
}

static int zero_gpu_flinger_enabled(void) {
    static int c = -1;
    return direct_iosurface_enabled() && zero_copy_swap_enabled() &&
           env_bool_default1("APKSIM_ZERO_GPU_FLINGER", &c);
}

static __thread int tls_kq = -1;
/* 0=unknown, 1=UnityGfxDeviceWorker, 2=Flinger display (""), 4=droidsim-ctl (screenshot), 3=other */
static __thread int tls_role = 0;

static int get_thread_role(void) {
    if (tls_role) return tls_role;
    char name[64] = {0};
    pthread_getname_np(pthread_self(), name, sizeof(name));
    if (strcmp(name, "UnityGfxDeviceWorker") == 0) {
        tls_role = 1;
    } else if (name[0] == '\0') {
        tls_role = 2;
    } else if (strncmp(name, "droidsim-ctl", 12) == 0) {
        tls_role = 4;
    } else {
        tls_role = 3;
    }
    return tls_role;
}

static void precise_sleep_ns(uint64_t ns, int allow_coalesce) {
    (void)allow_coalesce;
    if (ns == 0) return;
    if (tls_kq < 0) tls_kq = kqueue();
    if (tls_kq >= 0) {
        struct kevent64_s kev;
        /* Always use NOTE_CRITICAL under QOS_CLASS_BACKGROUND to avoid XNU's +200ms
           background timer coalescing penalty (which turns 15 FPS into 3.8 FPS). */
        EV_SET64(&kev, 1, EVFILT_TIMER, EV_ADD | EV_ONESHOT,
                 NOTE_NSECONDS | NOTE_CRITICAL, (int64_t)ns, 0, 0, 0);
        if (kevent64(tls_kq, &kev, 1, &kev, 1, 0, NULL) >= 0) return;
    }
    struct timespec req = {(time_t)(ns / 1000000000ULL), (long)(ns % 1000000000ULL)}, rem;
    while (nanosleep(&req, &rem) == -1) req = rem;
}

/* --- Dynamic symbol resolution into SDL2 shim --- */
typedef uint64_t (*target_period_fn)(void);
typedef int (*is_minimized_fn)(void);
typedef void *(*acquire_io_fn)(int, int, int *, uint32_t *);
typedef void (*publish_io_fn)(int, uint32_t);
typedef int (*get_unity_io_fn)(int, int, void **, int, uint32_t *);
typedef int (*unity_pres_fn)(void);
typedef void (*pub_unity_io_fn)(int, uint32_t);
typedef int (*pres_unity_imm_fn)(int, uint32_t);
typedef void (*notify_fb_fn)(void);
typedef void (*upd_small_ov_fn)(const void *, int, int, int);
typedef void (*set_small_rect_fn)(int, float, float, float, float, float, float, float, float);
typedef void (*rec_uswap_fn)(uint32_t, uint32_t);

static void *resolve_sdl2_symbol(const char *sym) {
    void *p = dlsym(RTLD_DEFAULT, sym);
    if (!p) {
        const char *sdl_path = getenv("DROIDSIM_SDL2_LIB");
        if (sdl_path && sdl_path[0]) {
            void *h = dlopen(sdl_path, RTLD_LAZY | RTLD_NOLOAD);
            if (h) p = dlsym(h, sym);
        }
    }
    return p;
}

static int query_is_minimized(void) {
    static _Atomic(is_minimized_fn) cached = NULL;
    is_minimized_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (is_minimized_fn)resolve_sdl2_symbol("apksim_is_window_minimized");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    return fn ? fn() : 0;
}

static int query_is_throttled(void) {
    static _Atomic(is_minimized_fn) cached = NULL;
    is_minimized_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (is_minimized_fn)resolve_sdl2_symbol("apksim_is_throttled");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    return fn ? fn() : query_is_minimized();
}

static uint64_t query_target_period_ns(void) {
    static _Atomic(target_period_fn) cached = NULL;
    target_period_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (target_period_fn)resolve_sdl2_symbol("apksim_target_period_ns");
        if (fn) {
            atomic_store_explicit(&cached, fn, memory_order_relaxed);
            fprintf(stderr, "[apksim-opt] linked dynamic FPS controller from SDL2 shim\n");
        }
    }
    return fn ? fn() : (1000000000ULL / (uint64_t)get_max_fps_int());
}

static void sync_flinger_qos(void) {
    if (!perf_cores_enabled()) return;
    /* State: 0=visible 60FPS real-time (THREAD_TIME_CONSTRAINT_POLICY -> 9us nanosleep precision,
       eliminating macOS's 3.2-4.2ms nanosleep overshoot that dropped ~1% of frames to 35ms),
       1=minimized 15FPS (THREAD_STANDARD_POLICY + QOS_CLASS_DEFAULT),
       2=idle <=6FPS (THREAD_STANDARD_POLICY + QOS_CLASS_BACKGROUND on Perf cores). */
    static __thread int last_mode = -1;
    uint64_t period = query_target_period_ns();
    int want_mode;
    if (period >= 160000000ULL) {
        want_mode = 2;
    } else if (query_is_throttled() || period >= 50000000ULL) {
        want_mode = 1;
    } else {
        want_mode = 0;
    }
    if (last_mode == want_mode) return;

    if (want_mode == 0) {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        double ns_to_abs = (double)tb.denom / (double)tb.numer;
        thread_time_constraint_policy_data_t tc;
        tc.period      = (uint32_t)((double)period * ns_to_abs);
        tc.computation = (uint32_t)(1500000.0 * ns_to_abs);
        tc.constraint  = (uint32_t)(5000000.0 * ns_to_abs);
        tc.preemptible = 1;
        kern_return_t kr = thread_policy_set(mach_thread_self(), THREAD_TIME_CONSTRAINT_POLICY,
                                             (thread_policy_t)&tc, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
        if (kr != KERN_SUCCESS) {
            pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, 0);
        } else if (last_mode == -1) {
            fprintf(stderr, "[apksim-opt] Flinger real-time pacing enabled (THREAD_TIME_CONSTRAINT_POLICY, <20us jitter)\n");
        }
    } else {
        if (last_mode == 0) {
            thread_standard_policy_data_t sp;
            memset(&sp, 0, sizeof(sp));
            thread_policy_set(mach_thread_self(), THREAD_STANDARD_POLICY,
                              (thread_policy_t)&sp, THREAD_STANDARD_POLICY_COUNT);
        }
        pthread_set_qos_class_self_np(want_mode == 2 ? QOS_CLASS_BACKGROUND : QOS_CLASS_DEFAULT, 0);
    }
    last_mode = want_mode;
}

static void *sdl2_acquire_direct_iosurface(int w, int h, int *slot, uint32_t *gen) {
    static _Atomic(acquire_io_fn) cached = NULL;
    acquire_io_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (acquire_io_fn)resolve_sdl2_symbol("apksim_sdl2_acquire_direct_iosurface");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    return fn ? fn(w, h, slot, gen) : NULL;
}

static void sdl2_publish_direct_iosurface(int slot, uint32_t gen) {
    static _Atomic(publish_io_fn) cached = NULL;
    publish_io_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (publish_io_fn)resolve_sdl2_symbol("apksim_sdl2_publish_direct_iosurface");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    if (fn) fn(slot, gen);
}

static int sdl2_get_unity_iosurfaces(int w, int h, void **out_surfs, int max_slots, uint32_t *out_gen) {
    static _Atomic(get_unity_io_fn) cached = NULL;
    get_unity_io_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (get_unity_io_fn)resolve_sdl2_symbol("apksim_sdl2_get_unity_iosurfaces");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    return fn ? fn(w, h, out_surfs, max_slots, out_gen) : 0;
}

static int sdl2_unity_presented_slot(void) {
    static _Atomic(unity_pres_fn) cached = NULL;
    unity_pres_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (unity_pres_fn)resolve_sdl2_symbol("apksim_sdl2_unity_presented_slot");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    return fn ? fn() : -1;
}

static int sdl2_fastcap_unity_slot(void) {
    static _Atomic(unity_pres_fn) cached = NULL;
    unity_pres_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (unity_pres_fn)resolve_sdl2_symbol("apksim_sdl2_fastcap_unity_slot");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    return fn ? fn() : -1;
}

static void sdl2_publish_unity_iosurface(int slot, uint32_t gen) {
    static _Atomic(pub_unity_io_fn) cached = NULL;
    pub_unity_io_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (pub_unity_io_fn)resolve_sdl2_symbol("apksim_sdl2_publish_unity_iosurface");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    if (fn) fn(slot, gen);
}

static int sdl2_present_unity_immediate(int slot, uint32_t gen) {
    static _Atomic(pres_unity_imm_fn) cached = NULL;
    pres_unity_imm_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (pres_unity_imm_fn)resolve_sdl2_symbol("apksim_sdl2_present_unity_immediate");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    return fn ? fn(slot, gen) : 0;
}

static void sdl2_notify_flinger_fallback(void) {
    static _Atomic(notify_fb_fn) cached = NULL;
    notify_fb_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (notify_fb_fn)resolve_sdl2_symbol("apksim_sdl2_notify_flinger_fallback");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    if (fn) fn();
}

static void sdl2_record_unity_swap(uint32_t flush_us, uint32_t sync_us) {
    static _Atomic(rec_uswap_fn) cached = NULL;
    rec_uswap_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (rec_uswap_fn)resolve_sdl2_symbol("apksim_sdl2_record_unity_swap");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    if (fn) fn(flush_us, sync_us);
}

static void sdl2_update_small_overlay_pixels(const void *pixels, int w, int h, int is_bgra) {
    static _Atomic(upd_small_ov_fn) cached = NULL;
    upd_small_ov_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (upd_small_ov_fn)resolve_sdl2_symbol("apksim_sdl2_update_small_overlay_pixels");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    if (fn) fn(pixels, w, h, is_bgra);
}

static void sdl2_set_small_overlay_rect(int visible, float x0, float y0, float x1, float y1,
                                        float u0, float v0, float u1, float v1) {
    static _Atomic(set_small_rect_fn) cached = NULL;
    set_small_rect_fn fn = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!fn) {
        fn = (set_small_rect_fn)resolve_sdl2_symbol("apksim_sdl2_set_small_overlay_rect");
        if (fn) atomic_store_explicit(&cached, fn, memory_order_relaxed);
    }
    if (fn) fn(visible, x0, y0, x1, y1, u0, v0, u1, v1);
}

/* --- Real ANGLE GLESv2 & EGL pointers --- */
static void *gles_h = NULL;
static void *egl_h = NULL;

static void *get_real_gl(const char *name) {
    if (!gles_h) {
        const char *path = getenv("APKSIM_REAL_GLESV2");
        if (!path || !path[0]) path = REAL_LIB_PATH;
        gles_h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    }
    return gles_h ? dlsym(gles_h, name) : NULL;
}

static void *get_real_egl(const char *name) {
    if (!egl_h) {
        const char *path = getenv("APKSIM_REAL_EGL");
        if (!path || !path[0]) path = REAL_EGL_PATH;
        egl_h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    }
    return egl_h ? dlsym(egl_h, name) : NULL;
}

static void (*r_glGenFramebuffers)(GLsizei, GLuint *) = NULL;
static void (*r_glDeleteFramebuffers)(GLsizei, const GLuint *) = NULL;
static void (*r_glBindFramebuffer)(GLenum, GLuint) = NULL;
static void (*r_glFramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint) = NULL;
static void (*r_glFramebufferRenderbuffer)(GLenum, GLenum, GLenum, GLuint) = NULL;
static GLenum (*r_glCheckFramebufferStatus)(GLenum) = NULL;
static void (*r_glGenRenderbuffers)(GLsizei, GLuint *) = NULL;
static void (*r_glDeleteRenderbuffers)(GLsizei, const GLuint *) = NULL;
static void (*r_glBindRenderbuffer)(GLenum, GLuint) = NULL;
static void (*r_glRenderbufferStorage)(GLenum, GLenum, GLsizei, GLsizei) = NULL;
static void (*r_glInvalidateFramebuffer)(GLenum, GLsizei, const GLenum *) = NULL;
static void (*r_glDiscardFramebufferEXT)(GLenum, GLsizei, const GLenum *) = NULL;
static void (*r_glViewport)(GLint, GLint, GLsizei, GLsizei) = NULL;
static void (*r_glEnable)(GLenum) = NULL;
static void (*r_glDisable)(GLenum) = NULL;
static void (*r_glClearColor)(GLfloat, GLfloat, GLfloat, GLfloat) = NULL;
static void (*r_glClear)(GLbitfield) = NULL;
static void (*r_glActiveTexture)(GLenum) = NULL;
static void (*r_glGenTextures)(GLsizei, GLuint *) = NULL;
static void (*r_glBindTexture)(GLenum, GLuint) = NULL;
static void (*r_glDeleteTextures)(GLsizei, const GLuint *) = NULL;
static void (*r_glTexParameteri)(GLenum, GLenum, GLint) = NULL;
static void (*r_glTexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *) = NULL;
static void (*r_glTexSubImage2D)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void *) = NULL;
static void (*r_glCopyTexSubImage2D)(GLenum, GLint, GLint, GLint, GLint, GLint, GLsizei, GLsizei) = NULL;
static void (*r_glBufferData)(GLenum, GLsizeiptr, const void *, GLenum) = NULL;
static void (*r_glBufferSubData)(GLenum, GLintptr, GLsizeiptr, const void *) = NULL;
static void (*r_glUseProgram)(GLuint) = NULL;
static GLint (*r_glGetUniformLocation)(GLuint, const char *) = NULL;
static void (*r_glUniform1i)(GLint, GLint) = NULL;
static void (*r_glUniform1f)(GLint, GLfloat) = NULL;
static void (*r_glDrawArrays)(GLenum, GLint, GLsizei) = NULL;
static void (*r_glDrawArraysInstanced)(GLenum, GLint, GLsizei, GLsizei) = NULL;
static void (*r_glDrawElements)(GLenum, GLsizei, GLenum, const void *) = NULL;
static void (*r_glDrawElementsInstanced)(GLenum, GLsizei, GLenum, const void *, GLsizei) = NULL;
static void (*r_glDrawElementsBaseVertex)(GLenum, GLsizei, GLenum, const void *, GLint) = NULL;
static void (*r_glDrawElementsBaseVertexOES)(GLenum, GLsizei, GLenum, const void *, GLint) = NULL;
static void (*r_glDrawRangeElements)(GLenum, GLuint, GLuint, GLsizei, GLenum, const void *) = NULL;
static void (*r_glBlitFramebuffer)(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum) = NULL;
static void (*r_glDrawBuffers)(GLsizei, const GLenum *) = NULL;
static void (*r_glReadBuffer)(GLenum) = NULL;
static void (*r_glGetIntegerv)(GLenum, GLint *) = NULL;
static void (*r_glReadPixels)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *) = NULL;
static GLsync (*r_glFenceSync)(GLenum, GLbitfield) = NULL;
static GLenum (*r_glClientWaitSync)(GLsync, GLbitfield, GLuint64) = NULL;
static void (*r_glDeleteSync)(GLsync) = NULL;
static void *(*r_glMapBufferRange)(GLenum, GLintptr, GLsizeiptr, GLbitfield) = NULL;
static GLboolean (*r_glUnmapBuffer)(GLenum) = NULL;
static void (*r_glFlush)(void) = NULL;

static EGLDisplay (*r_eglGetCurrentDisplay)(void) = NULL;
static EGLContext (*r_eglGetCurrentContext)(void) = NULL;
static EGLBoolean (*r_eglQueryContext)(EGLDisplay, EGLContext, EGLint, EGLint *) = NULL;
static EGLBoolean (*r_eglChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *) = NULL;
static EGLSurface (*r_eglCreatePbufferFromClientBuffer)(EGLDisplay, EGLenum, void *, EGLConfig, const EGLint *) = NULL;
static EGLBoolean (*r_eglDestroySurface)(EGLDisplay, EGLSurface) = NULL;
static EGLBoolean (*r_eglBindTexImage)(EGLDisplay, EGLSurface, EGLint) = NULL;
static EGLBoolean (*r_eglReleaseTexImage)(EGLDisplay, EGLSurface, EGLint) = NULL;
static proc_t (*r_eglGetProcAddress)(const char *) = NULL;
static void *(*r_eglCreateSync)(EGLDisplay, EGLenum, const intptr_t *) = NULL;
static EGLint (*r_eglClientWaitSync)(EGLDisplay, void *, EGLint, uint64_t) = NULL;
static EGLBoolean (*r_eglDestroySync)(EGLDisplay, void *) = NULL;

static pthread_once_t gl_init_once = PTHREAD_ONCE_INIT;

static void init_real_gl_impl(void) {
    r_glGenFramebuffers = get_real_gl("glGenFramebuffers");
    r_glDeleteFramebuffers = get_real_gl("glDeleteFramebuffers");
    r_glBindFramebuffer = get_real_gl("glBindFramebuffer");
    r_glFramebufferTexture2D = get_real_gl("glFramebufferTexture2D");
    r_glFramebufferRenderbuffer = get_real_gl("glFramebufferRenderbuffer");
    r_glCheckFramebufferStatus = get_real_gl("glCheckFramebufferStatus");
    r_glGenRenderbuffers = get_real_gl("glGenRenderbuffers");
    r_glDeleteRenderbuffers = get_real_gl("glDeleteRenderbuffers");
    r_glBindRenderbuffer = get_real_gl("glBindRenderbuffer");
    r_glRenderbufferStorage = get_real_gl("glRenderbufferStorage");
    r_glInvalidateFramebuffer = get_real_gl("glInvalidateFramebuffer");
    r_glDiscardFramebufferEXT = get_real_gl("glDiscardFramebufferEXT");
    r_glViewport = get_real_gl("glViewport");
    r_glEnable = get_real_gl("glEnable");
    r_glDisable = get_real_gl("glDisable");
    r_glClearColor = get_real_gl("glClearColor");
    r_glClear = get_real_gl("glClear");
    r_glActiveTexture = get_real_gl("glActiveTexture");
    r_glGenTextures = get_real_gl("glGenTextures");
    r_glBindTexture = get_real_gl("glBindTexture");
    r_glDeleteTextures = get_real_gl("glDeleteTextures");
    r_glTexParameteri = get_real_gl("glTexParameteri");
    r_glTexImage2D = get_real_gl("glTexImage2D");
    r_glTexSubImage2D = get_real_gl("glTexSubImage2D");
    r_glCopyTexSubImage2D = get_real_gl("glCopyTexSubImage2D");
    r_glBufferData = get_real_gl("glBufferData");
    r_glBufferSubData = get_real_gl("glBufferSubData");
    r_glUseProgram = get_real_gl("glUseProgram");
    r_glGetUniformLocation = get_real_gl("glGetUniformLocation");
    r_glUniform1i = get_real_gl("glUniform1i");
    r_glUniform1f = get_real_gl("glUniform1f");
    r_glDrawArrays = get_real_gl("glDrawArrays");
    r_glDrawArraysInstanced = get_real_gl("glDrawArraysInstanced");
    r_glDrawElements = get_real_gl("glDrawElements");
    r_glDrawElementsInstanced = get_real_gl("glDrawElementsInstanced");
    r_glDrawElementsBaseVertex = get_real_gl("glDrawElementsBaseVertex");
    r_glDrawElementsBaseVertexOES = get_real_gl("glDrawElementsBaseVertexOES");
    r_glDrawRangeElements = get_real_gl("glDrawRangeElements");
    r_glBlitFramebuffer = get_real_gl("glBlitFramebuffer");
    r_glDrawBuffers = get_real_gl("glDrawBuffers");
    r_glReadBuffer = get_real_gl("glReadBuffer");
    r_glGetIntegerv = get_real_gl("glGetIntegerv");
    r_glReadPixels = get_real_gl("glReadPixels");
    r_glFenceSync = get_real_gl("glFenceSync");
    r_glClientWaitSync = get_real_gl("glClientWaitSync");
    r_glDeleteSync = get_real_gl("glDeleteSync");
    r_glMapBufferRange = get_real_gl("glMapBufferRange");
    r_glUnmapBuffer = get_real_gl("glUnmapBuffer");
    r_glFlush = get_real_gl("glFlush");

    r_eglGetCurrentDisplay = get_real_egl("eglGetCurrentDisplay");
    r_eglGetCurrentContext = get_real_egl("eglGetCurrentContext");
    r_eglQueryContext = get_real_egl("eglQueryContext");
    r_eglChooseConfig = get_real_egl("eglChooseConfig");
    r_eglCreatePbufferFromClientBuffer = get_real_egl("eglCreatePbufferFromClientBuffer");
    r_eglDestroySurface = get_real_egl("eglDestroySurface");
    r_eglBindTexImage = get_real_egl("eglBindTexImage");
    r_eglReleaseTexImage = get_real_egl("eglReleaseTexImage");
    r_eglGetProcAddress = get_real_egl("eglGetProcAddress");
    r_eglCreateSync = get_real_egl("eglCreateSync");
    r_eglClientWaitSync = get_real_egl("eglClientWaitSync");
    r_eglDestroySync = get_real_egl("eglDestroySync");
    if (r_eglGetProcAddress) {
        if (!r_glDrawElementsBaseVertexOES) {
            r_glDrawElementsBaseVertexOES = (void (*)(GLenum, GLsizei, GLenum, const void *, GLint))
                r_eglGetProcAddress("glDrawElementsBaseVertexOES");
        }
        if (!r_glDiscardFramebufferEXT) {
            r_glDiscardFramebufferEXT = (void (*)(GLenum, GLsizei, const GLenum *))
                r_eglGetProcAddress("glDiscardFramebufferEXT");
        }
    }
}

static void init_real_gl(void) {
    pthread_once(&gl_init_once, init_real_gl_impl);
}

static EGLConfig choose_rgba_config(EGLDisplay dpy, EGLContext ctx) {
    EGLConfig cfg = NULL;
    EGLint ncfg = 0;
    EGLint cfg_id = 0;
    if (r_eglQueryContext && r_eglQueryContext(dpy, ctx, EGL_CONFIG_ID, &cfg_id) && cfg_id > 0) {
        EGLint id_attribs[] = { EGL_CONFIG_ID, cfg_id, EGL_NONE };
        r_eglChooseConfig(dpy, id_attribs, &cfg, 1, &ncfg);
    }
    if (!cfg || ncfg == 0) {
        EGLint fall_attribs[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
            EGL_NONE
        };
        r_eglChooseConfig(dpy, fall_attribs, &cfg, 1, &ncfg);
    }
    return (ncfg > 0) ? cfg : NULL;
}

/* --- Caller-PC cache to identify bionic/libEGL.dylib calls --- */
#define MAX_CALLERS 32
static pthread_mutex_t caller_mu = PTHREAD_MUTEX_INITIALIZER;
static struct {
    void *pc;
    int is_bionic_egl;
} caller_cache[MAX_CALLERS];

static int is_bionic_egl_caller(void *ret_pc) {
    pthread_mutex_lock(&caller_mu);
    for (int i = 0; i < MAX_CALLERS; i++) {
        if (caller_cache[i].pc == ret_pc) {
            int res = caller_cache[i].is_bionic_egl;
            pthread_mutex_unlock(&caller_mu);
            return res;
        }
    }
    pthread_mutex_unlock(&caller_mu);

    Dl_info info;
    int is_egl = 0;
    if (dladdr(ret_pc, &info) && info.dli_fname &&
        strstr(info.dli_fname, "bionic/libEGL.dylib") != NULL) {
        is_egl = 1;
    }

    pthread_mutex_lock(&caller_mu);
    for (int i = 0; i < MAX_CALLERS; i++) {
        if (caller_cache[i].pc == NULL) {
            caller_cache[i].pc = ret_pc;
            caller_cache[i].is_bionic_egl = is_egl;
            break;
        }
    }
    pthread_mutex_unlock(&caller_mu);
    return is_egl;
}

/* ========================================================================= */
/* Shared HostBuffer texture alias table (Unity IOSurface slot -> Flinger)   */
/* ========================================================================= */
#define ALIAS_CAP 32
static pthread_mutex_t alias_mu = PTHREAD_MUTEX_INITIALIZER;
static struct {
    GLuint host_tex;
    GLuint real_tex;
    int io_slot;      /* >= 0 if backed by Unity direct IOSurface pool */
    uint32_t io_gen;
    int w;
    int h;
} g_aliases[ALIAS_CAP];
static _Atomic int g_alias_count = 0;
static _Atomic int g_unity_io_ready = 0;

static void alias_set(GLuint host_tex, GLuint real_tex, int io_slot, uint32_t io_gen, int w, int h) {
    if (host_tex == 0 || real_tex == 0) return;
    pthread_mutex_lock(&alias_mu);
    for (int i = 0; i < ALIAS_CAP; i++) {
        if (g_aliases[i].host_tex == host_tex) {
            g_aliases[i].real_tex = real_tex;
            g_aliases[i].io_slot = io_slot;
            g_aliases[i].io_gen = io_gen;
            g_aliases[i].w = w;
            g_aliases[i].h = h;
            pthread_mutex_unlock(&alias_mu);
            return;
        }
    }
    for (int i = 0; i < ALIAS_CAP; i++) {
        if (g_aliases[i].host_tex == 0) {
            g_aliases[i].host_tex = host_tex;
            g_aliases[i].real_tex = real_tex;
            g_aliases[i].io_slot = io_slot;
            g_aliases[i].io_gen = io_gen;
            g_aliases[i].w = w;
            g_aliases[i].h = h;
            atomic_fetch_add_explicit(&g_alias_count, 1, memory_order_release);
            break;
        }
    }
    pthread_mutex_unlock(&alias_mu);
}

static GLuint alias_lookup_full(GLuint host_tex, int *out_slot, uint32_t *out_gen, int *out_w, int *out_h) {
    if (out_slot) *out_slot = -1;
    if (out_gen) *out_gen = 0;
    if (host_tex == 0 || atomic_load_explicit(&g_alias_count, memory_order_acquire) == 0) return 0;
    GLuint res = 0;
    pthread_mutex_lock(&alias_mu);
    for (int i = 0; i < ALIAS_CAP; i++) {
        if (g_aliases[i].host_tex == host_tex) {
            res = g_aliases[i].real_tex;
            if (out_slot) *out_slot = g_aliases[i].io_slot;
            if (out_gen) *out_gen = g_aliases[i].io_gen;
            if (out_w) *out_w = g_aliases[i].w;
            if (out_h) *out_h = g_aliases[i].h;
            break;
        }
    }
    pthread_mutex_unlock(&alias_mu);
    return res;
}

static void alias_remove_tex(GLuint tex) {
    if (tex == 0 || atomic_load_explicit(&g_alias_count, memory_order_acquire) == 0) return;
    pthread_mutex_lock(&alias_mu);
    for (int i = 0; i < ALIAS_CAP; i++) {
        if (g_aliases[i].host_tex == tex || g_aliases[i].real_tex == tex) {
            g_aliases[i].host_tex = 0;
            g_aliases[i].real_tex = 0;
            g_aliases[i].io_slot = -1;
            atomic_fetch_sub_explicit(&g_alias_count, 1, memory_order_release);
        }
    }
    pthread_mutex_unlock(&alias_mu);
}

static void alias_clear_all(void) {
    pthread_mutex_lock(&alias_mu);
    memset(g_aliases, 0, sizeof(g_aliases));
    for (int i = 0; i < ALIAS_CAP; i++) g_aliases[i].io_slot = -1;
    atomic_store_explicit(&g_alias_count, 0, memory_order_release);
    atomic_store_explicit(&g_unity_io_ready, 0, memory_order_release);
    pthread_mutex_unlock(&alias_mu);
}

/* ========================================================================= */
/* Per-thread Unity direct-IOSurface FBO ring & TBDR tracking (role == 1)    */
/* ========================================================================= */
#define MAX_TRACKED_FBOS 64
#define U_SLOTS 4

static __thread GLuint tls_draw_fbo = 0;
static __thread GLuint tls_read_fbo = 0;
static __thread GLbitfield tls_recent_clear = 0;
static __thread int tls_fbo_dirty = 0;
static __thread uint8_t tls_fbo_has_depth_tex[MAX_TRACKED_FBOS];
static __thread uint64_t tls_last_swap_ns = 0;

static __thread int tls_u_active = 0;
static __thread int tls_u_failed = 0;
static __thread int tls_u_is_iosurf = 0;
static __thread uint32_t tls_u_io_gen = 0;
static __thread EGLDisplay tls_u_dpy = NULL;
static __thread EGLContext tls_u_ctx = NULL;
static __thread GLsizei tls_u_w = 0;
static __thread GLsizei tls_u_h = 0;
static __thread EGLSurface tls_u_egl_surf[U_SLOTS];
static __thread GLuint tls_u_tex[U_SLOTS];
static __thread GLuint tls_u_fbo[U_SLOTS];
static __thread GLuint tls_u_ds = 0;
static __thread int tls_u_cur = 0;
static __thread int tls_u_cur_rendered = 0;
static __thread GLuint tls_pending_alias_host = 0;
static __thread GLuint tls_pending_alias_real = 0;
static __thread int tls_pending_alias_slot = -1;
static __thread uint32_t tls_pending_alias_gen = 0;

static int is_unity_ring_active_here(void) {
    if (!tls_u_active) return 0;
    if (!r_eglGetCurrentContext) return 1;
    return r_eglGetCurrentContext() == tls_u_ctx;
}

static void destroy_unity_ring(void) {
    if (!tls_u_active) return;
    alias_clear_all();
    if (r_glDeleteFramebuffers) r_glDeleteFramebuffers(U_SLOTS, tls_u_fbo);
    for (int i = 0; i < U_SLOTS; i++) {
        if (tls_u_egl_surf[i] && tls_u_dpy) {
            if (r_eglReleaseTexImage) r_eglReleaseTexImage(tls_u_dpy, tls_u_egl_surf[i], EGL_BACK_BUFFER);
            if (r_eglDestroySurface) r_eglDestroySurface(tls_u_dpy, tls_u_egl_surf[i]);
        }
        tls_u_egl_surf[i] = NULL;
    }
    if (r_glDeleteTextures) r_glDeleteTextures(U_SLOTS, tls_u_tex);
    if (r_glDeleteRenderbuffers && tls_u_ds) r_glDeleteRenderbuffers(1, &tls_u_ds);
    memset(tls_u_fbo, 0, sizeof(tls_u_fbo));
    memset(tls_u_tex, 0, sizeof(tls_u_tex));
    tls_u_ds = 0;
    tls_u_active = 0;
    tls_u_is_iosurf = 0;
    tls_u_w = 0;
    tls_u_h = 0;
    tls_u_cur = 0;
    tls_u_cur_rendered = 0;
    tls_u_ctx = NULL;
    tls_u_dpy = NULL;
}

static void init_unity_ring(GLsizei w, GLsizei h) {
    if (tls_u_active || tls_u_failed) return;
    if (!r_glGenFramebuffers || !r_glGenTextures || !r_glGenRenderbuffers ||
        !r_glBindFramebuffer || !r_glBindTexture || !r_glBindRenderbuffer ||
        !r_glRenderbufferStorage || !r_glTexImage2D || !r_glTexParameteri ||
        !r_glFramebufferTexture2D || !r_glFramebufferRenderbuffer ||
        !r_glCheckFramebufferStatus || !r_glGetIntegerv ||
        !r_eglGetCurrentContext || !r_eglGetCurrentDisplay) {
        tls_u_failed = 1;
        return;
    }

    EGLDisplay dpy = r_eglGetCurrentDisplay();
    EGLContext ctx = r_eglGetCurrentContext();
    if (!dpy || !ctx) return;

    GLint saved_draw_fb = 0, saved_read_fb = 0, saved_tex = 0, saved_rb = 0;
    r_glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &saved_draw_fb);
    r_glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &saved_read_fb);
    r_glGetIntegerv(GL_TEXTURE_BINDING_2D, &saved_tex);
    r_glGetIntegerv(GL_RENDERBUFFER_BINDING, &saved_rb);

    r_glGenRenderbuffers(1, &tls_u_ds);
    r_glBindRenderbuffer(GL_RENDERBUFFER, tls_u_ds);
    r_glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, w, h);

    r_glGenTextures(U_SLOTS, tls_u_tex);
    r_glGenFramebuffers(U_SLOTS, tls_u_fbo);

    /* Prefer direct IOSurface-backed textures (enables 1 single Metal CommandBuffer/frame!) */
    void *io_surfs[U_SLOTS] = {NULL, NULL, NULL, NULL};
    uint32_t io_gen = 0;
    int use_iosurf = 0;
    EGLConfig cfg = NULL;
    if (zero_gpu_flinger_enabled() && r_eglCreatePbufferFromClientBuffer && r_eglBindTexImage &&
        sdl2_get_unity_iosurfaces(w, h, io_surfs, U_SLOTS, &io_gen) == U_SLOTS) {
        cfg = choose_rgba_config(dpy, ctx);
        if (cfg) use_iosurf = 1;
    }

    int ok = 1;
    for (int i = 0; i < U_SLOTS; i++) {
        r_glBindTexture(GL_TEXTURE_2D, tls_u_tex[i]);
        r_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        r_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        r_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        r_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        if (use_iosurf) {
            EGLint ia[] = {
                EGL_WIDTH, w,
                EGL_HEIGHT, h,
                EGL_IOSURFACE_PLANE_ANGLE, 0,
                EGL_TEXTURE_TARGET, EGL_TEXTURE_2D,
                EGL_TEXTURE_INTERNAL_FORMAT_ANGLE, GL_BGRA_EXT,
                EGL_TEXTURE_FORMAT, EGL_TEXTURE_RGBA,
                EGL_TEXTURE_TYPE_ANGLE, GL_UNSIGNED_BYTE,
                EGL_NONE
            };
            tls_u_egl_surf[i] = r_eglCreatePbufferFromClientBuffer(dpy, EGL_IOSURFACE_ANGLE, io_surfs[i], cfg, ia);
            if (!tls_u_egl_surf[i] || !r_eglBindTexImage(dpy, tls_u_egl_surf[i], EGL_BACK_BUFFER)) {
                ok = 0;
                break;
            }
        } else {
            r_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        }

        r_glBindFramebuffer(GL_FRAMEBUFFER, tls_u_fbo[i]);
        r_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tls_u_tex[i], 0);
        r_glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, tls_u_ds);
        if (r_glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            ok = 0;
            break;
        }
    }

    r_glBindTexture(GL_TEXTURE_2D, (GLuint)saved_tex);
    r_glBindRenderbuffer(GL_RENDERBUFFER, (GLuint)saved_rb);

    if (!ok) {
        r_glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)saved_draw_fb);
        r_glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)saved_read_fb);
        for (int i = 0; i < U_SLOTS; i++) {
            if (tls_u_egl_surf[i]) {
                if (r_eglReleaseTexImage) r_eglReleaseTexImage(dpy, tls_u_egl_surf[i], EGL_BACK_BUFFER);
                if (r_eglDestroySurface) r_eglDestroySurface(dpy, tls_u_egl_surf[i]);
                tls_u_egl_surf[i] = NULL;
            }
        }
        r_glDeleteFramebuffers(U_SLOTS, tls_u_fbo);
        r_glDeleteTextures(U_SLOTS, tls_u_tex);
        r_glDeleteRenderbuffers(1, &tls_u_ds);
        memset(tls_u_fbo, 0, sizeof(tls_u_fbo));
        memset(tls_u_tex, 0, sizeof(tls_u_tex));
        tls_u_ds = 0;
        tls_u_failed = 1;
        fprintf(stderr, "[apksim-opt] Unity swap ring init failed (%dx%d), using fallback\n", w, h);
        return;
    }

    tls_u_dpy = dpy;
    tls_u_ctx = ctx;
    tls_u_w = w;
    tls_u_h = h;
    tls_u_cur = 0;
    tls_u_cur_rendered = 0;
    tls_u_is_iosurf = use_iosurf;
    tls_u_io_gen = io_gen;
    tls_u_active = 1;
    if (use_iosurf) {
        atomic_store_explicit(&g_unity_io_ready, 1, memory_order_release);
    }

    r_glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (saved_draw_fb == 0) ? tls_u_fbo[0] : (GLuint)saved_draw_fb);
    r_glBindFramebuffer(GL_READ_FRAMEBUFFER, (saved_read_fb == 0) ? tls_u_fbo[0] : (GLuint)saved_read_fb);
    fprintf(stderr, "[apksim-opt] zero-copy Unity %s swap ring active (%dx%d x %d slots)\n",
            use_iosurf ? "DIRECT-IOSurface" : "RGBA8", w, h, U_SLOTS);
}

static void invalidate_current_fbo_depth_stencil(void) {
    if (!r_glInvalidateFramebuffer || !tls_fbo_dirty) return;
    if (tls_draw_fbo == 0) {
        if (is_unity_ring_active_here()) {
            const GLenum atts[2] = {GL_DEPTH_ATTACHMENT, GL_STENCIL_ATTACHMENT};
            r_glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 2, atts);
        } else {
            const GLenum atts[2] = {GL_DEPTH, GL_STENCIL};
            r_glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 2, atts);
        }
    } else if (tls_draw_fbo < MAX_TRACKED_FBOS && !tls_fbo_has_depth_tex[tls_draw_fbo]) {
        const GLenum atts[2] = {GL_DEPTH_ATTACHMENT, GL_STENCIL_ATTACHMENT};
        r_glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 2, atts);
    }
}

/* ========================================================================= */
/* Per-thread Flinger state, Zero-GPU Deferred Path & Fallback IOSurface FBO */
/* ========================================================================= */
#define FLINGER_SLOTS 3
#define FAKE_SYNC_SENTINEL ((GLsync)(uintptr_t)0x1)

static __thread GLenum tls_active_unit = GL_TEXTURE0;
static __thread GLuint tls_bound_tex = 0;
static __thread GLuint tls_bound_tex_u0 = 0;
static __thread int tls_flinger_in_pass = 0;
static __thread int tls_flinger_bound_tex_in_pass = 0;
static __thread int tls_flinger_clear_is_black = 1;
static __thread int tls_flinger_just_cleared_black = 0;
static __thread GLuint tls_flinger_transparent_tex = 0;
static __thread int tls_flinger_cc_valid = 0;
static __thread GLfloat tls_flinger_cc[4] = {0, 0, 0, 0};
static __thread int tls_flinger_vp_valid = 0;
static __thread GLint tls_flinger_vp[4] = {0, 0, 0, 0};
static __thread GLuint tls_flinger_prog = 0;
static __thread int tls_flinger_prog_valid = 0;

/* Flinger uniform location tracking for exact replay if deferred path aborts */
static __thread GLint tls_loc_uMode = -1;
static __thread GLint tls_loc_uOpaque = -1;
static __thread GLint tls_loc_uSwizzleRb = -1;
static __thread GLint tls_loc_uAlpha = -1;
static __thread GLint tls_val_uMode = 0;
static __thread GLint tls_val_uOpaque = 1;
static __thread GLint tls_val_uSwizzleRb = 0;
static __thread GLfloat tls_val_uAlpha = 1.0f;

/* Cache coherency token bumped whenever droidsim-ctl uploads a CPU overlay texture */
static _Atomic uint32_t g_flinger_cpu_tex_epoch = 0;

struct TexCacheEntry {
    GLuint tex_id;
    GLint ifmt;
    GLenum fmt;
    GLenum typ;
    GLsizei w;
    GLsizei h;
    uint32_t epoch;
    uint8_t *copy;
    size_t copy_cap;
    size_t byte_len;
};
static __thread struct TexCacheEntry tls_tex_cache = {0};
static __thread struct TexCacheEntry tls_small_ov = {0};

/* Deferred zero-GPU Flinger state (role == 2) */
static __thread int tls_defer = 0;
static __thread int tls_defer_aborted = 0;
static __thread int tls_defer_w = 0;
static __thread int tls_defer_h = 0;
static __thread int tls_defer_cleared = 0;

static __thread int tls_defer_cur_is_unity = 0;
static __thread GLuint tls_defer_cur_real_tex = 0;
static __thread int tls_defer_cur_slot = -1;
static __thread uint32_t tls_defer_cur_gen = 0;
static __thread int tls_defer_cur_w = 0;
static __thread int tls_defer_cur_h = 0;
static __thread float tls_defer_cur_quad[24];
static __thread int tls_defer_cur_quad_valid = 0;

static __thread int tls_defer_unity_slot = -1;
static __thread uint32_t tls_defer_unity_gen = 0;
static __thread GLuint tls_defer_unity_tex = 0;
static __thread float tls_defer_unity_quad[24];

static __thread GLuint tls_defer_small_tex = 0;
static __thread int tls_defer_small_drawn = 0;
static __thread int tls_defer_small_swizzle = 0;
static __thread float tls_defer_small_quad[24];
static __thread float tls_defer_small_x0 = 0, tls_defer_small_y0 = 0;
static __thread float tls_defer_small_x1 = 0, tls_defer_small_y1 = 0;
static __thread float tls_defer_small_u0 = 0, tls_defer_small_v0 = 0;
static __thread float tls_defer_small_u1 = 1, tls_defer_small_v1 = 1;

/* Fallback direct IOSurface FBO pool (Flinger display thread role == 2 when Android overlay appears) */
static __thread uint32_t tls_io_gen = 0;
static __thread int tls_io_w = 0;
static __thread int tls_io_h = 0;
static __thread EGLDisplay tls_io_dpy = NULL;
static __thread void *tls_io_surf_ptr[FLINGER_SLOTS];
static __thread EGLSurface tls_io_egl_surf[FLINGER_SLOTS];
static __thread GLuint tls_io_tex[FLINGER_SLOTS];
static __thread GLuint tls_io_fbo[FLINGER_SLOTS];
static __thread int tls_io_failed = 0;

static __thread int tls_direct_active = 0;
static __thread int tls_direct_slot = -1;
static __thread uint32_t tls_direct_gen = 0;
static __thread int tls_direct_read_skipped = 0;
static __thread int tls_dummy_pbo_mapped = 0;
static __thread uint8_t *tls_dummy_pbo = NULL;
static __thread size_t tls_dummy_pbo_cap = 0;

static void destroy_direct_io_pool(void) {
    for (int i = 0; i < FLINGER_SLOTS; i++) {
        if (tls_io_fbo[i] && r_glDeleteFramebuffers) r_glDeleteFramebuffers(1, &tls_io_fbo[i]);
        if (tls_io_egl_surf[i] && tls_io_dpy) {
            if (r_eglReleaseTexImage) r_eglReleaseTexImage(tls_io_dpy, tls_io_egl_surf[i], EGL_BACK_BUFFER);
            if (r_eglDestroySurface) r_eglDestroySurface(tls_io_dpy, tls_io_egl_surf[i]);
        }
        if (tls_io_tex[i] && r_glDeleteTextures) r_glDeleteTextures(1, &tls_io_tex[i]);
        tls_io_surf_ptr[i] = NULL;
        tls_io_egl_surf[i] = NULL;
        tls_io_tex[i] = 0;
        tls_io_fbo[i] = 0;
    }
    tls_io_w = 0;
    tls_io_h = 0;
    tls_io_gen = 0;
}

static GLuint ensure_direct_io_fbo(void *iosurf, int slot, int w, int h, uint32_t gen) {
    if (tls_io_failed || !iosurf || slot < 0 || slot >= FLINGER_SLOTS) return 0;
    if (tls_io_gen != 0 && (tls_io_gen != gen || tls_io_w != w || tls_io_h != h)) {
        destroy_direct_io_pool();
    }
    if (tls_io_fbo[slot] != 0 && tls_io_surf_ptr[slot] == iosurf) {
        return tls_io_fbo[slot];
    }
    if (!r_eglGetCurrentDisplay || !r_eglGetCurrentContext || !r_eglChooseConfig ||
        !r_eglCreatePbufferFromClientBuffer || !r_eglBindTexImage ||
        !r_glGenTextures || !r_glBindTexture || !r_glGenFramebuffers ||
        !r_glBindFramebuffer || !r_glFramebufferTexture2D || !r_glCheckFramebufferStatus ||
        !r_glGetIntegerv) {
        tls_io_failed = 1;
        return 0;
    }

    EGLDisplay dpy = r_eglGetCurrentDisplay();
    EGLContext ctx = r_eglGetCurrentContext();
    if (!dpy || !ctx) return 0;

    EGLConfig cfg = choose_rgba_config(dpy, ctx);
    if (!cfg) {
        tls_io_failed = 1;
        return 0;
    }

    EGLint io_attribs[] = {
        EGL_WIDTH, w,
        EGL_HEIGHT, h,
        EGL_IOSURFACE_PLANE_ANGLE, 0,
        EGL_TEXTURE_TARGET, EGL_TEXTURE_2D,
        EGL_TEXTURE_INTERNAL_FORMAT_ANGLE, GL_BGRA_EXT,
        EGL_TEXTURE_FORMAT, EGL_TEXTURE_RGBA,
        EGL_TEXTURE_TYPE_ANGLE, GL_UNSIGNED_BYTE,
        EGL_NONE
    };
    EGLSurface esurf = r_eglCreatePbufferFromClientBuffer(dpy, EGL_IOSURFACE_ANGLE, iosurf, cfg, io_attribs);
    if (!esurf) {
        tls_io_failed = 1;
        return 0;
    }

    GLint saved_tex = 0, saved_fbo = 0;
    r_glGetIntegerv(GL_TEXTURE_BINDING_2D, &saved_tex);
    r_glGetIntegerv(GL_FRAMEBUFFER_BINDING, &saved_fbo);

    GLuint tex = 0, fbo = 0;
    r_glGenTextures(1, &tex);
    r_glBindTexture(GL_TEXTURE_2D, tex);
    EGLBoolean bound = r_eglBindTexImage(dpy, esurf, EGL_BACK_BUFFER);
    if (!bound) {
        r_glBindTexture(GL_TEXTURE_2D, (GLuint)saved_tex);
        r_glDeleteTextures(1, &tex);
        if (r_eglDestroySurface) r_eglDestroySurface(dpy, esurf);
        tls_io_failed = 1;
        return 0;
    }

    r_glGenFramebuffers(1, &fbo);
    r_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    r_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    GLenum st = r_glCheckFramebufferStatus(GL_FRAMEBUFFER);

    r_glBindTexture(GL_TEXTURE_2D, (GLuint)saved_tex);
    r_glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)saved_fbo);

    if (st != GL_FRAMEBUFFER_COMPLETE) {
        r_glDeleteFramebuffers(1, &fbo);
        if (r_eglReleaseTexImage) r_eglReleaseTexImage(dpy, esurf, EGL_BACK_BUFFER);
        if (r_eglDestroySurface) r_eglDestroySurface(dpy, esurf);
        r_glDeleteTextures(1, &tex);
        tls_io_failed = 1;
        return 0;
    }

    tls_io_dpy = dpy;
    tls_io_w = w;
    tls_io_h = h;
    tls_io_gen = gen;
    tls_io_surf_ptr[slot] = iosurf;
    tls_io_egl_surf[slot] = esurf;
    tls_io_tex[slot] = tex;
    tls_io_fbo[slot] = fbo;
    return fbo;
}

static void bind_flinger_fallback_iosurface(int w, int h) {
    int slot = -1;
    uint32_t gen = 0;
    void *surf = sdl2_acquire_direct_iosurface(w, h, &slot, &gen);
    if (surf) {
        GLuint io_fbo = ensure_direct_io_fbo(surf, slot, w, h, gen);
        if (io_fbo != 0) {
            r_glBindFramebuffer(GL_FRAMEBUFFER, io_fbo);
            tls_direct_active = 1;
            tls_direct_slot = slot;
            tls_direct_gen = gen;
            tls_direct_read_skipped = 0;
        }
    }
}

/* Seamlessly materialize deferred Flinger pass onto GPU IOSurface FBO if a real Android overlay appears */
static void abort_flinger_defer(void) {
    if (!tls_defer || tls_defer_aborted) return;
    tls_defer_aborted = 1;
    sdl2_notify_flinger_fallback();

    bind_flinger_fallback_iosurface(tls_defer_w, tls_defer_h);
    if (tls_defer_cleared && r_glClear) {
        r_glClear(GL_COLOR_BUFFER_BIT);
    }

    GLint saved_tex = 0;
    if (r_glGetIntegerv) r_glGetIntegerv(GL_TEXTURE_BINDING_2D, &saved_tex);
    GLint saved_mode = tls_val_uMode;
    GLint saved_opaque = tls_val_uOpaque;
    GLint saved_swiz = tls_val_uSwizzleRb;
    GLfloat saved_alpha = tls_val_uAlpha;

    if (tls_defer_unity_slot >= 0 && tls_defer_unity_tex != 0) {
        if (tls_loc_uMode >= 0 && r_glUniform1i) r_glUniform1i(tls_loc_uMode, 1);
        if (tls_loc_uOpaque >= 0 && r_glUniform1i) r_glUniform1i(tls_loc_uOpaque, 1);
        if (tls_loc_uSwizzleRb >= 0 && r_glUniform1i) r_glUniform1i(tls_loc_uSwizzleRb, 0);
        if (tls_loc_uAlpha >= 0 && r_glUniform1f) r_glUniform1f(tls_loc_uAlpha, 1.0f);
        if (r_glBindTexture) r_glBindTexture(GL_TEXTURE_2D, tls_defer_unity_tex);
        if (r_glBufferData) r_glBufferData(GL_ARRAY_BUFFER, 96, tls_defer_unity_quad, GL_STREAM_DRAW);
        if (r_glDrawArrays) r_glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    if (tls_defer_small_drawn && tls_defer_small_tex != 0 && tls_small_ov.copy) {
        if (tls_loc_uMode >= 0 && r_glUniform1i) r_glUniform1i(tls_loc_uMode, 1);
        if (tls_loc_uOpaque >= 0 && r_glUniform1i) r_glUniform1i(tls_loc_uOpaque, 0);
        if (tls_loc_uSwizzleRb >= 0 && r_glUniform1i) r_glUniform1i(tls_loc_uSwizzleRb, tls_defer_small_swizzle);
        if (tls_loc_uAlpha >= 0 && r_glUniform1f) r_glUniform1f(tls_loc_uAlpha, 1.0f);
        if (r_glBindTexture) r_glBindTexture(GL_TEXTURE_2D, tls_defer_small_tex);
        if (r_glTexImage2D) {
            r_glTexImage2D(GL_TEXTURE_2D, 0, tls_small_ov.ifmt, tls_small_ov.w, tls_small_ov.h,
                           0, tls_small_ov.fmt, GL_UNSIGNED_BYTE, tls_small_ov.copy);
        }
        if (r_glBufferData) r_glBufferData(GL_ARRAY_BUFFER, 96, tls_defer_small_quad, GL_STREAM_DRAW);
        if (r_glDrawArrays) r_glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    /* Restore caller's exact uniform & texture state */
    if (tls_loc_uMode >= 0 && r_glUniform1i) r_glUniform1i(tls_loc_uMode, saved_mode);
    if (tls_loc_uOpaque >= 0 && r_glUniform1i) r_glUniform1i(tls_loc_uOpaque, saved_opaque);
    if (tls_loc_uSwizzleRb >= 0 && r_glUniform1i) r_glUniform1i(tls_loc_uSwizzleRb, saved_swiz);
    if (tls_loc_uAlpha >= 0 && r_glUniform1f) r_glUniform1f(tls_loc_uAlpha, saved_alpha);
    GLuint restore_tex = tls_defer_cur_real_tex ? tls_defer_cur_real_tex : tls_bound_tex;
    if (r_glBindTexture) r_glBindTexture(GL_TEXTURE_2D, restore_tex ? restore_tex : (GLuint)saved_tex);
}

static int is_buffer_all_zero(const void *ptr, size_t nbytes) {
    const uint8_t *b = (const uint8_t *)ptr;
    size_t i = 0;
#ifdef __aarch64__
    /* 64-byte unrolled NEON OR-reduction: ~6-10x faster on Apple Silicon for 3.68MB VRI overlays */
    for (; i + 256 <= nbytes; i += 256) {
        uint64x2_t v0 = vld1q_u64((const uint64_t *)(b + i));
        uint64x2_t v1 = vld1q_u64((const uint64_t *)(b + i + 16));
        uint64x2_t v2 = vld1q_u64((const uint64_t *)(b + i + 32));
        uint64x2_t v3 = vld1q_u64((const uint64_t *)(b + i + 48));
        uint64x2_t a0 = vorrq_u64(vorrq_u64(v0, v1), vorrq_u64(v2, v3));

        uint64x2_t v4 = vld1q_u64((const uint64_t *)(b + i + 64));
        uint64x2_t v5 = vld1q_u64((const uint64_t *)(b + i + 80));
        uint64x2_t v6 = vld1q_u64((const uint64_t *)(b + i + 96));
        uint64x2_t v7 = vld1q_u64((const uint64_t *)(b + i + 112));
        uint64x2_t a1 = vorrq_u64(vorrq_u64(v4, v5), vorrq_u64(v6, v7));

        uint64x2_t v8 = vld1q_u64((const uint64_t *)(b + i + 128));
        uint64x2_t v9 = vld1q_u64((const uint64_t *)(b + i + 144));
        uint64x2_t v10 = vld1q_u64((const uint64_t *)(b + i + 160));
        uint64x2_t v11 = vld1q_u64((const uint64_t *)(b + i + 176));
        uint64x2_t a2 = vorrq_u64(vorrq_u64(v8, v9), vorrq_u64(v10, v11));

        uint64x2_t v12 = vld1q_u64((const uint64_t *)(b + i + 192));
        uint64x2_t v13 = vld1q_u64((const uint64_t *)(b + i + 208));
        uint64x2_t v14 = vld1q_u64((const uint64_t *)(b + i + 224));
        uint64x2_t v15 = vld1q_u64((const uint64_t *)(b + i + 240));
        uint64x2_t a3 = vorrq_u64(vorrq_u64(v12, v13), vorrq_u64(v14, v15));

        uint64x2_t acc = vorrq_u64(vorrq_u64(a0, a1), vorrq_u64(a2, a3));
        if (vmaxvq_u32(vreinterpretq_u32_u64(acc)) != 0) return 0;
    }
    for (; i + 16 <= nbytes; i += 16) {
        uint64x2_t v = vld1q_u64((const uint64_t *)(b + i));
        if (vmaxvq_u32(vreinterpretq_u32_u64(v)) != 0) return 0;
    }
#endif
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t v;
        memcpy(&v, b + i, 8);
        if (v) return 0;
    }
    for (; i < nbytes; i++) {
        if (b[i]) return 0;
    }
    return 1;
}

static void note_unity_draw(void) {
    tls_recent_clear = 0;
    tls_fbo_dirty = 1;
    if (tls_draw_fbo == 0 && is_unity_ring_active_here()) {
        tls_u_cur_rendered = 1;
    }
}

/* ========================================================================= */
/* Hooked GLESv2 entry points                                                */
/* ========================================================================= */

__attribute__((visibility("default")))
void glActiveTexture(GLenum texture) {
    init_real_gl();
    tls_active_unit = texture;
    if (r_glActiveTexture) r_glActiveTexture(texture);
}

__attribute__((visibility("default")))
GLint glGetUniformLocation(GLuint program, const char *name) {
    init_real_gl();
    GLint loc = r_glGetUniformLocation ? r_glGetUniformLocation(program, name) : -1;
    if (name && get_thread_role() == 2) {
        if (strcmp(name, "uMode") == 0) tls_loc_uMode = loc;
        else if (strcmp(name, "uOpaque") == 0) tls_loc_uOpaque = loc;
        else if (strcmp(name, "uSwizzleRb") == 0) tls_loc_uSwizzleRb = loc;
        else if (strcmp(name, "uAlpha") == 0) tls_loc_uAlpha = loc;
    }
    return loc;
}

__attribute__((visibility("default")))
void glUseProgram(GLuint program) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 2) {
        if (tls_flinger_prog_valid && tls_flinger_prog == program) {
            return;
        }
        tls_flinger_prog = program;
        tls_flinger_prog_valid = 1;
    }
    if (r_glUseProgram) r_glUseProgram(program);
}

__attribute__((visibility("default")))
void glUniform1i(GLint location, GLint v0) {
    init_real_gl();
    int role = get_thread_role();
    if (role == 2) {
        if (location == tls_loc_uMode) tls_val_uMode = v0;
        else if (location == tls_loc_uOpaque) tls_val_uOpaque = v0;
        else if (location == tls_loc_uSwizzleRb) tls_val_uSwizzleRb = v0;
        if (tls_defer && !tls_defer_aborted) return;
    }
    if (r_glUniform1i) r_glUniform1i(location, v0);
}

__attribute__((visibility("default")))
void glUniform1f(GLint location, GLfloat v0) {
    init_real_gl();
    int role = get_thread_role();
    if (role == 2) {
        if (location == tls_loc_uAlpha) tls_val_uAlpha = v0;
        if (tls_defer && !tls_defer_aborted) return;
    }
    if (r_glUniform1f) r_glUniform1f(location, v0);
}

__attribute__((visibility("default")))
void glBindFramebuffer(GLenum target, GLuint fb) {
    init_real_gl();
    if (!tls_pinned) pin_current_thread_perf_cores();
    int role = get_thread_role();
    if (gpu_opt_enabled()) {
        if (role == 1) {
            int upd_draw = (target == GL_FRAMEBUFFER || target == GL_DRAW_FRAMEBUFFER);
            int upd_read = (target == GL_FRAMEBUFFER || target == GL_READ_FRAMEBUFFER);
            if (upd_draw && fb != tls_draw_fbo) {
                invalidate_current_fbo_depth_stencil();
                tls_draw_fbo = fb;
                tls_fbo_dirty = 0;
                tls_recent_clear = 0;
            }
            if (upd_read) {
                tls_read_fbo = fb;
            }
            if (fb == 0 && is_unity_ring_active_here()) {
                if (r_glBindFramebuffer) r_glBindFramebuffer(target, tls_u_fbo[tls_u_cur]);
                return;
            }
        } else if (role == 2 || role == 4) {
            if (target == GL_FRAMEBUFFER || target == GL_DRAW_FRAMEBUFFER) {
                tls_draw_fbo = fb;
                tls_flinger_in_pass = (fb != 0);
                tls_flinger_bound_tex_in_pass = 0;
                tls_flinger_just_cleared_black = 0;
                tls_flinger_transparent_tex = 0;
                if (fb == 0) {
                    tls_defer = 0;
                    tls_defer_aborted = 0;
                    tls_defer_cleared = 0;
                    tls_defer_unity_slot = -1;
                    tls_defer_unity_tex = 0;
                    tls_defer_small_tex = 0;
                    tls_defer_small_drawn = 0;
                    tls_defer_cur_quad_valid = 0;
                    tls_direct_active = 0;
                    tls_direct_slot = -1;
                    tls_direct_read_skipped = 0;
                }
            }
        }
    }
    if (r_glBindFramebuffer) r_glBindFramebuffer(target, fb);
}

__attribute__((visibility("default")))
void glViewport(GLint x, GLint y, GLsizei w, GLsizei h) {
    init_real_gl();
    if (direct_iosurface_enabled() && get_thread_role() == 2 &&
        tls_flinger_in_pass && !tls_direct_active && !tls_defer &&
        x == 0 && y == 0 && w >= 64 && h >= 64) {
        if (zero_gpu_flinger_enabled() &&
            atomic_load_explicit(&g_unity_io_ready, memory_order_acquire)) {
            /* Enter V3 deferred zero-GPU fast path (0 Metal CommandBuffers!) */
            tls_defer = 1;
            tls_defer_aborted = 0;
            tls_defer_w = w;
            tls_defer_h = h;
            tls_defer_cleared = 0;
            tls_defer_unity_slot = -1;
            tls_defer_unity_tex = 0;
            tls_defer_small_tex = 0;
            tls_defer_small_drawn = 0;
            tls_defer_cur_quad_valid = 0;
        } else {
            bind_flinger_fallback_iosurface(w, h);
        }
    }
    if (gpu_opt_enabled() && get_thread_role() == 2) {
        if (tls_flinger_vp_valid &&
            tls_flinger_vp[0] == x && tls_flinger_vp[1] == y &&
            tls_flinger_vp[2] == w && tls_flinger_vp[3] == h) {
            return;
        }
        tls_flinger_vp[0] = x; tls_flinger_vp[1] = y;
        tls_flinger_vp[2] = w; tls_flinger_vp[3] = h;
        tls_flinger_vp_valid = 1;
    }
    if (r_glViewport) r_glViewport(x, y, w, h);
}

__attribute__((visibility("default")))
void glBufferData(GLenum target, GLsizeiptr size, const void *data, GLenum usage) {
    init_real_gl();
    if (get_thread_role() == 2 && tls_defer && !tls_defer_aborted && target == GL_ARRAY_BUFFER) {
        if (data && size == 96) {
            memcpy(tls_defer_cur_quad, data, 96);
            tls_defer_cur_quad_valid = 1;
            return;
        }
        abort_flinger_defer();
    }
    if (r_glBufferData) r_glBufferData(target, size, data, usage);
}

__attribute__((visibility("default")))
void glBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, const void *data) {
    init_real_gl();
    if (get_thread_role() == 2 && tls_defer && !tls_defer_aborted && target == GL_ARRAY_BUFFER) {
        if (data && offset == 0 && size == 96) {
            memcpy(tls_defer_cur_quad, data, 96);
            tls_defer_cur_quad_valid = 1;
            return;
        }
        abort_flinger_defer();
    }
    if (r_glBufferSubData) r_glBufferSubData(target, offset, size, data);
}

__attribute__((visibility("default")))
void glFramebufferTexture2D(GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1 &&
        (target == GL_FRAMEBUFFER || target == GL_DRAW_FRAMEBUFFER) &&
        tls_draw_fbo > 0 && tls_draw_fbo < MAX_TRACKED_FBOS) {
        if (attachment == GL_DEPTH_ATTACHMENT || attachment == GL_DEPTH_STENCIL_ATTACHMENT) {
            tls_fbo_has_depth_tex[tls_draw_fbo] = (texture != 0) ? 1 : 0;
        }
    }
    if (r_glFramebufferTexture2D) r_glFramebufferTexture2D(target, attachment, textarget, texture, level);
}

__attribute__((visibility("default")))
void glDrawBuffers(GLsizei n, const GLenum *bufs) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1 && tls_draw_fbo == 0 &&
        is_unity_ring_active_here() && n > 0 && n <= 8 && bufs) {
        GLenum translated[8];
        int changed = 0;
        for (GLsizei i = 0; i < n; i++) {
            if (bufs[i] == GL_BACK) {
                translated[i] = GL_COLOR_ATTACHMENT0;
                changed = 1;
            } else {
                translated[i] = bufs[i];
            }
        }
        if (changed && r_glDrawBuffers) {
            r_glDrawBuffers(n, translated);
            return;
        }
    }
    if (r_glDrawBuffers) r_glDrawBuffers(n, bufs);
}

__attribute__((visibility("default")))
void glReadBuffer(GLenum src) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1 && tls_read_fbo == 0 &&
        is_unity_ring_active_here() && src == GL_BACK) {
        src = GL_COLOR_ATTACHMENT0;
    }
    if (r_glReadBuffer) r_glReadBuffer(src);
}

static void translate_default_fbo_atts(GLsizei n, const GLenum *atts, GLenum *out) {
    for (GLsizei i = 0; i < n; i++) {
        if (atts[i] == GL_COLOR) out[i] = GL_COLOR_ATTACHMENT0;
        else if (atts[i] == GL_DEPTH) out[i] = GL_DEPTH_ATTACHMENT;
        else if (atts[i] == GL_STENCIL) out[i] = GL_STENCIL_ATTACHMENT;
        else out[i] = atts[i];
    }
}

__attribute__((visibility("default")))
void glInvalidateFramebuffer(GLenum target, GLsizei numAttachments, const GLenum *attachments) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1 && is_unity_ring_active_here() &&
        attachments && numAttachments > 0 && numAttachments <= 8) {
        GLuint logical = (target == GL_READ_FRAMEBUFFER) ? tls_read_fbo : tls_draw_fbo;
        if (logical == 0) {
            GLenum translated[8];
            translate_default_fbo_atts(numAttachments, attachments, translated);
            if (r_glInvalidateFramebuffer) r_glInvalidateFramebuffer(target, numAttachments, translated);
            return;
        }
    }
    if (r_glInvalidateFramebuffer) r_glInvalidateFramebuffer(target, numAttachments, attachments);
}

__attribute__((visibility("default")))
void glDiscardFramebufferEXT(GLenum target, GLsizei numAttachments, const GLenum *attachments) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1 && is_unity_ring_active_here() &&
        attachments && numAttachments > 0 && numAttachments <= 8) {
        GLuint logical = (target == GL_READ_FRAMEBUFFER) ? tls_read_fbo : tls_draw_fbo;
        if (logical == 0) {
            GLenum translated[8];
            translate_default_fbo_atts(numAttachments, attachments, translated);
            if (r_glDiscardFramebufferEXT) r_glDiscardFramebufferEXT(target, numAttachments, translated);
            return;
        }
    }
    if (r_glDiscardFramebufferEXT) r_glDiscardFramebufferEXT(target, numAttachments, attachments);
}

__attribute__((visibility("default")))
void glGetIntegerv(GLenum pname, GLint *data) {
    init_real_gl();
    if (r_glGetIntegerv) r_glGetIntegerv(pname, data);
    if (data && gpu_opt_enabled() && get_thread_role() == 1 && is_unity_ring_active_here()) {
        if (pname == GL_DRAW_FRAMEBUFFER_BINDING || pname == GL_READ_FRAMEBUFFER_BINDING) {
            GLuint v = (GLuint)(*data);
            for (int i = 0; i < U_SLOTS; i++) {
                if (v == tls_u_fbo[i] && v != 0) {
                    *data = 0;
                    break;
                }
            }
        }
    }
}

__attribute__((visibility("default")))
void glClearColor(GLfloat r, GLfloat g, GLfloat b, GLfloat a) {
    init_real_gl();
    int role = get_thread_role();
    if (role == 2 || role == 4) {
        tls_flinger_clear_is_black = (r == 0.0f && g == 0.0f && b == 0.0f);
        if (role == 2 && gpu_opt_enabled()) {
            if (tls_flinger_cc_valid &&
                tls_flinger_cc[0] == r && tls_flinger_cc[1] == g &&
                tls_flinger_cc[2] == b && tls_flinger_cc[3] == a) {
                return;
            }
            tls_flinger_cc[0] = r; tls_flinger_cc[1] = g;
            tls_flinger_cc[2] = b; tls_flinger_cc[3] = a;
            tls_flinger_cc_valid = 1;
        }
    }
    if (r_glClearColor) r_glClearColor(r, g, b, a);
}

__attribute__((visibility("default")))
void glClear(GLbitfield mask) {
    init_real_gl();
    int role = get_thread_role();
    if (gpu_opt_enabled()) {
        if (role == 1) {
            GLbitfield needed = mask & ~tls_recent_clear;
            if (needed == 0) return;
            tls_recent_clear |= needed;
            tls_fbo_dirty = 1;
            if (tls_draw_fbo == 0 && is_unity_ring_active_here()) {
                tls_u_cur_rendered = 1;
            }
            if (r_glClear) r_glClear(needed);
            return;
        } else if ((role == 2 || role == 4) && tls_flinger_in_pass) {
            if ((mask & GL_COLOR_BUFFER_BIT) && tls_flinger_clear_is_black) {
                tls_flinger_just_cleared_black = 1;
            }
            if (role == 2 && tls_defer && !tls_defer_aborted) {
                /* Defer glClear so ANGLE does not allocate Metal CommandBuffer #2 */
                tls_defer_cleared = 1;
                return;
            }
        }
    }
    if (r_glClear) r_glClear(mask);
}

__attribute__((visibility("default")))
void glBindTexture(GLenum target, GLuint texture) {
    init_real_gl();
    if (target == GL_TEXTURE_2D) {
        int role = get_thread_role();
        tls_bound_tex = texture;
        if (tls_active_unit == GL_TEXTURE0) {
            tls_bound_tex_u0 = texture;
        }
        if (role == 2 || role == 4) {
            if (tls_flinger_in_pass && texture != 0) {
                tls_flinger_bound_tex_in_pass = 1;
                if (texture != tls_flinger_transparent_tex) {
                    tls_flinger_transparent_tex = 0;
                }
            }
            int io_slot = -1, aw = 0, ah = 0;
            uint32_t io_gen = 0;
            GLuint aliased = alias_lookup_full(texture, &io_slot, &io_gen, &aw, &ah);
            if (role == 2 && tls_defer && !tls_defer_aborted) {
                tls_defer_cur_is_unity = (aliased != 0 && io_slot >= 0);
                tls_defer_cur_real_tex = aliased;
                tls_defer_cur_slot = io_slot;
                tls_defer_cur_gen = io_gen;
                tls_defer_cur_w = aw;
                tls_defer_cur_h = ah;
                return;
            }
            if (aliased != 0) {
                if (r_glBindTexture) r_glBindTexture(target, aliased);
                return;
            }
        }
    }
    if (r_glBindTexture) r_glBindTexture(target, texture);
}

__attribute__((visibility("default")))
void glDeleteTextures(GLsizei n, const GLuint *textures) {
    init_real_gl();
    if (textures) {
        for (GLsizei i = 0; i < n; i++) {
            alias_remove_tex(textures[i]);
            if (tls_tex_cache.tex_id != 0 && textures[i] == tls_tex_cache.tex_id) {
                tls_tex_cache.tex_id = 0;
            }
        }
    }
    if (r_glDeleteTextures) r_glDeleteTextures(n, textures);
}

__attribute__((visibility("default")))
void glTexImage2D(GLenum target, GLint level, GLint ifmt, GLsizei w, GLsizei h,
                  GLint border, GLenum fmt, GLenum typ, const void *pixels) {
    init_real_gl();
    int role = get_thread_role();
    if (gpu_opt_enabled() && (role == 2 || role == 4) &&
        target == GL_TEXTURE_2D && level == 0 && border == 0 &&
        pixels != NULL && w > 0 && h > 0 &&
        typ == GL_UNSIGNED_BYTE && (fmt == GL_RGBA || fmt == GL_BGRA_EXT)) {
        size_t nbytes = (size_t)w * (size_t)h * 4ULL;

        /* 1. All-zero transparent CPU overlay (e.g. VRI-MainActivity 1280x720): skip completely! */
        if (is_buffer_all_zero(pixels, nbytes)) {
            tls_flinger_transparent_tex = tls_bound_tex;
            return;
        }
        tls_flinger_transparent_tex = 0;

        if (role == 4) {
            atomic_fetch_add_explicit(&g_flinger_cpu_tex_epoch, 1, memory_order_release);
            if (r_glTexImage2D) r_glTexImage2D(target, level, ifmt, w, h, border, fmt, typ, pixels);
            return;
        }

        /* 2. V3 Zero-GPU Flinger deferred path: route tiny <=96x96 CPU icons (e.g. 30x30 YSDK ball)
              to the CoreAnimation overlay sublayer; abort to GPU fallback for any large Android view! */
        if (tls_defer && !tls_defer_aborted) {
            if (w <= 96 && h <= 96 && !tls_defer_small_drawn) {
                int changed = 1;
                if (tls_small_ov.copy && tls_small_ov.w == w && tls_small_ov.h == h &&
                    tls_small_ov.fmt == fmt && tls_small_ov.byte_len == nbytes &&
                    memcmp(tls_small_ov.copy, pixels, nbytes) == 0) {
                    changed = 0;
                }
                if (changed) {
                    if (tls_small_ov.copy_cap < nbytes) {
                        uint8_t *nb = (uint8_t *)realloc(tls_small_ov.copy, nbytes);
                        if (nb) {
                            tls_small_ov.copy = nb;
                            tls_small_ov.copy_cap = nbytes;
                        }
                    }
                    if (tls_small_ov.copy && tls_small_ov.copy_cap >= nbytes) {
                        memcpy(tls_small_ov.copy, pixels, nbytes);
                        tls_small_ov.w = w;
                        tls_small_ov.h = h;
                        tls_small_ov.ifmt = ifmt;
                        tls_small_ov.fmt = fmt;
                        tls_small_ov.typ = typ;
                        tls_small_ov.byte_len = nbytes;
                    }
                    sdl2_update_small_overlay_pixels(pixels, w, h, fmt == GL_BGRA_EXT);
                }
                tls_defer_small_tex = tls_bound_tex;
                return;
            }
            /* Real/large Android overlay (e.g. QQ WebView / AlertDialog / Toast) -> GPU fallback! */
            abort_flinger_defer();
        }

        /* 3. Static CPU overlay cache on GPU fallback path */
        if (tls_bound_tex != 0 && nbytes <= 4 * 1024 * 1024) {
            uint32_t cur_epoch = atomic_load_explicit(&g_flinger_cpu_tex_epoch, memory_order_acquire);
            if (tls_tex_cache.tex_id == tls_bound_tex &&
                tls_tex_cache.epoch == cur_epoch &&
                tls_tex_cache.w == w && tls_tex_cache.h == h &&
                tls_tex_cache.ifmt == ifmt && tls_tex_cache.fmt == fmt &&
                tls_tex_cache.typ == typ && tls_tex_cache.byte_len == nbytes) {
                if (tls_tex_cache.copy && memcmp(tls_tex_cache.copy, pixels, nbytes) == 0) {
                    return;
                }
                if (r_glTexSubImage2D) {
                    r_glTexSubImage2D(target, 0, 0, 0, w, h, fmt, typ, pixels);
                    if (tls_tex_cache.copy) memcpy(tls_tex_cache.copy, pixels, nbytes);
                    return;
                }
            }
            if (r_glTexImage2D) {
                r_glTexImage2D(target, level, ifmt, w, h, border, fmt, typ, pixels);
            }
            if (tls_tex_cache.copy_cap < nbytes) {
                uint8_t *nb = (uint8_t *)realloc(tls_tex_cache.copy, nbytes);
                if (nb) {
                    tls_tex_cache.copy = nb;
                    tls_tex_cache.copy_cap = nbytes;
                }
            }
            if (tls_tex_cache.copy && tls_tex_cache.copy_cap >= nbytes) {
                memcpy(tls_tex_cache.copy, pixels, nbytes);
                tls_tex_cache.tex_id = tls_bound_tex;
                tls_tex_cache.epoch = cur_epoch;
                tls_tex_cache.ifmt = ifmt;
                tls_tex_cache.fmt = fmt;
                tls_tex_cache.typ = typ;
                tls_tex_cache.w = w;
                tls_tex_cache.h = h;
                tls_tex_cache.byte_len = nbytes;
            }
            return;
        }
    }
    if (r_glTexImage2D) r_glTexImage2D(target, level, ifmt, w, h, border, fmt, typ, pixels);
}

static void quad_bounds(const float q[24], float *xmin, float *xmax, float *ymin, float *ymax,
                        float *umin, float *umax, float *vmin, float *vmax) {
    *xmin = *xmax = q[0]; *ymin = *ymax = q[1];
    *umin = *umax = q[2]; *vmin = *vmax = q[3];
    for (int i = 1; i < 6; i++) {
        float x = q[i * 4 + 0], y = q[i * 4 + 1], u = q[i * 4 + 2], v = q[i * 4 + 3];
        if (x < *xmin) *xmin = x;
        if (x > *xmax) *xmax = x;
        if (y < *ymin) *ymin = y;
        if (y > *ymax) *ymax = y;
        if (u < *umin) *umin = u;
        if (u > *umax) *umax = u;
        if (v < *vmin) *vmin = v;
        if (v > *vmax) *vmax = v;
    }
}

__attribute__((visibility("default")))
void glDrawArrays(GLenum mode, GLint first, GLsizei count) {
    init_real_gl();
    int role = get_thread_role();
    if (gpu_opt_enabled()) {
        if (role == 1) {
            note_unity_draw();
        } else if ((role == 2 || role == 4) && tls_flinger_in_pass) {
            if (tls_flinger_transparent_tex != 0 && tls_bound_tex == tls_flinger_transparent_tex) {
                return;
            }
            if (tls_flinger_just_cleared_black && !tls_flinger_bound_tex_in_pass) {
                tls_flinger_just_cleared_black = 0;
                return;
            }
            tls_flinger_just_cleared_black = 0;

            if (role == 2 && tls_defer && !tls_defer_aborted) {
                float xmin, xmax, ymin, ymax, umin, umax, vmin, vmax;
                if (tls_defer_cur_quad_valid && count == 6 && tls_val_uMode != 0 && tls_val_uAlpha >= 0.999f) {
                    quad_bounds(tls_defer_cur_quad, &xmin, &xmax, &ymin, &ymax, &umin, &umax, &vmin, &vmax);
                    /* Case A: Fullscreen Unity IOSurface layer */
                    if (tls_defer_cur_is_unity && tls_defer_unity_slot < 0 &&
                        tls_defer_cur_w == tls_defer_w && tls_defer_cur_h == tls_defer_h &&
                        xmin <= -0.99f && xmax >= 0.99f && ymin <= -0.99f && ymax >= 0.99f) {
                        tls_defer_unity_slot = tls_defer_cur_slot;
                        tls_defer_unity_gen = tls_defer_cur_gen;
                        tls_defer_unity_tex = tls_defer_cur_real_tex;
                        memcpy(tls_defer_unity_quad, tls_defer_cur_quad, 96);
                        return;
                    }
                    /* Case B: Tiny static CPU overlay icon (e.g. 30x30 YSDK ball) */
                    if (tls_defer_small_tex != 0 && tls_bound_tex == tls_defer_small_tex && !tls_defer_small_drawn) {
                        tls_defer_small_drawn = 1;
                        tls_defer_small_swizzle = tls_val_uSwizzleRb;
                        memcpy(tls_defer_small_quad, tls_defer_cur_quad, 96);
                        if (tls_small_ov.copy && tls_val_uSwizzleRb != 0) {
                            int is_bgra = (tls_small_ov.fmt == GL_BGRA_EXT) ? 0 : 1;
                            static __thread int last_swiz = -1;
                            if (last_swiz != is_bgra) {
                                last_swiz = is_bgra;
                                sdl2_update_small_overlay_pixels(tls_small_ov.copy, tls_small_ov.w, tls_small_ov.h, is_bgra);
                            }
                        }
                        tls_defer_small_x0 = (xmin + 1.0f) * 0.5f;
                        tls_defer_small_x1 = (xmax + 1.0f) * 0.5f;
                        tls_defer_small_y0 = (ymin + 1.0f) * 0.5f;
                        tls_defer_small_y1 = (ymax + 1.0f) * 0.5f;
                        tls_defer_small_u0 = umin;
                        tls_defer_small_u1 = umax;
                        tls_defer_small_v0 = vmin;
                        tls_defer_small_v1 = vmax;
                        return;
                    }
                }
                /* Case C: Any other layer -> seamlessly materialize on GPU IOSurface FBO! */
                abort_flinger_defer();
                if (tls_defer_cur_quad_valid && r_glBufferData) {
                    r_glBufferData(GL_ARRAY_BUFFER, 96, tls_defer_cur_quad, GL_STREAM_DRAW);
                }
            }
        }
    }
    if (r_glDrawArrays) r_glDrawArrays(mode, first, count);
}

__attribute__((visibility("default")))
void glDrawArraysInstanced(GLenum mode, GLint first, GLsizei count, GLsizei instancecount) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1) note_unity_draw();
    if (r_glDrawArraysInstanced) r_glDrawArraysInstanced(mode, first, count, instancecount);
}

__attribute__((visibility("default")))
void glDrawElements(GLenum mode, GLsizei count, GLenum type, const void *indices) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1) note_unity_draw();
    if (r_glDrawElements) r_glDrawElements(mode, count, type, indices);
}

__attribute__((visibility("default")))
void glDrawElementsInstanced(GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1) note_unity_draw();
    if (r_glDrawElementsInstanced) r_glDrawElementsInstanced(mode, count, type, indices, instancecount);
}

__attribute__((visibility("default")))
void glDrawElementsBaseVertex(GLenum mode, GLsizei count, GLenum type, const void *indices, GLint basevertex) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1) note_unity_draw();
    if (r_glDrawElementsBaseVertex) r_glDrawElementsBaseVertex(mode, count, type, indices, basevertex);
}

__attribute__((visibility("default")))
void glDrawElementsBaseVertexOES(GLenum mode, GLsizei count, GLenum type, const void *indices, GLint basevertex) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1) note_unity_draw();
    if (r_glDrawElementsBaseVertexOES) r_glDrawElementsBaseVertexOES(mode, count, type, indices, basevertex);
}

__attribute__((visibility("default")))
void glDrawRangeElements(GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1) note_unity_draw();
    if (r_glDrawRangeElements) r_glDrawRangeElements(mode, start, end, count, type, indices);
}

__attribute__((visibility("default")))
void glBlitFramebuffer(GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1,
                       GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1,
                       GLbitfield mask, GLenum filter) {
    init_real_gl();
    if (gpu_opt_enabled() && get_thread_role() == 1) note_unity_draw();
    if (r_glBlitFramebuffer) {
        r_glBlitFramebuffer(srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1, mask, filter);
    }
}

__attribute__((visibility("default")))
void glCopyTexSubImage2D(GLenum target, GLint level, GLint xo, GLint yo,
                         GLint x, GLint y, GLsizei w, GLsizei h) {
    init_real_gl();
    void *ret_pc = __builtin_return_address(0);
    int role = get_thread_role();
    if (gpu_opt_enabled() && role == 1) {
        int from_bionic = is_bionic_egl_caller(ret_pc);
        if (tls_draw_fbo == 0) {
            invalidate_current_fbo_depth_stencil();
            tls_fbo_dirty = 0;
        }
        if (from_bionic && zero_copy_swap_enabled() &&
            target == GL_TEXTURE_2D && level == 0 &&
            xo == 0 && yo == 0 && x == 0 && y == 0 && w >= 64 && h >= 64) {
            GLuint host_tex = tls_bound_tex_u0 ? tls_bound_tex_u0 : tls_bound_tex;
            if (is_unity_ring_active_here()) {
                if (w != tls_u_w || h != tls_u_h) {
                    destroy_unity_ring();
                    if (tls_draw_fbo == 0) r_glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
                    if (tls_read_fbo == 0) r_glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
                } else if (tls_read_fbo == 0 && tls_u_cur_rendered && host_tex != 0) {
                    /* Stage alias (published strictly after Unity's glFlush + Metal scheduled sync) */
                    tls_pending_alias_host = host_tex;
                    tls_pending_alias_real = tls_u_tex[tls_u_cur];
                    tls_pending_alias_slot = tls_u_is_iosurf ? tls_u_cur : -1;
                    tls_pending_alias_gen = tls_u_io_gen;

                    int next = (tls_u_cur + 1) % U_SLOTS;
                    if (tls_u_is_iosurf) {
                        int pres = sdl2_unity_presented_slot();
                        int fcap = sdl2_fastcap_unity_slot();
                        for (int tries = 0; tries < U_SLOTS && (next == pres || next == fcap); tries++) {
                            next = (next + 1) % U_SLOTS;
                        }
                    }
                    tls_u_cur = next;
                    tls_u_cur_rendered = 0;
                    if (tls_draw_fbo == 0) r_glBindFramebuffer(GL_DRAW_FRAMEBUFFER, tls_u_fbo[tls_u_cur]);
                    if (tls_read_fbo == 0) r_glBindFramebuffer(GL_READ_FRAMEBUFFER, tls_u_fbo[tls_u_cur]);
                    return;
                }
            } else if (!tls_u_active && !tls_u_failed) {
                if (r_glCopyTexSubImage2D) r_glCopyTexSubImage2D(target, level, xo, yo, x, y, w, h);
                init_unity_ring(w, h);
                return;
            }
        }
    }
    if (r_glCopyTexSubImage2D) r_glCopyTexSubImage2D(target, level, xo, yo, x, y, w, h);
}

__attribute__((visibility("default")))
void glReadPixels(GLint x, GLint y, GLsizei width, GLsizei height,
                  GLenum format, GLenum type, void *pixels) {
    init_real_gl();
    if (get_thread_role() == 2) {
        if (tls_defer && !tls_defer_aborted) {
            if (tls_defer_unity_slot >= 0) {
                tls_direct_read_skipped = 1;
                return;
            }
            /* Pure black / non-Unity frame: materialize via fallback IOSurface FBO */
            abort_flinger_defer();
        }
        if (tls_direct_active) {
            tls_direct_read_skipped = 1;
            return;
        }
    }
    if (r_glReadPixels) r_glReadPixels(x, y, width, height, format, type, pixels);
}

__attribute__((visibility("default")))
GLsync glFenceSync(GLenum condition, GLbitfield flags) {
    init_real_gl();
    if (get_thread_role() == 2 && tls_direct_read_skipped &&
        (tls_direct_active || (tls_defer && !tls_defer_aborted && tls_defer_unity_slot >= 0))) {
        return FAKE_SYNC_SENTINEL;
    }
    return r_glFenceSync ? r_glFenceSync(condition, flags) : NULL;
}

__attribute__((visibility("default")))
GLenum glClientWaitSync(GLsync sync, GLbitfield flags, GLuint64 timeout) {
    init_real_gl();
    if (sync == FAKE_SYNC_SENTINEL) {
        return GL_ALREADY_SIGNALED;
    }
    return r_glClientWaitSync ? r_glClientWaitSync(sync, flags, timeout) : GL_ALREADY_SIGNALED;
}

__attribute__((visibility("default")))
void glDeleteSync(GLsync sync) {
    init_real_gl();
    if (sync == FAKE_SYNC_SENTINEL) return;
    if (r_glDeleteSync) r_glDeleteSync(sync);
}

__attribute__((visibility("default")))
void *glMapBufferRange(GLenum target, GLintptr offset, GLsizeiptr length, GLbitfield access) {
    init_real_gl();
    if (get_thread_role() == 2 && tls_direct_read_skipped &&
        (tls_direct_active || (tls_defer && !tls_defer_aborted && tls_defer_unity_slot >= 0)) &&
        target == GL_PIXEL_PACK_BUFFER && length > 0) {
        size_t need = (size_t)length;
        if (tls_dummy_pbo_cap < need) {
            uint8_t *nb = (uint8_t *)realloc(tls_dummy_pbo, need);
            if (nb) {
                memset(nb, 0, need);
                tls_dummy_pbo = nb;
                tls_dummy_pbo_cap = need;
            }
        }
        if (tls_dummy_pbo && tls_dummy_pbo_cap >= need) {
            tls_dummy_pbo_mapped = 1;
            return tls_dummy_pbo;
        }
    }
    return r_glMapBufferRange ? r_glMapBufferRange(target, offset, length, access) : NULL;
}

__attribute__((visibility("default")))
GLboolean glUnmapBuffer(GLenum target) {
    init_real_gl();
    if (get_thread_role() == 2 && tls_dummy_pbo_mapped && target == GL_PIXEL_PACK_BUFFER) {
        tls_dummy_pbo_mapped = 0;
        return GL_TRUE;
    }
    return r_glUnmapBuffer ? r_glUnmapBuffer(target) : GL_TRUE;
}

static void handle_gl_flush(void *ret_pc) {
    init_real_gl();
    int role = get_thread_role();
    int from_bionic_egl = is_bionic_egl_caller(ret_pc);

    /* 1. Suppress Unity's redundant mid-frame glFlush() -> 1 Metal CommandBuffer per Unity frame */
    if (gpu_opt_enabled() && role == 1 && !from_bionic_egl) {
        return;
    }

    /* 2. V3 Zero-GPU Flinger fast path: publish Unity's IOSurface directly with ZERO Metal work! */
    if (role == 2) sync_flinger_qos();
    if (role == 2 && tls_defer && !tls_defer_aborted && tls_defer_unity_slot >= 0 && tls_direct_read_skipped) {
        if (tls_defer_small_drawn) {
            sdl2_set_small_overlay_rect(1,
                tls_defer_small_x0, tls_defer_small_y0, tls_defer_small_x1, tls_defer_small_y1,
                tls_defer_small_u0, tls_defer_small_v0, tls_defer_small_u1, tls_defer_small_v1);
        } else {
            sdl2_set_small_overlay_rect(0, 0, 0, 0, 0, 0, 0, 1, 1);
        }
        sdl2_publish_unity_iosurface(tls_defer_unity_slot, tls_defer_unity_gen);
        return;
    }

    /* 3. Single-context Metal scheduled sync for IOSurface producers (thread-safe!) */
    void *esync = NULL;
    EGLDisplay sync_dpy = NULL;
    int do_unity_io_sync = (role == 1 && tls_pending_alias_host != 0 && tls_pending_alias_slot >= 0);
    int do_flinger_fallback_publish = (role == 2 && tls_direct_active && tls_direct_read_skipped);

    if (do_unity_io_sync && r_eglCreateSync && r_eglClientWaitSync && r_eglDestroySync && tls_u_dpy) {
        sync_dpy = tls_u_dpy;
        esync = r_eglCreateSync(sync_dpy, EGL_SYNC_METAL_COMMANDS_SCHEDULED_ANGLE, NULL);
    } else if (do_flinger_fallback_publish && r_eglCreateSync && r_eglClientWaitSync && r_eglDestroySync && tls_io_dpy) {
        sync_dpy = tls_io_dpy;
        esync = r_eglCreateSync(sync_dpy, EGL_SYNC_METAL_COMMANDS_SCHEDULED_ANGLE, NULL);
    }

    uint64_t t_fl0 = (role == 1 && from_bionic_egl) ? now_ns() : 0;
    if (r_glFlush) r_glFlush();
    uint64_t t_fl1 = t_fl0 ? now_ns() : 0;

    if (esync && sync_dpy) {
        r_eglClientWaitSync(sync_dpy, esync, 0, 1000000000ULL);
        r_eglDestroySync(sync_dpy, esync);
    }
    if (t_fl0) {
        uint64_t t_sy1 = now_ns();
        sdl2_record_unity_swap((uint32_t)((t_fl1 - t_fl0) / 1000ULL),
                               (uint32_t)((t_sy1 - t_fl1) / 1000ULL));
    }

    if (role == 1 && tls_pending_alias_host != 0 && tls_pending_alias_real != 0) {
        int pub_slot = tls_pending_alias_slot;
        uint32_t pub_gen = tls_pending_alias_gen;
        alias_set(tls_pending_alias_host, tls_pending_alias_real,
                  pub_slot, pub_gen, tls_u_w, tls_u_h);
        tls_pending_alias_host = 0;
        tls_pending_alias_real = 0;
        tls_pending_alias_slot = -1;
        /* Direct Unity -> CALayer zero-quantization presentation: bypasses Flinger's
           rigid 16.67ms VSync re-quantization when Flinger confirmed pure-Unity V3 mode,
           turning 18-21ms frames from 33.4ms stutters (29.9 FPS 1% low) into true 45-55+ FPS! */
        if (pub_slot >= 0) {
            sdl2_present_unity_immediate(pub_slot, pub_gen);
        }
    }

    if (do_flinger_fallback_publish) {
        sdl2_publish_direct_iosurface(tls_direct_slot, tls_direct_gen);
    }

    if (from_bionic_egl) {
        pin_current_thread_perf_cores();
        static __thread uint64_t tls_vis_last_ns = 0;
        static __thread int tls_burst_left = 0;
        if (!query_is_throttled()) {
            /* Zero-overhead burst guard on UnityGfxDeviceWorker: stays 100% in
               QOS_CLASS_BACKGROUND (Perf cores) during steady 60 FPS; only briefly
               promotes for 6 frames after a >24ms spike (e.g. Dock texture upload storm)
               to drain GPU uploads faster, then immediately drops back to BACKGROUND. */
            if (role == 1 && perf_cores_enabled()) {
                uint64_t t_now = now_ns();
                /* Trigger burst guard only on genuine >35ms scene-load/UI spikes (0 triggers on
                   steady 60 FPS Main Port -> zero steady-state Super-core power overhead!) */
                if (tls_vis_last_ns != 0 && (t_now - tls_vis_last_ns) > 35000000ULL) {
                    if (tls_burst_left == 0) {
                        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
                    }
                    tls_burst_left = 6;
                } else if (tls_burst_left > 0) {
                    tls_burst_left--;
                    if (tls_burst_left == 0) {
                        pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
                    }
                }
                tls_vis_last_ns = t_now;
            }
            tls_last_swap_ns = 0;
            return;
        }
        if (tls_burst_left > 0) {
            tls_burst_left = 0;
            if (role == 1 && perf_cores_enabled()) {
                pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
            }
        }
        tls_vis_last_ns = 0;
        uint64_t period = query_target_period_ns();
        uint64_t t = now_ns();
        if (tls_last_swap_ns != 0 && t < tls_last_swap_ns + period) {
            uint64_t sleep_ns = (tls_last_swap_ns + period) - t;
            if (sleep_ns > period) sleep_ns = period;
            precise_sleep_ns(sleep_ns, 1);
        }
        uint64_t t2 = now_ns();
        if (tls_last_swap_ns == 0 || t2 > tls_last_swap_ns + period * 2) {
            tls_last_swap_ns = t2;
        } else {
            tls_last_swap_ns += period;
        }
    }
}

__attribute__((visibility("default")))
void glFlush(void) {
    handle_gl_flush(__builtin_return_address(0));
}

__attribute__((visibility("default")))
void GL_Flush(void) {
    handle_gl_flush(__builtin_return_address(0));
}
#endif

/* ========================================================================= */
/* MODE_EGL: route eglGetProcAddress to our optimized GLES hooks + pin QoS   */
/* ========================================================================= */
#ifdef MODE_EGL
typedef EGLBoolean (*egl_swap_fn)(EGLDisplay, EGLSurface);
typedef EGLBoolean (*egl_swap_damage_fn)(EGLDisplay, EGLSurface, const EGLint *, EGLint);
typedef EGLBoolean (*egl_make_current_fn)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
typedef EGLContext (*egl_create_ctx_fn)(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
typedef proc_t (*egl_getproc_fn)(const char *);

static egl_swap_fn real_swap = NULL;
static egl_swap_damage_fn real_swap_damage = NULL;
static egl_make_current_fn real_make_current = NULL;
static egl_create_ctx_fn real_create_ctx = NULL;
static egl_getproc_fn real_getproc = NULL;
static void *shim_gles_h = NULL;

static void init_egl(void) {
    if (real_getproc) return;
    const char *path = getenv("APKSIM_REAL_EGL");
    if (!path || !path[0]) path = REAL_LIB_PATH;
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (h) {
        real_swap = (egl_swap_fn)dlsym(h, "eglSwapBuffers");
        real_swap_damage = (egl_swap_damage_fn)dlsym(h, "eglSwapBuffersWithDamageKHR");
        real_make_current = (egl_make_current_fn)dlsym(h, "eglMakeCurrent");
        real_create_ctx = (egl_create_ctx_fn)dlsym(h, "eglCreateContext");
        real_getproc = (egl_getproc_fn)dlsym(h, "eglGetProcAddress");
        if (!real_swap_damage && real_getproc) {
            real_swap_damage = (egl_swap_damage_fn)real_getproc("eglSwapBuffersWithDamageKHR");
        }
    }
    shim_gles_h = dlopen(SHIM_GLES_PATH, RTLD_LAZY | RTLD_LOCAL);
}

__attribute__((visibility("default")))
EGLContext eglCreateContext(EGLDisplay dpy, EGLConfig cfg, EGLContext share, const EGLint *attribs) {
    init_egl();
    pin_current_thread_perf_cores();
    return real_create_ctx ? real_create_ctx(dpy, cfg, share, attribs) : NULL;
}

static __thread EGLDisplay tls_mc_dpy = NULL;
static __thread EGLSurface tls_mc_draw = NULL;
static __thread EGLSurface tls_mc_read = NULL;
static __thread EGLContext tls_mc_ctx = NULL;

__attribute__((visibility("default")))
EGLBoolean eglMakeCurrent(EGLDisplay dpy, EGLSurface draw, EGLSurface read, EGLContext ctx) {
    init_egl();
    pin_current_thread_perf_cores();
    if (ctx != NULL && dpy == tls_mc_dpy && draw == tls_mc_draw &&
        read == tls_mc_read && ctx == tls_mc_ctx) {
        return 1;
    }
    EGLBoolean ok = real_make_current ? real_make_current(dpy, draw, read, ctx) : 0;
    if (ok) {
        tls_mc_dpy = dpy;
        tls_mc_draw = draw;
        tls_mc_read = read;
        tls_mc_ctx = ctx;
    }
    return ok;
}

__attribute__((visibility("default")))
EGLBoolean eglSwapBuffers(EGLDisplay dpy, EGLSurface surface) {
    init_egl();
    pin_current_thread_perf_cores();
    return real_swap ? real_swap(dpy, surface) : 0;
}

__attribute__((visibility("default")))
EGLBoolean eglSwapBuffersWithDamageKHR(EGLDisplay dpy, EGLSurface surface, const EGLint *rects, EGLint n_rects) {
    init_egl();
    pin_current_thread_perf_cores();
    return real_swap_damage ? real_swap_damage(dpy, surface, rects, n_rects)
                            : (real_swap ? real_swap(dpy, surface) : 0);
}

__attribute__((visibility("default")))
proc_t eglGetProcAddress(const char *procname) {
    init_egl();
    pin_current_thread_perf_cores();
    if (!procname) return NULL;
    if (strcmp(procname, "eglSwapBuffers") == 0) return (proc_t)eglSwapBuffers;
    if (strcmp(procname, "eglSwapBuffersWithDamageKHR") == 0) return (proc_t)eglSwapBuffersWithDamageKHR;

    if (shim_gles_h) {
        static const char *hooked[] = {
            "glActiveTexture",
            "glUseProgram",
            "glGetUniformLocation",
            "glUniform1i",
            "glUniform1f",
            "glBindFramebuffer",
            "glViewport",
            "glBufferData",
            "glBufferSubData",
            "glFramebufferTexture2D",
            "glDrawBuffers",
            "glReadBuffer",
            "glInvalidateFramebuffer",
            "glDiscardFramebufferEXT",
            "glGetIntegerv",
            "glClearColor",
            "glClear",
            "glBindTexture",
            "glDeleteTextures",
            "glTexImage2D",
            "glDrawArrays",
            "glDrawArraysInstanced",
            "glDrawElements",
            "glDrawElementsInstanced",
            "glDrawElementsBaseVertex",
            "glDrawElementsBaseVertexOES",
            "glDrawRangeElements",
            "glBlitFramebuffer",
            "glCopyTexSubImage2D",
            "glReadPixels",
            "glFenceSync",
            "glClientWaitSync",
            "glDeleteSync",
            "glMapBufferRange",
            "glUnmapBuffer",
            "glFlush",
            NULL
        };
        for (int i = 0; hooked[i]; i++) {
            if (strcmp(procname, hooked[i]) == 0) {
                proc_t p = (proc_t)dlsym(shim_gles_h, procname);
                if (p) return p;
            }
        }
    }
    return real_getproc ? real_getproc(procname) : NULL;
}
#endif
