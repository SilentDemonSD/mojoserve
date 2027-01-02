#if (defined(_WIN32) || defined(__GLIBC__)) && !defined(MOJOSERVE_CHECK)
#ifdef _WIN32
#define OPEN_DRIVER() LoadLibraryExA("nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32)
#define FIND_CALL(library, name) GetProcAddress(library, name)
#else
#include <dlfcn.h>
#define OPEN_DRIVER() dlopen("libcuda.so.1", RTLD_NOW)
#define FIND_CALL(library, name) dlsym(library, name)
#endif

static const char *const kernels[] = {"small_1", "small_4", "small_8", "large_1", "large_4", "large_8", "mixed_1", "mixed_4", "mixed_8",
                                      "score", "mix", "collect", "pick", "heed", "play", "carry", "experts", "play_shapes", "play_levels", "play_turns", "small_press", "large_press", "mixed_press", "small_wide_press", "large_wide_press",
                                      "mixed_wide_press", "attend_press", "heads_press"};
enum { KERNELS = sizeof kernels / sizeof *kernels, PRESSES = 20, SPARE = 64 << 20 };

static const char programs[] = {
#include "gpu.h"
    , 0};
static const char press_programs[] = {
#include "press.h"
    , 0};

#define DRIVER(name) (*name)
static struct {
    int DRIVER(cuInit)(unsigned);
    int DRIVER(cuDeviceGet)(int *, int);
    int DRIVER(cuDeviceGetName)(char *, int, int);
    int DRIVER(cuDeviceGetAttribute)(int *, int, int);
    int DRIVER(cuCtxCreate_v2)(void **, unsigned, int);
    int DRIVER(cuModuleLoadDataEx)(void **, const void *, unsigned, int *, void **);
    int DRIVER(cuModuleGetFunction)(void **, void *, const char *);
    int DRIVER(cuMemAlloc_v2)(uint64_t *, size_t);
    int DRIVER(cuCtxDestroy_v2)(void *);
    int DRIVER(cuMemAddressReserve)(uint64_t *, size_t, size_t, uint64_t, unsigned long long);
    int DRIVER(cuMemCreate)(uint64_t *, size_t, const void *, unsigned long long);
    int DRIVER(cuMemMap)(uint64_t, size_t, size_t, uint64_t, unsigned long long);
    int DRIVER(cuMemSetAccess)(uint64_t, size_t, const void *, size_t);
    int DRIVER(cuMemUnmap)(uint64_t, size_t);
    int DRIVER(cuMemRelease)(uint64_t);
    int DRIVER(cuMemAddressFree)(uint64_t, size_t);
    int DRIVER(cuMemFree_v2)(uint64_t);
    int DRIVER(cuMemcpyHtoD_v2)(uint64_t, const void *, size_t);
    int DRIVER(cuMemcpyAsync)(uint64_t, uint64_t, size_t, void *);
    int DRIVER(cuMemHostRegister_v2)(void *, size_t, unsigned);
    int DRIVER(cuMemHostGetDevicePointer_v2)(uint64_t *, void *, unsigned);
    int DRIVER(cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
    int DRIVER(cuGetErrorName)(int, const char **);
    int DRIVER(cuStreamCreate)(void **, unsigned);
    int DRIVER(cuEventCreate)(void **, unsigned);
    int DRIVER(cuEventRecord)(void *, void *);
    int DRIVER(cuEventSynchronize)(void *);
    int DRIVER(cuStreamBeginCapture_v2)(void *, int);
    int DRIVER(cuStreamEndCapture)(void *, void **);
    int DRIVER(cuGraphInstantiateWithFlags)(void **, void *, unsigned long long);
    int DRIVER(cuGraphLaunch)(void *, void *);
    int DRIVER(cuGraphDestroy)(void *);
    int DRIVER(cuGraphExecDestroy)(void *);
} driver;
static void *functions[KERNELS];
static int device, presses, growing;
static void *context;
static uint64_t reserved;
static size_t reserved_length;
static void *line, *flags[2];
static unsigned launched, awaited;
enum { PLANS = 256 };
static struct {
    int64_t key;
    void *graph;
} plans[PLANS];
static int newest, recording;

static void check(int error, const char *work) {
    if (!error) return;
    const char *name = "unknown";
    driver.cuGetErrorName(error, &name);
    fprintf(stderr, "mojoserve: the graphics card could not %s: %s\n", work, name);
    exit(1);
}

static void load(const char *source, int first, int last) {
    static char report[4096];
    int options[] = {5, 6};
    void *values[] = {report, (void *)(uintptr_t)sizeof report}, *module;
    int error = driver.cuModuleLoadDataEx(&module, source, 2, options, values);
    if (error) fprintf(stderr, "%s\n", report);
    check(error, "load the kernels");
    for (int index = first; index < last; index++)
        check(driver.cuModuleGetFunction(&functions[index], module, kernels[index]), "find a kernel");
}

int32_t mojoserve_gpu_presses(void) { return presses; }

void mojoserve_gpu_close(void) {
    if (!context) return;
    for (int index = 0; index < PLANS; index++)
        if (plans[index].graph) check(driver.cuGraphExecDestroy(plans[index].graph), "drop an old plan");
    if (reserved) check(driver.cuMemAddressFree(reserved, reserved_length), "give memory back");
    reserved = 0;
    check(driver.cuCtxDestroy_v2(context), "stop");
    context = NULL;
    memset(plans, 0, sizeof plans);
    launched = awaited = 0;
}

int32_t mojoserve_gpu_open(void) {
    void *library = OPEN_DRIVER();
    if (!library) return 0;
#define SEEK(name) (driver.name = (void *)FIND_CALL(library, #name))
#define FIND(name) if (!SEEK(name)) return 0
    FIND(cuInit);
    FIND(cuDeviceGet);
    FIND(cuDeviceGetName);
    FIND(cuDeviceGetAttribute);
    FIND(cuCtxCreate_v2);
    FIND(cuModuleLoadDataEx);
    FIND(cuModuleGetFunction);
    FIND(cuMemAlloc_v2);
    FIND(cuCtxDestroy_v2);
    FIND(cuMemFree_v2);
    FIND(cuMemcpyHtoD_v2);
    FIND(cuMemcpyAsync);
    FIND(cuMemHostRegister_v2);
    FIND(cuMemHostGetDevicePointer_v2);
    FIND(cuLaunchKernel);
    FIND(cuGetErrorName);
    FIND(cuStreamCreate);
    FIND(cuEventCreate);
    FIND(cuEventRecord);
    FIND(cuEventSynchronize);
    FIND(cuStreamBeginCapture_v2);
    FIND(cuStreamEndCapture);
    FIND(cuGraphInstantiateWithFlags);
    FIND(cuGraphLaunch);
    FIND(cuGraphDestroy);
    FIND(cuGraphExecDestroy);
    growing = SEEK(cuMemAddressReserve) && SEEK(cuMemCreate) && SEEK(cuMemMap) && SEEK(cuMemSetAccess) && SEEK(cuMemUnmap) && SEEK(cuMemRelease) && SEEK(cuMemAddressFree);
    if (driver.cuInit(0) || driver.cuDeviceGet(&device, 0)) return 0;
    int able = 0;
    growing = growing && !driver.cuDeviceGetAttribute(&able, 102, device) && able;
    check(driver.cuCtxCreate_v2(&context, 0, device), "start");
    check(driver.cuStreamCreate(&line, 0), "open a line of work");
    for (int index = 0; index < 2; index++) check(driver.cuEventCreate(&flags[index], 0), "make a flag");
    load(programs, 0, PRESSES);
    int family;
    check(driver.cuDeviceGetAttribute(&family, 75, device), "tell its family");
    presses = family >= 8;
    if (presses) load(press_programs, PRESSES, KERNELS);
    return 1;
}

intptr_t mojoserve_gpu_name(char *text, intptr_t length) {
    check(driver.cuDeviceGetName(text, (int)length, device), "tell its name");
    return strlen(text);
}

intptr_t mojoserve_gpu_room(intptr_t length) {
    uint64_t address = 0;
    return driver.cuMemAlloc_v2(&address, length) ? 0 : (intptr_t)address;
}

intptr_t mojoserve_gpu_reserve(intptr_t length) {
    if (!growing) return mojoserve_gpu_room(length);
    reserved_length = length;
    return driver.cuMemAddressReserve(&reserved, length, 0, 0, 0) ? 0 : (intptr_t)reserved;
}

void mojoserve_gpu_yield(intptr_t address, intptr_t length) {
    if (growing) check(driver.cuMemUnmap(address, length), "give memory back");
}

int32_t mojoserve_gpu_claim(intptr_t address, intptr_t length) {
    if (!growing) return 1;
    struct {
        int type, handles, place, number;
        void *security;
        unsigned char rest[8];
    } kind = {1, 0, 1, device, NULL, {0}};
    struct {
        int place, number, rights;
    } access = {1, device, 3};
    uint64_t handle;
    if (driver.cuMemCreate(&handle, length, &kind, 0)) return 0;
    int error = driver.cuMemMap(address, length, 0, handle, 0);
    check(driver.cuMemRelease(handle), "share memory");
    if (error) return 0;
    intptr_t spare = driver.cuMemSetAccess(address, length, &access, 1) ? 0 : mojoserve_gpu_room(SPARE);
    if (spare) check(driver.cuMemFree_v2(spare), "give memory back");
    else mojoserve_gpu_yield(address, length);
    return spare != 0;
}

void mojoserve_gpu_put(intptr_t target, intptr_t source, intptr_t length) {
    check(driver.cuMemcpyHtoD_v2(target, (void *)source, length), "receive data");
}

void mojoserve_gpu_copy(intptr_t target, intptr_t source, intptr_t length) {
    check(driver.cuMemcpyAsync(target, source, length, line), "copy data");
}

intptr_t mojoserve_gpu_share(intptr_t address, intptr_t length) {
    uint64_t shared = 0;
    check(driver.cuMemHostRegister_v2((void *)address, length, 2), "share memory");
    check(driver.cuMemHostGetDevicePointer_v2(&shared, (void *)address, 0), "share memory");
    return shared;
}

void mojoserve_gpu_run(int32_t kernel, int32_t x, int32_t y, int32_t z, int32_t lanes, int64_t *cells, int32_t count) {
    void *values[20];
    for (int index = 0; index < count; index++) values[index] = &cells[index];
    check(driver.cuLaunchKernel(functions[kernel], x, y, z, lanes, 1, 1, 0, line, values, NULL), "run a kernel");
}

int32_t mojoserve_gpu_record(int64_t key) {
    recording = 0;
    for (int index = 0; index < PLANS; index++)
        if (plans[index].graph && plans[index].key == key) {
            newest = index;
            return 0;
        }
    static int next;
    newest = next++ % PLANS;
    if (plans[newest].graph) check(driver.cuGraphExecDestroy(plans[newest].graph), "drop an old plan");
    plans[newest].key = key;
    check(driver.cuStreamBeginCapture_v2(line, 0), "record a plan");
    return recording = 1;
}

void mojoserve_gpu_launch(void) {
    if (recording) {
        void *graph;
        check(driver.cuStreamEndCapture(line, &graph), "record a plan");
        check(driver.cuGraphInstantiateWithFlags(&plans[newest].graph, graph, 0), "prepare a plan");
        check(driver.cuGraphDestroy(graph), "drop a recording");
    }
    check(driver.cuGraphLaunch(plans[newest].graph, line), "run a plan");
    check(driver.cuEventRecord(flags[launched++ % 2], line), "raise a flag");
}

void mojoserve_gpu_wait(void) {
    check(driver.cuEventSynchronize(flags[awaited++ % 2]), "finish a plan");
}
#else
void mojoserve_gpu_close(void) {}
intptr_t mojoserve_gpu_reserve(intptr_t length) { (void)length; return 0; }
int32_t mojoserve_gpu_claim(intptr_t address, intptr_t length) { (void)address, (void)length; return 0; }
void mojoserve_gpu_yield(intptr_t address, intptr_t length) { (void)address, (void)length; }
int32_t mojoserve_gpu_open(void) { return 0; }
int32_t mojoserve_gpu_presses(void) { return 0; }
intptr_t mojoserve_gpu_name(char *text, intptr_t length) { (void)text, (void)length; return 0; }
intptr_t mojoserve_gpu_room(intptr_t length) { (void)length; return 0; }
void mojoserve_gpu_put(intptr_t target, intptr_t source, intptr_t length) { (void)target, (void)source, (void)length; }
void mojoserve_gpu_copy(intptr_t target, intptr_t source, intptr_t length) { (void)target, (void)source, (void)length; }
intptr_t mojoserve_gpu_share(intptr_t address, intptr_t length) { (void)address, (void)length; return 0; }
void mojoserve_gpu_run(int32_t kernel, int32_t x, int32_t y, int32_t z, int32_t lanes, int64_t *cells, int32_t count) {
    (void)kernel, (void)x, (void)y, (void)z, (void)lanes, (void)cells, (void)count;
}
int32_t mojoserve_gpu_record(int64_t key) { (void)key; return 0; }
void mojoserve_gpu_launch(void) {}
void mojoserve_gpu_wait(void) {}
#endif
