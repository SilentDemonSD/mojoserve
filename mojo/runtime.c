#define _GNU_SOURCE
#define _CRT_RAND_S
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <io.h>
#include <shellapi.h>
#define poll WSAPoll
#define GONE_EARLY 0
#else
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#ifdef __linux__
#include <linux/futex.h>
#include <sys/auxv.h>
#include <sys/syscall.h>
#define GONE_EARLY POLLRDHUP
#endif

#ifdef __APPLE__
#include <sys/random.h>
#include <sys/sysctl.h>
#define GONE_EARLY 0
int __ulock_wait(uint32_t operation, void *address, uint64_t value, uint32_t timeout);
int __ulock_wake(uint32_t operation, void *address, uint64_t value);
#endif

#ifdef __x86_64__
#include <cpuid.h>
#endif

enum { CAN_READ = 1, CAN_WRITE = 2, GONE = 4 };

#ifndef MOJOSERVE_CHECK
static const unsigned char page[] = {
#include "page.h"
};

static const char recipes[] = {
#include "recipes.h"
, 0};

const char *mojoserve_recipes(void) { return recipes; }

#define ENTRY(name) int name(int, char **, int, const unsigned char *, intptr_t)

ENTRY(mojoserve_wide);
ENTRY(mojoserve_basic);
#ifdef __x86_64__
ENTRY(mojoserve_newest);
#endif
#endif

#ifndef MOJOSERVE_CHECK
void *KGEN_CompilerRT_AlignedAlloc(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size ? size : 1, alignment);
#else
    void *memory = NULL;
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    return posix_memalign(&memory, alignment, size ? size : 1) ? NULL : memory;
#endif
}

void KGEN_CompilerRT_AlignedFree(void *memory) {
#ifdef _WIN32
    _aligned_free(memory);
#else
    free(memory);
#endif
}

intptr_t KGEN_CompilerRT_GetStackTrace(void **buffer, intptr_t depth) {
    (void)buffer;
    (void)depth;
    return 0;
}

int KGEN_CompilerRT_fprintf(FILE *file, const char *format, ...) {
    va_list values;
    va_start(values, format);
    int written = vfprintf(file, format, values);
    va_end(values);
    return written;
}

#endif

intptr_t mojoserve_reserve(intptr_t length, int32_t huge) {
#ifdef _WIN32
    (void)huge;
    return (intptr_t)VirtualAlloc(NULL, length, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void *memory = mmap(NULL, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (memory == MAP_FAILED) return 0;
#ifdef __linux__
    if (huge) madvise(memory, length, MADV_HUGEPAGE);
#else
    (void)huge;
#endif
    return (intptr_t)memory;
#endif
}

#ifdef _WIN32
static wchar_t *widen(const char *text) {
    int length = MultiByteToWideChar(CP_UTF8, 0, text, -1, NULL, 0);
    wchar_t *wide = malloc(length * sizeof(wchar_t));
    if (wide) MultiByteToWideChar(CP_UTF8, 0, text, -1, wide, length);
    return wide;
}
#endif

intptr_t mojoserve_map(const char *path, intptr_t *length) {
#ifdef _WIN32
    wchar_t *wide = widen(path);
    HANDLE file = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(wide);
    if (file == INVALID_HANDLE_VALUE) return 0;
    LARGE_INTEGER size = {0};
    GetFileSizeEx(file, &size);
    *length = size.QuadPart;
    HANDLE mapping = CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(file);
    if (!mapping) return 0;
    void *memory = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mapping);
    return (intptr_t)memory;
#else
    int file = open(path, O_RDONLY);
    if (file < 0) return 0;
    *length = lseek(file, 0, SEEK_END);
    void *memory = mmap(NULL, *length, PROT_READ, MAP_SHARED, file, 0);
    close(file);
    return memory == MAP_FAILED ? 0 : (intptr_t)memory;
#endif
}

int32_t mojoserve_save(const char *path, const char *text, intptr_t length) {
#ifdef _WIN32
    wchar_t *wide = widen(path);
    FILE *file = wide ? _wfopen(wide, L"wb") : NULL;
    free(wide);
#else
    FILE *file = fopen(path, "wb");
#endif
    if (!file) return 0;
    int32_t whole = fwrite(text, 1, (size_t)length, file) == (size_t)length;
    return fclose(file) == 0 && whole;
}

int32_t mojoserve_learns(void) { return getenv("MOJOSERVE_LEARN") != NULL; }

void mojoserve_unmap(intptr_t address, intptr_t length, int32_t file) {
#ifdef _WIN32
    (void)length;
    if (file) UnmapViewOfFile((void *)address);
    else VirtualFree((void *)address, 0, MEM_RELEASE);
#else
    (void)file;
    munmap((void *)address, length);
#endif
}

void mojoserve_release(intptr_t address, intptr_t length, int32_t file) {
#ifdef _WIN32
    intptr_t size = 4096;
#else
    intptr_t size = sysconf(_SC_PAGESIZE);
#endif
    intptr_t first = (address + size - 1) / size * size, last = (address + length) / size * size;
    if (last <= first) return;
#ifdef _WIN32
    if (file) VirtualUnlock((void *)first, last - first);
    else DiscardVirtualMemory((void *)first, last - first);
#elif defined(__APPLE__)
    madvise((void *)first, last - first, file ? MADV_DONTNEED : MADV_FREE);
#else
    (void)file;
    madvise((void *)first, last - first, MADV_DONTNEED);
#endif
}

intptr_t mojoserve_start_thread(void *(*work)(void *), void *input) {
#ifdef _WIN32
    return (intptr_t)CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE)(void *)work, input, 0, NULL);
#else
    pthread_t thread;
    return pthread_create(&thread, NULL, work, input) ? 0 : (intptr_t)thread;
#endif
}

void mojoserve_join_thread(intptr_t thread) {
#ifdef _WIN32
    WaitForSingleObject((HANDLE)thread, INFINITE);
    CloseHandle((HANDLE)thread);
#else
    pthread_join((pthread_t)thread, NULL);
#endif
}

void mojoserve_sleep_on(int32_t *cell, int32_t seen) {
#ifdef _WIN32
    WaitOnAddress(cell, &seen, sizeof seen, INFINITE);
#elif defined(__APPLE__)
    __ulock_wait(1, cell, (uint32_t)seen, 0);
#else
    syscall(SYS_futex, cell, FUTEX_WAIT_PRIVATE, seen, NULL);
#endif
}

void mojoserve_wake(int32_t *cell) {
#ifdef _WIN32
    WakeByAddressAll(cell);
#elif defined(__APPLE__)
    __ulock_wake(1 | 0x100, cell, 0);
#else
    syscall(SYS_futex, cell, FUTEX_WAKE_PRIVATE, INT32_MAX);
#endif
}

void mojoserve_yield(void) {
#ifdef _WIN32
    SwitchToThread();
#else
    sched_yield();
#endif
}

uint64_t mojoserve_random(void) {
    uint64_t value = 0;
#ifdef _WIN32
    unsigned low = 0, high = 0;
    rand_s(&low);
    rand_s(&high);
    value = (uint64_t)high << 32 | low;
#elif defined(__APPLE__)
    getentropy(&value, sizeof value);
#else
    syscall(SYS_getrandom, &value, sizeof value, 0);
#endif
    return value;
}

int64_t mojoserve_date(void) { return time(NULL); }

int64_t mojoserve_clock(void) {
#ifdef _WIN32
    LARGE_INTEGER count, rate;
    QueryPerformanceCounter(&count);
    QueryPerformanceFrequency(&rate);
    return count.QuadPart / rate.QuadPart * 1000000 + count.QuadPart % rate.QuadPart * 1000000 / rate.QuadPart;
#else
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec * 1000000LL + now.tv_nsec / 1000;
#endif
}

intptr_t mojoserve_read_input(void *target, intptr_t length) { return read(0, target, length); }

static void prepare(int socket) {
#ifdef _WIN32
    u_long on = 1;
    ioctlsocket(socket, FIONBIO, &on);
#else
    fcntl(socket, F_SETFL, fcntl(socket, F_GETFL) | O_NONBLOCK);
    fcntl(socket, F_SETFD, FD_CLOEXEC);
#endif
}

static int would_wait(void) {
#ifdef _WIN32
    return WSAGetLastError() == WSAEWOULDBLOCK;
#else
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
#endif
}

void mojoserve_close(int32_t socket) {
#ifdef _WIN32
    closesocket(socket);
#else
    close(socket);
#endif
}

int32_t mojoserve_listen(const char *host, int32_t port) {
    struct sockaddr_in address = {.sin_family = AF_INET, .sin_port = htons(port)};
    if (inet_pton(AF_INET, host, &address.sin_addr) != 1) return -1;
    int on = 1, listener = (int)socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) return -1;
    prepare(listener);
#ifdef _WIN32
    setsockopt(listener, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (char *)&on, sizeof on);
#else
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
#endif
    if (bind(listener, (struct sockaddr *)&address, sizeof address) || listen(listener, 512)) {
        mojoserve_close(listener);
        return -1;
    }
    return listener;
}

int32_t mojoserve_accept(int32_t listener) {
    int on = 1, socket = (int)accept(listener, NULL, NULL);
    if (socket < 0) return -1;
    prepare(socket);
    setsockopt(socket, IPPROTO_TCP, TCP_NODELAY, (char *)&on, sizeof on);
    return socket;
}

int32_t mojoserve_poll(const int32_t *sockets, int32_t *states, intptr_t count, int32_t patience) {
    static struct pollfd *watch;
    static intptr_t room;
    if (count > room) {
        room = count * 2;
        watch = realloc(watch, room * sizeof *watch);
        if (!watch) abort();
    }
    for (intptr_t index = 0; index < count; index++) {
        watch[index].fd = sockets[index];
        watch[index].events = GONE_EARLY | (states[index] & CAN_READ ? POLLIN : 0) | (states[index] & CAN_WRITE ? POLLOUT : 0);
        watch[index].revents = 0;
    }
    int ready = poll(watch, count, patience);
    for (intptr_t index = 0; index < count; index++) {
        int found = ready > 0 ? watch[index].revents : 0;
        states[index] = (found & POLLIN ? CAN_READ : 0) | (found & POLLOUT ? CAN_WRITE : 0) |
                        (found & (GONE_EARLY | POLLERR | POLLHUP | POLLNVAL) ? GONE : 0);
    }
    return ready;
}

intptr_t mojoserve_receive(int32_t socket, void *target, intptr_t length) {
    intptr_t count = recv(socket, target, length, 0);
    return count > 0 ? count : count < 0 && would_wait() ? 0 : -1;
}

intptr_t mojoserve_send(int32_t socket, const void *source, intptr_t length) {
#ifdef MSG_NOSIGNAL
    intptr_t count = send(socket, source, length, MSG_NOSIGNAL);
#else
    intptr_t count = send(socket, source, length, 0);
#endif
    return count >= 0 ? count : would_wait() ? 0 : -1;
}

#include "gpu/driver.c"

#ifndef MOJOSERVE_CHECK
#ifdef __linux__
static long read_number(int processor, const char *name) {
    char path[96];
    long value = -1;
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", processor, name);
    FILE *file = fopen(path, "r");
    if (!file) return -1;
    if (fscanf(file, "%ld", &value) != 1) value = -1;
    fclose(file);
    return value;
}

static int core_count(const cpu_set_t *allowed) {
    cpu_set_t seen;
    CPU_ZERO(&seen);
    for (int processor = 0; processor < CPU_SETSIZE; processor++) {
        if (!CPU_ISSET(processor, allowed)) continue;
        long core = read_number(processor, "thread_siblings_list");
        if (core < 0 || core >= CPU_SETSIZE) return CPU_COUNT(allowed);
        CPU_SET(core, &seen);
    }
    return CPU_COUNT(&seen);
}
#endif

static int thread_count(void) {
#ifdef _WIN32
    DWORD_PTR ours = 1, all;
    GetProcessAffinityMask(GetCurrentProcess(), &ours, &all);
    int threads = __builtin_popcountll(ours), cores = 0;
    DWORD size = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &size);
    char *list = malloc(size);
    if (list && GetLogicalProcessorInformationEx(RelationProcessorCore, (void *)list, &size))
        for (DWORD place = 0; place < size; place += ((SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(list + place))->Size) cores++;
    free(list);
    return threads > 2 && cores && cores < threads ? cores : threads;
#elif defined(__APPLE__)
    int threads = 0;
    size_t size = sizeof threads;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &threads, &size, NULL, 0) || threads < 1)
        sysctlbyname("hw.physicalcpu", &threads, &size, NULL, 0);
    return threads > 0 ? threads : 1;
#else
    cpu_set_t allowed;
    int threads = sched_getaffinity(0, sizeof allowed, &allowed) ? 1 : CPU_COUNT(&allowed);
    if (threads > 2) threads = core_count(&allowed);
    long quota, period;
    FILE *file = fopen("/sys/fs/cgroup/cpu.max", "r");
    if (file) {
        if (fscanf(file, "%ld %ld", &quota, &period) == 2 && (quota + period - 1) / period < threads)
            threads = (quota + period - 1) / period;
        fclose(file);
    }
    return threads > 0 ? threads : 1;
#endif
}

static int processor_level(void) {
#ifdef __x86_64__
    unsigned a, b, c, d, low, high;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & (1u << 12 | 1u << 27 | 1u << 29)) != (1u << 12 | 1u << 27 | 1u << 29)) return 0;
    __asm__("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    if ((low & 6) != 6 || !__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(b & 1u << 5)) return 0;
    unsigned wide = 1u << 16 | 1u << 17 | 1u << 28 | 1u << 30 | 1u << 31;
    return (low & 0xe0) != 0xe0 || (b & wide) != wide ? 1 : c & 1u << 11 ? 3 : 2;
#elif defined(_WIN32)
    return IsProcessorFeaturePresent(43) ? 2 : 1;
#elif defined(__APPLE__)
    return 2;
#else
    return getauxval(AT_HWCAP) & 1 << 20 ? 2 : 1;
#endif
}

static void leave(int signal) { _exit(signal == SIGINT ? 130 : 0); }

int main(int count, char **words) {
    signal(SIGINT, leave);
    signal(SIGTERM, leave);
#ifdef _WIN32
    WSADATA data;
    WSAStartup(MAKEWORD(2, 2), &data);
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    wchar_t **wide = CommandLineToArgvW(GetCommandLineW(), &count);
    words = calloc(count + 1, sizeof *words);
    for (int index = 0; index < count; index++) {
        int length = WideCharToMultiByte(CP_UTF8, 0, wide[index], -1, NULL, 0, NULL, NULL);
        words[index] = malloc(length);
        WideCharToMultiByte(CP_UTF8, 0, wide[index], -1, words[index], length, NULL, NULL);
    }
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    int level = processor_level();
    if (!level) {
        fputs("mojoserve: this processor has no AVX2 support\n", stderr);
        return 1;
    }
    const char *limit = getenv("MOJOSERVE_LEVEL");
    if (limit && atoi(limit) > 0 && atoi(limit) < level) level = atoi(limit);
#ifdef __x86_64__
    if (level == 3) return mojoserve_newest(count, words, thread_count(), page, sizeof page);
#endif
    return (level == 2 ? mojoserve_wide : mojoserve_basic)(count, words, thread_count(), page, sizeof page);
}
#endif
