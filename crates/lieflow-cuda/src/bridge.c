#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int device, arch;
  void *context, *module, *fn[16];
} Cache;
static Cache cache[64];
static void *driver, *rtc;
#define API(lib, name, ...)                                                    \
  static int (*name)(__VA_ARGS__);                                             \
  if (!name && !(*(void **)(&name) = dlsym(lib, #name))) {                     \
    snprintf(error, 4096, "missing %s", #name);                                \
    return 1;                                                                  \
  }
#define CHECK(call)                                                            \
  do {                                                                         \
    int rc = (call);                                                           \
    if (rc) {                                                                  \
      snprintf(error, 4096, "%s returned %d", #call, rc);                      \
      goto fail;                                                               \
    }                                                                          \
  } while (0)

static int compile(Cache *entry, const char *src, const char *path,
                   char *error) {
  const char *override = getenv("LIEFLOW_NVRTC");
  const char *names[] = {override,      "libnvrtc.so.13",   "libnvrtc.so.12",
                         "libnvrtc.so", "libnvrtc.so.11.2", path};
  for (int i = 0; i < 6 && !rtc; i++) {
    if (!names[i] || !*names[i])
      continue;
    rtc = dlopen(names[i], RTLD_NOW | RTLD_NOLOAD);
    if (!rtc && i == 0)
      rtc = dlopen(names[i], RTLD_NOW);
  }
  for (int i = 1; i < 6 && !rtc; i++)
    if (names[i] && *names[i])
      rtc = dlopen(names[i], RTLD_NOW);
  if (!rtc) {
    snprintf(error, 4096, "set LIEFLOW_NVRTC to libnvrtc.so path");
    return 1;
  }
  API(rtc, nvrtcCreateProgram, void **, const char *, const char *, int,
      const char **, const char **)
  API(rtc, nvrtcCompileProgram, void *, int, const char **)
  API(rtc, nvrtcGetProgramLogSize, void *, size_t *)
  API(rtc, nvrtcGetProgramLog, void *, char *)
  API(rtc, nvrtcGetCUBINSize, void *, size_t *)
  API(rtc, nvrtcGetCUBIN, void *, char *)
  API(rtc, nvrtcDestroyProgram, void **)
  API(driver, cuModuleLoadData, void **, const void *)
  API(driver, cuModuleGetFunction, void **, void *, const char *)
  API(driver, cuModuleUnload, void *)
  void *prog = NULL, *data = NULL;
  char arch[64];
  snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d", entry->arch);
  const char *opts[] = {arch, "--std=c++17"};
  size_t size;
  CHECK(nvrtcCreateProgram(&prog, src, "jets.cu", 0, NULL, NULL));
  if (nvrtcCompileProgram(prog, 2, opts)) {
    CHECK(nvrtcGetProgramLogSize(prog, &size));
    data = calloc(size + 1, 1);
    if (data) {
      nvrtcGetProgramLog(prog, data);
      snprintf(error, 4096, "%s", (char *)data);
    }
    goto fail;
  }
  CHECK(nvrtcGetCUBINSize(prog, &size));
  data = malloc(size);
  if (!data)
    goto fail;
  CHECK(nvrtcGetCUBIN(prog, data));
  CHECK(cuModuleLoadData(&entry->module, data));
  const char *functions[] = {"retract_ctrl",        "rel_twists",
                             "forward_jets",        "backward_sample_vjp",
                             "pullback_delta_ctrl", "group_pose",
                             "group_log", "group_log_vjp"};
  int (*load)(void *) = dlsym(driver, "cuFuncLoad");
  for (int i = 0; i < 16; i++) {
    char name[96];
    snprintf(name, sizeof name, "%s_kernel_%s", functions[i % 8],
             i < 8 ? "f32" : "f64");
    CHECK(cuModuleGetFunction(&entry->fn[i], entry->module, name));
    if (load)
      CHECK(load(entry->fn[i]));
  }
  free(data);
  nvrtcDestroyProgram(&prog);
  return 0;
fail:
  if (entry->module)
    cuModuleUnload(entry->module);
  entry->module = NULL;
  free(data);
  if (prog)
    nvrtcDestroyProgram(&prog);
  return 1;
}

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int launch(int device, uintptr_t stream, const int *c,
                  const uintptr_t *buffers, const char *src, const char *path,
                  char *error) {
  if (!driver)
    driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (!driver)
    driver = dlopen("libcuda.so.1", RTLD_NOW);
  if (!driver) {
    snprintf(error, 4096, "libcuda.so.1 unavailable");
    return 1;
  }
  API(driver, cuCtxGetCurrent, void **)
  API(driver, cuCtxGetDevice, int *)
  API(driver, cuDeviceGetAttribute, int *, int, int)
  API(driver, cuLaunchKernel, void *, unsigned, unsigned, unsigned, unsigned,
      unsigned, unsigned, unsigned, void *, void **, void **)
  void *context = NULL;
  int active, major, minor;
  CHECK(cuCtxGetCurrent(&context));
  CHECK(cuCtxGetDevice(&active));
  if (device == -1)
    device = active;
  if (active != device) {
    snprintf(error, 4096, "device mismatch");
    return 1;
  }
  Cache *entry = NULL;
  for (int i = 0; i < 64; i++) {
    if (!cache[i].module ||
        (cache[i].device == device && cache[i].context == context)) {
      entry = &cache[i];
      break;
    }
  }
  if (!entry) {
    snprintf(error, 4096, "CUDA context cache full");
    return 1;
  }
  if (!entry->module) {
    if (!src) {
      snprintf(error, 4096, "CUDA module not initialized");
      return 1;
    }
    CHECK(cuDeviceGetAttribute(&major, 75, device));
    CHECK(cuDeviceGetAttribute(&minor, 76, device));
    entry->device = device;
    entry->context = context;
    entry->arch = 10 * major + minor;
    if (compile(entry, src, path, error))
      return 1;
  }
  int batch = c[0], n = c[1], m = c[2];
  if (!src) {
    API(driver, cuMemsetD8Async, uintptr_t, unsigned char, size_t, void *)
    CHECK(cuMemsetD8Async(buffers[10], 0, 4ull * (c[3] ? batch : n),
                          (void *)stream));
    if (c[3] && c[9] && batch)
      CHECK(cuMemsetD8Async(buffers[c[5] ? 7 : 8], 0,
                            (size_t)batch * n * (c[5] ? c[5] : 3) *
                                (c[8] ? 8 : 4),
                            (void *)stream));
  }
  if (!batch)
    return 0;
  if (c[3] == 0) {
    void *args[] = {(void *)c, (void *)buffers};
    int index = (c[8] ? 8 : 0) + (c[4] ? 6 + c[9] : 5);
    CHECK(cuLaunchKernel(entry->fn[index], (n + 127) / 128, 1, 1, 128,
                         1, 1, 0, (void *)stream, args, NULL));
    return 0;
  }
  if (batch < 0 || n <= c[3] || c[3] < 1 || c[3] > 8 || m < 0 || c[4] < 0 ||
      c[4] > 3 || (c[5] != 0 && c[5] != 3 && c[5] != 6) ||
      batch > INT32_MAX / 64 / n || (m && batch > INT32_MAX / 64 / m)) {
    snprintf(error, 4096, "invalid CUDA dimensions");
    return 1;
  }
  for (int i = 0; i < 11; i++) {
    if (!c[5] && (i == 1 || i == 4 || i == 5 || i == 7))
      continue;
    if (!c[9] && i >= 7 && i <= 9)
      continue;
    if (!m && (i == 3 || i == 6 || i == 9))
      continue;
    if (!buffers[i]) {
      snprintf(error, 4096, "missing CUDA buffer %d", i);
      return 1;
    }
  }
  void *args[] = {(void *)c, (void *)buffers};
  int sizes[] = {batch * n, batch * (n - 1), batch * m, batch * m, batch * n};
  for (int i = 0; i < 5; i++) {
    if (!c[5] && i != 2 + c[9])
      continue;
    if (!sizes[i] || (c[9] ? i == 2 : i >= 3))
      continue;
    CHECK(cuLaunchKernel(entry->fn[i + (c[8] ? 8 : 0)], (sizes[i] + 127) / 128,
                         1, 1, 128, 1, 1, 0, (void *)stream, args, NULL));
  }
  return 0;
fail:
  return 1;
}

int lf_launch(int device, uintptr_t stream, const int *c,
              const uintptr_t *buffers, const char *src, const char *path,
              char *error) {
  pthread_mutex_lock(&lock);
  int rc = launch(device, stream, c, buffers, src, path, error);
  pthread_mutex_unlock(&lock);
  return rc;
}
