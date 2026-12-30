#include <assert.h>
#include "../src/xla_ffi.c"

struct Error { int code; };
static Error failure;
static const char *last_message;
static Error *create(Create *c) {
  last_message = c->message;
  failure.code = c->code;
  return &failure;
}

int lf_launch(int device, uintptr_t stream, const int *config,
              const uintptr_t *ptr, const char *src, const char *path,
              char *message) {
  (void)device;
  (void)stream;
  (void)config;
  (void)ptr;
  (void)src;
  (void)path;
  (void)message;
  assert(0);
  return -1;
}

int main(void) {
  Api api = {.size = sizeof(Api), .version = {sizeof(Version), NULL, 0, 3},
             .create = create};
  Metadata meta = {.size = sizeof(Metadata)};
  Extension e = {sizeof(Extension), 1, NULL, &meta};
  Extension head = {offsetof(Extension, meta), 99, &e, NULL};
  Frame f = {.size = sizeof(Frame), .ext = &head, .api = &api, .stage = 99};
  assert(!handle(&f, 3, 0) && meta.traits == 1);
  f.ext = NULL;
  assert(handle(&f, 3, 0) == &failure && failure.code == 3);

  assert(strstr(last_message, "stage"));

  double values[8] = {0};
  int64_t dims[] = {2, 2};
  Buffer x = {sizeof(Buffer), NULL, 12, values, 2, dims};
  Buffer y = x;
  assert(!disjoint(&x, &y));
  y.data = values + 3;
  assert(!disjoint(&x, &y));
  y.data = values + 4;
  assert(disjoint(&x, &y));
  dims[0] = 0;
  assert(disjoint(&x, &x));
  int64_t input_dims[] = {1, 3}, output_dims[] = {1, 4}, status_dims[] = {1};
  Buffer input = {sizeof(Buffer), NULL, 12, values, 2, input_dims};
  Buffer output = {sizeof(Buffer), NULL, 12, values + 1, 2, output_dims};
  Buffer status = {sizeof(Buffer), NULL, 4, values + 6, 1, status_dims};
  void *args[] = {&input}, *rets[] = {&output, &status};
  int types[] = {1, 1}, attrs[] = {3, 3}, base = 0, width = 3;
  Name has_base = {"has_base", 8}, width_name = {"width", 5};
  Name *names[] = {&has_base, &width_name};
  Scalar a = {4, &base}, b = {4, &width};
  Scalar *scalars[] = {&a, &b};
  f.stage = 3;
  f.args = (List){sizeof(List), NULL, 1, types, args};
  f.rets = (List){sizeof(List), NULL, 2, types, rets};
  f.attrs = (Attrs){sizeof(Attrs), NULL, 2, attrs, names, scalars};
  assert(handle(&f, 3, 0) == &failure && failure.code == 3);
  assert(strstr(last_message, "disjoint"));
  return 0;
}
