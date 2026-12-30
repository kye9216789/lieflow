#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct Error Error;
typedef struct {
  size_t size;
  void *ext;
  int major, minor;
} Version;
typedef struct {
  size_t size;
  Version version;
  uint32_t traits;
} Metadata;
typedef struct {
  size_t size;
  int type;
  void *next;
  Metadata *meta;
} Extension;
typedef struct {
  size_t size;
  void *ext;
  const char *message;
  int code;
} Create;
typedef struct {
  size_t size;
  void *ext, *ctx, *stream;
} Stream;
typedef struct {
  size_t size;
  void *ext;
  Version version;
  void *internal;
  Error *(*create)(Create *);
  void (*details)(void), (*destroy)(void), (*reg)(void);
  Error *(*get)(Stream *);
} Api;
typedef struct {
  size_t size;
  void *ext;
  int dtype;
  void *data;
  int64_t rank, *dims;
} Buffer;
typedef struct {
  size_t size;
  void *ext;
  int64_t count;
  int *types;
  void **items;
} List;
typedef struct {
  const char *ptr;
  size_t len;
} Name;
typedef struct {
  int dtype;
  void *value;
} Scalar;
typedef struct {
  size_t size;
  void *ext;
  int64_t count;
  int *types;
  Name **names;
  Scalar **values;
} Attrs;
typedef struct {
  size_t size;
  Extension *ext;
  const Api *api;
  void *ctx;
  int stage;
  List args, rets;
  Attrs attrs;
} Frame;

extern int lf_launch(int, uintptr_t, const int *, const uintptr_t *,
                     const char *, const char *, char *);
static _Atomic(const char *) source;

static Error *error(Frame *f, int code, const char *msg) {
  Create c = {offsetof(Create, code) + sizeof(int), NULL, msg, code};
  return f->api->create(&c);
}

static Buffer *buffer(List l, int i) {
  if (l.size < sizeof(List) || i >= l.count || !l.types || !l.items ||
      l.types[i] != 1)
    return NULL;
  Buffer *b = l.items[i];
  if (!b || b->size < sizeof(Buffer) || b->rank < 1 || b->rank > 32 || !b->dims)
    return NULL;
  return b;
}

static int shape(Buffer *b, Buffer *x, int dtype, int a, int w) {
  int lead = (int)x->rank - 2;
  if (!b || b->dtype != dtype || b->rank != lead + 1 + (a >= 0))
    return 0;
  int empty = 0;
  for (int i = 0; i < lead; i++) {
    if (b->dims[i] != x->dims[i])
      return 0;
    empty |= !x->dims[i];
  }
  if (a >= 0 && b->dims[lead] != a)
    return 0;
  return b->dims[b->rank - 1] == w &&
         (empty || !w || a == 0 ||
          (b->data && (uintptr_t)b->data % (dtype == 12 ? 8 : 4) == 0));
}

static int attribute(Attrs a, int i, const char *key) {
  if (!a.types || !a.names || !a.values || a.types[i] != 3)
    return -1;
  Name *n = a.names[i];
  Scalar *s = a.values[i];
  if (!n || !n->ptr || n->len != strlen(key) || memcmp(n->ptr, key, n->len) ||
      !s || s->dtype != 4 || !s->value)
    return -1;
  int value;
  memcpy(&value, s->value, 4);
  return value;
}

static int disjoint(Buffer *a, Buffer *b) {
  Buffer *pair[] = {a, b};
  uintptr_t start[2], end[2];
  for (int i = 0; i < 2; ++i) {
    Buffer *v = pair[i];
    uintptr_t bytes = v->dtype == 12 ? 8u : 4u;
    for (int j = 0; j < v->rank; ++j) {
      uintptr_t dim = (uintptr_t)v->dims[j];
      if (!dim)
        return 1;
      if (bytes > UINTPTR_MAX / dim)
        return 0;
      bytes *= dim;
    }
    start[i] = (uintptr_t)v->data;
    if (start[i] > UINTPTR_MAX - bytes)
      return 0;
    end[i] = start[i] + bytes;
  }
  return end[0] <= start[1] || end[1] <= start[0];
}

#define REQUIRE(test)                                                          \
  do {                                                                         \
    if (!(test))                                                               \
      return error(f, 3, "invalid lieflow FFI " #test);                        \
  } while (0)
static Error *handle(Frame *f, int kind, int back) {
  if (!f || f->size < offsetof(Frame, ctx) || !f->api ||
      f->api->size < offsetof(Api, details) || !f->api->create)
    return NULL;
  const Api *api = f->api;
  REQUIRE(api->size >= sizeof(Api) && api->version.size >= sizeof(Version) &&
          api->version.major == 0 && api->version.minor >= 3);
  for (Extension *e = f->ext; e; e = e->next) {
    REQUIRE(e->size >= offsetof(Extension, meta));
    if (e->type != 1)
      continue;
    REQUIRE(e->size >= sizeof(Extension) && e->type == 1 && e->meta &&
            e->meta->size >= offsetof(Metadata, traits) + 4);
    e->meta->version = (Version){sizeof(Version), NULL, 0, 3};
    e->meta->traits = 1;
    return NULL;
  }
  REQUIRE(f->size >= sizeof(Frame));
  enum { INSTANTIATE, PREPARE, INITIALIZE, EXECUTE, RECORD };
  switch (f->stage) {
  case INSTANTIATE:
  case PREPARE:
    return NULL;
  case INITIALIZE:
  case EXECUTE:
  case RECORD:
    break;
  default:
    return error(f, 3, "unknown lieflow FFI execution stage");
  }
  char msg[4096] = {0};
  int c[10] = {0};
  uintptr_t ptr[11] = {0};
  if (f->stage == INITIALIZE)
    return lf_launch(-1, 0, c, ptr, atomic_load(&source), "", msg)
               ? error(f, 13, msg)
               : NULL;
  Attrs a = f->attrs;
  int log_map = kind == 4, group = kind >= 3, r3 = kind == 2;
  REQUIRE(a.size >= sizeof(Attrs) && a.count == (group ? 2 : 3));
  int base = group ? attribute(a, 0, "has_base") : !r3;
  int p = group ? 0 : attribute(a, 0, "degree"),
      order = group ? 0 : attribute(a, 1, "max_order");
  int d = attribute(a, (int)a.count - 1, "width");
  REQUIRE((base == 0 || base == 1) && (d == 3 || d == 6) && (!r3 || d == 3));
  REQUIRE(group || (p >= 1 && p <= 8 && order >= 0 && order <= 3));
  List in = f->args, out = f->rets;
  REQUIRE(in.count == base + 1 + !group * 2 + back);
  REQUIRE(out.count ==
          2 + back * (group ? base : 1) + (!group && !r3) * (2 + back));
  Buffer *x = buffer(in, base + !group);
  REQUIRE(x && x->rank >= 2 && (x->dtype == 11 || x->dtype == 12));
  int t = x->dtype, b = 1;
  for (int i = 0; i < x->rank - 2; i++) {
    int64_t v = x->dims[i];
    REQUIRE(v >= 0 && v <= INT32_MAX && (!v || b <= INT32_MAX / v));
    b *= (int)v;
  }
  int64_t count = x->dims[x->rank - 2];
  REQUIRE(count >= 0 && count <= INT32_MAX / 64);
  int n = (int)count;
  REQUIRE((!n || b <= INT32_MAX / 64 / n) &&
          (group || n > p));
  int i = 0, j = 0, m = 0;
#define TAKE(list, index, slot, type, rows, cols)                              \
  do {                                                                         \
    Buffer *item = buffer(list, index);                                        \
    REQUIRE(shape(item, x, type, rows, cols));                                 \
    ptr[slot] = (uintptr_t)item->data;                                         \
  } while (0)
  if (!group)
    TAKE(in, i++, 0, t, -1, n + p + 1);
  if (base)
    TAKE(in, i++, 1, t, n, d + 1);
  TAKE(in, i++, 2, t, n, d + log_map);
  if (!group) {
    Buffer *u = buffer(in, i);
    REQUIRE(u);
    int64_t q = u->dims[u->rank - 1];
    REQUIRE(q >= 0 && q <= INT32_MAX / 64 && (!q || b <= INT32_MAX / 64 / q));
    m = (int)q;
    TAKE(in, i++, 3, t, -1, m);
  }
  int rows = group ? n : m, cols = group ? d + 1 - log_map : r3 ? 12 : 34;
  if (back) {
    TAKE(in, i++, 6, t, rows, cols);
    TAKE(out, j++, 8, t, n, d + log_map);
    if (group && base) {
      TAKE(out, j++, 7, t, n, d + 1);
    }
    if (!group)
      TAKE(out, j++, 9, t, -1, m);
  } else
    TAKE(out, j++, 6, t, rows, cols);
  if (!group && !r3) {
    TAKE(out, j++, 4, t, n, 7);
    TAKE(out, j++, 5, t, n - 1, 6);
    if (back)
      TAKE(out, j++, 7, t, n, d);
  }
  TAKE(out, j++, 10, 4, -1, group ? n : 1);
  if (!b || !n)
    return NULL;
  for (int dst = 0; dst < j; ++dst) {
    for (int src = 0; src < i; ++src)
      REQUIRE(disjoint(out.items[dst], in.items[src]));
    for (int prev = 0; prev < dst; ++prev)
      REQUIRE(disjoint(out.items[dst], out.items[prev]));
  }
  int config[] = {group ? 1 : b, group ? b * n : n,   m,    p,       log_map ? 1 : order,
                  r3 ? 0 : d,    5 + 2 * (kind == 1), base, t == 12, back};
  Stream stream = {sizeof(Stream), NULL, f->ctx, NULL};
  REQUIRE(api->get && f->ctx);
  Error *err = api->get(&stream);
  if (err)
    return err;
  REQUIRE(stream.stream);
  return lf_launch(-1, (uintptr_t)stream.stream, config, ptr, NULL, NULL, msg)
             ? error(f, 13, msg)
             : NULL;
}

#define TARGET(name, k)                                                        \
  static Error *lieflow_cuda_##name##_fwd(Frame *f) {                          \
    return handle(f, k, 0);                                                    \
  }                                                                            \
  static Error *lieflow_cuda_##name##_vjp(Frame *f) { return handle(f, k, 1); }
TARGET(jets, 0)
TARGET(left_jets, 1)
TARGET(r3_jets, 2)
TARGET(group, 3)
TARGET(group_log, 4)
void *lf_target(size_t index, const char *src) {
  static Error *(*handlers[])(Frame *) = {
      lieflow_cuda_jets_fwd,      lieflow_cuda_jets_vjp,
      lieflow_cuda_left_jets_fwd, lieflow_cuda_left_jets_vjp,
      lieflow_cuda_r3_jets_fwd,   lieflow_cuda_r3_jets_vjp,
      lieflow_cuda_group_fwd,     lieflow_cuda_group_vjp,
      lieflow_cuda_group_log_fwd, lieflow_cuda_group_log_vjp};
  atomic_store(&source, src);
  void *target = NULL;
  _Static_assert(sizeof(target) == sizeof(handlers[0]), "pointer size");
  if (index < 10)
    memcpy(&target, &handlers[index], sizeof(target));
  return target;
}
