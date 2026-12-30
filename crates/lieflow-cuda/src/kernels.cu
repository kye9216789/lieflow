#define D __device__ __forceinline__
#define TT template <class T>
struct Config {
  int batch, n, m, p, order, d, kbatch, basebatch, fp64, back;
};
TT struct V {
  T x, y, z;
  D V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
  D V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
  D V operator*(T s) const { return {x * s, y * s, z * s}; }
  D void save(T *a) const {
    a[0] = x;
    a[1] = y;
    a[2] = z;
  }
  D void add(T *a) const {
    atomicAdd(a, x);
    atomicAdd(a + 1, y);
    atomicAdd(a + 2, z);
  }
};
TT D V<T> read3(const T *a) { return {a[0], a[1], a[2]}; }
TT D T dot(V<T> a, V<T> b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
TT D V<T> cross(V<T> a, V<T> b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
TT struct X {
  V<T> v, w;
  D X operator+(X b) const { return {v + b.v, w + b.w}; }
  D X operator-(X b) const { return {v - b.v, w - b.w}; }
  D X operator*(T s) const { return {v * s, w * s}; }
  D void save(T *a, int d) const {
    if (d == 6)
      v.save(a);
    w.save(a + d - 3);
  }
  D void add(T *a, int d) const {
    if (d == 6)
      v.add(a);
    w.add(a + d - 3);
  }
};
TT D X<T> twist(const T *a, int d) {
  return {d == 6 ? read3(a) : V<T>{}, read3(a + d - 3)};
}
TT D T dot(X<T> a, X<T> b) {
  return ((dot(a.v, b.v) + a.w.x * b.w.x) + a.w.y * b.w.y) + a.w.z * b.w.z;
}
TT D X<T> bracket(X<T> a, X<T> b) {
  return {cross(a.v, b.w) + cross(a.w, b.v), cross(a.w, b.w)};
}
TT D X<T> adT(X<T> a, X<T> b) {
  return {cross(b.v, a.w), cross(b.w, a.w) + cross(b.v, a.v)};
}
TT struct Pose {
  T r;
  V<T> q, t;
  D V<T> rot(V<T> a) const {
    auto b = cross(q, a) * 2;
    return a + b * r + cross(q, b);
  }
  D Pose inv() const {
    Pose b = {r, q * (-1), {}};
    b.t = b.rot(t) * (-1);
    return b;
  }
  D Pose unit() const {
    T s = sqrt(r * r + q.x * q.x + q.y * q.y + q.z * q.z);
    return {r / s, {q.x / s, q.y / s, q.z / s}, t};
  }
  D Pose operator*(Pose b) const {
    return Pose{r * b.r - dot(q, b.q), q * b.r + b.q * r + cross(q, b.q),
                t + rot(b.t)}
        .unit();
  }
  D X<T> adj(X<T> x) const {
    auto w = rot(x.w);
    return {rot(x.v) + cross(t, w), w};
  }
  D X<T> invAdjT(X<T> x) const {
    auto v = rot(x.v);
    return {v, rot(x.w) + cross(t, v)};
  }
};
TT struct Buffers {
  T *k, *base, *delta, *u;
  Pose<T> *ctrl;
  X<T> *omega;
  T *out, *eta, *gd, *gu;
  unsigned *status;
};
TT D T norm(V<T> w) {
  T z = dot(w, w);
  return isfinite(z) ? sqrt(z) : hypot(hypot(w.x, w.y), w.z);
}
TT D bool small(T a) { return a < (sizeof(T) == 4 ? T(.25) : T(.025)); }
TT D Pose<T> exponential(X<T> x) {
  T a = norm(x.w), h = a * T(.5), s = sin(h), c = cos(h);
  if (small(a)) {
    T z = a * a;
    T b = T(.5) + z * (T(-1. / 24) + z * (T(1. / 720) - z * T(1. / 40320)));
    T f = T(1. / 6) +
          z * (T(-1. / 120) + z * (T(1. / 5040) - z * T(1. / 362880)));
    auto v = cross(x.w, x.v);
    return Pose<T>{c, x.w * (a == 0 ? T(.5) : s / a),
                   x.v + v * b + cross(x.w, v) * f}
        .unit();
  }
  auto axis = x.w * (1 / a), v = cross(axis, x.v);
  return Pose<T>{c, axis * s,
                 axis * dot(axis, x.v) - cross(axis, v) * (2 * s * c / a) +
                     v * (2 * s * s / a)}
      .unit();
}
TT D X<T> logarithm(Pose<T> g) {
  T n = norm(g.q), a = 2 * atan2(n, abs(g.r));
  T factor;
  if (small(a)) {
    T r = n / abs(g.r), z = r * r;
    factor = (2 / abs(g.r)) *
             (1 + z * (T(-1. / 3) + z * (T(1. / 5) +
                          z * (T(-1. / 7) + z * T(1. / 9)))));
  } else {
    factor = a / n;
  }
  auto w = g.q * (g.r < 0 ? -factor : factor);
  T z = a * a;
  T b = small(a) ? T(1. / 12) + z * (T(1. / 720) +
                                     z * (T(1. / 30240) + z * T(1. / 1209600)))
                 : (1 - a * T(.5) * abs(g.r) / n) / z;
  auto v = cross(w, g.t);
  return {g.t - v * T(.5) + cross(w, v) * b, w};
}
TT D X<T> jrT(X<T> x, X<T> g, bool inverse = false) {
  T a = norm(x.w), b, f, db, df;
  auto w = x.w, v = x.v;
  if (small(a)) {
    T z = a * a, h = dot(w, v);
    if (inverse) {
      b = T(-.5);
      db = 0;
      f = T(1. / 12) +
          z * (T(1. / 720) + z * (T(1. / 30240) + z * T(1. / 1209600)));
      df = h * (T(1. / 360) + z * (T(1. / 7560) + z * T(1. / 201600)));
    } else {
      b = T(.5) + z * (T(-1. / 24) + z * (T(1. / 720) - z * T(1. / 40320)));
      f = T(1. / 6) +
          z * (T(-1. / 120) + z * (T(1. / 5040) - z * T(1. / 362880)));
      db = h * (T(-1. / 12) + z * (T(1. / 180) - z * T(1. / 6720)));
      df = h * (T(-1. / 60) + z * (T(1. / 1260) - z * T(1. / 60480)));
    }
  } else {
    w = w * (1 / a);
    T h = dot(w, v);
    v = (v - w * h) * (1 / a);
    T s = sin(a * T(.5)), c = cos(a * T(.5));
    if (inverse) {
      b = -a * T(.5);
      db = -h * T(.5);
      f = 1 + b * c / s;
      df = h * (a * T(.25) / (s * s) - T(.5) * c / s);
    } else {
      b = 2 * s * s / a;
      f = 1 - 2 * s * c / a;
      db = h * ((2 * s * c - b) / a);
      df = h * ((2 * s * c / a - (c * c - s * s)) / a);
    }
  }
  auto u = cross(w, g.v), r = cross(w, g.w), du = cross(v, g.v);
  return {g.v + u * b + cross(w, u) * f,
          g.w + r * b + cross(w, r) * f + du * b + u * db +
              (cross(v, u) + cross(w, du)) * f + cross(w, u) * df};
}
TT D void retract_ctrl(Config c, Buffers<T> b, int i) {
  if (i >= c.batch * c.n)
    return;
  if (c.kbatch & 4) b.status += i / c.n;
  auto a = b.base + (c.basebatch ? i : i % c.n) * (c.d + 1);
  Pose<T> g = {a[0], read3(a + 1), c.d == 6 ? read3(a + 4) : V<T>{}};
  auto y = g.unit() * exponential(twist(b.delta + i * c.d, c.d));
  if (!isfinite(y.r) || !isfinite(y.t.x) || !isfinite(y.t.y) ||
      !isfinite(y.t.z))
    atomicOr(b.status, 1u);
  b.ctrl[i] = y;
}
TT D void rel_twists(Config c, Buffers<T> b, int i) {
  if (i >= c.batch * (c.n - 1))
    return;
  int j = i + i / (c.n - 1);
  b.omega[i] = logarithm(b.ctrl[j].inv() * b.ctrl[j + 1]);
}
TT D void pullback_delta_ctrl(Config c, Buffers<T> b, int i) {
  if (i >= c.batch * c.n)
    return;
  if (c.kbatch & 4) b.status += i / c.n;
  int j = i * c.d;
  bool active = false;
  for (int l = 0; l < c.d; l++)
    active |= b.eta[j + l] != 0;
  auto result =
      active ? jrT(twist(b.delta + j, c.d), twist(b.eta + j, c.d)) : X<T>{};
  result.save(b.gd + j, c.d);
  for (int l = 0; l < c.d; l++)
    if (!isfinite(b.gd[j + l]))
      atomicOr(b.status, 4u);
}
TT struct Basis {
  T l[5];
};
TT D void basis(const T *k, T u, int p, int order, Basis<T> *out) {
  T prev[4][10] = {};
  prev[0][p] = 1;
  for (int q = 1; q <= p; q++) {
    T left[4] = {};
    for (int j = p - q; j <= p; j++) {
      T right[4] = {};
      if (j < p) {
        T span = k[j + q + 1] - k[j + 1];
        for (int r = 0; r < 4; r++)
          right[r] = span == 0 ? 0 : prev[r][j + 1] / span;
      }
      if (q == p && j < p)
        for (int r = 1; r <= order; r++)
          out[j].l[r] = q * right[r - 1];
      prev[0][j] = (u - k[j]) * left[0] + (k[j + q + 1] - u) * right[0];
      for (int r = 1; r < 4; r++)
        prev[r][j] = q * (left[r - 1] - right[r - 1]);
      for (int r = 0; r < 4; r++)
        left[r] = right[r];
    }
  }
  T sum = 0;
  for (int j = p - 1; j >= 0; j--) {
    sum += prev[0][j + 1];
    out[j].l[0] = sum;
  }
}
TT struct Stage {
  X<T> a, b, c;
};
TT D X<T> pose_bar(Pose<T> g, T *out, int d) {
  V<T> w = {};
  for (int i = 0; i < 3; i++) {
    V<T> e = {T(i == 0), T(i == 1), T(i == 2)};
    V<T> col = {out[i], out[i + 3], out[i + 6]};
    w = w + cross(e, g.inv().rot(col));
  }
  auto v = read3(out + 31);
  w = w + (v * g.r - cross(g.q, v) - g.q * out[30]) * T(.5);
  return {d == 6 ? g.inv().rot(read3(out + 9)) : V<T>{}, w};
}
template <class T, bool back>
D void r3_bspline(Config c, Buffers<T> b, int i, int base, Basis<T> *coeff) {
  T *out = b.out + 12 * i;
  T gu = 0;
  V<T> rows[4] = {};
  for (int j = 0; j <= c.p; j++) {
    V<T> x = read3(b.delta + 3 * (base + j)), grad = {};
    if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z))
      atomicOr(b.status, 1u);
    for (int r = 0; r <= c.order; r++) {
      T w = (j ? coeff[j-1].l[r] : T(r == 0)) - (j < c.p ? coeff[j].l[r] : 0);
      if (back) {
        T dw = (j ? coeff[j-1].l[r+1] : 0) - (j < c.p ? coeff[j].l[r+1] : 0);
        auto bar = read3(out + 3*r);
        grad = grad + bar * w;
        gu += dot(bar, x) * dw;
      } else {
        rows[r] = rows[r] + x * w;
      }
    }
    if (back) {
      T *dst = b.gd + 3 * (base + j);
      T x = atomicAdd(dst, grad.x);
      T y = atomicAdd(dst + 1, grad.y);
      T z = atomicAdd(dst + 2, grad.z);
      if (!isfinite(x + grad.x) || !isfinite(y + grad.y) || !isfinite(z + grad.z))
        atomicOr(b.status, 4u);
    }
  }
  if (back) {
    b.gu[i] = gu;
    if (!isfinite(gu)) atomicOr(b.status, 4u);
  } else {
    for (int r = 0; r < 4; r++) rows[r].save(out + 3*r);
    for (int j = 0; j < 12; j++) if (!isfinite(out[j])) atomicOr(b.status, 4u);
  }
}
template <class T, bool back> D void samples(Config c, Buffers<T> b, int i) {
  if (i >= c.batch * c.m)
    return;
  int lane = i / c.m;
  if (c.kbatch & 4) b.status += lane;
  auto k = b.k + ((c.kbatch & 1) ? lane * (c.n + c.p + 1) : 0);
  T u = b.u[i];
  int width = c.d ? 34 : 12;
  auto out = b.out + width * i;
  if (back) {
    bool active = false;
    for (int j = 0; j < width; j++)
      active |= out[j] != 0;
    if (!active) {
      b.gu[i] = 0;
      return;
    }
  }
  bool valid = u >= k[c.p] && u <= k[c.n] && k[c.p] < k[c.n];
  for (int j = 0; j < c.n + c.p + 1; j++)
    valid = valid && isfinite(k[j]) && (!j || k[j] >= k[j - 1]) &&
            (j >= c.n || k[j + c.p + 1] > k[j]);
  if (!valid) {
    atomicOr(b.status, 2u);
    if (back)
      b.gu[i] = 0;
    else
      for (int j = 0; j < width; j++)
        out[j] = T(nan(""));
    return;
  }
  bool take_right = u == k[c.p] || (!(c.kbatch & 2) && u != k[c.n]);
  int low = c.p, high = c.n;
  while (low + 1 < high) {
    int mid = (low + high) / 2;
    if (k[mid] < u || (k[mid] == u && take_right))
      low = mid;
    else
      high = mid;
  }
  int start = low - c.p, base = lane * c.n + start;

  Basis<T> coeff[8] = {};
  basis(k + start, u, c.p, c.order + int(back), coeff);
  if (!c.d) return r3_bspline<T, back>(c,b,i,base,coeff);
  auto omega = b.omega + base - lane;
  Pose<T> g = b.ctrl[base];
  X<T> vel = {}, acc = {}, jerk = {};
  Stage<T> tape[8];
  for (int j = 0; j < c.p; j++) {
    auto l = coeff[j].l;
    auto o = omega[j];
    auto f = exponential(o * l[0]), inv = f.inv();
    g = g * f;
    auto a = inv.adj(vel), bb = inv.adj(acc), cc = inv.adj(jerk);
    if (back)
      tape[j] = {a, bb, cc};
    auto x = o * l[1], y = o * l[2], da = bb + bracket(a, x);
    vel = a + x;
    acc = da + y;
    jerk = cc + bracket(bb + da, x) + bracket(a, y) + o * l[3];
  }
  if (!back) {
    for (int j = 0; j < 3; j++) {
      auto col = g.rot({T(j == 0), T(j == 1), T(j == 2)});
      out[j] = col.x;
      out[j + 3] = col.y;
      out[j + 6] = col.z;
    }
    g.t.save(out + 9);
    vel.save(out + 12, 6);
    (c.order >= 2 ? acc : X<T>{}).save(out + 18, 6);
    (c.order >= 3 ? jerk : X<T>{}).save(out + 24, 6);
    out[30] = g.r;
    g.q.save(out + 31);
    for (int j = 0; j < width; j++)
      if (!isfinite(out[j]))
        atomicOr(b.status, 4u);
    return;
  }
  auto gp = pose_bar(g, out, c.d);
  X<T> zero = {};
  auto gv = c.order >= 1 ? twist(out + 12, 6) : zero,
       ga = c.order >= 2 ? twist(out + 18, 6) : zero,
       gj = c.order >= 3 ? twist(out + 24, 6) : zero;
  T gu = 0;
  for (int j = c.p - 1; j >= 0; j--) {
    auto o = omega[j];
    auto l = coeff[j].l;
    auto f = exponential(o * l[0]);
    auto a = tape[j].a, bb = tape[j].b, cc = tape[j].c;
    auto x = o * l[1], y = o * l[2], da = bb + bracket(a, x);
    auto gd = ga - adT(x, gj);
    auto gb = gd - adT(x, gj);
    auto gaa = gv - adT(y, gj) - adT(x, gd);
    auto gx = gv + adT(bb + da, gj) + adT(a, gd);
    auto gy = ga + adT(a, gj);
    auto gf = adT(cc, gj) + adT(bb, gb) + adT(a, gaa) + gp;
    auto go = jrT(o * l[0], gf) * l[0] + gx * l[1] + gy * l[2] + gj * l[3];
    gu += l[4] * dot(o, gj);
    gu -= l[2] * dot(bracket(o, bb + da), gj);
    gu -= l[3] * dot(bracket(o, a), gj);
    gu += l[3] * dot(o, ga);
    gu -= l[2] * dot(bracket(o, a), gd);
    gu += l[2] * dot(o, gv);
    gu += l[1] * dot(o, gf);
    auto right = jrT(o, go, true);
    auto left = jrT(o * T(-1), go, true) * T(-1);
    right.add(b.eta + (base + j + 1) * c.d, c.d);
    left.add(b.eta + (base + j) * c.d, c.d);
    gp = f.invAdjT(gp);
    gv = f.invAdjT(gaa);
    ga = f.invAdjT(gb);
    gj = f.invAdjT(gj);
  }
  gp.add(b.eta + base * c.d, c.d);
  b.gu[i] = gu;
  if (!isfinite(gu))
    atomicOr(b.status, 4u);
}
TT D void forward_jets(Config c, Buffers<T> b, int i) {
  samples<T, false>(c, b, i);
}
TT D void backward_sample_vjp(Config c, Buffers<T> b, int i) {
  samples<T, true>(c, b, i);
}
#define KERNEL(name, type, suffix)                                             \
  extern "C" __global__ void name##_kernel_##suffix(Config c,                  \
                                                    Buffers<type> b) {         \
    name(c, b, blockIdx.x * blockDim.x + threadIdx.x);                         \
  }
#define BOTH(name) KERNEL(name, float, f32) KERNEL(name, double, f64)
BOTH(retract_ctrl)
BOTH(rel_twists)
BOTH(forward_jets)
BOTH(backward_sample_vjp)
BOTH(pullback_delta_ctrl)
TT D void group_pose(Config c, Buffers<T> b, int i) {
  if (i >= c.n) return;
  if (c.kbatch & 4) b.status += i;
  int j = i * (c.d + 1);
  auto x = twist(b.delta + i * c.d, c.d);
  auto step = exponential(x);
  Pose<T> base = {1, {}, {}};
  T len = 1;
  if (c.basebatch) {
    auto a = b.base + j;
    base = {a[0], read3(a + 1), c.d == 6 ? read3(a + 4) : V<T>{}};
    len = hypot(hypot(base.r, base.q.x), hypot(base.q.y, base.q.z));
    base.r /= len;
    base.q = base.q * (1 / len);
  }
  auto y = base * step;
  auto out = b.out + j;
  if (!c.back) {
    out[0] = y.r;
    y.q.save(out + 1);
    if (c.d == 6) y.t.save(out + 4);
  } else {
    auto h = read3(out + 1);
    auto w = (h * y.r - y.q * out[0] - cross(y.q, h)) * T(.5);
    X<T> g = {c.d == 6 ? y.inv().rot(read3(out + 4)) : V<T>{}, w};
    auto dx = b.gd + i * c.d;
    jrT(x, g).save(dx, c.d);
    for (int k = 0; k < c.d; ++k)
      if (!isfinite(dx[k])) atomicOr(b.status, 4u);
    if (!c.basebatch) return;
    auto r = step.invAdjT(g);
    out = b.eta + j;
    out[0] = -2 * dot(base.q, r.w) / len;
    ((r.w * base.r + cross(base.q, r.w)) * (2 / len)).save(out + 1);
    if (c.d == 6) base.rot(r.v).save(out + 4);
  }
  for (int k = 0; k <= c.d; ++k)
    if (!isfinite(out[k])) atomicOr(b.status, 4u);
}
BOTH(group_pose)

TT D Pose<T> normalized_pose(const T *a, int d, T &scale, T &length) {
  scale = max(max(abs(a[0]), abs(a[1])), max(abs(a[2]), abs(a[3])));
  Pose<T> p = {a[0] / scale, {a[1] / scale, a[2] / scale, a[3] / scale},
               d == 6 ? read3(a + 4) : V<T>{}};
  length = sqrt(p.r * p.r + dot(p.q, p.q));
  return {p.r / length, p.q * (1 / length), p.t};
}

TT D void ambient(Pose<T> p, T scale, T length, X<T> g, T *out, int d) {
  auto w = g.w * (2 / length);
  out[0] = -dot(p.q, w) / scale;
  auto v = w * p.r + cross(p.q, w);
  out[1] = v.x / scale;
  out[2] = v.y / scale;
  out[3] = v.z / scale;
  if (d == 6) p.rot(g.v).save(out + 4);
}

template <class T, bool Back>
D void log_map(Config c, Buffers<T> b, int i) {
  if (i >= c.n) return;
  int j = i * (c.d + 1), k = i * c.d;
  T st, lt, sb, lb;
  auto target = normalized_pose(b.delta + j, c.d, st, lt);
  Pose<T> base, rel = target;
  if (c.basebatch) {
    base = normalized_pose(b.base + j, c.d, sb, lb);
    Pose<T> inv = {base.r, base.q * (-1), {}};
    rel = inv * target;
    rel.t = inv.rot(target.t - base.t);
  }
  auto x = logarithm(rel);
  if (Back) {
    auto g = twist(b.out + k, c.d);
    ambient(target, st, lt, jrT(x, g, true), b.gd + j, c.d);
    if (c.basebatch)
      ambient(base, sb, lb, jrT(x * T(-1), g, true) * T(-1), b.eta + j, c.d);
  } else {
    x.save(b.out + k, c.d);
  }
  for (int h = 0; h < c.d + Back; ++h)
    if (Back ? (!isfinite(b.gd[j + h]) || (c.basebatch && !isfinite(b.eta[j + h])))
             : !isfinite(b.out[k + h]))
      atomicOr(b.status + ((c.kbatch & 4) ? i : 0), 4u);
}
TT D void group_log(Config c, Buffers<T> b, int i) { log_map<T, false>(c, b, i); }
TT D void group_log_vjp(Config c, Buffers<T> b, int i) { log_map<T, true>(c, b, i); }
BOTH(group_log)
BOTH(group_log_vjp)
