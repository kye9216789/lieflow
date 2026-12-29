#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use lieflow_core::{SE3Jet, SE3Spline, SO3Jet, SO3Spline, Side, SE3, SO3};
#[cfg(feature = "diff")]
use lieflow_core::{SE3JetCotangent, SO3JetCotangent};

const CONTROL_COUNT: usize = 64;
const DEGREES: [usize; 2] = [3, 5];
const BATCH_SIZES: [usize; 4] = [64, 256, 1024, 4096];
#[cfg(feature = "diff")]
const CSR_SIZES: [usize; 2] = [256, 1024];

fn zero_so3_jet() -> SO3Jet {
    SO3Jet {
        pose: SO3::identity(),
        vel: [0.0; 3],
        acc: [0.0; 3],
        jerk: [0.0; 3],
    }
}

fn zero_se3_jet() -> SE3Jet {
    SE3Jet {
        pose: SE3::identity(),
        vel: [0.0; 6],
        acc: [0.0; 6],
        jerk: [0.0; 6],
    }
}

fn make_so3_poses(count: usize) -> Vec<SO3> {
    (0..count)
        .map(|i| {
            let t = i as f64 * 0.12;
            let omega = [0.35 * t.sin(), -0.28 * t.cos(), 0.22 * (0.5 * t).sin()];
            SO3::exp(&omega).unwrap()
        })
        .collect()
}

fn make_se3_poses(count: usize) -> Vec<SE3> {
    make_so3_poses(count)
        .into_iter()
        .enumerate()
        .map(|(i, rot)| {
            let t = i as f64 * 0.15;
            let trans = [t, 0.5 * t.sin(), -0.35 * t.cos()];
            SE3::from_rot_trans(rot, trans).unwrap()
        })
        .collect()
}

fn make_so3_spline(degree: usize) -> SO3Spline {
    SO3Spline::uniform_open(degree, make_so3_poses(CONTROL_COUNT), 0.1, 0.0).unwrap()
}

fn make_se3_spline(degree: usize) -> SE3Spline {
    SE3Spline::uniform_open(degree, make_se3_poses(CONTROL_COUNT), 0.1, 0.0).unwrap()
}

fn make_query_params(domain: (f64, f64), count: usize) -> Vec<f64> {
    let span = domain.1 - domain.0;
    (0..count)
        .map(|i| domain.0 + span * ((i as f64) + 0.5) / (count as f64))
        .collect()
}

fn batch_mode_label() -> &'static str {
    if cfg!(feature = "parallel") {
        "rayon"
    } else {
        "batch_serial"
    }
}

fn bench_lie_primitives(c: &mut Criterion) {
    #[cfg(all(feature = "diff", feature = "linalg"))]
    bench_fit(c);
    let axis = [0.36, -0.48, 0.80];
    let rho = [0.75, -0.40, 1.10];
    let regimes = [
        ("small_0.05", 0.05_f64),
        ("general_1.2", 1.2_f64),
        ("near_pi_3.1", 3.1_f64),
    ];

    let mut so3_group = c.benchmark_group("lie_so3");
    for &(label, angle) in &regimes {
        let omega = [axis[0] * angle, axis[1] * angle, axis[2] * angle];
        let rot = SO3::exp(&omega).unwrap();

        so3_group.bench_with_input(BenchmarkId::new("exp", label), &omega, |b, w| {
            b.iter(|| black_box(SO3::exp(black_box(w)).unwrap()));
        });
        so3_group.bench_with_input(BenchmarkId::new("log", label), &rot, |b, r| {
            b.iter(|| black_box(black_box(r).log()));
        });
        so3_group.bench_with_input(BenchmarkId::new("left_jacobian", label), &omega, |b, w| {
            b.iter(|| black_box(SO3::left_jacobian(black_box(w)).unwrap()));
        });
        so3_group.bench_with_input(
            BenchmarkId::new("left_jacobian_inv", label),
            &omega,
            |b, w| {
                b.iter(|| black_box(SO3::left_jacobian_inv(black_box(w)).unwrap()));
            },
        );
    }
    so3_group.finish();

    let mut se3_group = c.benchmark_group("lie_se3");
    for &(label, angle) in &regimes {
        let xi = [
            rho[0],
            rho[1],
            rho[2],
            axis[0] * angle,
            axis[1] * angle,
            axis[2] * angle,
        ];
        let pose = SE3::exp(&xi).unwrap();

        se3_group.bench_with_input(BenchmarkId::new("exp", label), &xi, |b, v| {
            b.iter(|| black_box(SE3::exp(black_box(v)).unwrap()));
        });
        se3_group.bench_with_input(BenchmarkId::new("log", label), &pose, |b, t| {
            b.iter(|| black_box(black_box(t).log().unwrap()));
        });
        se3_group.bench_with_input(BenchmarkId::new("left_jacobian", label), &xi, |b, v| {
            b.iter(|| black_box(SE3::left_jacobian(black_box(v)).unwrap()));
        });
        se3_group.bench_with_input(BenchmarkId::new("left_jacobian_inv", label), &xi, |b, v| {
            b.iter(|| black_box(SE3::left_jacobian_inv(black_box(v)).unwrap()));
        });
    }
    se3_group.finish();
}

fn bench_spline_single(c: &mut Criterion) {
    let mut so3_group = c.benchmark_group("spline_so3_single");
    for &degree in &DEGREES {
        let spline = make_so3_spline(degree);
        let (u_min, u_max) = spline.domain();
        let u_mid = 0.5 * (u_min + u_max);
        let mut ws = spline.workspace().unwrap();

        so3_group.bench_function(BenchmarkId::new("eval_ws", format!("p{degree}")), |b| {
            b.iter(|| {
                black_box(
                    spline
                        .eval_with_workspace(black_box(u_mid), &mut ws)
                        .unwrap(),
                )
            });
        });

        for order in 0..=3 {
            so3_group.bench_function(
                BenchmarkId::new("eval_jet_ws", format!("p{degree}_ord{order}")),
                |b| {
                    b.iter(|| {
                        black_box(
                            spline
                                .eval_jet_with_workspace(
                                    black_box(u_mid),
                                    order,
                                    Side::Right,
                                    &mut ws,
                                )
                                .unwrap(),
                        )
                    });
                },
            );
        }
    }
    so3_group.finish();

    let mut se3_group = c.benchmark_group("spline_se3_single");
    for &degree in &DEGREES {
        let spline = make_se3_spline(degree);
        let (u_min, u_max) = spline.domain();
        let u_mid = 0.5 * (u_min + u_max);
        let mut ws = spline.workspace().unwrap();

        se3_group.bench_function(BenchmarkId::new("eval_ws", format!("p{degree}")), |b| {
            b.iter(|| {
                black_box(
                    spline
                        .eval_with_workspace(black_box(u_mid), &mut ws)
                        .unwrap(),
                )
            });
        });

        for order in 0..=3 {
            se3_group.bench_function(
                BenchmarkId::new("eval_jet_ws", format!("p{degree}_ord{order}")),
                |b| {
                    b.iter(|| {
                        black_box(
                            spline
                                .eval_jet_with_workspace(
                                    black_box(u_mid),
                                    order,
                                    Side::Right,
                                    &mut ws,
                                )
                                .unwrap(),
                        )
                    });
                },
            );
        }
    }
    se3_group.finish();
}

fn bench_spline_batch(c: &mut Criterion) {
    let parallel_label = batch_mode_label();

    let mut so3_group = c.benchmark_group("spline_so3_batch");
    for &degree in &DEGREES {
        let spline = make_so3_spline(degree);
        let domain = spline.domain();
        let mut ws = spline.workspace().unwrap();
        for &order in &[2usize, 3usize] {
            for &m in &BATCH_SIZES {
                let params = make_query_params(domain, m);
                let mut out = vec![zero_so3_jet(); m];
                so3_group.throughput(Throughput::Elements(m as u64));

                so3_group.bench_with_input(
                    BenchmarkId::new(format!("p{degree}_ord{order}_serial"), m),
                    &params,
                    |b, us| {
                        b.iter(|| {
                            spline
                                .eval_jets_batch_with_workspace_into(
                                    black_box(us),
                                    order,
                                    &mut out,
                                    &mut ws,
                                )
                                .unwrap();
                            black_box(&out);
                        });
                    },
                );

                so3_group.bench_with_input(
                    BenchmarkId::new(format!("p{degree}_ord{order}_{parallel_label}"), m),
                    &params,
                    |b, us| {
                        b.iter(|| {
                            spline
                                .eval_jets_batch_into(black_box(us), order, &mut out)
                                .unwrap();
                            black_box(&out);
                        });
                    },
                );
            }
        }
    }
    so3_group.finish();

    let mut se3_group = c.benchmark_group("spline_se3_batch");
    for &degree in &DEGREES {
        let spline = make_se3_spline(degree);
        let domain = spline.domain();
        let mut ws = spline.workspace().unwrap();
        for &order in &[2usize, 3usize] {
            for &m in &BATCH_SIZES {
                let params = make_query_params(domain, m);
                let mut out = vec![zero_se3_jet(); m];
                se3_group.throughput(Throughput::Elements(m as u64));

                se3_group.bench_with_input(
                    BenchmarkId::new(format!("p{degree}_ord{order}_serial"), m),
                    &params,
                    |b, us| {
                        b.iter(|| {
                            spline
                                .eval_jets_batch_with_workspace_into(
                                    black_box(us),
                                    order,
                                    &mut out,
                                    &mut ws,
                                )
                                .unwrap();
                            black_box(&out);
                        });
                    },
                );

                se3_group.bench_with_input(
                    BenchmarkId::new(format!("p{degree}_ord{order}_{parallel_label}"), m),
                    &params,
                    |b, us| {
                        b.iter(|| {
                            spline
                                .eval_jets_batch_into(black_box(us), order, &mut out)
                                .unwrap();
                            black_box(&out);
                        });
                    },
                );
            }
        }
    }
    se3_group.finish();
}

#[cfg(feature = "diff")]
fn bench_diff_single(c: &mut Criterion) {
    let d_ctrl_so3: Vec<[f64; 3]> = (0..CONTROL_COUNT)
        .map(|i| {
            let f = i as f64 * 0.07;
            [0.1 * f.sin(), -0.08 * f.cos(), 0.05]
        })
        .collect();
    let d_ctrl_se3: Vec<[f64; 6]> = (0..CONTROL_COUNT)
        .map(|i| {
            let f = i as f64 * 0.07;
            [0.12 * f.cos(), -0.06, 0.09 * f.sin(), 0.05, -0.04, 0.03]
        })
        .collect();
    let cot_so3 = SO3JetCotangent {
        pose: [0.3, -0.2, 0.1],
        vel: [0.2, 0.4, -0.1],
        acc: [-0.1, 0.2, 0.3],
        jerk: [0.1, -0.3, 0.2],
    };
    let cot_se3 = SE3JetCotangent {
        pose: [0.3, -0.2, 0.1, 0.2, -0.1, 0.3],
        vel: [0.2, 0.4, -0.1, -0.2, 0.1, 0.2],
        acc: [-0.1, 0.2, 0.3, 0.1, 0.3, -0.2],
        jerk: [0.1, -0.3, 0.2, 0.2, -0.2, 0.1],
    };

    let mut so3_group = c.benchmark_group("diff_so3_single");
    for &degree in &DEGREES {
        let spline = make_so3_spline(degree);
        let (u_min, u_max) = spline.domain();
        let u_mid = 0.5 * (u_min + u_max);
        let mut ws = spline.diff_workspace().unwrap();
        let mut bar_active = vec![[0.0; 3]; degree + 1];
        let mut jac_active = vec![[[0.0; 3]; 3]; degree + 1];

        so3_group.bench_function(
            BenchmarkId::new("pose_jac_active_ws", format!("p{degree}")),
            |b| {
                b.iter(|| {
                    let res = spline
                        .pose_jacobian_active_with_workspace_into(
                            black_box(u_mid),
                            Side::Right,
                            &mut jac_active,
                            &mut ws,
                        )
                        .unwrap();
                    black_box((res, &jac_active));
                });
            },
        );

        for order in 0..=2 {
            so3_group.bench_function(
                BenchmarkId::new("jvp_jet_ws", format!("p{degree}_ord{order}")),
                |b| {
                    b.iter(|| {
                        black_box(
                            spline
                                .jvp_jet_with_workspace(
                                    black_box(u_mid),
                                    order,
                                    Side::Right,
                                    black_box(&d_ctrl_so3),
                                    black_box(0.4),
                                    &mut ws,
                                )
                                .unwrap(),
                        )
                    });
                },
            );

            so3_group.bench_function(
                BenchmarkId::new("vjp_jet_active_ws", format!("p{degree}_ord{order}")),
                |b| {
                    b.iter(|| {
                        let res = spline
                            .vjp_jet_active_with_workspace_into(
                                black_box(u_mid),
                                order,
                                Side::Right,
                                black_box(&cot_so3),
                                &mut bar_active,
                                &mut ws,
                            )
                            .unwrap();
                        black_box((res, &bar_active));
                    });
                },
            );

            so3_group.bench_function(
                BenchmarkId::new("jet_jac_active_ws", format!("p{degree}_ord{order}")),
                |b| {
                    b.iter(|| {
                        let res = spline
                            .jet_jacobians_active_with_workspace_into(
                                black_box(u_mid),
                                order,
                                Side::Right,
                                &mut jac_active,
                                &mut ws,
                            )
                            .unwrap();
                        black_box((res, &jac_active));
                    });
                },
            );
        }
    }
    so3_group.finish();

    let mut se3_group = c.benchmark_group("diff_se3_single");
    for &degree in &DEGREES {
        let spline = make_se3_spline(degree);
        let (u_min, u_max) = spline.domain();
        let u_mid = 0.5 * (u_min + u_max);
        let mut ws = spline.diff_workspace().unwrap();
        let mut bar_active = vec![[0.0; 6]; degree + 1];
        let mut jac_active = vec![[[0.0; 6]; 6]; degree + 1];

        se3_group.bench_function(
            BenchmarkId::new("pose_jac_active_ws", format!("p{degree}")),
            |b| {
                b.iter(|| {
                    let res = spline
                        .pose_jacobian_active_with_workspace_into(
                            black_box(u_mid),
                            Side::Right,
                            &mut jac_active,
                            &mut ws,
                        )
                        .unwrap();
                    black_box((res, &jac_active));
                });
            },
        );

        for order in 0..=2 {
            se3_group.bench_function(
                BenchmarkId::new("jvp_jet_ws", format!("p{degree}_ord{order}")),
                |b| {
                    b.iter(|| {
                        black_box(
                            spline
                                .jvp_jet_with_workspace(
                                    black_box(u_mid),
                                    order,
                                    Side::Right,
                                    black_box(&d_ctrl_se3),
                                    black_box(0.4),
                                    &mut ws,
                                )
                                .unwrap(),
                        )
                    });
                },
            );

            se3_group.bench_function(
                BenchmarkId::new("vjp_jet_active_ws", format!("p{degree}_ord{order}")),
                |b| {
                    b.iter(|| {
                        let res = spline
                            .vjp_jet_active_with_workspace_into(
                                black_box(u_mid),
                                order,
                                Side::Right,
                                black_box(&cot_se3),
                                &mut bar_active,
                                &mut ws,
                            )
                            .unwrap();
                        black_box((res, &bar_active));
                    });
                },
            );

            se3_group.bench_function(
                BenchmarkId::new("jet_jac_active_ws", format!("p{degree}_ord{order}")),
                |b| {
                    b.iter(|| {
                        let res = spline
                            .jet_jacobians_active_with_workspace_into(
                                black_box(u_mid),
                                order,
                                Side::Right,
                                &mut jac_active,
                                &mut ws,
                            )
                            .unwrap();
                        black_box((res, &jac_active));
                    });
                },
            );
        }
    }
    se3_group.finish();
}

#[cfg(feature = "diff")]
fn bench_diff_batch_and_csr(c: &mut Criterion) {
    let parallel_label = batch_mode_label();
    let cot_so3 = SO3JetCotangent {
        pose: [0.3, -0.2, 0.1],
        vel: [0.2, 0.4, -0.1],
        acc: [-0.1, 0.2, 0.3],
        jerk: [0.0; 3],
    };
    let cot_se3 = SE3JetCotangent {
        pose: [0.3, -0.2, 0.1, 0.2, -0.1, 0.3],
        vel: [0.2, 0.4, -0.1, -0.2, 0.1, 0.2],
        acc: [-0.1, 0.2, 0.3, 0.1, 0.3, -0.2],
        jerk: [0.0; 6],
    };

    let mut so3_vjp = c.benchmark_group("diff_so3_vjp_batch");
    for &degree in &DEGREES {
        let spline = make_so3_spline(degree);
        let domain = spline.domain();
        let mut ws = spline.diff_workspace().unwrap();
        let mut bar_ctrl = vec![[0.0; 3]; CONTROL_COUNT];
        for &m in &BATCH_SIZES {
            let params = make_query_params(domain, m);
            let cots = vec![cot_so3; m];
            let mut bar_u = vec![0.0; m];
            so3_vjp.throughput(Throughput::Elements(m as u64));

            so3_vjp.bench_with_input(
                BenchmarkId::new(format!("p{degree}_ord2_serial"), m),
                &params,
                |b, us| {
                    b.iter(|| {
                        spline
                            .vjp_jets_batch_with_workspace_into(
                                black_box(us),
                                2,
                                black_box(&cots),
                                &mut bar_ctrl,
                                &mut bar_u,
                                &mut ws,
                            )
                            .unwrap();
                        black_box((&bar_ctrl, &bar_u));
                    });
                },
            );

            so3_vjp.bench_with_input(
                BenchmarkId::new(format!("p{degree}_ord2_{parallel_label}"), m),
                &params,
                |b, us| {
                    b.iter(|| {
                        spline
                            .vjp_jets_batch_into(
                                black_box(us),
                                2,
                                black_box(&cots),
                                &mut bar_ctrl,
                                &mut bar_u,
                            )
                            .unwrap();
                        black_box((&bar_ctrl, &bar_u));
                    });
                },
            );
        }
    }
    so3_vjp.finish();

    let mut se3_vjp = c.benchmark_group("diff_se3_vjp_batch");
    for &degree in &DEGREES {
        let spline = make_se3_spline(degree);
        let domain = spline.domain();
        let mut ws = spline.diff_workspace().unwrap();
        let mut bar_ctrl = vec![[0.0; 6]; CONTROL_COUNT];
        for &m in &BATCH_SIZES {
            let params = make_query_params(domain, m);
            let cots = vec![cot_se3; m];
            let mut bar_u = vec![0.0; m];
            se3_vjp.throughput(Throughput::Elements(m as u64));

            se3_vjp.bench_with_input(
                BenchmarkId::new(format!("p{degree}_ord2_serial"), m),
                &params,
                |b, us| {
                    b.iter(|| {
                        spline
                            .vjp_jets_batch_with_workspace_into(
                                black_box(us),
                                2,
                                black_box(&cots),
                                &mut bar_ctrl,
                                &mut bar_u,
                                &mut ws,
                            )
                            .unwrap();
                        black_box((&bar_ctrl, &bar_u));
                    });
                },
            );

            se3_vjp.bench_with_input(
                BenchmarkId::new(format!("p{degree}_ord2_{parallel_label}"), m),
                &params,
                |b, us| {
                    b.iter(|| {
                        spline
                            .vjp_jets_batch_into(
                                black_box(us),
                                2,
                                black_box(&cots),
                                &mut bar_ctrl,
                                &mut bar_u,
                            )
                            .unwrap();
                        black_box((&bar_ctrl, &bar_u));
                    });
                },
            );
        }
    }
    se3_vjp.finish();

    let mut csr_group = c.benchmark_group("diff_csr");
    for &degree in &DEGREES {
        let so3_spline = make_so3_spline(degree);
        let se3_spline = make_se3_spline(degree);
        let so3_domain = so3_spline.domain();
        let se3_domain = se3_spline.domain();
        for &m in &CSR_SIZES {
            let so3_params = make_query_params(so3_domain, m);
            let se3_params = make_query_params(se3_domain, m);
            csr_group.throughput(Throughput::Elements(m as u64));

            csr_group.bench_with_input(
                BenchmarkId::new(format!("so3_p{degree}_pose_csr"), m),
                &so3_params,
                |b, us| {
                    b.iter(|| black_box(so3_spline.pose_jacobian_csr(black_box(us)).unwrap()));
                },
            );
            csr_group.bench_with_input(
                BenchmarkId::new(format!("so3_p{degree}_jet_ord2_csr"), m),
                &so3_params,
                |b, us| {
                    b.iter(|| black_box(so3_spline.jet_jacobian_csr(black_box(us), 2).unwrap()));
                },
            );
            csr_group.bench_with_input(
                BenchmarkId::new(format!("se3_p{degree}_pose_csr"), m),
                &se3_params,
                |b, us| {
                    b.iter(|| black_box(se3_spline.pose_jacobian_csr(black_box(us)).unwrap()));
                },
            );
            csr_group.bench_with_input(
                BenchmarkId::new(format!("se3_p{degree}_jet_ord2_csr"), m),
                &se3_params,
                |b, us| {
                    b.iter(|| black_box(se3_spline.jet_jacobian_csr(black_box(us), 2).unwrap()));
                },
            );
        }
    }
    csr_group.finish();
}

#[cfg(feature = "diff")]
criterion_group!(
    benches,
    bench_lie_primitives,
    bench_spline_single,
    bench_spline_batch,
    bench_diff_single,
    bench_diff_batch_and_csr
);

#[cfg(not(feature = "diff"))]
criterion_group!(
    benches,
    bench_lie_primitives,
    bench_spline_single,
    bench_spline_batch
);

criterion_main!(benches);

#[cfg(all(feature = "diff", feature = "linalg"))]
fn bench_fit(c: &mut Criterion) {
    use lieflow_core::{uniform_clamped_knots, FitOptions, SplitSE3Spline};
    let mut group = c.benchmark_group("fit_lsq");
    let options = FitOptions {
        pin_start: 1,
        ..Default::default()
    };
    for n in [8, 16] {
        let m = 2 * n;
        let knots = uniform_clamped_knots(3, n).unwrap();
        let params: Vec<_> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
        let poses = make_se3_poses(m);
        let init: Vec<_> = (0..n).map(|i| poses[i * (m - 1) / (n - 1)]).collect();
        macro_rules! measure {
            ($s:ty,$label:literal,$poses:ident,$init:ident) => {
                group.throughput(Throughput::Elements(1));
                group.bench_function(format!("{}/{m}x{n}", $label), |b| {
                    b.iter(|| {
                        <$s>::fit_lsq(
                            3,
                            knots.clone(),
                            &params,
                            &$poses,
                            Some(&$init),
                            None,
                            options,
                        )
                        .unwrap()
                    })
                });
                if n == 16 {
                    let targets = $poses.repeat(256);
                    let controls = $init.repeat(256);
                    group.throughput(Throughput::Elements(256));
                    group.bench_function(format!("{}/batch256", $label), |b| {
                        b.iter(|| {
                            <$s>::fit_lsq_batch(
                                3,
                                &knots,
                                &params,
                                &targets,
                                Some(&controls),
                                None,
                                options,
                            )
                            .unwrap()
                        })
                    });
                }
            };
        }
        let rotations: Vec<_> = poses.iter().map(SE3::rotation).collect();
        let initial: Vec<_> = init.iter().map(SE3::rotation).collect();
        measure!(SO3Spline, "so3", rotations, initial);
        measure!(SE3Spline, "se3", poses, init);
        measure!(SplitSE3Spline, "split", poses, init);
    }
    group.finish();
}
