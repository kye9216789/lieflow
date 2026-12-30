use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

fn driver_error(err: super::CudaError) -> PyErr {
    PyRuntimeError::new_err(format!("CUDA: {err:?}"))
}

#[pyfunction]
pub fn _cuda_prewarm(device: i32, nvrtc: &str) -> PyResult<()> {
    unsafe { super::launch(device, 0, [0; 10], [0; 11], nvrtc) }.map_err(driver_error)
}

#[pyfunction(signature=(device,config,buffers,nvrtc,*,left=false))]
pub fn _cuda_launch_forward_tensors(
    py: Python<'_>,
    device: i32,
    config: [i32; 9],
    buffers: [Bound<'_, PyAny>; 8],
    nvrtc: &str,
    left: bool,
) -> PyResult<()> {
    launch_tensors(py, device, config, &buffers, false, nvrtc, left)
}

#[pyfunction(signature=(device,config,buffers,nvrtc,*,left=false))]
pub fn _cuda_launch_backward_tensors(
    py: Python<'_>,
    device: i32,
    config: [i32; 9],
    buffers: [Bound<'_, PyAny>; 11],
    nvrtc: &str,
    left: bool,
) -> PyResult<()> {
    launch_tensors(py, device, config, &buffers, true, nvrtc, left)
}

#[pyfunction]
pub fn _cuda_r3_tensors(
    py: Python<'_>,
    device: i32,
    config: [i32; 9],
    buffers: Vec<Bound<'_, PyAny>>,
    back: bool,
    nvrtc: &str,
) -> PyResult<()> {
    if config[5] != 0 || buffers.len() != if back { 7 } else { 5 } {
        return Err(PyValueError::new_err("Invalid R3 buffers"));
    }
    launch_tensors(py, device, config, &buffers, back, nvrtc, false)
}

fn launch_tensors(
    py: Python<'_>,
    device: i32,
    config: [i32; 9],
    buffers: &[Bound<'_, PyAny>],
    back: bool,
    nvrtc: &str,
    left: bool,
) -> PyResult<()> {
    let [batch, n, m, p, order, d, kbatch, basebatch, fp64] = config;
    if device < 0
        || batch <= 0
        || !(1..=8).contains(&p)
        || n <= p
        || m < 0
        || !(0..=3).contains(&order)
        || !(matches!(d, 3 | 6) || (d == 0 && buffers.len() == if back { 7 } else { 5 }))
        || ![kbatch, basebatch, fp64]
            .iter()
            .all(|&v| matches!(v, 0 | 1))
        || batch > i32::MAX / 64 / n
        || (m > 0 && batch > i32::MAX / 64 / m)
    {
        return Err(PyValueError::new_err("Invalid CUDA dimensions or flags"));
    }
    let controls = batch * n;
    let samples = batch * m;
    let mut sizes = [
        (n + p + 1) * if kbatch == 1 { batch } else { 1 },
        (d + 1) * if basebatch == 1 { controls } else { n },
        controls * d,
        samples,
        controls * 7,
        batch * (n - 1) * 6,
        samples * 34,
        controls * d,
        controls * d,
        samples,
        1,
    ];
    if d == 0 {
        sizes[2] = controls * 3;
        sizes[6] = samples * 12;
        sizes[8] = controls * 3;
    }
    checked_launch(py, device, config, buffers, back, nvrtc, left, sizes, None)
}

#[pyfunction]
pub fn _cuda_group_tensors(
    py: Python<'_>,
    device: i32,
    config: [i32; 4],
    buffers: Vec<Bound<'_, PyAny>>,
    back: bool,
    nvrtc: &str,
) -> PyResult<()> {
    group_launch(py, device, config, buffers, back, nvrtc, false)
}

#[pyfunction]
pub fn _cuda_group_log_tensors(
    py: Python<'_>,
    device: i32,
    config: [i32; 4],
    buffers: Vec<Bound<'_, PyAny>>,
    back: bool,
    nvrtc: &str,
) -> PyResult<()> {
    group_launch(py, device, config, buffers, back, nvrtc, true)
}

fn group_launch(
    py: Python<'_>,
    device: i32,
    config: [i32; 4],
    buffers: Vec<Bound<'_, PyAny>>,
    back: bool,
    nvrtc: &str,
    log: bool,
) -> PyResult<()> {
    let [n, d, base, fp64] = config;
    if device < 0
        || !(1..=i32::MAX / 7).contains(&n)
        || !matches!(d, 3 | 6)
        || !matches!(base, 0 | 1)
        || !matches!(fp64, 0 | 1)
    {
        return Err(PyValueError::new_err("Invalid group dimensions"));
    }
    let slots: &[usize] = match (base, back) {
        (1, true) => &[1, 2, 6, 7, 8, 10],
        (1, false) => &[1, 2, 6, 10],
        (_, true) => &[2, 6, 8, 10],
        _ => &[2, 6, 10],
    };
    if buffers.len() != slots.len() {
        return Err(PyValueError::new_err("Invalid group buffers"));
    }
    let q = n * (d + 1);
    let input = if log { q } else { n * d };
    let output = if log { n * d } else { q };
    checked_launch(
        py,
        device,
        [1, n, 0, 0, i32::from(log), d, 0, base, fp64],
        &buffers,
        back,
        nvrtc,
        false,
        [0, q, input, 0, 0, 0, output, q, input, 0, 1],
        Some(slots),
    )
}

#[allow(clippy::too_many_arguments)]
fn checked_launch(
    py: Python<'_>,
    device: i32,
    config: [i32; 9],
    buffers: &[Bound<'_, PyAny>],
    back: bool,
    nvrtc: &str,
    left: bool,
    sizes: [i32; 11],
    slots: Option<&[usize]>,
) -> PyResult<()> {
    let d = config[5];
    let fp64 = config[8];
    let torch = py.import("torch")?;
    let tensor = torch.getattr("Tensor")?;
    let parameter = torch.getattr("nn")?.getattr("Parameter")?;
    let dtype = torch.getattr(if fp64 == 1 { "float64" } else { "float32" })?;
    let status_dtype = torch.getattr("int32")?;
    let stream = torch
        .getattr("cuda")?
        .call_method1("current_stream", (device,))?
        .getattr("cuda_stream")?
        .extract::<usize>()?;
    let mut pointers = [0usize; 11];
    let mut ranges = [(0usize, 0usize); 11];
    for (index, t) in buffers.iter().enumerate() {
        let slot = if let Some(indices) = slots {
            indices[index]
        } else if index + 1 == buffers.len() {
            10
        } else if d == 0 {
            [0, 2, 3, 6, 8, 9][index]
        } else {
            index
        };
        let expected = if slot == 10 { &status_dtype } else { &dtype };
        let align = if slot == 10 || fp64 == 0 { 4 } else { 8 };
        let count = sizes[slot] as usize;
        if !(t.get_type().is(&tensor) || t.get_type().is(&parameter))
            || !t.getattr("is_cuda")?.is_truthy()?
            || tensor.call_method1("get_device", (t,))?.extract::<i32>()? != device
            || !t.getattr("dtype")?.is(expected)
            || !tensor.call_method1("is_contiguous", (t,))?.is_truthy()?
            || tensor.call_method1("is_neg", (t,))?.is_truthy()?
            || tensor.call_method1("numel", (t,))?.extract::<usize>()? != count
        {
            return Err(PyValueError::new_err(format!("Invalid CUDA tensor in slot {slot}: expected contiguous {count} elements on cuda:{device} with dtype {expected}")));
        }
        let capacity = tensor
            .call_method1("untyped_storage", (t,))?
            .call_method0("nbytes")?
            .extract::<usize>()?
            / align;
        let offset = tensor
            .call_method1("storage_offset", (t,))?
            .extract::<usize>()?;
        if count > capacity.saturating_sub(offset) {
            return Err(PyValueError::new_err(format!(
                "Undersized CUDA storage in slot {slot}"
            )));
        }
        let ptr = tensor.call_method1("data_ptr", (t,))?.extract::<usize>()?;
        if count > 0 && (ptr == 0 || ptr % align != 0) {
            return Err(PyValueError::new_err(format!(
                "Invalid CUDA storage in slot {slot}"
            )));
        }
        let end = ptr
            .checked_add(count * align)
            .ok_or_else(|| PyValueError::new_err("CUDA address overflow"))?;
        for (j, &(lo, hi)) in ranges[..slot].iter().enumerate() {
            let writable = |i| i >= 4 && !(back && i == 6);
            if count > 0 && lo < hi && (writable(slot) || writable(j)) && ptr < hi && lo < end {
                return Err(PyValueError::new_err(
                    "CUDA output or scratch storage overlaps another tensor",
                ));
            }
        }
        pointers[slot] = ptr;
        ranges[slot] = (ptr, end);
    }
    let mut cfg = [0; 10];
    cfg[..9].copy_from_slice(&config);
    cfg[6] |= i32::from(left) << 1;
    cfg[9] = i32::from(back);
    unsafe { super::launch(device, stream, cfg, pointers, nvrtc) }.map_err(driver_error)
}

#[cfg(target_os = "linux")]
#[pyfunction]
pub fn _cuda_xla_ffi_targets(py: Python<'_>) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
    use std::ffi::{c_char, c_void};
    unsafe extern "C" {
        fn lf_target(index: usize, source: *const c_char) -> *mut c_void;
    }
    let targets = pyo3::types::PyDict::new(py);
    for (i, op) in ["jets", "left_jets", "r3_jets", "group", "group_log"]
        .iter()
        .enumerate()
    {
        for (j, phase) in ["fwd", "vjp"].iter().enumerate() {
            let capsule = unsafe {
                let ptr = lf_target(
                    2 * i + j,
                    concat!(include_str!("kernels.cu"), "\0").as_ptr().cast(),
                );
                Bound::from_owned_ptr_or_err(
                    py,
                    pyo3::ffi::PyCapsule_New(ptr, c"xla._CUSTOM_CALL_TARGET".as_ptr(), None),
                )?
            };
            targets.set_item(format!("lieflow_cuda_{op}_{phase}"), capsule)?;
        }
    }
    Ok(targets)
}
