#[derive(Debug)]
pub enum CudaError {
    Unavailable,
    Driver(String),
}
#[cfg(target_os = "linux")]
#[allow(clippy::missing_safety_doc)]
pub unsafe fn launch(
    device: i32,
    stream: usize,
    config: [i32; 10],
    buffers: [usize; 11],
    nvrtc: &str,
) -> Result<(), CudaError> {
    use std::ffi::{c_char, CStr};
    unsafe extern "C" {
        fn lf_launch(
            device: i32,
            stream: usize,
            config: *const i32,
            buffers: *const usize,
            source: *const c_char,
            path: *const c_char,
            error: *mut c_char,
        ) -> i32;
    }
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK.lock().map_err(|_| CudaError::Unavailable)?;
    let source = concat!(include_str!("kernels.cu"), "\0");
    let mut error = [0; 4096];
    let mut path = [0u8; 4096];
    if nvrtc.len() >= path.len() || nvrtc.as_bytes().contains(&0) {
        return Err(CudaError::Unavailable);
    }
    path[..nvrtc.len()].copy_from_slice(nvrtc.as_bytes());
    let rc = unsafe {
        lf_launch(
            device,
            stream,
            config.as_ptr(),
            buffers.as_ptr(),
            source.as_ptr().cast(),
            path.as_ptr().cast(),
            error.as_mut_ptr(),
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Driver(
            unsafe { CStr::from_ptr(error.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
        ))
    }
}
#[cfg(not(target_os = "linux"))]
#[allow(clippy::missing_safety_doc)]
pub unsafe fn launch(
    _: i32,
    _: usize,
    _: [i32; 10],
    _: [usize; 11],
    _: &str,
) -> Result<(), CudaError> {
    Err(CudaError::Unavailable)
}

#[cfg(all(test, not(target_os = "linux")))]
#[test]
fn prewarm_is_unavailable() {
    assert!(matches!(
        unsafe { launch(0, 0, [0; 10], [0; 11], "") },
        Err(CudaError::Unavailable)
    ));
}

#[cfg(feature = "pyo3")]
pub mod tensors;
