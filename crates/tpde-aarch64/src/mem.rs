use crate::Error;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod platform {
    use super::Error;
    use std::ptr::NonNull;

    const MAP_JIT: libc::c_int = 0x0800;

    unsafe extern "C" {
        fn pthread_jit_write_protect_np(enabled: libc::c_int);
        fn sys_icache_invalidate(start: *mut libc::c_void, len: usize);
    }

    struct WriteGuard;

    impl WriteGuard {
        fn new() -> Self {
            // The only code run with writes enabled is the bounded copy below.
            unsafe { pthread_jit_write_protect_np(0) };
            Self
        }
    }

    impl Drop for WriteGuard {
        fn drop(&mut self) {
            unsafe { pthread_jit_write_protect_np(1) };
        }
    }

    pub struct Executable {
        ptr: NonNull<libc::c_void>,
        len: usize,
    }

    // Published memory is immutable. The allocation stays mapped for the lifetime of every call.
    unsafe impl Send for Executable {}
    unsafe impl Sync for Executable {}

    impl Executable {
        pub fn new(words: &[u32]) -> Result<Self, Error> {
            let bytes = std::mem::size_of_val(words);
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let page = usize::try_from(page_size)
                .ok()
                .filter(|p| p.is_power_of_two())
                .ok_or_else(|| Error("invalid system page size".into()))?;
            let len = bytes
                .checked_next_multiple_of(page)
                .filter(|&len| len != 0)
                .ok_or_else(|| Error("invalid executable allocation size".into()))?;
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | MAP_JIT,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(Error(format!(
                    "MAP_JIT: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let ptr = NonNull::new(ptr).expect("anonymous mmap returned address zero");
            let executable = Self { ptr, len };
            {
                let _guard = WriteGuard::new();
                unsafe {
                    std::ptr::copy_nonoverlapping(words.as_ptr(), ptr.cast().as_ptr(), words.len())
                };
            }
            unsafe { sys_icache_invalidate(ptr.as_ptr(), bytes) };
            Ok(executable)
        }

        pub fn entry(&self) -> *const () {
            self.ptr.as_ptr().cast()
        }
    }

    impl Drop for Executable {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.ptr.as_ptr(), self.len) };
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn write_protection_is_restored_on_unwind() {
            let executable = Executable::new(&[0xd2800540, 0xd65f03c0]).unwrap();
            let unwind = std::panic::catch_unwind(|| {
                let _guard = WriteGuard::new();
                panic!("unwind through the JIT write guard");
            });
            assert!(unwind.is_err());
            let entry = unsafe {
                std::mem::transmute::<*const (), unsafe extern "C" fn() -> u64>(executable.entry())
            };
            assert_eq!(unsafe { entry() }, 42);
        }
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod platform {
    use super::Error;

    pub struct Executable;

    impl Executable {
        pub fn new(_: &[u32]) -> Result<Self, Error> {
            Err(Error(
                "native execution requires Apple Silicon macOS".into(),
            ))
        }

        pub fn entry(&self) -> *const () {
            unreachable!()
        }
    }
}

pub(crate) use platform::Executable;
