//! Opens the system Vulkan loader at runtime and returns its `vkGetInstanceProcAddr`.
//!
//! Hand-written instead of `libloading` so that no import library has to be generated at
//! build time (the Windows GNU toolchain would need `dlltool` and an assembler for that)
//! and to keep the dependency count low for mobile targets. The library is loaded once
//! and never unloaded, so function pointers obtained from it stay valid for the whole
//! process lifetime.

use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;

use ash::vk;

#[cfg(windows)]
mod sys {
    use super::{c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub(super) const CANDIDATES: &[&str] = &["vulkan-1.dll"];

    pub(super) fn open(name: &str) -> *mut c_void {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 string alive for the call.
        unsafe { LoadLibraryW(wide.as_ptr()) }
    }

    pub(super) fn symbol(lib: *mut c_void, name: &std::ffi::CStr) -> *mut c_void {
        // SAFETY: `lib` is a module handle returned by LoadLibraryW and never freed;
        // `name` is NUL-terminated.
        unsafe { GetProcAddress(lib, name.as_ptr()) }
    }
}

#[cfg(unix)]
mod sys {
    use super::{c_char, c_void};
    use std::ffi::c_int;

    // Provided by libc (glibc >= 2.34, bionic, musl) or libdl, which std already links.
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    /// `RTLD_NOW` has the value 2 on Linux, Android and Apple platforms.
    const RTLD_NOW: c_int = 2;

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(super) const CANDIDATES: &[&str] = &[
        "libvulkan.dylib",
        "libvulkan.1.dylib",
        "libMoltenVK.dylib",
        "MoltenVK.framework/MoltenVK",
    ];
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    pub(super) const CANDIDATES: &[&str] = &["libvulkan.so.1", "libvulkan.so"];

    pub(super) fn open(name: &str) -> *mut c_void {
        let Ok(c) = std::ffi::CString::new(name) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `c` is NUL-terminated and alive for the call.
        unsafe { dlopen(c.as_ptr(), RTLD_NOW) }
    }

    pub(super) fn symbol(lib: *mut c_void, name: &std::ffi::CStr) -> *mut c_void {
        // SAFETY: `lib` was returned by dlopen and is never closed; `name` is
        // NUL-terminated.
        unsafe { dlsym(lib, name.as_ptr()) }
    }
}

#[cfg(not(any(windows, unix)))]
mod sys {
    use super::c_void;
    pub(super) const CANDIDATES: &[&str] = &[];
    pub(super) fn open(_: &str) -> *mut c_void {
        std::ptr::null_mut()
    }
    pub(super) fn symbol(_: *mut c_void, _: &std::ffi::CStr) -> *mut c_void {
        std::ptr::null_mut()
    }
}

const GET_INSTANCE_PROC_ADDR: &CStr = c"vkGetInstanceProcAddr";

/// The loader's entry point, or why it could not be found. Cached for the process.
pub(crate) fn get_instance_proc_addr() -> Result<vk::PFN_vkGetInstanceProcAddr, String> {
    static LOADED: OnceLock<Result<vk::PFN_vkGetInstanceProcAddr, String>> = OnceLock::new();
    LOADED
        .get_or_init(|| {
            for name in sys::CANDIDATES {
                let lib = sys::open(name);
                if lib.is_null() {
                    continue;
                }
                let sym = sys::symbol(lib, GET_INSTANCE_PROC_ADDR);
                if sym.is_null() {
                    continue;
                }
                // SAFETY: the Vulkan specification defines `vkGetInstanceProcAddr`,
                // exported by every loader, with exactly this signature; the library is
                // never unloaded, so the pointer stays valid.
                let f = unsafe {
                    std::mem::transmute::<*mut c_void, vk::PFN_vkGetInstanceProcAddr>(sym)
                };
                return Ok(f);
            }
            Err(format!(
                "Vulkan loader not found (tried {})",
                sys::CANDIDATES.join(", ")
            ))
        })
        .clone()
}
