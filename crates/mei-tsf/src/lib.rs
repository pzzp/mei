//! Thin Windows Text Services Framework (TSF) COM in-process DLL for Mei IME.

mod span_tracker;

#[cfg(windows)]
mod display_attr;
#[cfg(windows)]
mod edit_session;
#[cfg(windows)]
mod guids;
#[cfg(windows)]
mod ipc_client;
#[cfg(windows)]
mod lang_bar;
#[cfg(windows)]
mod register;
#[cfg(windows)]
mod text_service;
#[cfg(windows)]
mod ui_element;

#[cfg(windows)]
mod win_exports {
    use std::ffi::c_void;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::ptr;
    use std::sync::atomic::{AtomicIsize, AtomicU32, Ordering};
    use std::sync::{Mutex, MutexGuard};

    use windows::Win32::Foundation::{
        CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_FAIL, E_INVALIDARG, E_POINTER, FALSE,
        HINSTANCE, HMODULE, S_FALSE, S_OK, TRUE,
    };
    use windows::Win32::System::Com::{IClassFactory, IClassFactory_Impl};
    use windows::Win32::System::LibraryLoader::DisableThreadLibraryCalls;
    use windows::Win32::System::SystemServices::DLL_PROCESS_ATTACH;
    use windows_core::{
        BOOL, ComObject, Error, GUID, HRESULT, IUnknown, Interface, Ref, Result, implement,
    };

    use crate::guids::CLSID_MEI_TEXT_SERVICE;
    use crate::register;
    use crate::text_service::MeiTextService;

    static DLL_INSTANCE: AtomicIsize = AtomicIsize::new(0);
    static DLL_REF_COUNT: AtomicU32 = AtomicU32::new(0);

    pub(crate) fn dll_hmodule() -> Option<HMODULE> {
        let raw = DLL_INSTANCE.load(Ordering::Acquire);
        if raw == 0 {
            None
        } else {
            Some(HMODULE(raw as *mut c_void))
        }
    }

    pub(crate) fn dll_add_ref() {
        DLL_REF_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn dll_release() {
        DLL_REF_COUNT.fetch_sub(1, Ordering::Release);
    }

    pub(crate) fn lock_or_recover<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn catch_unwind_res<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
        catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err(Error::from_hresult(E_FAIL)))
    }

    pub(crate) fn catch_unwind_bool(f: impl FnOnce() -> Result<BOOL>) -> Result<BOOL> {
        catch_unwind(AssertUnwindSafe(f)).unwrap_or(Ok(FALSE))
    }

    fn catch_unwind_hresult(f: impl FnOnce() -> HRESULT) -> HRESULT {
        catch_unwind(AssertUnwindSafe(f)).unwrap_or(E_FAIL)
    }

    #[implement(IClassFactory)]
    struct MeiClassFactory;

    impl MeiClassFactory {
        fn new() -> Self {
            dll_add_ref();
            Self
        }
    }

    impl Drop for MeiClassFactory {
        fn drop(&mut self) {
            dll_release();
        }
    }

    impl IClassFactory_Impl for MeiClassFactory_Impl {
        fn CreateInstance(
            &self,
            punkouter: Ref<IUnknown>,
            riid: *const GUID,
            ppvobject: *mut *mut c_void,
        ) -> Result<()> {
            catch_unwind_res(|| {
                if ppvobject.is_null() {
                    return Err(Error::from_hresult(E_POINTER));
                }
                unsafe { ppvobject.write(ptr::null_mut()) };
                if riid.is_null() {
                    return Err(Error::from_hresult(E_INVALIDARG));
                }
                if punkouter.is_some() {
                    return Err(Error::from_hresult(CLASS_E_NOAGGREGATION));
                }

                let obj = ComObject::new(MeiTextService::new());
                let unknown: IUnknown = obj.into_interface();
                unsafe { unknown.query(riid, ppvobject) }.ok()
            })
        }

        fn LockServer(&self, flock: BOOL) -> Result<()> {
            catch_unwind_res(|| {
                if flock.as_bool() {
                    dll_add_ref();
                } else {
                    dll_release();
                }
                Ok(())
            })
        }
    }

    /// DLL entry point. Strictly minimal: stores `HINSTANCE` atomically and disables
    /// thread attach/detach notifications — zero allocations, locks, I/O, or COM calls.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn DllMain(
        hinst_dll: HINSTANCE,
        fdw_reason: u32,
        _lpv_reserved: *const c_void,
    ) -> BOOL {
        if fdw_reason == DLL_PROCESS_ATTACH {
            DLL_INSTANCE.store(hinst_dll.0 as isize, Ordering::Release);
            let _ = unsafe { DisableThreadLibraryCalls(HMODULE(hinst_dll.0)) };
        }
        TRUE
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn DllGetClassObject(
        rclsid: *const GUID,
        riid: *const GUID,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        catch_unwind_hresult(|| {
            if ppv.is_null() {
                return E_POINTER;
            }
            unsafe { ppv.write(ptr::null_mut()) };
            if rclsid.is_null() || riid.is_null() {
                return E_INVALIDARG;
            }
            if unsafe { *rclsid } != CLSID_MEI_TEXT_SERVICE {
                return CLASS_E_CLASSNOTAVAILABLE;
            }

            let factory: IClassFactory = MeiClassFactory::new().into();
            unsafe { factory.query(riid, ppv) }
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn DllCanUnloadNow() -> HRESULT {
        catch_unwind_hresult(|| {
            if DLL_REF_COUNT.load(Ordering::Acquire) == 0 {
                S_OK
            } else {
                S_FALSE
            }
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn DllRegisterServer() -> HRESULT {
        catch_unwind_hresult(|| match register::register_server() {
            Ok(()) => S_OK,
            Err(err) => err.code(),
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn DllUnregisterServer() -> HRESULT {
        catch_unwind_hresult(|| match register::unregister_server() {
            Ok(()) => S_OK,
            Err(err) => err.code(),
        })
    }
}

#[cfg(windows)]
pub(crate) use win_exports::{
    catch_unwind_bool, catch_unwind_res, dll_add_ref, dll_hmodule, dll_release, lock_or_recover,
};
