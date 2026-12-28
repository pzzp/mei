//! COM Registry and TSF profile/category registration (`DllRegisterServer` /
//! `DllUnregisterServer`).

use windows::Win32::Foundation::{
    E_FAIL, ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND, ERROR_SUCCESS, RPC_E_CHANGED_MODE,
    S_FALSE, S_OK,
};
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
    CoUninitialize,
};
use windows::Win32::System::LibraryLoader::GetModuleFileNameW;
use windows::Win32::System::Registry::{
    HKEY, HKEY_CLASSES_ROOT, KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SZ, RegCloseKey,
    RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW,
};
use windows::Win32::UI::Input::KeyboardAndMouse::HKL;
use windows::Win32::UI::TextServices::{
    CLSID_TF_CategoryMgr, CLSID_TF_InputProcessorProfiles, GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
    GUID_TFCAT_TIP_KEYBOARD, GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT, GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
    GUID_TFCAT_TIPCAP_UIELEMENTENABLED, ITfCategoryMgr, ITfInputProcessorProfileMgr,
};
use windows_core::{Error, GUID, PCWSTR, Result};

use crate::dll_hmodule;
use crate::guids::{CLSID_MEI_TEXT_SERVICE, GUID_MEI_PROFILE_ZH_CN, format_guid_braced};

const LANGID_ZH_CN: u16 = 0x0804;
const PROFILE_DESCRIPTION: &str = "mei 输入法";

const TIP_CATEGORIES: [GUID; 5] = [
    GUID_TFCAT_TIP_KEYBOARD,
    GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
    GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
    GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
    GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
];

struct ComInitGuard {
    should_uninit: bool,
}

impl ComInitGuard {
    fn init() -> Result<Self> {
        let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        if hr == S_OK || hr == S_FALSE {
            Ok(Self {
                should_uninit: true,
            })
        } else if hr == RPC_E_CHANGED_MODE {
            Ok(Self {
                should_uninit: false,
            })
        } else {
            Err(Error::from_hresult(hr))
        }
    }
}

impl Drop for ComInitGuard {
    fn drop(&mut self) {
        if self.should_uninit {
            unsafe { CoUninitialize() };
        }
    }
}

struct RegKeyGuard(HKEY);

impl Drop for RegKeyGuard {
    fn drop(&mut self) {
        let _ = unsafe { RegCloseKey(self.0) };
    }
}

fn to_wide_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn dll_module_path_wide_no_nul() -> Result<Vec<u16>> {
    let hmod = dll_hmodule().ok_or_else(|| Error::from_hresult(E_FAIL))?;
    let mut buf = vec![0u16; 512];
    loop {
        let n = unsafe { GetModuleFileNameW(Some(hmod), &mut buf) } as usize;
        if n == 0 {
            return Err(Error::from_thread());
        }
        if n < buf.len() {
            buf.truncate(n);
            return Ok(buf);
        }
        if buf.len() >= 32_768 {
            return Err(Error::from_hresult(E_FAIL));
        }
        buf.resize(buf.len() * 2, 0);
    }
}

fn set_reg_sz(hkey: HKEY, name: Option<&str>, wide_with_nul: &[u16]) -> Result<()> {
    let name_wide = name.map(to_wide_nul);
    let name_ptr = name_wide
        .as_ref()
        .map_or(PCWSTR::null(), |w| PCWSTR(w.as_ptr()));
    let bytes = unsafe {
        std::slice::from_raw_parts(wide_with_nul.as_ptr().cast::<u8>(), wide_with_nul.len() * 2)
    };
    unsafe { RegSetValueExW(hkey, name_ptr, None, REG_SZ, Some(bytes)) }.ok()
}

fn create_clsid_registry(dll_path_no_nul: &[u16]) -> Result<()> {
    let clsid_subkey = format!("CLSID\\{}", format_guid_braced(&CLSID_MEI_TEXT_SERVICE));
    let inproc_subkey = format!("{clsid_subkey}\\InprocServer32");

    let clsid_wide = to_wide_nul(&clsid_subkey);
    let mut clsid_key = HKEY::default();
    unsafe {
        RegCreateKeyExW(
            HKEY_CLASSES_ROOT,
            PCWSTR(clsid_wide.as_ptr()),
            None,
            PCWSTR::null(),
            REG_OPTION_NON_VOLATILE,
            KEY_WRITE,
            None,
            &mut clsid_key,
            None,
        )
    }
    .ok()?;
    let _clsid_guard = RegKeyGuard(clsid_key);
    set_reg_sz(clsid_key, None, &to_wide_nul(PROFILE_DESCRIPTION))?;

    let inproc_wide = to_wide_nul(&inproc_subkey);
    let mut inproc_key = HKEY::default();
    unsafe {
        RegCreateKeyExW(
            HKEY_CLASSES_ROOT,
            PCWSTR(inproc_wide.as_ptr()),
            None,
            PCWSTR::null(),
            REG_OPTION_NON_VOLATILE,
            KEY_WRITE,
            None,
            &mut inproc_key,
            None,
        )
    }
    .ok()?;
    let _inproc_guard = RegKeyGuard(inproc_key);

    let mut dll_path_nul = Vec::with_capacity(dll_path_no_nul.len() + 1);
    dll_path_nul.extend_from_slice(dll_path_no_nul);
    dll_path_nul.push(0);
    set_reg_sz(inproc_key, None, &dll_path_nul)?;
    set_reg_sz(inproc_key, Some("ThreadingModel"), &to_wide_nul("Apartment"))?;
    Ok(())
}

fn delete_clsid_registry() -> Result<()> {
    let clsid_subkey = format!("CLSID\\{}", format_guid_braced(&CLSID_MEI_TEXT_SERVICE));
    let clsid_wide = to_wide_nul(&clsid_subkey);
    let status = unsafe { RegDeleteTreeW(HKEY_CLASSES_ROOT, PCWSTR(clsid_wide.as_ptr())) };
    if status == ERROR_SUCCESS
        || status == ERROR_FILE_NOT_FOUND
        || status == ERROR_PATH_NOT_FOUND
    {
        Ok(())
    } else {
        status.ok()
    }
}

pub fn register_server() -> Result<()> {
    let _com = ComInitGuard::init()?;
    let dll_path = dll_module_path_wide_no_nul()?;

    create_clsid_registry(&dll_path)?;

    let res: Result<()> = (|| {
        let profile_mgr: ITfInputProcessorProfileMgr = unsafe {
            CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER)
        }?;
        let desc_utf16: Vec<u16> = PROFILE_DESCRIPTION.encode_utf16().collect();
        // `ITfInputProcessorProfileMgr::RegisterProfile`'s `dwFlags` accepts `TF_RP_*`
        // (0 for standard visible profile); passing `TF_IPP_CAPS_*` causes `E_INVALIDARG`.
        // Immersive, systray, UIElement, and display-attribute capabilities are registered
        // below via `ITfCategoryMgr::RegisterCategory`.
        // Unregister any prior profile first so Windows 11 refreshes the cached profile icon.
        let _ = unsafe {
            profile_mgr.UnregisterProfile(
                &CLSID_MEI_TEXT_SERVICE,
                LANGID_ZH_CN,
                &GUID_MEI_PROFILE_ZH_CN,
                0,
            )
        };
        unsafe {
            profile_mgr.RegisterProfile(
                &CLSID_MEI_TEXT_SERVICE,
                LANGID_ZH_CN,
                &GUID_MEI_PROFILE_ZH_CN,
                &desc_utf16,
                &dll_path,
                0,
                HKL::default(),
                0,
                true,
                0,
            )
        }?;

        let cat_mgr: ITfCategoryMgr =
            unsafe { CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER) }?;
        for cat in &TIP_CATEGORIES {
            unsafe {
                cat_mgr.RegisterCategory(&CLSID_MEI_TEXT_SERVICE, cat, &CLSID_MEI_TEXT_SERVICE)
            }?;
        }
        Ok(())
    })();

    if res.is_err() {
        let _ = unregister_server();
    }
    res
}

pub fn unregister_server() -> Result<()> {
    let _com = ComInitGuard::init()?;

    if let Ok(cat_mgr) =
        unsafe { CoCreateInstance::<_, ITfCategoryMgr>(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER) }
    {
        for cat in TIP_CATEGORIES.iter().rev() {
            let _ = unsafe {
                cat_mgr.UnregisterCategory(&CLSID_MEI_TEXT_SERVICE, cat, &CLSID_MEI_TEXT_SERVICE)
            };
        }
    }

    if let Ok(profile_mgr) = unsafe {
        CoCreateInstance::<_, ITfInputProcessorProfileMgr>(
            &CLSID_TF_InputProcessorProfiles,
            None,
            CLSCTX_INPROC_SERVER,
        )
    } {
        let _ = unsafe {
            profile_mgr.UnregisterProfile(
                &CLSID_MEI_TEXT_SERVICE,
                LANGID_ZH_CN,
                &GUID_MEI_PROFILE_ZH_CN,
                0,
            )
        };
    }

    delete_clsid_registry()
}
