//! TSF display attribute definitions (`ITfDisplayAttributeInfo` & enumerator).
//!
//! Renders unconverted input segments with a dotted underline (`TF_LS_DOT`) and
//! locked / converted prefix segments with a solid underline (`TF_LS_SOLID`).

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows::Win32::Foundation::{E_INVALIDARG, FALSE, S_FALSE};
use windows::Win32::UI::TextServices::{
    IEnumTfDisplayAttributeInfo, IEnumTfDisplayAttributeInfo_Impl, ITfDisplayAttributeInfo,
    ITfDisplayAttributeInfo_Impl, TF_ATTR_CONVERTED, TF_ATTR_INPUT, TF_CT_NONE, TF_DA_COLOR,
    TF_DISPLAYATTRIBUTE, TF_LS_DOT, TF_LS_SOLID,
};
use windows_core::{BSTR, Error, GUID, Result, implement};

use crate::guids::{GUID_MEI_DISPLAY_ATTR_INPUT, GUID_MEI_DISPLAY_ATTR_LOCKED};
use crate::{catch_unwind_res, dll_add_ref, dll_release, lock_or_recover};

const ATTR_COUNT: usize = 2;

fn none_color() -> TF_DA_COLOR {
    TF_DA_COLOR {
        r#type: TF_CT_NONE,
        Anonymous: Default::default(),
    }
}

fn input_default_attr() -> TF_DISPLAYATTRIBUTE {
    TF_DISPLAYATTRIBUTE {
        crText: none_color(),
        crBk: none_color(),
        lsStyle: TF_LS_DOT,
        fBoldLine: FALSE,
        crLine: none_color(),
        bAttr: TF_ATTR_INPUT,
    }
}

fn locked_default_attr() -> TF_DISPLAYATTRIBUTE {
    TF_DISPLAYATTRIBUTE {
        crText: none_color(),
        crBk: none_color(),
        lsStyle: TF_LS_SOLID,
        fBoldLine: FALSE,
        crLine: none_color(),
        bAttr: TF_ATTR_CONVERTED,
    }
}

#[implement(ITfDisplayAttributeInfo)]
pub struct MeiDisplayAttributeInfo {
    guid: GUID,
    description: &'static str,
    default_attr: TF_DISPLAYATTRIBUTE,
    current_attr: Mutex<TF_DISPLAYATTRIBUTE>,
}

impl MeiDisplayAttributeInfo {
    pub fn new_input() -> ITfDisplayAttributeInfo {
        Self::new(
            GUID_MEI_DISPLAY_ATTR_INPUT,
            "Mei Input",
            input_default_attr(),
        )
        .into()
    }

    pub fn new_locked() -> ITfDisplayAttributeInfo {
        Self::new(
            GUID_MEI_DISPLAY_ATTR_LOCKED,
            "Mei Locked",
            locked_default_attr(),
        )
        .into()
    }

    fn new(guid: GUID, description: &'static str, default_attr: TF_DISPLAYATTRIBUTE) -> Self {
        dll_add_ref();
        Self {
            guid,
            description,
            default_attr,
            current_attr: Mutex::new(default_attr),
        }
    }
}

impl Drop for MeiDisplayAttributeInfo {
    fn drop(&mut self) {
        dll_release();
    }
}

impl ITfDisplayAttributeInfo_Impl for MeiDisplayAttributeInfo_Impl {
    fn GetGUID(&self) -> Result<GUID> {
        catch_unwind_res(|| Ok(self.guid))
    }

    fn GetDescription(&self) -> Result<BSTR> {
        catch_unwind_res(|| Ok(BSTR::from(self.description)))
    }

    fn GetAttributeInfo(&self, pda: *mut TF_DISPLAYATTRIBUTE) -> Result<()> {
        catch_unwind_res(|| {
            if pda.is_null() {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            let attr = *lock_or_recover(&self.current_attr);
            unsafe { pda.write(attr) };
            Ok(())
        })
    }

    fn SetAttributeInfo(&self, pda: *const TF_DISPLAYATTRIBUTE) -> Result<()> {
        catch_unwind_res(|| {
            if pda.is_null() {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            let attr = unsafe { *pda };
            *lock_or_recover(&self.current_attr) = attr;
            Ok(())
        })
    }

    fn Reset(&self) -> Result<()> {
        catch_unwind_res(|| {
            *lock_or_recover(&self.current_attr) = self.default_attr;
            Ok(())
        })
    }
}

#[implement(IEnumTfDisplayAttributeInfo)]
pub struct MeiEnumDisplayAttributeInfo {
    index: AtomicUsize,
}

impl MeiEnumDisplayAttributeInfo {
    pub fn new() -> Self {
        Self::with_index(0)
    }

    fn with_index(index: usize) -> Self {
        dll_add_ref();
        Self {
            index: AtomicUsize::new(index.min(ATTR_COUNT)),
        }
    }
}

impl Drop for MeiEnumDisplayAttributeInfo {
    fn drop(&mut self) {
        dll_release();
    }
}

impl IEnumTfDisplayAttributeInfo_Impl for MeiEnumDisplayAttributeInfo_Impl {
    fn Clone(&self) -> Result<IEnumTfDisplayAttributeInfo> {
        catch_unwind_res(|| {
            Ok(MeiEnumDisplayAttributeInfo::with_index(self.index.load(Ordering::Acquire)).into())
        })
    }

    fn Next(
        &self,
        ulcount: u32,
        rginfo: *mut Option<ITfDisplayAttributeInfo>,
        pcfetched: *mut u32,
    ) -> Result<()> {
        catch_unwind_res(|| {
            if ulcount == 0 {
                if !pcfetched.is_null() {
                    unsafe { pcfetched.write(0) };
                }
                return Ok(());
            }
            if rginfo.is_null() || (ulcount > 1 && pcfetched.is_null()) {
                return Err(Error::from_hresult(E_INVALIDARG));
            }

            let mut fetched = 0usize;
            while fetched < ulcount as usize {
                let idx = self.index.load(Ordering::Acquire);
                if idx >= ATTR_COUNT {
                    break;
                }
                if self
                    .index
                    .compare_exchange(idx, idx + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    continue;
                }
                let info = match idx {
                    0 => MeiDisplayAttributeInfo::new_input(),
                    _ => MeiDisplayAttributeInfo::new_locked(),
                };
                unsafe { rginfo.add(fetched).write(Some(info)) };
                fetched += 1;
            }

            if !pcfetched.is_null() {
                unsafe { pcfetched.write(fetched as u32) };
            }

            if fetched == ulcount as usize {
                Ok(())
            } else {
                Err(Error::from_hresult(S_FALSE))
            }
        })
    }

    fn Reset(&self) -> Result<()> {
        catch_unwind_res(|| {
            self.index.store(0, Ordering::Release);
            Ok(())
        })
    }

    fn Skip(&self, ulcount: u32) -> Result<()> {
        catch_unwind_res(|| {
            let mut skipped = 0usize;
            let _ = self
                .index
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    let remaining = ATTR_COUNT.saturating_sub(cur);
                    skipped = (ulcount as usize).min(remaining);
                    Some(cur + skipped)
                });
            if skipped == ulcount as usize {
                Ok(())
            } else {
                Err(Error::from_hresult(S_FALSE))
            }
        })
    }
}
