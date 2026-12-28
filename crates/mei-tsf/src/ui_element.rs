//! TSF UI-less candidate list element (`ITfUIElement` + `ITfCandidateListUIElement`).
//!
//! DirectX fullscreen games (e.g. League of Legends) register an `ITfUIElementSink`
//! and set `*pbShow = FALSE` in `BeginUIElement` so they can query candidate strings
//! via this interface and render them natively inside their own graphics pipeline
//! without an external desktop popup window breaking exclusive fullscreen.

use std::rc::Rc;
use std::sync::Mutex;

use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::Win32::UI::TextServices::{
    ITfCandidateListUIElement, ITfCandidateListUIElement_Impl, ITfDocumentMgr, ITfUIElement_Impl,
    TF_CLUIE_COUNT, TF_CLUIE_CURRENTPAGE, TF_CLUIE_DOCUMENTMGR, TF_CLUIE_PAGEINDEX,
    TF_CLUIE_SELECTION, TF_CLUIE_STRING,
};
use windows_core::{BOOL, BSTR, Error, GUID, Result, implement};

use crate::guids::GUID_MEI_UI_ELEMENT_CANDIDATE;
use crate::{catch_unwind_res, dll_add_ref, dll_release, lock_or_recover};

const ALL_CLUIE_FLAGS: u32 = TF_CLUIE_DOCUMENTMGR
    | TF_CLUIE_COUNT
    | TF_CLUIE_SELECTION
    | TF_CLUIE_STRING
    | TF_CLUIE_PAGEINDEX
    | TF_CLUIE_CURRENTPAGE;

/// Active candidate page snapshot shared between `MeiTextService` and `MeiCandidateListUIElement`
/// on the same STA thread. Kept in its own mutex (independent of `ServiceState`) so host
/// `ITfUIElementSink` callbacks can read it re-entrantly without ever deadlocking.
#[derive(Default)]
pub struct CandidateSnapshot {
    pub doc_mgr: Option<ITfDocumentMgr>,
    pub items: Vec<String>,
    pub selection: u32,
    pub shown: bool,
}

#[implement(ITfCandidateListUIElement)]
pub struct MeiCandidateListUIElement {
    snapshot: Rc<Mutex<CandidateSnapshot>>,
}

impl MeiCandidateListUIElement {
    pub fn new(snapshot: Rc<Mutex<CandidateSnapshot>>) -> Self {
        dll_add_ref();
        Self { snapshot }
    }
}

impl Drop for MeiCandidateListUIElement {
    fn drop(&mut self) {
        dll_release();
    }
}

impl ITfUIElement_Impl for MeiCandidateListUIElement_Impl {
    fn GetDescription(&self) -> Result<BSTR> {
        catch_unwind_res(|| Ok(BSTR::from("MEI Candidate List")))
    }

    fn GetGUID(&self) -> Result<GUID> {
        catch_unwind_res(|| Ok(GUID_MEI_UI_ELEMENT_CANDIDATE))
    }

    fn Show(&self, bshow: BOOL) -> Result<()> {
        catch_unwind_res(|| {
            lock_or_recover(&self.snapshot).shown = bshow.as_bool();
            Ok(())
        })
    }

    fn IsShown(&self) -> Result<BOOL> {
        catch_unwind_res(|| Ok(BOOL::from(lock_or_recover(&self.snapshot).shown)))
    }
}

impl ITfCandidateListUIElement_Impl for MeiCandidateListUIElement_Impl {
    fn GetUpdatedFlags(&self) -> Result<u32> {
        catch_unwind_res(|| Ok(ALL_CLUIE_FLAGS))
    }

    fn GetDocumentMgr(&self) -> Result<ITfDocumentMgr> {
        catch_unwind_res(|| {
            lock_or_recover(&self.snapshot)
                .doc_mgr
                .clone()
                .ok_or_else(|| Error::from_hresult(E_FAIL))
        })
    }

    fn GetCount(&self) -> Result<u32> {
        catch_unwind_res(|| Ok(lock_or_recover(&self.snapshot).items.len() as u32))
    }

    fn GetSelection(&self) -> Result<u32> {
        catch_unwind_res(|| {
            let snap = lock_or_recover(&self.snapshot);
            if snap.items.is_empty() {
                Ok(0)
            } else {
                Ok(snap.selection.min(snap.items.len() as u32 - 1))
            }
        })
    }

    fn GetString(&self, uindex: u32) -> Result<BSTR> {
        catch_unwind_res(|| {
            let snap = lock_or_recover(&self.snapshot);
            let s = snap
                .items
                .get(uindex as usize)
                .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
            Ok(BSTR::from(s.as_str()))
        })
    }

    fn GetPageIndex(&self, pindex: *mut u32, usize: u32, pupagecnt: *mut u32) -> Result<()> {
        catch_unwind_res(|| {
            if pupagecnt.is_null() {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            let has_items = !lock_or_recover(&self.snapshot).items.is_empty();
            let page_cnt = u32::from(has_items);
            unsafe { pupagecnt.write(page_cnt) };
            if !pindex.is_null() && page_cnt > 0 {
                if usize < page_cnt {
                    return Err(Error::from_hresult(E_INVALIDARG));
                }
                unsafe { pindex.write(0) };
            }
            Ok(())
        })
    }

    fn SetPageIndex(&self, _pindex: *const u32, _upagecnt: u32) -> Result<()> {
        Ok(())
    }

    fn GetCurrentPage(&self) -> Result<u32> {
        Ok(0)
    }
}
