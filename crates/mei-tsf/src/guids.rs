//! Permanent COM CLSID, TSF profile, and display attribute GUIDs for Mei IME.

use windows_core::GUID;

/// COM CLSID of `MeiTextService` (`{6B4E9C31-7F2A-4D85-9E1C-3A5B7D9F0101}`).
pub const CLSID_MEI_TEXT_SERVICE: GUID = GUID::from_u128(0x6b4e9c31_7f2a_4d85_9e1c_3a5b7d9f0101);

/// TSF language profile GUID for Simplified Chinese (`0x0804`).
pub const GUID_MEI_PROFILE_ZH_CN: GUID = GUID::from_u128(0x6b4e9c31_7f2a_4d85_9e1c_3a5b7d9f0102);

/// Display attribute GUID for active unconverted input segments (dotted underline).
pub const GUID_MEI_DISPLAY_ATTR_INPUT: GUID =
    GUID::from_u128(0x6b4e9c31_7f2a_4d85_9e1c_3a5b7d9f0103);

/// Display attribute GUID for locked / converted prefix segments (solid underline).
pub const GUID_MEI_DISPLAY_ATTR_LOCKED: GUID =
    GUID::from_u128(0x6b4e9c31_7f2a_4d85_9e1c_3a5b7d9f0104);

/// TSF UIElement GUID for Mei's UI-less candidate list (`ITfCandidateListUIElement`).
pub const GUID_MEI_UI_ELEMENT_CANDIDATE: GUID =
    GUID::from_u128(0x6b4e9c31_7f2a_4d85_9e1c_3a5b7d9f0105);

/// Formats a GUID in canonical braced uppercase registry form:
/// `{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}`.
pub fn format_guid_braced(g: &GUID) -> String {
    format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7],
    )
}
