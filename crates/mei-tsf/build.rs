//! Embeds `assets/mei.ico` as Win32 icon resource #1 (index 0) into `mei_tsf.dll`
//! by emitting a standard COFF/Win32 `.res` file in pure Rust (zero external crates
//! and zero dependency on `rc.exe` being on `PATH`).

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=assets/mei.ico");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let ico_path = manifest_dir.join("assets").join("mei.ico");
    let ico = fs::read(&ico_path).expect("failed to read assets/mei.ico");

    let res = build_icon_res(&ico).expect("invalid assets/mei.ico");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let res_path = out_dir.join("mei_tsf_icon.res");
    fs::write(&res_path, res).expect("failed to write mei_tsf_icon.res");

    // Link the `.res` resource directly into `mei_tsf.dll` (`cdylib`).
    println!("cargo:rustc-link-arg-cdylib={}", res_path.display());
}

fn push_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn pad4(buf: &mut Vec<u8>) {
    while !buf.len().is_multiple_of(4) {
        buf.push(0);
    }
}

/// Appends one standard Win32 `.res` entry with numeric type & numeric ID.
fn push_res_entry(out: &mut Vec<u8>, res_type: u16, res_id: u16, data: &[u8]) {
    const HEADER_SIZE: u32 = 32; // fixed header when both type and name are numeric ordinals
    push_u32(out, data.len() as u32); // DataSize
    push_u32(out, HEADER_SIZE); // HeaderSize
    push_u16(out, 0xFFFF); // numeric TYPE marker
    push_u16(out, res_type);
    push_u16(out, 0xFFFF); // numeric NAME marker
    push_u16(out, res_id);
    push_u32(out, 0); // DataVersion
    push_u16(out, 0x1030); // MemoryFlags (MOVEABLE | PURE | DISCARDABLE)
    push_u16(out, 0x0409); // LanguageId (en-US neutral)
    push_u32(out, 0); // Version
    push_u32(out, 0); // Characteristics
    out.extend_from_slice(data);
    pad4(out);
}

fn build_icon_res(ico: &[u8]) -> Result<Vec<u8>, &'static str> {
    if ico.len() < 6 {
        return Err("ico too short");
    }
    let reserved = u16::from_le_bytes([ico[0], ico[1]]);
    let ico_type = u16::from_le_bytes([ico[2], ico[3]]);
    let count = u16::from_le_bytes([ico[4], ico[5]]) as usize;
    if reserved != 0 || ico_type != 1 || count == 0 || ico.len() < 6 + count * 16 {
        return Err("invalid ico header");
    }

    let mut out = Vec::with_capacity(ico.len() + 256);
    // Standard 32-byte Win32 `.res` null sentinel header.
    push_u32(&mut out, 0); // DataSize
    push_u32(&mut out, 32); // HeaderSize
    push_u16(&mut out, 0xFFFF);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0xFFFF);
    push_u16(&mut out, 0);
    push_u32(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);

    // Build RT_GROUP_ICON payload (`NEWHEADER` + `RESDIR` entries) while emitting each RT_ICON.
    const RT_ICON: u16 = 3;
    const RT_GROUP_ICON: u16 = 14;

    let mut group = Vec::with_capacity(6 + count * 14);
    push_u16(&mut group, 0); // reserved
    push_u16(&mut group, 1); // type = icon
    push_u16(&mut group, count as u16);

    for i in 0..count {
        let e = &ico[6 + i * 16..6 + (i + 1) * 16];
        let bytes_in_res = u32::from_le_bytes([e[8], e[9], e[10], e[11]]) as usize;
        let img_offset = u32::from_le_bytes([e[12], e[13], e[14], e[15]]) as usize;
        if img_offset.checked_add(bytes_in_res).is_none_or(|end| end > ico.len()) {
            return Err("ico entry out of bounds");
        }
        let icon_id = (i + 1) as u16;
        push_res_entry(&mut out, RT_ICON, icon_id, &ico[img_offset..img_offset + bytes_in_res]);

        // Copy first 12 bytes of ICONDIRENTRY (width, height, colors, reserved, planes, bpp, size)
        // followed by the 2-byte resource ordinal ID.
        group.extend_from_slice(&e[..12]);
        push_u16(&mut group, icon_id);
    }

    push_res_entry(&mut out, RT_GROUP_ICON, 1, &group);
    Ok(out)
}
