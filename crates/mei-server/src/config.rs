//! Minimalist persistent configuration (`%APPDATA%\Mei\config.toml`) for `mei-server`.
//!
//! Uses a plain `key = value` format with zero external parser dependencies so it stays
//! human-editable and is atomically written when changed from the system tray menu.

use mei_core::decoder::LmBackend;
use mei_core::syllable::FuzzyFlags;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageKeys {
    CommaPeriod,
    MinusEqual,
    Both,
}

impl PageKeys {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CommaPeriod => "comma_period",
            Self::MinusEqual => "minus_equal",
            Self::Both => "both",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "comma_period" | "comma" | ",." => Some(Self::CommaPeriod),
            "minus_equal" | "minus" | "-=" => Some(Self::MinusEqual),
            "both" | "all" => Some(Self::Both),
            _ => None,
        }
    }

    #[inline]
    pub fn allows_comma_period(self) -> bool {
        matches!(self, Self::CommaPeriod | Self::Both)
    }

    #[inline]
    pub fn allows_minus_equal(self) -> bool {
        matches!(self, Self::MinusEqual | Self::Both)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    pub page_keys: PageKeys,
    pub page_size: usize,
    pub fuzzy: FuzzyFlags,
    pub lm_backend: LmBackend,
    pub neural_model: Option<PathBuf>,
    pub full_width_punct: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            page_keys: PageKeys::CommaPeriod,
            page_size: 7,
            fuzzy: FuzzyFlags::NONE,
            lm_backend: LmBackend::Ngram,
            neural_model: None,
            full_width_punct: true,
        }
    }
}

impl ServerConfig {
    pub fn load(path: &Path) -> Self {
        let Ok(content) = fs::read_to_string(path) else {
            return Self::default();
        };
        Self::parse_str(&content)
    }

    pub fn parse_str(content: &str) -> Self {
        let mut cfg = Self::default();
        for raw_line in content.lines() {
            let line = raw_line.trim().trim_start_matches('\u{feff}');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, val)) = line.split_once('=') else {
                continue;
            };
            let key = key.trim();
            let val = val.trim().trim_matches('"').trim_matches('\'');
            match key {
                "page_keys" => {
                    if let Some(pk) = PageKeys::parse(val) {
                        cfg.page_keys = pk;
                    }
                }
                "page_size" => {
                    if let Ok(n) = val.parse::<usize>() {
                        cfg.page_size = n.clamp(mei_ipc::MIN_CANDIDATES_PER_PAGE, mei_ipc::MAX_CANDIDATES_PER_PAGE);
                    }
                }
                "fuzzy" => match val.to_ascii_lowercase().as_str() {
                    "none" | "off" => cfg.fuzzy = FuzzyFlags::NONE,
                    "common" => cfg.fuzzy = FuzzyFlags::COMMON,
                    "all" => cfg.fuzzy = FuzzyFlags::ALL,
                    _ => {}
                },
                "lm_backend" | "lm" => {
                    if let Some(lm) = LmBackend::parse(val) {
                        cfg.lm_backend = lm;
                    }
                }
                "neural_model" => {
                    if !val.is_empty() {
                        cfg.neural_model = Some(PathBuf::from(val));
                    }
                }
                "full_width_punct" => {
                    if let Ok(b) = val.parse::<bool>() {
                        cfg.full_width_punct = b;
                    }
                }
                _ => {}
            }
        }
        cfg
    }

    pub fn to_toml_string(&self) -> String {
        let fuzzy = if self.fuzzy == FuzzyFlags::ALL {
            "all"
        } else if self.fuzzy == FuzzyFlags::COMMON {
            "common"
        } else {
            "none"
        };
        let neural_model_line = match &self.neural_model {
            Some(p) => format!("neural_model = \"{}\"\n", p.to_string_lossy()),
            None => "# neural_model = \"\"\n".to_string(),
        };
        format!(
            "# MEI 配置（可在任务栏「中/英」图标右键菜单中修改，或手动编辑后重启 mei-server）\n\
             # 翻页快捷键: comma_period (,/.), minus_equal (-/=), both (同时启用)\n\
             page_keys = {}\n\
             # 每页候选数量 (5..=9)\n\
             page_size = {}\n\
             # 模糊音: none / common / all\n\
             fuzzy = {}\n\
             # 语言模型: ngram (默认 3-gram 统计模型) / neural (Mei-15M 神经语言模型)\n\
             lm_backend = {}\n\
             # 可选自定义 GGUF 神经模型路径（默认自动加载 data/compiled/zh_neural.gguf）\n\
             {}\
             # 中文全角标点: true / false\n\
             full_width_punct = {}\n",
            self.page_keys.as_str(),
            self.page_size.clamp(mei_ipc::MIN_CANDIDATES_PER_PAGE, mei_ipc::MAX_CANDIDATES_PER_PAGE),
            fuzzy,
            self.lm_backend.as_str(),
            neural_model_line,
            self.full_width_punct,
        )
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            "{}.{}.{seq}.tmp",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("config.toml"),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        let payload = self.to_toml_string();
        let write_res = (|| -> io::Result<()> {
            let mut f = File::create(&tmp_path)?;
            f.write_all(payload.as_bytes())?;
            f.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_defaults() {
        let def = ServerConfig::default();
        assert_eq!(def.page_keys, PageKeys::CommaPeriod);
        assert_eq!(def.page_size, 7);
        assert_eq!(def.fuzzy, FuzzyFlags::NONE);
        assert_eq!(def.lm_backend, LmBackend::Ngram);
        assert_eq!(def.neural_model, None);
        assert!(def.full_width_punct);

        let custom = ServerConfig {
            page_keys: PageKeys::Both,
            page_size: 9,
            fuzzy: FuzzyFlags::COMMON,
            lm_backend: LmBackend::Neural,
            neural_model: Some(PathBuf::from("C:/ProgramData/Mei/compiled/zh_neural.gguf")),
            full_width_punct: false,
        };
        let parsed = ServerConfig::parse_str(&custom.to_toml_string());
        assert_eq!(parsed, custom);

        let dir = std::env::temp_dir().join(format!("mei_cfg_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let p = dir.join("config.toml");
        custom.save(&p).unwrap();
        assert_eq!(ServerConfig::load(&p), custom);
        let _ = fs::remove_dir_all(&dir);
    }
}
