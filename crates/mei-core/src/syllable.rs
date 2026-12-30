//! Standard Mandarin full-pinyin syllable table (~414 canonical syllables)
//! sorted in strict ASCII lexicographical order.
//!
//! Because `SyllableId` values are assigned in ASCII lexicographical order,
//! every valid pinyin prefix (e.g. `"z"`, `"zh"`, `"zhon"`) corresponds to a
//! single contiguous inclusive range `SyllableRange { lo, hi }`.

/// 1-based canonical full-pinyin syllable ID (`1..=SYLLABLE_COUNT`).
/// `0` is reserved as invalid / trie root sentinel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct SyllableId(pub u16);

impl SyllableId {
    pub const ROOT: Self = Self(0);

    #[inline]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        debug_assert!(self.0 >= 1 && (self.0 as usize) <= SYLLABLES.len());
        SYLLABLES[(self.0 - 1) as usize]
    }

    #[inline]
    pub fn first_byte(self) -> u8 {
        self.as_str().as_bytes()[0]
    }
}

/// Inclusive range of lexicographically adjacent `SyllableId`s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SyllableRange {
    pub lo: SyllableId,
    pub hi: SyllableId,
}

impl SyllableRange {
    #[inline]
    pub const fn single(id: SyllableId) -> Self {
        Self { lo: id, hi: id }
    }

    #[inline]
    pub const fn is_single(self) -> bool {
        self.lo.0 == self.hi.0
    }

    #[inline]
    pub const fn len(self) -> usize {
        if self.lo.0 > self.hi.0 {
            0
        } else {
            (self.hi.0 - self.lo.0) as usize + 1
        }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.lo.0 > self.hi.0
    }
}

/// Bitflags controlling fuzzy pinyin equivalence rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FuzzyFlags(pub u32);

impl FuzzyFlags {
    pub const NONE: Self = Self(0);
    pub const Z_ZH: Self = Self(1 << 0);
    pub const C_CH: Self = Self(1 << 1);
    pub const S_SH: Self = Self(1 << 2);
    pub const L_N: Self = Self(1 << 3);
    pub const F_H: Self = Self(1 << 4);
    pub const R_L: Self = Self(1 << 5);
    pub const AN_ANG: Self = Self(1 << 6);
    pub const EN_ENG: Self = Self(1 << 7);
    pub const IN_ING: Self = Self(1 << 8);
    pub const IAN_IANG: Self = Self(1 << 9);
    pub const UAN_UANG: Self = Self(1 << 10);

    /// Most commonly requested fuzzy pairs in Mandarin typing.
    pub const COMMON: Self = Self(
        Self::Z_ZH.0
            | Self::C_CH.0
            | Self::S_SH.0
            | Self::AN_ANG.0
            | Self::EN_ENG.0
            | Self::IN_ING.0
            | Self::IAN_IANG.0
            | Self::UAN_UANG.0,
    );

    pub const ALL: Self = Self((1 << 11) - 1);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn toggle(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Canonical 414 Mandarin full-pinyin syllables in strict ASCII lexicographical order.
/// Uses `lv`, `lve`, `nv`, `nve` (matching rime-ice), with `lue`/`nue` accepted as aliases.
pub const SYLLABLE_COUNT: usize = 414;

pub const SYLLABLES: [&str; SYLLABLE_COUNT] = [
    "a", "ai", "an", "ang", "ao",
    "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biang", "biao", "bie", "bin", "bing", "bo", "bu",
    "ca", "cai", "can", "cang", "cao", "ce", "cei", "cen", "ceng",
    "cha", "chai", "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo",
    "ci", "cong", "cou", "cu", "cuan", "cui", "cun", "cuo",
    "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan", "dui", "dun", "duo",
    "e", "ei", "en", "eng", "er",
    "fa", "fan", "fang", "fei", "fen", "feng", "fiao", "fo", "fou", "fu",
    "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
    "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
    "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun",
    "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
    "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu", "lo", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve",
    "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu",
    "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nuo", "nv", "nve",
    "o", "ou",
    "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu",
    "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun",
    "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo",
    "sa", "sai", "san", "sang", "sao", "se", "sen", "seng",
    "sha", "shai", "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo",
    "si", "song", "sou", "su", "suan", "sui", "sun", "suo",
    "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo",
    "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
    "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
    "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
    "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng",
    "zha", "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo",
    "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
];

/// Normalizes common full-pinyin spelling variants (e.g. `lue` -> `lve`, `nue` -> `nve`,
/// `jv`/`qv`/`xv`/`yv` -> `ju`/`qu`/`xu`/`yu`).
#[inline]
pub fn normalize_alias(s: &str) -> &str {
    match s {
        "lue" => "lve",
        "nue" => "nve",
        "jv" => "ju",
        "jva" => "jua",
        "jve" => "jue",
        "jvan" => "juan",
        "jvn" => "jun",
        "qv" => "qu",
        "qva" => "qua",
        "qve" => "que",
        "qvan" => "quan",
        "qvn" => "qun",
        "xv" => "xu",
        "xva" => "xua",
        "xve" => "xue",
        "xvan" => "xuan",
        "xvn" => "xun",
        "yv" => "yu",
        "yva" => "yua",
        "yve" => "yue",
        "yvan" => "yuan",
        "yvn" => "yun",
        other => other,
    }
}

/// Compile-time first-byte bucket offsets into `SYLLABLES` (`[a..=z]`),
/// narrowing `lookup_exact` / `lookup_prefix_range` from 414 items to `<= 34` items in O(1).
const FIRST_BYTE_BUCKETS: [u16; 27] = {
    let mut buckets = [0u16; 27];
    let mut i = 0usize;
    let mut b = 0usize;
    while b < 26 {
        let target = b'a' + b as u8;
        while i < SYLLABLE_COUNT && SYLLABLES[i].as_bytes()[0] < target {
            i += 1;
        }
        buckets[b] = i as u16;
        b += 1;
    }
    buckets[26] = SYLLABLE_COUNT as u16;
    buckets
};

/// Exact lookup of a lowercase full-pinyin syllable (including common `u`/`v` aliases).
#[inline]
pub fn lookup_exact(s: &str) -> Option<SyllableId> {
    let norm = normalize_alias(s);
    let b0 = *norm.as_bytes().first()?;
    if !b0.is_ascii_lowercase() {
        return None;
    }
    let idx = (b0 - b'a') as usize;
    let lo = FIRST_BYTE_BUCKETS[idx] as usize;
    let hi = FIRST_BYTE_BUCKETS[idx + 1] as usize;
    if lo == hi {
        return None;
    }
    SYLLABLES[lo..hi]
        .binary_search(&norm)
        .ok()
        .map(|rel| SyllableId((lo + rel + 1) as u16))
}

/// Finds the contiguous `SyllableRange` of all canonical syllables starting with `prefix`.
#[inline]
pub fn lookup_prefix_range(prefix: &str) -> Option<SyllableRange> {
    let norm = normalize_alias(prefix);
    let b0 = *norm.as_bytes().first()?;
    if !b0.is_ascii_lowercase() {
        return None;
    }
    let idx = (b0 - b'a') as usize;
    let b_lo = FIRST_BYTE_BUCKETS[idx] as usize;
    let b_hi = FIRST_BYTE_BUCKETS[idx + 1] as usize;
    if b_lo == b_hi {
        return None;
    }
    if norm.len() == 1 {
        return Some(SyllableRange {
            lo: SyllableId((b_lo + 1) as u16),
            hi: SyllableId(b_hi as u16),
        });
    }
    let bucket = &SYLLABLES[b_lo..b_hi];
    let rel_lo = bucket.partition_point(|&syl| syl < norm);
    if rel_lo >= bucket.len() || !bucket[rel_lo].starts_with(norm) {
        return None;
    }
    let mut rel_hi = rel_lo;
    while rel_hi + 1 < bucket.len() && bucket[rel_hi + 1].starts_with(norm) {
        rel_hi += 1;
    }
    Some(SyllableRange {
        lo: SyllableId((b_lo + rel_lo + 1) as u16),
        hi: SyllableId((b_lo + rel_hi + 1) as u16),
    })
}

/// Parses a space-separated pinyin string (e.g. `"zhong guo"`) into `SyllableId`s.
pub fn parse_pinyin_sequence(s: &str) -> Option<Vec<SyllableId>> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        let lower;
        let tok_lc = if tok.bytes().any(|b| b.is_ascii_uppercase()) {
            lower = tok.to_ascii_lowercase();
            lower.as_str()
        } else {
            tok
        };
        out.push(lookup_exact(tok_lc)?);
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Packs 1..=8 ASCII lowercase initial bytes into a single `u64` key.
/// Bytes are placed from MSB to LSB so distinct lengths never collide and
/// numeric order matches ASCII lexicographical order.
#[inline]
pub fn pack_initial_bytes(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() || bytes.len() > 8 {
        return None;
    }
    let mut key = 0u64;
    for (i, &b) in bytes.iter().enumerate() {
        if !b.is_ascii_lowercase() {
            return None;
        }
        key |= (b as u64) << (56 - i * 8);
    }
    Some(key)
}

#[inline]
pub fn pack_syllable_initials(syllables: &[SyllableId]) -> Option<u64> {
    if syllables.is_empty() || syllables.len() > 8 {
        return None;
    }
    let mut key = 0u64;
    for (i, &syl) in syllables.iter().enumerate() {
        key |= (syl.first_byte() as u64) << (56 - i * 8);
    }
    Some(key)
}

/// Splits a canonical syllable into `(initial, final_)`.
fn split_initial_final(s: &str) -> (&str, &str) {
    for init in ["zh", "ch", "sh"] {
        if let Some(rest) = s.strip_prefix(init) {
            return (init, rest);
        }
    }
    let b = s.as_bytes()[0];
    if matches!(b, b'a' | b'e' | b'o') {
        ("", s)
    } else {
        (&s[..1], &s[1..])
    }
}

/// Populates `out` with all valid syllables reachable from the typed span `typed` (a valid
/// syllable or not, e.g. `ten -> teng`, `teng -> ten`) by the enabled fuzzy rules, excluding
/// `typed` itself. Returns the number of entries written.
pub fn fuzzy_equivalents(typed: &str, flags: FuzzyFlags, out: &mut [SyllableId; 8]) -> usize {
    if flags.is_empty() || typed.is_empty() {
        return 0;
    }
    let self_id = lookup_exact(typed);
    let (init, fin) = split_initial_final(typed);

    let mut alt_inits = [""; 3];
    let mut n_inits = 1usize;
    alt_inits[0] = init;

    let mut push_init = |s: &'static str| {
        if !alt_inits[..n_inits].contains(&s) && n_inits < alt_inits.len() {
            alt_inits[n_inits] = s;
            n_inits += 1;
        }
    };

    if flags.contains(FuzzyFlags::Z_ZH) {
        if init == "z" { push_init("zh"); } else if init == "zh" { push_init("z"); }
    }
    if flags.contains(FuzzyFlags::C_CH) {
        if init == "c" { push_init("ch"); } else if init == "ch" { push_init("c"); }
    }
    if flags.contains(FuzzyFlags::S_SH) {
        if init == "s" { push_init("sh"); } else if init == "sh" { push_init("s"); }
    }
    if flags.contains(FuzzyFlags::L_N) {
        if init == "l" { push_init("n"); } else if init == "n" { push_init("l"); }
    }
    if flags.contains(FuzzyFlags::F_H) {
        if init == "f" { push_init("h"); } else if init == "h" { push_init("f"); }
    }
    if flags.contains(FuzzyFlags::R_L) {
        if init == "r" { push_init("l"); } else if init == "l" { push_init("r"); }
    }

    let mut alt_fins = [""; 2];
    let mut n_fins = 1usize;
    alt_fins[0] = fin;

    let mut push_fin = |s: &'static str| {
        if !alt_fins[..n_fins].contains(&s) && n_fins < alt_fins.len() {
            alt_fins[n_fins] = s;
            n_fins += 1;
        }
    };

    if flags.contains(FuzzyFlags::AN_ANG) {
        if fin == "an" { push_fin("ang"); } else if fin == "ang" { push_fin("an"); }
    }
    if flags.contains(FuzzyFlags::EN_ENG) {
        if fin == "en" { push_fin("eng"); } else if fin == "eng" { push_fin("en"); }
    }
    if flags.contains(FuzzyFlags::IN_ING) {
        if fin == "in" { push_fin("ing"); } else if fin == "ing" { push_fin("in"); }
    }
    if flags.contains(FuzzyFlags::IAN_IANG) {
        if fin == "ian" { push_fin("iang"); } else if fin == "iang" { push_fin("ian"); }
    }
    if flags.contains(FuzzyFlags::UAN_UANG) {
        if fin == "uan" { push_fin("uang"); } else if fin == "uang" { push_fin("uan"); }
    }

    let mut count = 0usize;
    let mut buf = [0u8; 8];
    for &i in &alt_inits[..n_inits] {
        for &f in &alt_fins[..n_fins] {
            if i == init && f == fin {
                continue;
            }
            let len = i.len() + f.len();
            if len > buf.len() {
                continue;
            }
            buf[..i.len()].copy_from_slice(i.as_bytes());
            buf[i.len()..len].copy_from_slice(f.as_bytes());
            if let Ok(cand) = std::str::from_utf8(&buf[..len])
                && let Some(cand_id) = lookup_exact(cand)
                && Some(cand_id) != self_id
                && !out[..count].contains(&cand_id)
                && count < out.len()
            {
                out[count] = cand_id;
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syllables_are_strictly_sorted_and_unique() {
        for pair in SYLLABLES.windows(2) {
            assert!(
                pair[0] < pair[1],
                "syllables not strictly sorted: {} >= {}",
                pair[0],
                pair[1]
            );
        }
        for (idx, &syl) in SYLLABLES.iter().enumerate() {
            let id = lookup_exact(syl).expect("syllable must resolve");
            assert_eq!(id.0 as usize, idx + 1);
            assert_eq!(id.as_str(), syl);
        }
    }

    #[test]
    fn aliases_and_prefix_ranges_work() {
        assert_eq!(lookup_exact("lue"), lookup_exact("lve"));
        assert_eq!(lookup_exact("nue"), lookup_exact("nve"));

        let z_range = lookup_prefix_range("z").unwrap();
        assert_eq!(z_range.lo.as_str(), "za");
        assert_eq!(z_range.hi.as_str(), "zuo");

        let zh_range = lookup_prefix_range("zh").unwrap();
        assert_eq!(zh_range.lo.as_str(), "zha");
        assert_eq!(zh_range.hi.as_str(), "zhuo");
        assert!(z_range.lo <= zh_range.lo && zh_range.hi <= z_range.hi);

        let zho_range = lookup_prefix_range("zho").unwrap();
        assert_eq!(zho_range.lo.as_str(), "zhong");
        assert_eq!(zho_range.hi.as_str(), "zhou");

        for (alias, expected) in [
            ("jva", "juan"),
            ("qva", "quan"),
            ("xva", "xuan"),
            ("yva", "yuan"),
        ] {
            let r = lookup_prefix_range(alias).expect("alias prefix must resolve");
            assert_eq!(r.lo.as_str(), expected);
            assert_eq!(r.hi.as_str(), expected);
            assert!(lookup_exact(alias).is_none());
        }
    }

    #[test]
    fn fuzzy_equivalents_handles_combined_rules() {
        let mut out = [SyllableId::ROOT; 8];
        let n = fuzzy_equivalents("zang", FuzzyFlags::Z_ZH.union(FuzzyFlags::AN_ANG), &mut out);
        let strs: Vec<&str> = out[..n].iter().map(|id| id.as_str()).collect();
        assert!(strs.contains(&"zhang"));
        assert!(strs.contains(&"zan"));
        assert!(strs.contains(&"zhan"));
        assert_eq!(n, 3);

        // Typed spans that are not valid syllables map too (`ten -> teng`, `sua -> shua`).
        let n = fuzzy_equivalents("ten", FuzzyFlags::EN_ENG, &mut out);
        assert_eq!(out[..n].iter().map(|id| id.as_str()).collect::<Vec<_>>(), vec!["teng"]);
        let n = fuzzy_equivalents("sua", FuzzyFlags::S_SH, &mut out);
        assert_eq!(out[..n].iter().map(|id| id.as_str()).collect::<Vec<_>>(), vec!["shua"]);
    }

    #[test]
    fn initial_packing_is_bijective_and_ordered() {
        let k1 = pack_initial_bytes(b"zg").unwrap();
        let k2 = pack_initial_bytes(b"zga").unwrap();
        let k3 = pack_initial_bytes(b"zh").unwrap();
        assert!(k1 < k2);
        assert!(k2 < k3);
    }
}
