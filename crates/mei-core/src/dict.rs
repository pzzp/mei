//! Zero-copy read-only Chinese (`ZhDict`) and English (`EnDict`) dictionaries.

use crate::format::{
    dequantize_ln, en_char_to_bit, hash_word, log_add_exp, EnTrieNode, FastHashMap, FastHashSet,
    FormatError, InitialEntry, MappedImage, Posting, ZhTrieNode, EN_ALPHABET_SIZE,
    FLAG_EXTENSION_DICT, FLAG_LM_CALIBRATED, MAGIC_EN_DICT, MAGIC_ZH_DICT,
};
use crate::syllable::{SyllableId, SyllableRange, SYLLABLE_COUNT};
use std::path::Path;

const ZH_SEC_NODES: usize = 0;
const ZH_SEC_POSTINGS: usize = 1;
const ZH_SEC_STRINGS: usize = 2;
const ZH_SEC_INITIALS: usize = 3;
const ZH_SEC_INITIAL_POSTINGS: usize = 4;
const ZH_SECTION_COUNT: usize = 5;

/// Zero-copy read-only Chinese full-pinyin dictionary.
///
/// Sections:
/// 0: `ZhTrieNode[]` (BFS contiguous sorted children)
/// 1: `Posting[]` (trie postings, pre-sorted descending by `log_prob_q`)
/// 2: `u8[]` (UTF-8 string pool)
/// 3: `InitialEntry[]` (sorted by `key` for fast multi-char pure jianpin)
/// 4: `Posting[]` (initial shortcut postings referencing the same string pool)
pub struct ZhDict {
    image: MappedImage,
    /// O(1) direct lookup table for root children (`root_children[syl.0] == child_node_idx`,
    /// `0` when absent since root itself is `0` and all children have `idx >= 1`).
    root_children: Box<[u32; SYLLABLE_COUNT + 1]>,
    /// Exact marginalized `ln P(word) = logsumexp_r ln P(word, r)` across readings for
    /// multi-reading words (`FLAG_LM_CALIBRATED`), recovering `ln P(reading | word)` without `StaticLm`.
    polyphone_marginal_ln: FastHashMap<u64, f32>,
    /// Marginalized single-character log-probabilities `ln P(c) = logsumexp_r ln P(c, r)` across
    /// all 1-character entries in `ZH_SEC_POSTINGS`, used for normalized empty-context 1st-char priors.
    char_unigram_ln: FastHashMap<char, f32>,
    /// Word hashes of 2-character Chinese compounds present at depth-2 `(s1, s2)` trie nodes,
    /// enabling `O(1)` wrong-reading `1 + 1` polyphone concatenation detection (`yinxing` vs `银行`)
    /// without `StaticLm`.
    two_char_hashes: FastHashSet<u64>,
}

impl ZhDict {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let image = MappedImage::open(path, MAGIC_ZH_DICT, ZH_SECTION_COUNT)?;
        Self::validate(image)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let image = MappedImage::from_bytes(bytes, MAGIC_ZH_DICT, ZH_SECTION_COUNT)?;
        Self::validate(image)
    }

    fn validate(image: MappedImage) -> Result<Self, FormatError> {
        let nodes = image.section_slice::<ZhTrieNode>(ZH_SEC_NODES)?;
        let postings = image.section_slice::<Posting>(ZH_SEC_POSTINGS)?;
        let strings = image.section_bytes(ZH_SEC_STRINGS);
        let initials = image.section_slice::<InitialEntry>(ZH_SEC_INITIALS)?;
        let init_postings = image.section_slice::<Posting>(ZH_SEC_INITIAL_POSTINGS)?;

        if nodes.is_empty() {
            return Err(FormatError::InvalidSection("zh trie has no root node"));
        }
        if nodes[0].syllable_id != 0 {
            return Err(FormatError::InvalidSection("zh trie root syllable_id must be 0"));
        }
        for (idx, n) in nodes.iter().enumerate() {
            if idx > 0 && (n.syllable_id == 0 || n.syllable_id as usize > SYLLABLE_COUNT) {
                return Err(FormatError::InvalidSection("zh trie syllable_id out of range"));
            }
            let c_start = n.children_off as usize;
            if n.children_len > 0 && c_start <= idx {
                return Err(FormatError::InvalidSection(
                    "zh trie children offset must be strictly after parent",
                ));
            }
            let c_end = c_start.saturating_add(n.children_len as usize);
            let p_end = (n.postings_off as usize).saturating_add(n.postings_len as usize);
            if c_end > nodes.len() || p_end > postings.len() {
                return Err(FormatError::InvalidSection("zh trie node offset out of bounds"));
            }
            // Children must be strictly ascending by `syllable_id` for binary search & range queries.
            for pair in nodes[c_start..c_end].windows(2) {
                if pair[0].syllable_id >= pair[1].syllable_id {
                    return Err(FormatError::InvalidSection("zh trie children not strictly sorted"));
                }
            }
        }
        for pair in initials.windows(2) {
            if pair[0].key >= pair[1].key {
                return Err(FormatError::InvalidSection("zh initials table not strictly sorted"));
            }
        }
        for e in initials {
            let p_end = (e.postings_off as usize).saturating_add(e.postings_len as usize);
            if p_end > init_postings.len() {
                return Err(FormatError::InvalidSection("zh initial posting offset out of bounds"));
            }
        }
        let calibrated = (image.flags() & FLAG_LM_CALIBRATED) != 0;
        let mut first_ln_by_hash: FastHashMap<u64, f32> = FastHashMap::default();
        let mut polyphone_marginal_ln: FastHashMap<u64, f32> = FastHashMap::default();
        let mut char_unigram_ln: FastHashMap<char, f32> = FastHashMap::default();
        for p in postings {
            if p.str_len == 0 {
                return Err(FormatError::InvalidSection("zh posting string empty"));
            }
            let s_end = (p.str_off as usize).saturating_add(p.str_len as usize);
            let Ok(w) = strings
                .get(p.str_off as usize..s_end)
                .ok_or(())
                .and_then(|b| std::str::from_utf8(b).map_err(|_| ()))
            else {
                return Err(FormatError::InvalidSection("zh posting string invalid"));
            };
            let p_ln = dequantize_ln(p.log_prob_q);
            let mut w_chars = w.chars();
            if let (Some(ch), None) = (w_chars.next(), w_chars.next()) {
                char_unigram_ln
                    .entry(ch)
                    .and_modify(|sum| *sum = log_add_exp(*sum, p_ln))
                    .or_insert(p_ln);
            }
            if calibrated {
                let h = hash_word(w);
                if let Some(&first_ln) = first_ln_by_hash.get(&h) {
                    polyphone_marginal_ln
                        .entry(h)
                        .and_modify(|sum| *sum = log_add_exp(*sum, p_ln))
                        .or_insert_with(|| log_add_exp(first_ln, p_ln));
                } else {
                    first_ln_by_hash.insert(h, p_ln);
                }
            }
        }
        drop(first_ln_by_hash);
        for p in init_postings {
            if p.str_len == 0 {
                return Err(FormatError::InvalidSection("zh posting string empty"));
            }
            let s_end = (p.str_off as usize).saturating_add(p.str_len as usize);
            if s_end > strings.len() || std::str::from_utf8(&strings[p.str_off as usize..s_end]).is_err() {
                return Err(FormatError::InvalidSection("zh posting string invalid"));
            }
        }

        let mut root_children = Box::new([0u32; SYLLABLE_COUNT + 1]);
        let mut two_char_hashes: FastHashSet<u64> = FastHashSet::default();
        let r_start = nodes[0].children_off as usize;
        let r_end = r_start + nodes[0].children_len as usize;
        for (rel, child) in nodes[r_start..r_end].iter().enumerate() {
            root_children[child.syllable_id as usize] = (r_start + rel) as u32;
            let c2_start = child.children_off as usize;
            let c2_end = c2_start + child.children_len as usize;
            for n2 in &nodes[c2_start..c2_end] {
                let p_start = n2.postings_off as usize;
                let p_end = p_start + n2.postings_len as usize;
                for p in &postings[p_start..p_end] {
                    let s_start = p.str_off as usize;
                    let w = std::str::from_utf8(&strings[s_start..s_start + p.str_len as usize])
                        .expect("validated utf-8");
                    let mut chars = w.chars();
                    if chars.next().is_some() && chars.next().is_some() && chars.next().is_none() {
                        two_char_hashes.insert(hash_word(w));
                    }
                }
            }
        }
        Ok(Self {
            image,
            root_children,
            polyphone_marginal_ln,
            char_unigram_ln,
            two_char_hashes,
        })
    }

    #[inline]
    pub fn is_extension(&self) -> bool {
        (self.image.flags() & FLAG_EXTENSION_DICT) != 0
    }

    #[inline]
    pub fn is_lm_calibrated(&self) -> bool {
        (self.image.flags() & FLAG_LM_CALIBRATED) != 0
    }

    #[inline]
    pub fn polyphone_marginal_ln(&self, word_hash: u64) -> Option<f32> {
        self.polyphone_marginal_ln.get(&word_hash).copied()
    }

    /// Looks up the marginalized single-character log-probability `ln P(ch)` if `ch` exists as
    /// a 1-character entry in this dictionary.
    #[inline]
    pub fn char_unigram_ln(&self, ch: char) -> Option<f32> {
        self.char_unigram_ln.get(&ch).copied()
    }

    /// Iterates `(char, marginal_ln)` over all 1-character entries in this dictionary.
    #[inline]
    pub fn char_unigram_entries(&self) -> impl Iterator<Item = (char, f32)> + '_ {
        self.char_unigram_ln.iter().map(|(&c, &ln)| (c, ln))
    }

    /// Returns `true` if `word` is listed directly under the 2-syllable path `[s1, s2]`.
    #[inline]
    pub fn has_exact_two_syllable_word(
        &self,
        s1: SyllableId,
        s2: SyllableId,
        word: &str,
    ) -> bool {
        let Some(n1) = self.find_child(0, s1) else {
            return false;
        };
        let Some(n2) = self.find_child(n1, s2) else {
            return false;
        };
        self.node_postings(n2, usize::MAX).any(|(w, _)| w == word)
    }

    /// Returns `true` if `compound` exists in this dictionary as a 2-character, 2-syllable word,
    /// **but not** under reading `[s1, s2]` (e.g. `"银行"` under `[yin, xing]` instead of `[yin, hang]`).
    #[inline]
    pub fn is_wrong_reading_two_char_compound(
        &self,
        compound: &str,
        s1: SyllableId,
        s2: SyllableId,
    ) -> bool {
        self.two_char_hashes.contains(&hash_word(compound))
            && !self.has_exact_two_syllable_word(s1, s2, compound)
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes().len()
    }

    #[inline]
    pub fn posting_count(&self) -> usize {
        self.postings_all().len()
    }

    #[inline]
    fn nodes(&self) -> &[ZhTrieNode] {
        bytemuck::cast_slice(self.image.section_bytes(ZH_SEC_NODES))
    }

    #[inline]
    fn postings_all(&self) -> &[Posting] {
        bytemuck::cast_slice(self.image.section_bytes(ZH_SEC_POSTINGS))
    }

    #[inline]
    fn strings(&self) -> &[u8] {
        self.image.section_bytes(ZH_SEC_STRINGS)
    }

    #[inline]
    fn initials(&self) -> &[InitialEntry] {
        bytemuck::cast_slice(self.image.section_bytes(ZH_SEC_INITIALS))
    }

    #[inline]
    fn init_postings_all(&self) -> &[Posting] {
        bytemuck::cast_slice(self.image.section_bytes(ZH_SEC_INITIAL_POSTINGS))
    }

    #[inline]
    fn posting_str(&self, p: &Posting) -> &str {
        let start = p.str_off as usize;
        let end = start + p.str_len as usize;
        // Validated at load time.
        std::str::from_utf8(&self.strings()[start..end]).expect("validated utf-8")
    }

    #[inline]
    pub fn root(&self) -> u32 {
        0
    }

    #[inline]
    pub fn find_child(&self, node_idx: u32, syl: SyllableId) -> Option<u32> {
        if node_idx == 0 {
            let c = self.root_children[syl.0 as usize];
            return (c != 0).then_some(c);
        }
        let nodes = self.nodes();
        let node = &nodes[node_idx as usize];
        let base = node.children_off as usize;
        let children = &nodes[base..base + node.children_len as usize];
        if children.len() <= 12 {
            let target = syl.0;
            for (rel, c) in children.iter().enumerate() {
                if c.syllable_id >= target {
                    return (c.syllable_id == target).then_some((base + rel) as u32);
                }
            }
            None
        } else {
            children
                .binary_search_by_key(&syl.0, |c| c.syllable_id)
                .ok()
                .map(|rel| (base + rel) as u32)
        }
    }

    /// Returns `(first_child_node_idx, count)` for all children whose `syllable_id`
    /// falls within the inclusive `range`.
    #[inline]
    pub fn find_children_range(&self, node_idx: u32, range: SyllableRange) -> (u32, u32) {
        if range.is_empty() {
            return (0, 0);
        }
        let nodes = self.nodes();
        let node = &nodes[node_idx as usize];
        let base = node.children_off as usize;
        let children = &nodes[base..base + node.children_len as usize];
        let lo = children.partition_point(|c| c.syllable_id < range.lo.0);
        let hi = children.partition_point(|c| c.syllable_id <= range.hi.0);
        ((base + lo) as u32, hi.saturating_sub(lo) as u32)
    }

    #[inline]
    pub fn node_syllable(&self, node_idx: u32) -> SyllableId {
        SyllableId(self.nodes()[node_idx as usize].syllable_id)
    }

    /// Iterates up to `limit` highest-scoring `(word, ln_prob)` entries at `node_idx`.
    #[inline]
    pub fn node_postings(&self, node_idx: u32, limit: usize) -> impl Iterator<Item = (&str, f32)> {
        let node = &self.nodes()[node_idx as usize];
        let start = node.postings_off as usize;
        let count = (node.postings_len as usize).min(limit);
        self.postings_all()[start..start + count]
            .iter()
            .map(|p| (self.posting_str(p), dequantize_ln(p.log_prob_q)))
    }

    /// Exact multi-syllable lookup returning up to `limit` entries.
    pub fn lookup_exact(
        &self,
        syllables: &[SyllableId],
        limit: usize,
    ) -> impl Iterator<Item = (&str, f32)> {
        let mut cur = Some(0u32);
        for &syl in syllables {
            cur = cur.and_then(|n| self.find_child(n, syl));
        }
        let slice = match cur {
            Some(node_idx) => {
                let node = &self.nodes()[node_idx as usize];
                let start = node.postings_off as usize;
                let count = (node.postings_len as usize).min(limit);
                &self.postings_all()[start..start + count]
            }
            None => &[],
        };
        slice
            .iter()
            .map(|p| (self.posting_str(p), dequantize_ln(p.log_prob_q)))
    }

    /// Fast lookup of pure initial-letter jianpin (packed via `pack_initial_bytes`).
    pub fn lookup_initials(&self, key: u64, limit: usize) -> impl Iterator<Item = (&str, f32)> {
        let initials = self.initials();
        let slice = match initials.binary_search_by_key(&key, |e| e.key) {
            Ok(idx) => {
                let entry = &initials[idx];
                let start = entry.postings_off as usize;
                let count = (entry.postings_len as usize).min(limit);
                &self.init_postings_all()[start..start + count]
            }
            Err(_) => &[],
        };
        slice
            .iter()
            .map(|p| (self.posting_str(p), dequantize_ln(p.log_prob_q)))
    }
}

const EN_SEC_NODES: usize = 0;
const EN_SEC_POSTINGS: usize = 1;
const EN_SEC_STRINGS: usize = 2;
const EN_SECTION_COUNT: usize = 3;

/// Zero-copy read-only English dictionary backed by a compact 64-bit bitmap ASCII trie.
pub struct EnDict {
    image: MappedImage,
}

impl EnDict {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let image = MappedImage::open(path, MAGIC_EN_DICT, EN_SECTION_COUNT)?;
        Self::validate(image)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let image = MappedImage::from_bytes(bytes, MAGIC_EN_DICT, EN_SECTION_COUNT)?;
        Self::validate(image)
    }

    fn validate(image: MappedImage) -> Result<Self, FormatError> {
        let nodes = image.section_slice::<EnTrieNode>(EN_SEC_NODES)?;
        let postings = image.section_slice::<Posting>(EN_SEC_POSTINGS)?;
        let strings = image.section_bytes(EN_SEC_STRINGS);

        if nodes.is_empty() {
            return Err(FormatError::InvalidSection("en trie has no root node"));
        }
        for (idx, n) in nodes.iter().enumerate() {
            if (n.child_bitmap >> EN_ALPHABET_SIZE) != 0 {
                return Err(FormatError::InvalidSection(
                    "en trie child_bitmap has invalid high bits",
                ));
            }
            let c_len = n.child_bitmap.count_ones() as usize;
            let c_start = n.children_off as usize;
            if c_len > 0 && c_start <= idx {
                return Err(FormatError::InvalidSection(
                    "en trie children offset must be strictly after parent",
                ));
            }
            let c_end = c_start.saturating_add(c_len);
            let p_end = (n.postings_off as usize).saturating_add(n.postings_len as usize);
            if c_end > nodes.len() || p_end > postings.len() {
                return Err(FormatError::InvalidSection("en trie node offset out of bounds"));
            }
        }
        for p in postings {
            if p.str_len == 0 {
                return Err(FormatError::InvalidSection("en posting string empty"));
            }
            let s_end = (p.str_off as usize).saturating_add(p.str_len as usize);
            if s_end > strings.len() || std::str::from_utf8(&strings[p.str_off as usize..s_end]).is_err() {
                return Err(FormatError::InvalidSection("en posting string invalid"));
            }
        }
        Ok(Self { image })
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes().len()
    }

    #[inline]
    pub fn posting_count(&self) -> usize {
        self.postings_all().len()
    }

    #[inline]
    fn nodes(&self) -> &[EnTrieNode] {
        bytemuck::cast_slice(self.image.section_bytes(EN_SEC_NODES))
    }

    #[inline]
    fn postings_all(&self) -> &[Posting] {
        bytemuck::cast_slice(self.image.section_bytes(EN_SEC_POSTINGS))
    }

    #[inline]
    fn strings(&self) -> &[u8] {
        self.image.section_bytes(EN_SEC_STRINGS)
    }

    #[inline]
    fn posting_str(&self, p: &Posting) -> &str {
        let start = p.str_off as usize;
        let end = start + p.str_len as usize;
        std::str::from_utf8(&self.strings()[start..end]).expect("validated utf-8")
    }

    #[inline]
    pub fn find_child(&self, node_idx: u32, byte: u8) -> Option<u32> {
        let bit = en_char_to_bit(byte)?;
        let node = &self.nodes()[node_idx as usize];
        let mask = 1u64 << bit;
        if (node.child_bitmap & mask) == 0 {
            return None;
        }
        let rank = (node.child_bitmap & (mask - 1)).count_ones();
        Some(node.children_off + rank)
    }

    #[inline]
    pub fn walk(&self, bytes: &[u8]) -> Option<u32> {
        let mut node = 0u32;
        for &b in bytes {
            node = self.find_child(node, b)?;
        }
        Some(node)
    }

    #[inline]
    pub fn node_postings(&self, node_idx: u32, limit: usize) -> impl Iterator<Item = (&str, f32)> {
        let node = &self.nodes()[node_idx as usize];
        let start = node.postings_off as usize;
        let count = (node.postings_len as usize).min(limit);
        self.postings_all()[start..start + count]
            .iter()
            .map(|p| (self.posting_str(p), dequantize_ln(p.log_prob_q)))
    }

    /// Exact case-insensitive lookup returning canonical-cased entries.
    pub fn lookup_exact(&self, bytes: &[u8], limit: usize) -> impl Iterator<Item = (&str, f32)> {
        let slice = match self.walk(bytes) {
            Some(node_idx) => {
                let node = &self.nodes()[node_idx as usize];
                let start = node.postings_off as usize;
                let count = (node.postings_len as usize).min(limit);
                &self.postings_all()[start..start + count]
            }
            None => &[],
        };
        slice
            .iter()
            .map(|p| (self.posting_str(p), dequantize_ln(p.log_prob_q)))
    }

    /// Bounded BFS prefix completion from an already-walked trie `start_node`, returning
    /// top-scoring `(word, raw_ln_prob, extra_len)` entries excluding exact matches at `start_node`.
    pub fn lookup_prefix_from_node(
        &self,
        start_node: u32,
        limit: usize,
        max_extra_len: usize,
    ) -> Vec<(&str, f32, usize)> {
        if limit == 0 || max_extra_len == 0 {
            return Vec::new();
        }
        let nodes = self.nodes();
        let mut results: Vec<(&str, f32, usize)> = Vec::new();
        let mut queue: Vec<(u32, usize)> = Vec::with_capacity(64);
        let mut head = 0usize;

        let root_n = &nodes[start_node as usize];
        let root_children = root_n.child_bitmap.count_ones();
        for rel in 0..root_children {
            queue.push((root_n.children_off + rel, 1));
        }

        // Visit at most `MAX_VISITED` nodes to stay strictly sub-millisecond even on short
        // prefixes; queue entries beyond that are never visited, so they are never pushed.
        const MAX_VISITED: usize = 256;
        let mut visited = 0usize;
        while head < queue.len() && visited < MAX_VISITED {
            let (idx, depth) = queue[head];
            head += 1;
            visited += 1;

            let n = &nodes[idx as usize];
            if n.postings_len > 0 {
                let start = n.postings_off as usize;
                let count = (n.postings_len as usize).min(2);
                for p in &self.postings_all()[start..start + count] {
                    results.push((self.posting_str(p), dequantize_ln(p.log_prob_q), depth));
                }
            }
            if depth < max_extra_len {
                let cc = n.child_bitmap.count_ones();
                for rel in 0..cc.min(MAX_VISITED.saturating_sub(queue.len()) as u32) {
                    queue.push((n.children_off + rel, depth + 1));
                }
            }
        }

        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
        results.truncate(limit);
        results
    }

    /// Bounded BFS prefix completion from `prefix`, returning top-scoring
    /// `(word, raw_ln_prob, extra_len)` entries excluding exact matches of `prefix` itself
    /// (those come from `lookup_exact`).
    pub fn lookup_prefix(
        &self,
        prefix: &[u8],
        limit: usize,
        max_extra_len: usize,
    ) -> Vec<(&str, f32, usize)> {
        if limit == 0 || max_extra_len == 0 {
            return Vec::new();
        }
        let Some(start_node) = self.walk(prefix) else {
            return Vec::new();
        };
        self.lookup_prefix_from_node(start_node, limit, max_extra_len)
    }
}
