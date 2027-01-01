use super::lattice::{build_word_lattice, LatticeBuilder};
use super::*;
use crate::format::{
    en_char_to_bit, hash_word, quantize_ln, serialize_image, EnTrieNode, InitialEntry, LmBigram,
    LmUnigram, Posting, ZhTrieNode, FLAG_LM_CALIBRATED, MAGIC_EN_DICT, MAGIC_LM, MAGIC_ZH_DICT,
};
use crate::memory::MemoryConfig;
use crate::syllable::{pack_syllable_initials, parse_pinyin_sequence};
use std::collections::{BTreeMap, HashMap};

fn make_zh_dict(entries: &[(&str, &str, f32)], flags: u32) -> ZhDict {
    #[derive(Default)]
    struct Node {
        children: BTreeMap<u16, usize>,
        postings: Vec<(String, f32)>,
    }
    let mut arena = vec![Node::default()];
    let mut initial_map: BTreeMap<u64, Vec<(String, f32)>> = BTreeMap::new();
    for &(word, py, ln_p) in entries {
        let syls = parse_pinyin_sequence(py).unwrap();
        let mut cur = 0usize;
        for &s in &syls {
            let next = if let Some(&c) = arena[cur].children.get(&s.0) {
                c
            } else {
                let id = arena.len();
                arena.push(Node::default());
                arena[cur].children.insert(s.0, id);
                id
            };
            cur = next;
        }
        arena[cur].postings.push((word.to_string(), ln_p));
        if (2..=8).contains(&syls.len())
            && let Some(key) = pack_syllable_initials(&syls)
        {
            initial_map.entry(key).or_default().push((word.to_string(), ln_p));
        }
    }

    let mut bfs = vec![(0usize, 0u16)];
    let mut child_ranges = Vec::new();
    let mut head = 0usize;
    while head < bfs.len() {
        let (aid, _) = bfs[head];
        head += 1;
        let start = bfs.len() as u32;
        let count = arena[aid].children.len() as u16;
        for (&syl, &caid) in &arena[aid].children {
            bfs.push((caid, syl));
        }
        child_ranges.push((start, count));
    }

    let mut nodes = Vec::new();
    let mut postings = Vec::new();
    let mut strings = Vec::new();
    for (i, &(aid, syl)) in bfs.iter().enumerate() {
        let mut ps = arena[aid].postings.clone();
        ps.sort_by(|a, b| b.1.total_cmp(&a.1));
        let p_off = postings.len() as u32;
        let p_len = ps.len() as u16;
        for (w, lp) in ps {
            let str_off = strings.len() as u32;
            let str_len = w.len() as u16;
            strings.extend_from_slice(w.as_bytes());
            postings.push(Posting {
                str_off,
                str_len,
                log_prob_q: quantize_ln(lp),
            });
        }
        let (children_off, children_len) = child_ranges[i];
        nodes.push(ZhTrieNode {
            syllable_id: syl,
            postings_len: p_len,
            children_len,
            _pad: 0,
            children_off,
            postings_off: p_off,
        });
    }

    let mut initials = Vec::new();
    let mut init_postings = Vec::new();
    for (key, mut ps) in initial_map {
        ps.sort_by(|a, b| b.1.total_cmp(&a.1));
        let p_off = init_postings.len() as u32;
        let p_len = ps.len() as u16;
        for (w, lp) in ps {
            let str_off = strings.len() as u32;
            let str_len = w.len() as u16;
            strings.extend_from_slice(w.as_bytes());
            init_postings.push(Posting {
                str_off,
                str_len,
                log_prob_q: quantize_ln(lp),
            });
        }
        initials.push(InitialEntry {
            key,
            postings_off: p_off,
            postings_len: p_len,
            _pad: 0,
        });
    }

    let bytes = serialize_image(
        MAGIC_ZH_DICT,
        flags,
        &[
            bytemuck::cast_slice(&nodes),
            bytemuck::cast_slice(&postings),
            &strings,
            bytemuck::cast_slice(&initials),
            bytemuck::cast_slice(&init_postings),
        ],
    );
    ZhDict::from_bytes(&bytes).unwrap()
}

fn make_en_dict(entries: &[(&str, f32)]) -> EnDict {
    #[derive(Default)]
    struct Node {
        children: BTreeMap<u32, usize>,
        postings: Vec<(String, f32)>,
    }
    let mut arena = vec![Node::default()];
    for &(word, ln_p) in entries {
        let mut cur = 0usize;
        for &b in word.as_bytes() {
            let bit = en_char_to_bit(b).unwrap();
            let next = if let Some(&c) = arena[cur].children.get(&bit) {
                c
            } else {
                let id = arena.len();
                arena.push(Node::default());
                arena[cur].children.insert(bit, id);
                id
            };
            cur = next;
        }
        arena[cur].postings.push((word.to_string(), ln_p));
    }
    let mut bfs = vec![0usize];
    let mut child_info = Vec::new();
    let mut head = 0usize;
    while head < bfs.len() {
        let aid = bfs[head];
        head += 1;
        let start = bfs.len() as u32;
        let mut bm = 0u64;
        for (&bit, &caid) in &arena[aid].children {
            bm |= 1u64 << bit;
            bfs.push(caid);
        }
        child_info.push((bm, start));
    }
    let mut nodes = Vec::new();
    let mut postings = Vec::new();
    let mut strings = Vec::new();
    for (i, &aid) in bfs.iter().enumerate() {
        let mut ps = arena[aid].postings.clone();
        ps.sort_by(|a, b| b.1.total_cmp(&a.1));
        let p_off = postings.len() as u32;
        let p_len = ps.len() as u16;
        for (w, lp) in ps {
            let str_off = strings.len() as u32;
            let str_len = w.len() as u16;
            strings.extend_from_slice(w.as_bytes());
            postings.push(Posting {
                str_off,
                str_len,
                log_prob_q: quantize_ln(lp),
            });
        }
        let (child_bitmap, children_off) = child_info[i];
        nodes.push(EnTrieNode {
            child_bitmap,
            children_off,
            postings_off: p_off,
            postings_len: p_len,
            _pad: 0,
            _pad2: 0,
        });
    }
    let bytes = serialize_image(
        MAGIC_EN_DICT,
        0,
        &[
            bytemuck::cast_slice(&nodes),
            bytemuck::cast_slice(&postings),
            &strings,
        ],
    );
    EnDict::from_bytes(&bytes).unwrap()
}

fn make_lm(unigrams: &[(&str, f32, f32)], bigrams: &[(&str, &str, f32)]) -> StaticLm {
    let mut u_list: Vec<(u64, &str, LmUnigram)> = unigrams
        .iter()
        .map(|&(w, lp, bo)| {
            (
                hash_word(w),
                w,
                LmUnigram {
                    log_prob_q: quantize_ln(lp),
                    backoff_q: quantize_ln(bo),
                },
            )
        })
        .collect();
    u_list.sort_by_key(|x| x.0);
    let mut ids = HashMap::new();
    let mut u_hashes = Vec::new();
    let mut u_entries = Vec::new();
    for (i, (h, w, e)) in u_list.into_iter().enumerate() {
        ids.insert(w, i as u32);
        u_hashes.push(h);
        u_entries.push(e);
    }
    let mut b_list: Vec<(u64, LmBigram)> = bigrams
        .iter()
        .map(|&(w1, w2, lp)| {
            (
                ((ids[w1] as u64) << 32) | (ids[w2] as u64),
                LmBigram {
                    log_prob_q: quantize_ln(lp),
                    backoff_q: 0,
                },
            )
        })
        .collect();
    b_list.sort_by_key(|x| x.0);
    let b_keys: Vec<u64> = b_list.iter().map(|x| x.0).collect();
    let b_entries: Vec<LmBigram> = b_list.iter().map(|x| x.1).collect();
    let bytes = serialize_image(
        MAGIC_LM,
        0,
        &[
            bytemuck::cast_slice(&u_hashes),
            bytemuck::cast_slice(&u_entries),
            bytemuck::cast_slice(&b_keys),
            bytemuck::cast_slice(&b_entries),
            &[],
            &[],
        ],
    );
    StaticLm::from_bytes(&bytes).unwrap()
}

#[test]
fn b4_secondary_sentence_rule_and_en_prefix_guard() {
    let zh = make_zh_dict(
        &[
            ("好", "hao", -5.0),
            ("的", "de", -3.1),
            ("得", "de", -4.5),
            ("我", "wo", -4.5),
            ("喜欢", "xi huan", -6.0),
            ("这个", "zhe ge", -6.2),
            ("这", "zhe", -5.5),
            ("个", "ge", -5.0),
            ("哥", "ge", -6.5),
            ("上海", "shang hai", -6.5),
            ("上", "shang", -5.5),
            ("海", "hai", -6.5),
        ],
        FLAG_LM_CALIBRATED,
    );
    let en = make_en_dict(&[
        ("shanghaied", -13.0),
        ("shanghais", -13.5),
        ("interface", -7.0),
        ("interfaces", -8.0),
    ]);
    let lm = make_lm(
        &[
            ("<unk>", -14.4, 0.0),
            ("好", -5.0, -0.3),
            ("的", -3.1, -0.3),
            ("得", -4.5, -0.3),
            ("我", -4.5, -0.3),
            ("喜欢", -6.0, -0.3),
            ("这个", -6.2, -0.3),
            ("这", -5.5, -0.3),
            ("个", -5.0, -0.3),
            ("哥", -6.5, -0.3),
            ("上海", -6.5, -0.3),
            ("上", -5.5, -0.3),
            ("海", -6.5, -0.3),
        ],
        &[("好", "的", -3.0), ("好", "得", -4.2), ("我", "喜欢", -3.5)],
    );
    let lex = Lexicon {
        sys_zh: &zh,
        ext_zhs: &[],
        en: Some(&en),
        lm: Some(&lm),
        neural_lm: None,
        symbols: None,
    };
    let mem = UserMemory::in_memory(MemoryConfig::default());
    let cfg = DecoderConfig::default();

    // Short multi-word (<= 3 chars): keeps close secondary full sentence (`好得`).
    let haode = decode("haode", None, &lex, &mem, &cfg);
    let haode_top: Vec<&str> = haode.candidates.iter().take(2).map(|c| c.text.as_str()).collect();
    assert_eq!(haode_top, vec!["好的", "好得"]);

    // Long multi-word (>= 4 chars): keeps only 1 optimal full sentence, no broken `我喜欢这`.
    let long = decode("woxihuanzhege", None, &lex, &mem, &cfg);
    assert_eq!(long.candidates[0].text, "我喜欢这个");
    assert!(!long.candidates.iter().any(|c| c.text == "我喜欢这"));
    assert!(!long.candidates.iter().any(|c| c.text == "我喜欢这哥"));
    assert_eq!(long.candidates[1].text, "我");

    // Low-scoring English full-span prefix completions must not precede Chinese prefixes.
    let sh = decode("shanghai", None, &lex, &mem, &cfg);
    assert_eq!(sh.candidates[0].text, "上海");
    assert!(!sh.candidates.iter().any(|c| c.text == "shanghaied"));
    assert!(!sh.candidates.iter().any(|c| c.text == "shanghais"));

    // Pure English prefix completion input (no exact full match) still surfaces completions.
    let interf = decode("interfa", None, &lex, &mem, &cfg);
    assert_eq!(interf.candidates[0].text, "interface");
}

#[test]
fn ngram_hit_never_penalizes_uncalibrated_ext_word_supported_by_context() {
    // `事实` (calibrated system word) vs `实施` (only in an uncalibrated extension dict
    // with a compressed score, but in the LM with strong `开始 -> 实施` bigram support).
    let zh = make_zh_dict(
        &[("事实", "shi shi", -8.0), ("开始", "kai shi", -6.0)],
        FLAG_LM_CALIBRATED,
    );
    let ext_zhs = [make_zh_dict(&[("实施", "shi shi", -15.0)], 0)];
    let lm = make_lm(
        &[
            ("<unk>", -14.4, 0.0),
            ("事实", -8.0, 0.0),
            ("实施", -9.5, 0.0),
            ("开始", -6.0, -0.3),
        ],
        &[("开始", "实施", -7.0)],
    );
    let lex = Lexicon {
        sys_zh: &zh,
        ext_zhs: &ext_zhs,
        en: None,
        lm: Some(&lm),
        neural_lm: None,
        symbols: None,
    };
    let mem = UserMemory::in_memory(MemoryConfig::default());
    let cfg = DecoderConfig::default();

    assert_eq!(decode("shishi", None, &lex, &mem, &cfg).candidates[0].text, "事实");
    assert_eq!(
        decode("shishi", Some(("开始", Lang::Zh)), &lex, &mem, &cfg).candidates[0].text,
        "实施"
    );
}

#[test]
fn m2_user_dict_merge_preserves_calibrated_static_score_and_prune_uses_lm() {
    let mut mem = UserMemory::in_memory(MemoryConfig::default());
    let syls = parse_pinyin_sequence("shui shan").unwrap();
    mem.learn_commit(
        None,
        &[LearnedSegment {
            word: "水杉".into(),
            lang: Lang::Zh,
            syllables: syls.clone(),
        }],
        false,
    );

    let mut dedup = DedupMap::default();
    let mut builder = LatticeBuilder::with_dedup(8, &mut dedup);
    // Simulate sys_zh jianpin shortcut (`from_user_dict = false`, `lm_calibrated = true`,
    // `user_unigram_count = 0.0`, `syllables = []`) followed by `memory.lookup_zh_initials`
    // (`from_user_dict = true`, placeholder `-14.5`, `count = 1.0`, `syllables = [shui, shan]`).
    builder.insert(0, 2, "水杉", Lang::Zh, &[], -9.5, -2.8, 0.0, false, false, false, true, &mem);
    builder.insert(0, 2, "水杉", Lang::Zh, &syls, USER_OOV_PRIOR_LN, -2.5, 1.0, false, false, true, false, &mem);
    assert_eq!(builder.edges.len(), 1);
    let merged = &builder.edges[0];
    assert!(merged.lm_calibrated, "calibrated flag must survive user-dict merge");
    assert_eq!(merged.static_unigram_ln, -9.5, "static score must not be clobbered by USER_OOV_PRIOR_LN");
    assert_eq!(merged.pinyin_penalty, -2.5);
    assert_eq!(merged.user_unigram_count, 1.0);
    assert!(merged.from_user_dict);
    assert_eq!(merged.syllables.as_slice(), syls.as_slice());

    // Reverse insertion order produces the exact same merged static source.
    let mut rev_dedup = DedupMap::default();
    let mut rev = LatticeBuilder::with_dedup(8, &mut rev_dedup);
    rev.insert(0, 2, "水杉", Lang::Zh, &syls, USER_OOV_PRIOR_LN, -2.5, 1.0, false, false, true, false, &mem);
    rev.insert(0, 2, "水杉", Lang::Zh, &[], -9.5, -2.8, 0.0, false, false, false, true, &mem);
    let merged_rev = &rev.edges[0];
    assert!(merged_rev.lm_calibrated);
    assert_eq!(merged_rev.static_unigram_ln, -9.5);
    assert_eq!(merged_rev.pinyin_penalty, -2.5);
    assert_eq!(merged_rev.user_unigram_count, 1.0);
    assert_eq!(merged_rev.syllables.as_slice(), syls.as_slice());

    // LM-aware pruning: >16 uncalibrated 2-char candidates on span (0..6) must retain
    // an entry whose LM unigram (-3.0) lifts its `eval_edge_unigram_score` above
    // LM-OOV competitors that only had higher raw dict scores (-5.0..-6.7).
    let words = [
        "事实", "实施", "实时", "时事", "师事", "视事", "实事", "世事", "逝世",
        "石狮", "失实", "试石", "誓师", "食肆", "适时", "势狮", "示事", "室石",
    ];
    let mut entries: Vec<(&str, &str, f32)> = words
        .iter()
        .enumerate()
        .map(|(i, &w)| (w, "shi shi", -5.0 - 0.1 * i as f32))
        .collect();
    entries.push(("史诗", "shi shi", -10.0)); // lowest raw dict score, highest LM score
    let zh_many = make_zh_dict(&entries, 0);
    let lm_boost = make_lm(&[("<unk>", -14.4, 0.0), ("史诗", -3.0, 0.0)], &[]);
    let lex = Lexicon {
        sys_zh: &zh_many,
        ext_zhs: &[],
        en: None,
        lm: Some(&lm_boost),
        neural_lm: None,
        symbols: None,
    };
    let cfg = DecoderConfig {
        node_posting_limit: 25,
        ..Default::default()
    };
    let dag = SyllableDag::build("shishi", &cfg.dag);
    let empty_mem = UserMemory::in_memory(MemoryConfig::default());
    let empty_cache = empty_mem.eval_cache();
    let mut ws = DecodeWorkspace::default();
    let kept = build_word_lattice(
        "shishi",
        &dag,
        &lex,
        &empty_mem,
        &empty_cache,
        &cfg,
        &mut ws.dedup,
        &mut ws.syl_stack,
        &mut ws.prune_order,
        &mut ws.prune_keep,
    );
    assert!(
        kept.iter().any(|e| e.text == "史诗"),
        "LM-scored pruning must retain LM-high word"
    );
}

#[test]
fn m3_lm_oov_single_char_tombstone_demotes_and_keeps_reading_adj_clean() {
    let zh = make_zh_dict(
        &[
            ("䶮", "yan", -8.0),
            ("晏", "yan", -10.0),
            ("一", "yi", -4.0),
        ],
        FLAG_LM_CALIBRATED,
    );
    let lm = make_lm(&[("<unk>", -14.44, 0.0), ("一", -4.0, 0.0)], &[]);
    let lex = Lexicon {
        sys_zh: &zh,
        ext_zhs: &[],
        en: None,
        lm: Some(&lm),
        neural_lm: None,
        symbols: None,
    };
    let mut mem = UserMemory::in_memory(MemoryConfig::default());
    let cfg = DecoderConfig {
        include_trace: true,
        ..Default::default()
    };

    let before = decode("yan", None, &lex, &mem, &cfg);
    assert_eq!(before.candidates[0].text, "䶮");

    // Tombstoning LM-OOV single char must demote it by ~12.0 (not swallowed by `lm.unk_ln()`).
    mem.forget_word("䶮");
    let after = decode("yan", None, &lex, &mem, &cfg);
    assert_eq!(after.candidates[0].text, "晏");
    let c_yan = after.candidates.iter().find(|c| c.text == "晏").unwrap();
    let c_tomb = after.candidates.iter().find(|c| c.text == "䶮").unwrap();
    assert!(
        c_yan.score - c_tomb.score > 10.0,
        "LM-OOV tombstone must apply full -12.0 demotion: {} vs {}",
        c_yan.score,
        c_tomb.score
    );

    // Tombstoned LM-in-vocab single char keeps `reading_adj == 0.0` while `step_total` drops -12.0.
    mem.forget_word("一");
    let yi = decode("yi", None, &lex, &mem, &cfg);
    assert_eq!(yi.candidates[0].text, "一");
    assert_eq!(yi.top_trace.len(), 1);
    assert_eq!(yi.top_trace[0].reading_adj, 0.0);
    assert!((yi.top_trace[0].step_total - (-16.0)).abs() < 1e-3);
}

#[test]
fn m4_top_trace_aligns_on_raw_ascii_supplemental_winner_and_disable_flag() {
    // Supplemental exact word beyond `node_posting_limit = 2` boosted by 2-gram context.
    let zh = make_zh_dict(
        &[
            ("事实", "shi shi", -5.0),
            ("实施", "shi shi", -5.2),
            ("逝世", "shi shi", -6.5),
            ("伟", "wei", -6.0),
        ],
        FLAG_LM_CALIBRATED,
    );
    let lm = make_lm(
        &[
            ("<unk>", -14.4, 0.0),
            ("伟人", -6.0, -0.3),
            ("事实", -5.0, -0.3),
            ("实施", -5.2, -0.3),
            ("逝世", -6.5, -0.3),
        ],
        &[("伟人", "逝世", -1.5)],
    );
    let lex = Lexicon {
        sys_zh: &zh,
        ext_zhs: &[],
        en: None,
        lm: Some(&lm),
        neural_lm: None,
        symbols: None,
    };
    let mem = UserMemory::in_memory(MemoryConfig::default());
    let cfg = DecoderConfig {
        node_posting_limit: 2,
        include_trace: true,
        ..Default::default()
    };

    // Supplemental full-span word wins -> single-step `top_trace` aligns with `candidates[0]`.
    let supp = decode("shishi", Some(("伟人", Lang::Zh)), &lex, &mem, &cfg);
    assert_eq!(supp.candidates[0].text, "逝世");
    assert_eq!(supp.top_trace.len(), 1);
    assert_eq!(supp.top_trace[0].text, "逝世");
    assert!((supp.top_trace[0].step_total - supp.candidates[0].score).abs() < 1e-3);

    // `RawAscii` winning at rank 0 -> `top_trace` must be empty.
    let raw = decode("wei!", None, &lex, &mem, &cfg);
    assert_eq!(raw.candidates[0].kind, CandidateKind::RawAscii);
    assert!(raw.top_trace.is_empty());

    // `include_trace = false` -> zero trace generated while candidates stay identical.
    let mut no_trace_cfg = cfg.clone();
    no_trace_cfg.include_trace = false;
    let disabled = decode("shishi", Some(("伟人", Lang::Zh)), &lex, &mem, &no_trace_cfg);
    assert_eq!(disabled.candidates[0].text, "逝世");
    assert!(disabled.top_trace.is_empty());
}

#[test]
fn uppercase_oov_does_not_swallow_following_pinyin_and_populates_segment_spans() {
    let zh = make_zh_dict(
        &[
            ("用", "yong", -6.0),
            ("写", "xie", -6.2),
            ("一个", "yi ge", -5.2),
            ("输入法", "shu ru fa", -6.5),
            ("学", "xue", -6.2),
            ("语言", "yu yan", -6.5),
            ("西", "xi", -6.0),
            ("安", "an", -6.0),
            ("西安", "xi an", -7.5),
            ("中国", "zhong guo", -5.0),
        ],
        FLAG_LM_CALIBRATED,
    );
    let en = make_en_dict(&[
        ("Rust", -7.5),
        ("Go", -8.0),
        ("API", -7.5),
        ("bug", -8.5),
        ("UTF-8", -8.0),
        ("OpenAI", -8.0),
        ("open", -7.5),
    ]);
    let lm = make_lm(
        &[
            ("<unk>", -14.4, 0.0),
            ("用", -6.0, -0.3),
            ("写", -6.2, -0.3),
            ("一个", -5.2, -0.3),
            ("输入法", -6.5, -0.3),
            ("学", -6.2, -0.3),
            ("语言", -6.5, -0.3),
            ("西", -6.0, -0.3),
            ("安", -6.0, -0.3),
            ("西安", -7.5, -0.3),
            ("中国", -5.0, -0.3),
        ],
        &[("写", "一个", -3.5), ("一个", "输入法", -5.0)],
    );
    let lex = Lexicon {
        sys_zh: &zh,
        ext_zhs: &[],
        en: Some(&en),
        lm: Some(&lm),
        neural_lm: None,
        symbols: None,
    };
    let mem = UserMemory::in_memory(MemoryConfig::default());
    let cfg = DecoderConfig::default();

    // Uppercase known English words (`Rust`, `Go`) must not swallow following lowercase pinyin.
    let r = decode("yongRustxieyigeshurufa", None, &lex, &mem, &cfg);
    assert_eq!(r.candidates[0].text, "用Rust写一个输入法");
    assert_eq!(
        r.candidates[0].segment_spans,
        vec![(0, 4), (4, 8), (8, 11), (11, 15), (15, 22)]
    );
    assert_eq!(r.candidates[0].segments.len(), r.candidates[0].segment_spans.len());

    let g = decode("xueGoyuyan", None, &lex, &mem, &cfg);
    assert_eq!(g.candidates[0].text, "学Go语言");
    assert_eq!(g.candidates[0].segment_spans, vec![(0, 3), (3, 5), (5, 10)]);

    // Tech tokens and acronyms remain intact.
    assert_eq!(decode("APIbug", None, &lex, &mem, &cfg).candidates[0].text, "APIbug");
    assert_eq!(decode("UTF-8", None, &lex, &mem, &cfg).candidates[0].text, "UTF-8");
    assert_eq!(decode("OpenAI", None, &lex, &mem, &cfg).candidates[0].text, "OpenAI");
    assert_eq!(decode("TSF", None, &lex, &mem, &cfg).candidates[0].text, "TSF");
    assert_eq!(decode("Go", None, &lex, &mem, &cfg).candidates[0].text, "Go");
    assert_eq!(decode("Rust", None, &lex, &mem, &cfg).candidates[0].text, "Rust");

    // `segment_spans` invariant across apostrophe separators, trailing apostrophe, and RawAscii.
    let xian = decode("xi'an", None, &lex, &mem, &cfg);
    for c in &xian.candidates {
        assert_eq!(c.segments.len(), c.segment_spans.len());
        for &(s, e) in &c.segment_spans {
            assert!(s < e && e <= c.consumed_bytes);
        }
    }
    let trailing = decode("zhongguo'", None, &lex, &mem, &cfg);
    assert_eq!(trailing.candidates[0].text, "中国");
    assert_eq!(trailing.candidates[0].consumed_bytes, 9);
    assert_eq!(trailing.candidates[0].segment_spans, vec![(0, 8)]);

    let only_apo = decode("'", None, &lex, &mem, &cfg);
    assert_eq!(only_apo.candidates[0].segment_spans, vec![(0, 1)]);
}

#[test]
fn m5_backward_suffix_scores_english_tail_without_zh_to_en_penalty() {
    // Prefix `"用"` (`0..4`, score -6.0) + English suffix `"rust"` (`4..8`, score -7.0)
    // vs prefix `"涌入"` (`0..6`, score -7.5) + Chinese suffix `"斯"` (`6..8`, score -6.5).
    // Without a fake `-2.2` `Zh->En` switch penalty in `suffix_h`, `"用"` (-6.0 + -7.0 = -13.0)
    // beats `"涌入"` (-7.5 + -6.5 = -14.0); with the old `-2.2` bug, `"用"` scored -15.2 and lost!
    let zh = make_zh_dict(
        &[
            ("用", "yong", -6.0),
            ("涌入", "yong ru", -7.5),
            ("斯", "si", -6.5),
        ],
        FLAG_LM_CALIBRATED,
    );
    let en = make_en_dict(&[("rusi", -7.0)]);
    let lex = Lexicon {
        sys_zh: &zh,
        ext_zhs: &[],
        en: Some(&en),
        lm: None,
        neural_lm: None,
        symbols: None,
    };
    let mem = UserMemory::in_memory(MemoryConfig::default());
    let cfg = DecoderConfig::default();

    let res = decode("yongrusi", None, &lex, &mem, &cfg);
    let pos_yong = res.candidates.iter().position(|c| c.text == "用").unwrap();
    let pos_yongru = res.candidates.iter().position(|c| c.text == "涌入").unwrap();
    assert!(
        pos_yong < pos_yongru,
        "prefix followed by English suffix must not suffer fake Zh->En penalty in suffix_h: {:?}",
        res.candidates.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
}

#[test]
fn calibrated_zh_dict_marginalizes_uninterned_polyphones_without_prefix_collision() {
    // `make_zh_dict` appends every posting string at a distinct `str_off` without interning.
    // Even without `StaticLm`, `ZhDict` must recover `reading_adj = -ln(2)` on `"处"` (`chu` / `cu`).
    let zh = make_zh_dict(
        &[("处", "chu", -8.0), ("处", "cu", -8.0)],
        FLAG_LM_CALIBRATED,
    );
    let lex = Lexicon {
        sys_zh: &zh,
        ext_zhs: &[],
        en: None,
        lm: None,
        neural_lm: None,
        symbols: None,
    };
    let mem = UserMemory::in_memory(MemoryConfig::default());
    let cfg = DecoderConfig {
        include_trace: true,
        ..Default::default()
    };
    let res = decode("chu", None, &lex, &mem, &cfg);
    assert_eq!(res.candidates[0].text, "处");
    assert!(
        (res.top_trace[0].reading_adj - (-std::f32::consts::LN_2)).abs() < 0.02,
        "uninterned calibrated polyphone must marginalize to -ln(2), got {}",
        res.top_trace[0].reading_adj
    );
}
