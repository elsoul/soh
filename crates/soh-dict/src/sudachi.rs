//! Collision-safe, non-redundant modern & domain vocabulary importer for
//! Apache-2.0 `SudachiDict` (`small_lex.csv`, `core_lex.csv`, `notcore_lex.csv`).
//!
//! Design invariants:
//! 1. Zero external dependencies (`std` only, `#![forbid(unsafe_code)]`),
//!    streaming multi-hundred-megabyte CSVs line-by-line while computing their
//!    exact SHA-256 digest for deterministic dictionary provenance labels.
//! 2. Zero collision with existing Mozc kanji homophones:
//!    - **Tier 1 (Truly OOV readings)**: `reading` absent from Mozc OSS, manual
//!      words, and `supplement.tsv`, AND `surface` absent from existing Mozc
//!      surfaces (preventing artificial secondary heteronym collisions in
//!      `word_heteronym_log_reading_prior` and `WorkContext::extract`), AND not
//!      a trivial 2-part concatenation `(r1 + r2, s1 + s2)` of existing common
//!      Mozc entries (`cost <= 9,500`, preserving fine-grained `WorkContext`
//!      term segmentation).
//!    - **Tier 2 (Kana-only Mozc readings -> modern brand/ASCII-mixed form)**:
//!      `reading` exists in Mozc ONLY as pure kana (`エスディージーズ`, `ワンオンワン`)
//!      and `surface` supplies the canonical mixed-case/alphanumeric orthography
//!      (`SDGs`, `1on1`, `Webカメラ`) at a conservative cost (`>= existing + 250`,
//!      clamped to `6,200..11,500`) so context-free defaults stay conservative
//!      while `Soh-LM` promotes the canonical brand form in context.
//!    - **Tier 3 (Energy-guarded secondary homophones, secondary readings &
//!      disambiguating proper/place compounds)**:
//!      Admits canonical non-redundant `(reading, surface)` pairs absent from Mozc
//!      whose `reading` and/or `surface` already exists in Mozc (plus `固有名詞`/`地名`
//!      2-part compounds where at least one constituent is non-rank-1 in Mozc by
//!      `>= 600` cost, such as `京丹波`, `中東欧`, `常磐大`), enforcing boundary-folded
//!      CRF energy floors (`>= existing_reading_min_energy + 1_100` and
//!      `>= existing_surface_min_energy + 1_000`) so context-free `B0+P+SysA` rank-1
//!      and existing words' `word_heteronym_log_reading_prior` remain mathematically
//!      invariant while lifting lattice recall for `WorkContext` and `Soh-LM`.
//! 3. Strict hygiene filters: excludes `人名` (surname/given-name clause-fusion
//!    hazards), pure-kana surfaces, lowercase/Titlecase/long-ALL-CAPS English
//!    glosses (`subscription`, `Graduate`, `COMMENT`), English ordinals (`1st`,
//!    `2nd`, `100th`), sokuon-assimilated stems (`れいがっ`), postal non-palatalized
//!    large-kana ghosts (`かみべっしよ`), untyped administrative-suffix aliases
//!    (`よしおか -> 吉岡村`), UniDic lemma reading mismatches (`check_kana_affix`),
//!    productive `-づくり -> -作り` fusions, and multi-bunsetsu phrase titles
//!    containing internal particles.

use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead};

use crate::sha256::Hasher;

/// Resolved Mozc `user_pos.def` category name for an admitted Sudachi row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SudachiPos {
    /// `名詞` (`名詞,一般,*,*,*,*,*`)
    Noun,
    /// `名詞サ変` (`名詞,サ変接続,*,*,*,*,*`)
    SahenNoun,
    /// `名詞形動` (`名詞,形容動詞語幹,*,*,*,*,*`)
    NaAdjStem,
    /// `固有名詞` (`名詞,固有名詞,一般,*,*,*,*`)
    ProperNoun,
    /// `地名` (`名詞,固有名詞,地域,一般,*,*,*`)
    PlaceName,
}

impl SudachiPos {
    pub fn user_pos_name(self) -> &'static str {
        match self {
            SudachiPos::Noun => "名詞",
            SudachiPos::SahenNoun => "名詞サ変",
            SudachiPos::NaAdjStem => "名詞形動",
            SudachiPos::ProperNoun => "固有名詞",
            SudachiPos::PlaceName => "地名",
        }
    }

    pub fn is_proper(self) -> bool {
        matches!(self, SudachiPos::ProperNoun | SudachiPos::PlaceName)
    }
}

/// Which Sudachi CSV tier a source file represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SudachiTier {
    Small,
    Core,
    NotCore,
}

impl SudachiTier {
    pub fn from_filename(name: &str) -> Self {
        if name.contains("small") {
            SudachiTier::Small
        } else if name.contains("notcore") {
            SudachiTier::NotCore
        } else {
            SudachiTier::Core
        }
    }
}

/// Pre-filtered candidate row kept in memory across streaming CSV passes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SudachiCandidate {
    pub reading: String,
    pub surface: String,
    pub pos: SudachiPos,
    pub tier: SudachiTier,
    /// Raw Sudachi cost (`1..=14_000`).
    pub raw_cost: i32,
    pub has_ascii_alnum: bool,
    /// True when `NormalizedForm` headword equals `surface` (or is empty),
    /// filtering out Kyujitai/archaic kanji and digit-mazegaki variants in Tier 3.
    pub is_canonical: bool,
}

/// Leading-kanji compound/stem cost minima and `small_lex.csv` `LeftId` (`語種`)
/// mora statistics streamed from `SudachiDict`, used to detect bound Sino-Japanese
/// (`漢語`) 1-kanji readings whose surface token is dominated by compounds or verbal
/// stems with a different reading (`経[きょう]` vs `経過[けいか]`/`経る[へる]`) without
/// penalizing free native kun-yomi (`和語`) standalone nouns (`境[さかい]` vs `境界[きょうかい]`)
/// or mono-reading kanji (`説[せつ]` vs `説明[せつめい]`).
#[derive(Clone, Debug, Default)]
pub struct SudachiLeadKanjiStats {
    pub lead_any_min: HashMap<char, i32>,
    pub lead_prefix_min: HashMap<(char, String), i32>,
    pub standalone_lids: HashMap<(char, String), Vec<u16>>,
    pub free_numeral_pairs: HashSet<(char, String)>,
    pub lid_1kanji_mora_stats: HashMap<u16, (u32, u32)>,
    pub affix_min: HashMap<(char, String), i32>,
    pub other_pos_pairs: HashSet<(char, String)>,
    pub disabled_nominal_pairs: HashSet<(char, String)>,
}

impl SudachiLeadKanjiStats {
    pub fn merge_from(&mut self, other: Self) {
        for (ch, cost) in other.lead_any_min {
            self.lead_any_min
                .entry(ch)
                .and_modify(|p| *p = (*p).min(cost))
                .or_insert(cost);
        }
        for (k, cost) in other.lead_prefix_min {
            self.lead_prefix_min
                .entry(k)
                .and_modify(|p| *p = (*p).min(cost))
                .or_insert(cost);
        }
        for (k, lids) in other.standalone_lids {
            let dst = self.standalone_lids.entry(k).or_default();
            for lid in lids {
                if !dst.contains(&lid) {
                    dst.push(lid);
                }
            }
        }
        self.free_numeral_pairs.extend(other.free_numeral_pairs);
        for (lid, (tot, ge3)) in other.lid_1kanji_mora_stats {
            let entry = self.lid_1kanji_mora_stats.entry(lid).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(tot);
            entry.1 = entry.1.saturating_add(ge3);
        }
        for (k, cost) in other.affix_min {
            self.affix_min
                .entry(k)
                .and_modify(|p| *p = (*p).min(cost))
                .or_insert(cost);
        }
        self.other_pos_pairs.extend(other.other_pos_pairs);
        self.disabled_nominal_pairs
            .extend(other.disabled_nominal_pairs);
    }
}

#[inline]
fn reading_mora_count(hira: &str) -> usize {
    hira.chars()
        .filter(|c| {
            !matches!(
                c,
                'ゃ' | 'ゅ' | 'ょ' | 'ゎ' | 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ'
            )
        })
        .count()
}

/// Summary returned after streaming one Sudachi CSV file.
#[derive(Clone, Debug)]
pub struct StreamedSudachiCsv {
    pub role: String,
    pub sha256: String,
    pub bytes: u64,
    pub rows_read: usize,
    pub candidates: Vec<SudachiCandidate>,
    /// Minimum positive standalone nominal (`名詞,普通名詞`/`数詞` or `代名詞`)
    /// unigram cost per `(1-kanji surface, hiragana reading)` in `small_lex.csv`.
    pub single_kanji_standalone: HashMap<(char, String), i32>,
    /// Minimum positive unigram cost across all POS rows in `small_lex.csv`
    /// per `(1-kanji surface, hiragana reading)`.
    pub single_kanji_any: HashMap<(char, String), i32>,
    pub lead_kanji_stats: SudachiLeadKanjiStats,
}

/// Summary of base Mozc entries for a single reading, used to classify Tier 1/2/3
/// and enforce boundary-folded standalone energy floors without retaining vectors.
#[derive(Clone, Copy, Debug)]
pub struct ExistingReadingSummary {
    pub all_pure_kana: bool,
    pub min_cost: i16,
    pub min_energy: i32,
}

/// Summary of base Mozc entries for a single surface, used to preserve
/// `word_heteronym_log_reading_prior` invariance on all existing Mozc entries.
#[derive(Clone, Copy, Debug)]
pub struct ExistingSurfaceSummary {
    pub min_cost: i16,
    pub min_energy: i32,
}

/// Streams a Sudachi CSV from `reader`, computing its exact raw-byte SHA-256
/// digest while retaining only hygiene-validated candidate rows.
pub fn stream_sudachi_csv<R: BufRead>(
    mut reader: R,
    role: &str,
    tier: SudachiTier,
) -> io::Result<StreamedSudachiCsv> {
    let mut hasher = Hasher::new();
    let mut raw_line: Vec<u8> = Vec::with_capacity(512);
    let mut fields: Vec<String> = Vec::with_capacity(20);
    let mut candidates: Vec<SudachiCandidate> = Vec::new();
    let mut single_kanji_standalone: HashMap<(char, String), i32> = HashMap::new();
    let mut single_kanji_any: HashMap<(char, String), i32> = HashMap::new();
    let mut lead_kanji_stats = SudachiLeadKanjiStats::default();
    let mut rows_read = 0usize;

    loop {
        raw_line.clear();
        let n = reader.read_until(b'\n', &mut raw_line)?;
        if n == 0 {
            break;
        }
        hasher.update(&raw_line);
        let Ok(line_str) = std::str::from_utf8(&raw_line) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid UTF-8 in Sudachi CSV",
            ));
        };
        let trimmed = line_str.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        if !split_csv_line(trimmed, &mut fields) || fields.len() < 13 {
            continue;
        }
        if rows_read == 0 && fields[0] == "IndexForm" {
            rows_read += 1;
            continue;
        }
        rows_read += 1;

        let Ok(scost) = fields[3].parse::<i32>() else {
            continue;
        };
        let kata_reading = fields[11].as_str();
        let reading = kata_to_hira(kata_reading);
        let is_core_place =
            tier == SudachiTier::Core && fields[6] == "固有名詞" && fields[7] == "地名";
        let max_rd_chars = if is_core_place { 16 } else { 18 };
        if !is_valid_hira_reading(&reading, max_rd_chars) {
            continue;
        }
        let rd_chars = reading.chars().count();
        let sp = surf_raw_peek(&fields[0], &fields[4]);
        let mut sc_iter = sp.chars();
        if let Some(ch) = sc_iter.next().filter(|&c| is_kanji(c)) {
            let next_opt = sc_iter.next();
            let is_num_kanji = "〇一二三四五六七八九十百千万億兆京".contains(ch);
            if next_opt.is_none() && tier == SudachiTier::Small && rd_chars <= 8 {
                let norm_head = fields[12].split(',').next().unwrap_or("");
                let is_canon = norm_head.is_empty() || norm_head == sp;
                let is_numeral = fields[5] == "名詞" && fields[6] == "数詞";
                let is_common_or_pron =
                    (fields[5] == "名詞" && fields[6] == "普通名詞") || fields[5] == "代名詞";
                if scost <= 0 {
                    if !is_num_kanji && is_common_or_pron && is_canon {
                        lead_kanji_stats
                            .disabled_nominal_pairs
                            .insert((ch, reading.clone()));
                    }
                } else {
                    let key = (ch, reading.clone());
                    single_kanji_any
                        .entry(key.clone())
                        .and_modify(|prev| *prev = (*prev).min(scost))
                        .or_insert(scost);
                    if is_common_or_pron || is_numeral {
                        single_kanji_standalone
                            .entry(key.clone())
                            .and_modify(|prev| *prev = (*prev).min(scost))
                            .or_insert(scost);
                        if is_common_or_pron {
                            if let Ok(lid) = fields[1].parse::<u16>() {
                                let lids = lead_kanji_stats.standalone_lids.entry(key).or_default();
                                if !lids.contains(&lid) {
                                    lids.push(lid);
                                }
                                if !is_num_kanji {
                                    let st = lead_kanji_stats
                                        .lid_1kanji_mora_stats
                                        .entry(lid)
                                        .or_insert((0, 0));
                                    st.0 += 1;
                                    if reading_mora_count(&reading) >= 3 {
                                        st.1 += 1;
                                    }
                                }
                            }
                        } else if is_num_kanji {
                            lead_kanji_stats.free_numeral_pairs.insert(key);
                        }
                    } else if !is_num_kanji {
                        if matches!(fields[5].as_str(), "接尾辞" | "接頭辞") && is_canon {
                            lead_kanji_stats
                                .affix_min
                                .entry(key)
                                .and_modify(|prev| *prev = (*prev).min(scost))
                                .or_insert(scost);
                        } else {
                            lead_kanji_stats.other_pos_pairs.insert(key);
                        }
                    }
                }
            }
            if scost > 0 {
                let surf_chars = sp.chars().count();
                let track_lead = (tier == SudachiTier::Small && surf_chars <= 4)
                    || (tier == SudachiTier::Core
                        && (2..=4).contains(&surf_chars)
                        && sp[ch.len_utf8()..]
                            .chars()
                            .all(|c| matches!(c, '\u{3041}'..='\u{3096}')));
                if track_lead {
                    lead_kanji_stats
                        .lead_any_min
                        .entry(ch)
                        .and_modify(|p| *p = (*p).min(scost))
                        .or_insert(scost);
                    let mut prefix_end = 0usize;
                    for (k, (_, rch)) in reading.char_indices().enumerate() {
                        if k >= 5 {
                            break;
                        }
                        prefix_end += rch.len_utf8();
                        lead_kanji_stats
                            .lead_prefix_min
                            .entry((ch, reading[..prefix_end].to_owned()))
                            .and_modify(|p| *p = (*p).min(scost))
                            .or_insert(scost);
                    }
                }
            }
        }
        if rd_chars < 3 {
            continue;
        }
        let Some(pos) = map_sudachi_pos(
            tier,
            &fields[5],
            &fields[6],
            &fields[7],
            &fields[8],
            scost,
            surf_raw_peek(&fields[0], &fields[4]),
            rd_chars,
        ) else {
            continue;
        };

        let surf_raw = if !fields[4].is_empty() {
            if !fields[0].is_empty() && !fields[0].eq_ignore_ascii_case(&fields[4]) {
                continue;
            }
            fields[4].as_str()
        } else {
            fields[0].as_str()
        };
        if reading.ends_with('っ') && !surf_raw.ends_with('っ') && !surf_raw.ends_with('ッ') {
            continue;
        }
        if reading.ends_with("づくり") && surf_raw.ends_with("作り") {
            continue;
        }
        if has_untyped_admin_suffix(surf_raw, &reading) {
            continue;
        }

        let brand = is_brand_ascii(surf_raw);
        let jp_ok = is_valid_jp_surface(
            surf_raw,
            &reading,
            kata_reading,
            pos.is_proper(),
            if rd_chars > 14 { 14 } else { 12 },
        );
        if !brand && !jp_ok {
            continue;
        }
        let has_ascii_alnum = brand || surf_raw.chars().any(|c| c.is_ascii_alphanumeric());
        let norm_head = fields[12].split(',').next().unwrap_or("");
        let is_canonical = norm_head.is_empty() || norm_head == surf_raw;
        candidates.push(SudachiCandidate {
            reading,
            surface: surf_raw.to_owned(),
            pos,
            tier,
            raw_cost: scost,
            has_ascii_alnum,
            is_canonical,
        });
    }

    let (sha256, bytes) = hasher.finish_hex();
    Ok(StreamedSudachiCsv {
        role: role.to_owned(),
        sha256,
        bytes,
        rows_read,
        candidates,
        single_kanji_standalone,
        single_kanji_any,
        lead_kanji_stats,
    })
}

/// Derives calibrated 1-kanji standalone reading-prior cost deltas (`>= 1_500`
/// Mozc cost units) from `SudachiDict` (`small_lex.csv` + inflected `core_lex.csv`
/// 1-kanji stems) across standalone `普通名詞`/`代名詞` frequencies and Sino-Japanese
/// (`漢語`) compound/stem reading aliasing, while preserving free native kun-yomi
/// (`和語`) standalone nouns and mono-reading kanji.
pub fn compute_1kanji_heteronym_priors(
    standalone: &HashMap<(char, String), i32>,
    any_pos: &HashMap<(char, String), i32>,
    lead_stats: &SudachiLeadKanjiStats,
    dict_1kanji_pairs: &HashSet<(char, String)>,
    dict_1kanji_nom_costs: &HashMap<(char, String), i16>,
) -> Vec<soh_core::dict::ranking::HeteronymReadingPrior> {
    let is_free_wago_lid = |lid: u16| -> bool {
        lead_stats
            .lid_1kanji_mora_stats
            .get(&lid)
            .is_some_and(|&(tot, ge3)| tot > 0 && u64::from(ge3) * 20 >= u64::from(tot) * 3)
    };
    let mut min_nom_by_kanji: HashMap<char, (i32, i32)> = HashMap::new();
    for (&(ch, _), &sc) in standalone {
        min_nom_by_kanji
            .entry(ch)
            .and_modify(|(m1, m2)| {
                if sc < *m1 {
                    *m2 = *m1;
                    *m1 = sc;
                } else if sc < *m2 {
                    *m2 = sc;
                }
            })
            .or_insert((sc, i32::MAX));
    }
    let mut out = Vec::new();
    for (ch, reading) in dict_1kanji_pairs {
        let key = (*ch, reading.clone());
        let nom_bounds = min_nom_by_kanji.get(ch).copied();
        let mut delta = if let Some((min_nom, _)) = nom_bounds {
            if let Some(&sc) = standalone.get(&key) {
                let raw = sc.saturating_sub(min_nom);
                if raw >= 1_500 {
                    raw.min(7_500) as u16
                } else {
                    0
                }
            } else if let Some(&any_sc) = any_pos.get(&key) {
                let raw = any_sc.saturating_sub(min_nom).max(0).saturating_add(1_800);
                if raw >= 2_200 {
                    raw.min(7_500) as u16
                } else {
                    0
                }
            } else {
                let raw = 13_000i32.saturating_sub(min_nom);
                if raw >= 1_500 {
                    raw.min(4_500) as u16
                } else {
                    0
                }
            }
        } else {
            0
        };
        let unambig_primary = standalone.get(&key).is_some_and(|&sc| {
            sc < 8_800
                && nom_bounds.is_some_and(|(m1, m2)| sc == m1 && m2.saturating_sub(m1) >= 1_500)
        });
        let is_free_standalone = reading_mora_count(reading) >= 3
            || unambig_primary
            || lead_stats.free_numeral_pairs.contains(&key)
            || lead_stats
                .standalone_lids
                .get(&key)
                .is_some_and(|lids| lids.iter().copied().any(is_free_wago_lid));
        if !is_free_standalone
            && dict_1kanji_nom_costs
                .get(&key)
                .is_some_and(|&mc| mc >= 5_000)
        {
            let st_c = standalone
                .get(&key)
                .or_else(|| any_pos.get(&key))
                .copied()
                .unwrap_or(11_000);
            if let Some(&any_lead) = lead_stats.lead_any_min.get(ch) {
                let prefix_c = lead_stats
                    .lead_prefix_min
                    .get(&key)
                    .copied()
                    .unwrap_or(st_c)
                    .min(st_c);
                let lead_gap = prefix_c.saturating_sub(any_lead);
                if lead_gap >= 1_500 {
                    delta = delta.max(st_c.saturating_sub(any_lead).min(7_500) as u16);
                }
            }
        }
        if delta > 0 {
            out.push(soh_core::dict::ranking::HeteronymReadingPrior {
                surface: *ch,
                reading: reading.clone(),
                delta_cost: delta,
            });
        }
    }
    out.sort_by(|a, b| {
        (a.surface as u32)
            .cmp(&(b.surface as u32))
            .then_with(|| a.reading.as_bytes().cmp(b.reading.as_bytes()))
    });
    out
}

/// Derives positive unigram cost offsets for compound-contaminated 1-kanji
/// `名詞,一般` (`1851`) secondary/affix-only readings in Mozc OSS by comparing
/// Mozc's reading gap against `SudachiDict` (`small_lex.csv`) standalone
/// `普通名詞`/`代名詞` reading gaps, preserving free native kun-yomi (`和語`),
/// `>= 3`-mora readings, numerals, and non-nominal/non-affix POS readings.
pub fn compute_1kanji_general_noun_cost_offsets(
    standalone: &HashMap<(char, String), i32>,
    lead_stats: &SudachiLeadKanjiStats,
    mozc_1851_costs: &HashMap<(char, String), i16>,
    mozc_nom_costs: &HashMap<(char, String), i16>,
) -> HashMap<(char, String), i32> {
    let is_num_kanji = |c: char| "〇一二三四五六七八九十百千万億兆京".contains(c);
    let is_free_wago_lid = |lid: u16| -> bool {
        lead_stats
            .lid_1kanji_mora_stats
            .get(&lid)
            .is_some_and(|&(tot, ge3)| tot > 0 && u64::from(ge3) * 20 >= u64::from(tot) * 3)
    };
    let mut sud_by_ch: HashMap<char, Vec<(i32, &str)>> = HashMap::new();
    for ((ch, r), &sc) in standalone {
        if !is_num_kanji(*ch) {
            sud_by_ch.entry(*ch).or_default().push((sc, r.as_str()));
        }
    }
    for list in sud_by_ch.values_mut() {
        list.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    }

    let mut offsets = HashMap::new();
    for (&(ch, ref r), &mc_i16) in mozc_1851_costs {
        if is_num_kanji(ch) {
            continue;
        }
        let Some(sud_list) = sud_by_ch.get(&ch) else {
            continue;
        };
        let s_min = sud_list[0].0;
        let mc = i32::from(mc_i16);
        let key = (ch, r.clone());
        let (eff_s_gap, bound_or_dis) = if let Some(&sc) = standalone.get(&key) {
            if reading_mora_count(r) >= 3
                || lead_stats
                    .standalone_lids
                    .get(&key)
                    .is_some_and(|lids| lids.iter().copied().any(is_free_wago_lid))
            {
                continue;
            }
            (sc.saturating_sub(s_min).min(7_500), false)
        } else if let Some(&aff_sc) = lead_stats
            .affix_min
            .get(&key)
            .filter(|_| !lead_stats.other_pos_pairs.contains(&key))
        {
            if reading_mora_count(r) >= 3 {
                continue;
            }
            (
                aff_sc
                    .saturating_sub(s_min)
                    .max(0)
                    .saturating_add(1_800)
                    .min(7_500),
                true,
            )
        } else if !lead_stats.other_pos_pairs.contains(&key) && mc <= 5_200 {
            if lead_stats.disabled_nominal_pairs.contains(&key) {
                (13_000i32.saturating_sub(s_min).clamp(0, 7_500), true)
            } else if reading_mora_count(r) <= 2 {
                (13_000i32.saturating_sub(s_min).clamp(0, 4_500), false)
            } else {
                continue;
            }
        } else {
            continue;
        };

        if eff_s_gap < 3_100 {
            continue;
        }
        let sc_self = standalone.get(&key).copied().unwrap_or(i32::MAX);
        let mut ref_mc: Option<i32> = None;
        for &(sc_ref, r_ref) in sud_list {
            if r_ref == r.as_str() || sc_ref >= sc_self {
                continue;
            }
            let ref_key = (ch, r_ref.to_owned());
            if let Some(&c_ref) = mozc_1851_costs
                .get(&ref_key)
                .or_else(|| mozc_nom_costs.get(&ref_key))
            {
                let c_ref = i32::from(c_ref);
                ref_mc = Some(ref_mc.map_or(c_ref, |prev| prev.min(c_ref)));
            }
        }
        let Some(ref_mc) = ref_mc.filter(|&rm| rm <= mc + 500) else {
            continue;
        };
        let m_gap = (mc - ref_mc).max(0);
        if eff_s_gap - m_gap < 2_400 {
            continue;
        }
        let target_gap = if bound_or_dis {
            eff_s_gap
        } else {
            (eff_s_gap * 68) / 100
        };
        let cap = if bound_or_dis { 4_600 } else { 3_400 };
        let offset = (target_gap - m_gap).clamp(0, cap);
        if offset > 0 {
            offsets.insert(key, offset);
        }
    }
    offsets
}

/// Resolves streamed Sudachi candidates against the base Mozc lexicon and
/// returns deterministic `(reading, surface, pos, calibrated_cost)` tuples
/// ready to be converted into `PartEntry` records.
pub fn select_collision_safe_entries(
    batches: &[Vec<SudachiCandidate>],
    existing_readings: &HashMap<String, ExistingReadingSummary>,
    existing_surfaces: &HashMap<String, ExistingSurfaceSummary>,
    mozc_pair_costs: &HashMap<(String, String), i16>,
    pos_boundary_overhead: &HashMap<SudachiPos, i32>,
) -> Vec<(String, String, SudachiPos, i16)> {
    let mut sudachi_readings_by_surface: HashMap<&str, HashSet<&str>> = HashMap::new();
    for batch in batches {
        for cand in batch {
            sudachi_readings_by_surface
                .entry(cand.surface.as_str())
                .or_default()
                .insert(cand.reading.as_str());
        }
    }

    let mut chosen: HashMap<(String, String), (SudachiPos, i16)> = HashMap::new();
    let mut upsert = |reading: &str, surface: &str, pos: SudachiPos, cost: i16| {
        let key = (reading.to_owned(), surface.to_owned());
        match chosen.get_mut(&key) {
            Some(prev) if cost < prev.1 => *prev = (pos, cost),
            None => {
                chosen.insert(key, (pos, cost));
            }
            _ => {}
        }
    };

    for batch in batches {
        for cand in batch {
            if mozc_pair_costs.contains_key(&(cand.reading.clone(), cand.surface.clone())) {
                continue;
            }
            if has_palatalized_sibling(
                &cand.surface,
                &cand.reading,
                &sudachi_readings_by_surface,
                mozc_pair_costs,
            ) {
                continue;
            }

            let rd_chars = cand.reading.chars().count();
            let rd_chars_i32 = rd_chars as i32;
            let legacy_len_and_tier_ok = {
                let min_len = if cand.pos.is_proper() { 5 } else { 4 };
                let tier_ok = match cand.pos {
                    SudachiPos::ProperNoun => {
                        cand.tier != SudachiTier::NotCore || cand.raw_cost <= 9_000
                    }
                    SudachiPos::PlaceName => cand.tier != SudachiTier::NotCore,
                    _ => true,
                };
                (min_len..=14).contains(&rd_chars) && tier_ok
            };

            let existing_r = existing_readings.get(&cand.reading);
            let existing_s = existing_surfaces.get(&cand.surface);

            // Tier 2: reading exists in Mozc ONLY as pure kana, and Sudachi
            // supplies a brand / ASCII-mixed surface (`SDGs`, `1on1`).
            if let Some(er) = existing_r {
                if cand.has_ascii_alnum && er.all_pure_kana && legacy_len_and_tier_ok {
                    let t2_cost = (i32::from(er.min_cost) + 250).clamp(6_200, 11_500) as i16;
                    upsert(&cand.reading, &cand.surface, cand.pos, t2_cost);
                    continue;
                }
            }

            let two_part_gap = if !cand.has_ascii_alnum {
                min_two_part_mozc_homophone_gap(
                    &cand.reading,
                    &cand.surface,
                    existing_readings,
                    mozc_pair_costs,
                )
            } else {
                None
            };

            // Tier 1: truly OOV reading & truly OOV surface under legacy length/tier
            // bounds (preserves 100% of v0.6.0 Tier-1 admissions and cost curve).
            if existing_r.is_none()
                && existing_s.is_none()
                && two_part_gap.is_none()
                && legacy_len_and_tier_ok
            {
                let scaled =
                    (7_800 + (cand.raw_cost - 5_000).max(0) / 6 + 600 * (rd_chars_i32 - 4).max(0))
                        .clamp(7_800, 12_000) as i16;
                upsert(&cand.reading, &cand.surface, cand.pos, scaled);
                continue;
            }

            // Tier 3: energy-guarded secondary homophones, secondary readings,
            // short (`3..=4`-char) / `NotCore` expansions, and disambiguating
            // 2-part proper/place compounds (`京丹波`, `中東欧`, `常磐大`).
            if !is_eligible_tier3_surface(cand, rd_chars) {
                continue;
            }

            let mut cost_i32 =
                (7_400 + (cand.raw_cost - 5_000).max(0) / 5 + 450 * (rd_chars_i32 - 4).max(0))
                    .clamp(7_200, 12_000);

            if let Some((min_gap, min_two_part_base_cost)) = two_part_gap {
                // Only admit a 2-part Mozc concatenation when it is a pure-kanji
                // proper/place noun (or attested institutional/facility compound
                // such as `神川中学校`) whose constituent(s) trail Mozc's rank-1
                // homophones (`min_gap >= 250` for institutional suffixes, `>= 600`
                // for general proper/place compounds).
                let pure_kanji = cand.surface.chars().all(is_kanji);
                let is_inst = has_institutional_or_place_suffix(&cand.surface);
                let ok_2part = if is_inst {
                    cand.pos.is_proper() && pure_kanji && min_gap >= 250 && cand.raw_cost <= 17_500
                } else {
                    cand.pos.is_proper() && pure_kanji && min_gap >= 600 && cand.raw_cost <= 11_500
                };
                if !ok_2part {
                    continue;
                }
                let margin_2part = if is_inst { 1_050 } else { 1_500 };
                cost_i32 = if is_inst {
                    (min_two_part_base_cost + margin_2part).clamp(7_400, 12_800)
                } else {
                    cost_i32.max(min_two_part_base_cost + margin_2part)
                };
            }

            let b_sud = pos_boundary_overhead.get(&cand.pos).copied().unwrap_or(0);
            if let Some(er) = existing_r {
                let floor_r = (er.min_energy + 1_100 - b_sud).max(i32::from(er.min_cost) + 1_100);
                cost_i32 = cost_i32.max(floor_r);
            }
            if let Some(es) = existing_s {
                let floor_s = (es.min_energy + 1_000 - b_sud).max(i32::from(es.min_cost) + 1_000);
                cost_i32 = cost_i32.max(floor_s);
            }
            if cost_i32 > 13_200 {
                continue;
            }
            upsert(&cand.reading, &cand.surface, cand.pos, cost_i32 as i16);
        }
    }

    let mut out: Vec<(String, String, SudachiPos, i16)> = chosen
        .into_iter()
        .map(|((r, s), (pos, c))| (r, s, pos, c))
        .collect();
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

/// Returns `Some((min_homophone_gap, min_two_part_rank1_sum))` when `(reading, surface)`
/// can be decomposed into two existing common Mozc pairs `(r1, s1) + (r2, s2)`
/// (`cost <= 9,500`), where `min_homophone_gap = (c1 - min_cost[r1]) + (c2 - min_cost[r2])`.
fn min_two_part_mozc_homophone_gap(
    reading: &str,
    surface: &str,
    existing_readings: &HashMap<String, ExistingReadingSummary>,
    mozc_pair_costs: &HashMap<(String, String), i16>,
) -> Option<(i32, i32)> {
    let mut best: Option<(i32, i32)> = None;
    for (r_idx, _) in reading.char_indices().skip(1) {
        let r1 = &reading[..r_idx];
        let r2 = &reading[r_idx..];
        let (Some(er1), Some(er2)) = (existing_readings.get(r1), existing_readings.get(r2)) else {
            continue;
        };
        for (s_idx, _) in surface.char_indices().skip(1) {
            let s1 = &surface[..s_idx];
            let s2 = &surface[s_idx..];
            let (Some(&c1), Some(&c2)) = (
                mozc_pair_costs.get(&(r1.to_owned(), s1.to_owned())),
                mozc_pair_costs.get(&(r2.to_owned(), s2.to_owned())),
            ) else {
                continue;
            };
            if c1 <= 9_500 && c2 <= 9_500 {
                let gap = (i32::from(c1) - i32::from(er1.min_cost)).max(0)
                    + (i32::from(c2) - i32::from(er2.min_cost)).max(0);
                let base_sum = i32::from(er1.min_cost) + i32::from(er2.min_cost);
                if best.is_none_or(|(prev_gap, _)| gap < prev_gap) {
                    best = Some((gap, base_sum));
                }
            }
        }
    }
    best
}

fn has_palatalized_sibling(
    surface: &str,
    reading: &str,
    sudachi_readings_by_surface: &HashMap<&str, HashSet<&str>>,
    mozc_pair_costs: &HashMap<(String, String), i16>,
) -> bool {
    let sibs = sudachi_readings_by_surface.get(surface);
    for (big, small) in [('や', 'ゃ'), ('ゆ', 'ゅ'), ('よ', 'ょ'), ('つ', 'っ')] {
        if !reading.contains(big) {
            continue;
        }
        for (b_idx, ch) in reading.char_indices() {
            if ch != big {
                continue;
            }
            let mut alt = String::with_capacity(reading.len());
            alt.push_str(&reading[..b_idx]);
            alt.push(small);
            alt.push_str(&reading[b_idx + ch.len_utf8()..]);
            if sibs.is_some_and(|set| set.contains(alt.as_str()))
                || mozc_pair_costs.contains_key(&(alt, surface.to_owned()))
            {
                return true;
            }
        }
    }
    false
}

fn is_eligible_tier3_surface(cand: &SudachiCandidate, rd_chars: usize) -> bool {
    if cand.reading.starts_with('ぢ') || cand.reading.starts_with('づ') {
        return false;
    }
    if is_brand_ascii(&cand.surface) {
        return rd_chars >= 4;
    }
    if !cand.is_canonical && !cand.has_ascii_alnum {
        return false;
    }
    // Skip digit+kanji variants (`1次選考`, `1級`) already composed by Mozc numeral rules.
    if cand.surface.chars().any(|c| c.is_ascii_digit()) {
        return false;
    }
    let kanji_cnt = cand.surface.chars().filter(|&c| is_kanji(c)).count();
    if kanji_cnt == 0 {
        return false;
    }
    let pure_kanji = cand.surface.chars().all(is_kanji);
    if rd_chars <= 4 && !pure_kanji {
        let allowed_4char_brand = rd_chars == 4
            && cand.has_ascii_alnum
            && [
                "Web", "Mac", "Win", "Net", "App", "Git", "Pro", "Air", "Pay",
            ]
            .iter()
            .any(|p| cand.surface.starts_with(p));
        if !allowed_4char_brand {
            return false;
        }
    }
    let kata_cnt = cand.surface.chars().filter(|&c| is_kata(c)).count();
    !(kata_cnt > 0 && kanji_cnt < 2 && kata_cnt < 3)
}

/// Minimal RFC-4180 single-line CSV field splitter supporting quoted fields and
/// escaped `""` quotes without external crates.
fn split_csv_line(line: &str, out: &mut Vec<String>) -> bool {
    out.clear();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let n = bytes.len();
    loop {
        if i < n && bytes[i] == b'"' {
            i += 1;
            let start = i;
            let mut field = String::new();
            let mut chunk_start = start;
            let mut closed = false;
            while i < n {
                if bytes[i] == b'"' {
                    field.push_str(&line[chunk_start..i]);
                    if i + 1 < n && bytes[i + 1] == b'"' {
                        field.push('"');
                        i += 2;
                        chunk_start = i;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            if !closed {
                return false;
            }
            out.push(field);
            if i == n {
                break;
            }
            if bytes[i] != b',' {
                return false;
            }
            i += 1;
        } else {
            let start = i;
            while i < n && bytes[i] != b',' {
                i += 1;
            }
            out.push(line[start..i].to_owned());
            if i == n {
                break;
            }
            i += 1;
        }
    }
    true
}

fn has_institutional_or_place_suffix(surf: &str) -> bool {
    [
        "中学校",
        "高等学校",
        "高校",
        "小学校",
        "大学",
        "大学院",
        "学園",
        "病院",
        "美術館",
        "博物館",
        "競技場",
        "神社",
        "寺院",
        "空港",
        "市役所",
        "区役所",
        "町役場",
    ]
    .iter()
    .any(|suf| surf.ends_with(suf) && surf.len() > suf.len())
}

fn surf_raw_peek<'a>(idx_form: &'a str, headword: &'a str) -> &'a str {
    if !headword.is_empty() {
        headword
    } else {
        idx_form
    }
}

#[allow(clippy::too_many_arguments)]
fn map_sudachi_pos(
    tier: SudachiTier,
    pos1: &str,
    pos2: &str,
    pos3: &str,
    pos4: &str,
    scost: i32,
    surf: &str,
    rd_chars: usize,
) -> Option<SudachiPos> {
    if pos1 != "名詞" {
        return None;
    }
    // Only extend `max_scost` beyond the base hygiene ceiling for attested C-mode
    // institutional/facility compounds (`神川中学校` = 15,035, `国立競技場` = 16,069),
    // preventing bulk `notcore_lex.csv` entertainment titles from bloating the lattice.
    let inst_allowance = if rd_chars >= 6 && has_institutional_or_place_suffix(surf) {
        ((rd_chars.saturating_sub(4) as i32) * 900).min(5_000)
    } else {
        0
    };
    match pos2 {
        "普通名詞" => {
            let max_scost = (13_500 + inst_allowance).min(17_800);
            if !(1..=max_scost).contains(&scost) {
                return None;
            }
            match pos3 {
                "一般" => Some(SudachiPos::Noun),
                "サ変可能" | "サ変形状詞可能" => Some(SudachiPos::SahenNoun),
                "形状詞可能" => Some(SudachiPos::NaAdjStem),
                _ => None,
            }
        }
        "固有名詞" => match pos3 {
            "一般" => {
                let base_max = match tier {
                    SudachiTier::Small | SudachiTier::Core => 13_500,
                    SudachiTier::NotCore => 12_800,
                };
                let max_scost = (base_max + inst_allowance).min(17_800);
                (1..=max_scost)
                    .contains(&scost)
                    .then_some(SudachiPos::ProperNoun)
            }
            "地名" => {
                let place_max = (12_500 + inst_allowance).min(17_500);
                let ok = (pos4 == "国" && (1..=14_000).contains(&scost))
                    || (pos4 == "一般" && (1..=place_max).contains(&scost));
                ok.then_some(SudachiPos::PlaceName)
            }
            _ => None,
        },
        _ => None,
    }
}

pub fn kata_to_hira(s: &str) -> String {
    s.chars()
        .map(|c| {
            let cp = c as u32;
            if (0x30A1..=0x30F6).contains(&cp) {
                char::from_u32(cp - 0x60).unwrap_or(c)
            } else if c == '\u{FF5E}' {
                '\u{301C}'
            } else {
                c
            }
        })
        .collect()
}

pub fn is_hira(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c)
}

pub fn is_kata(c: char) -> bool {
    ('\u{30A1}'..='\u{30F6}').contains(&c) || matches!(c, 'ー' | '・')
}

pub fn is_pure_kana(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| is_hira(c) || is_kata(c))
}

fn is_kanji(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

fn is_valid_hira_reading(s: &str, max_chars: usize) -> bool {
    if s.is_empty() || s.starts_with('ー') {
        return false;
    }
    let count = s.chars().count();
    count <= max_chars && s.chars().all(|c| is_hira(c) || c == 'ー')
}

fn has_untyped_admin_suffix(surf: &str, rd: &str) -> bool {
    let Some(last) = surf.chars().next_back() else {
        return false;
    };
    if surf.chars().count() < 3 {
        return false;
    }
    match last {
        '村' => !rd.ends_with("むら") && !rd.ends_with("そん"),
        '町' => !rd.ends_with("まち") && !rd.ends_with("ちょう"),
        '市' => !rd.ends_with('し') && !rd.ends_with("いち"),
        '県' => !rd.ends_with("けん"),
        '区' => !rd.ends_with('く'),
        '駅' => !rd.ends_with("えき"),
        _ => false,
    }
}

fn is_english_ordinal(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    for suf in ["st", "nd", "rd", "th"] {
        if let Some(num) = lower.strip_suffix(suf) {
            if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

fn is_brand_ascii(s: &str) -> bool {
    let len = s.len();
    if !(3..=18).contains(&len) || !s.is_ascii() || is_english_ordinal(s) {
        return false;
    }
    let bytes = s.as_bytes();
    if !bytes[0].is_ascii_alphanumeric() || !bytes[len - 1].is_ascii_alphanumeric() {
        return false;
    }
    if !bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'+'))
    {
        return false;
    }
    let uppers = bytes.iter().filter(|&&b| b.is_ascii_uppercase()).count();
    let lowers = bytes.iter().filter(|&&b| b.is_ascii_lowercase()).count();
    let has_digit = bytes.iter().any(|&b| b.is_ascii_digit());
    let has_alpha = bytes.iter().any(|&b| b.is_ascii_alphabetic());
    if !has_alpha {
        return false;
    }
    if lowers == 0 && !has_digit {
        return (3..=4).contains(&len) && uppers == len;
    }
    let internal_upper = bytes
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
    let mixed_acronym = uppers >= 2 && lowers >= 1;
    (has_digit && has_alpha) || internal_upper || mixed_acronym
}

fn check_kana_affix(surf: &str, rd: &str) -> bool {
    let mut lead = String::new();
    for c in surf.chars() {
        if c == '・' {
            return true;
        }
        if is_hira(c) || ('\u{30A1}'..='\u{30F6}').contains(&c) || c == 'ー' {
            lead.push_str(&kata_to_hira(&c.to_string()));
        } else {
            break;
        }
    }
    if !lead.is_empty() && !rd.starts_with(&lead) {
        return false;
    }

    let mut trail_rev: Vec<char> = Vec::new();
    for c in surf.chars().rev() {
        if c == '・' {
            return true;
        }
        if is_hira(c) || ('\u{30A1}'..='\u{30F6}').contains(&c) || c == 'ー' {
            for hc in kata_to_hira(&c.to_string()).chars() {
                trail_rev.push(hc);
            }
        } else {
            break;
        }
    }
    if !trail_rev.is_empty() {
        trail_rev.reverse();
        let trail: String = trail_rev.into_iter().collect();
        if !rd.ends_with(&trail) {
            return false;
        }
    }
    true
}

fn is_trail_particle(c: char) -> bool {
    matches!(
        c,
        'は' | 'が' | 'を' | 'に' | 'へ' | 'で' | 'と' | 'も' | 'の' | 'や' | 'か' | 'ね' | 'よ'
    )
}

fn is_valid_jp_surface(
    s: &str,
    rd: &str,
    kata_rd: &str,
    is_proper: bool,
    max_surf_chars: usize,
) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if !(2..=max_surf_chars).contains(&chars.len()) || s == rd || s == kata_rd {
        return false;
    }
    if is_pure_kana(s) || !check_kana_affix(s, rd) {
        return false;
    }
    let first = chars[0];
    let last = *chars.last().unwrap_or(&first);
    if matches!(first, '〆' | '々' | 'ー' | '・') || is_trail_particle(last) {
        return false;
    }
    if !chars
        .iter()
        .all(|&c| is_kanji(c) || is_hira(c) || is_kata(c) || c.is_ascii_alphanumeric())
    {
        return false;
    }
    let hira_cnt = chars.iter().filter(|&&c| is_hira(c)).count();
    if (is_proper && hira_cnt > 0) || hira_cnt > 2 || is_hira(first) {
        return false;
    }
    if !is_proper && hira_cnt > 0 {
        for i in 1..chars.len().saturating_sub(1) {
            if matches!(chars[i], 'の' | 'を' | 'は' | 'が' | 'と' | 'や')
                && is_kanji(chars[i - 1])
                && is_kanji(chars[i + 1])
            {
                return false;
            }
        }
    }
    let has_k = chars.iter().any(|&c| is_kanji(c));
    if !has_k {
        let has_ascii_alpha = chars.iter().any(|&c| c.is_ascii_alphabetic());
        let has_kt = chars.iter().any(|&c| is_kata(c));
        if !(has_ascii_alpha && has_kt) {
            return false;
        }
    }
    if first.is_ascii_alphabetic() && (chars.len() < 2 || !chars[1].is_ascii_alphanumeric()) {
        return false;
    }
    let ascii_part: String = chars
        .iter()
        .copied()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    if !ascii_part.is_empty() {
        let a_up = ascii_part
            .chars()
            .filter(|c| c.is_ascii_uppercase())
            .count();
        let a_dig = ascii_part.chars().filter(|c| c.is_ascii_digit()).count();
        let allowed_prefix = matches!(
            ascii_part.as_str(),
            "Web" | "Mac" | "Win" | "Net" | "App" | "Git" | "Pro" | "Air" | "Pay" | "Line"
        );
        if !(a_up >= 2 || a_dig >= 1 || allowed_prefix) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn csv_splitter_handles_quoted_commas_and_escaped_quotes() {
        let mut fields = Vec::new();
        assert!(split_csv_line(
            r#"web会議,5144,5144,9777,Web会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ,"ウェブ会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ",*,A,"web/会議",*,*,*"#,
            &mut fields
        ));
        assert_eq!(fields[0], "web会議");
        assert_eq!(fields[4], "Web会議");
        assert_eq!(fields[11], "ウェブカイギ");
        assert_eq!(
            fields[12],
            "ウェブ会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ"
        );
    }

    #[test]
    fn filters_hygiene_hazards_and_preserves_collision_safe_tier1_tier2_tier3() {
        let csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
ai推論,5145,5145,9920,AI推論,名詞,普通名詞,サ変可能,*,*,*,エーアイスイロン,
sdgs,5144,5144,5000,SDGs,名詞,普通名詞,一般,*,*,*,エスディージーズ,
1on1,5144,5144,9000,,名詞,普通名詞,一般,*,*,*,ワンオンワン,
web会議,5144,5144,9777,Web会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ,\"ウェブ会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ\"
霊山寺,5146,5146,10500,霊山寺,名詞,固有名詞,一般,*,*,*,レイザンジ,霊山寺
京丹波,5147,5147,9219,京丹波,名詞,固有名詞,地名,一般,*,*,キョウタンバ,京丹波
神川中学校,4792,5146,15035,,名詞,固有名詞,一般,*,*,*,カミカワチュウガッコウ,
吉岡,5147,5147,10000,吉岡村,名詞,固有名詞,地名,一般,*,*,ヨシオカ,吉岡村
一擧,5144,5144,6754,一擧,名詞,普通名詞,一般,*,*,*,イッキョ,\"一挙,名詞,普通名詞,一般,*,*,*,イッキョ\"
subscription,5144,5144,5000,subscription,名詞,普通名詞,一般,*,*,*,サブスクリプション,
comment,5145,5145,5000,COMMENT,名詞,普通名詞,サ変可能,*,*,*,コメント,
2nd,5144,5144,3854,2nd,名詞,普通名詞,一般,*,*,*,セカンド,
命の奇跡,5146,5146,8000,命の奇跡,名詞,固有名詞,一般,*,*,*,イノチノキセキ,
一般の寡夫,5144,5144,12000,一般の寡夫,名詞,普通名詞,一般,*,*,*,イッパンノカフ,一般の寡夫
霊学,5144,5144,7000,霊学,名詞,普通名詞,一般,*,*,*,レイガッ,
クラブ関係者,5144,5144,8500,クラブ関係者,名詞,普通名詞,一般,*,*,*,クラブカンケイシャ,
水ナスビ,5144,5144,7840,,名詞,普通名詞,一般,*,*,*,ミズナス,
";
        let streamed = stream_sudachi_csv(
            Cursor::new(csv.as_bytes()),
            "sudachi-test.csv",
            SudachiTier::NotCore,
        )
        .unwrap();
        assert_eq!(streamed.sha256, crate::sha256::hex_digest(csv.as_bytes()));

        let mut existing_readings = HashMap::new();
        existing_readings.insert(
            "えすでぃーじーず".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: true,
                min_cost: 6_000,
                min_energy: 7_500,
            },
        );
        existing_readings.insert(
            "わんおんわん".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: true,
                min_cost: 6_200,
                min_energy: 7_700,
            },
        );
        existing_readings.insert(
            "うぇぶかいぎ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 6_100,
                min_energy: 7_600,
            },
        );
        existing_readings.insert(
            "いっきょ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_800,
                min_energy: 6_300,
            },
        );
        existing_readings.insert(
            "くらぶ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: true,
                min_cost: 4_500,
                min_energy: 6_000,
            },
        );
        existing_readings.insert(
            "かんけいしゃ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_800,
                min_energy: 6_300,
            },
        );
        existing_readings.insert(
            "きょう".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 3_100,
                min_energy: 4_600,
            },
        );
        existing_readings.insert(
            "たんば".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 5_200,
                min_energy: 6_700,
            },
        );
        existing_readings.insert(
            "かみかわ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_836,
                min_energy: 6_336,
            },
        );
        existing_readings.insert(
            "ちゅうがっこう".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_195,
                min_energy: 5_695,
            },
        );

        let mut existing_surfaces = HashMap::new();
        existing_surfaces.insert(
            "霊山寺".to_owned(),
            ExistingSurfaceSummary {
                min_cost: 7_200,
                min_energy: 9_100,
            },
        );

        let mut mozc_pair_costs = HashMap::new();
        mozc_pair_costs.insert(("くらぶ".to_owned(), "クラブ".to_owned()), 4_500);
        mozc_pair_costs.insert(("かんけいしゃ".to_owned(), "関係者".to_owned()), 4_800);
        mozc_pair_costs.insert(("きょう".to_owned(), "今日".to_owned()), 3_100);
        mozc_pair_costs.insert(("きょう".to_owned(), "京".to_owned()), 7_500);
        mozc_pair_costs.insert(("たんば".to_owned(), "丹波".to_owned()), 5_200);
        mozc_pair_costs.insert(("かみかわ".to_owned(), "上川".to_owned()), 4_836);
        mozc_pair_costs.insert(("かみかわ".to_owned(), "神川".to_owned()), 5_293);
        mozc_pair_costs.insert(("ちゅうがっこう".to_owned(), "中学校".to_owned()), 4_195);
        mozc_pair_costs.insert(("りょうぜんじ".to_owned(), "霊山寺".to_owned()), 7_200);
        mozc_pair_costs.insert(("うぇぶかいぎ".to_owned(), "ウェブ会議".to_owned()), 6_100);

        let mut pos_overhead = HashMap::new();
        pos_overhead.insert(SudachiPos::Noun, 1_500);
        pos_overhead.insert(SudachiPos::SahenNoun, 1_500);
        pos_overhead.insert(SudachiPos::ProperNoun, 1_900);
        pos_overhead.insert(SudachiPos::PlaceName, 1_900);

        let selected = select_collision_safe_entries(
            &[streamed.candidates],
            &existing_readings,
            &existing_surfaces,
            &mozc_pair_costs,
            &pos_overhead,
        );
        let pairs: Vec<(&str, &str)> = selected
            .iter()
            .map(|(r, s, _, _)| (r.as_str(), s.as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("うぇぶかいぎ", "Web会議"),
                ("えすでぃーじーず", "SDGs"),
                ("えーあいすいろん", "AI推論"),
                ("かみかわちゅうがっこう", "神川中学校"),
                ("きょうたんば", "京丹波"),
                ("れいざんじ", "霊山寺"),
                ("わんおんわん", "1on1"),
            ]
        );
        // Verify Tier-3 energy floors on `Web会議` and `霊山寺`.
        let web_cost = selected
            .iter()
            .find(|(_, s, _, _)| s == "Web会議")
            .unwrap()
            .3;
        assert!(i32::from(web_cost) + 1_500 >= 7_600 + 1_050);
        let reizan_cost = selected
            .iter()
            .find(|(_, s, _, _)| s == "霊山寺")
            .unwrap()
            .3;
        assert!(i32::from(reizan_cost) >= 7_200 + 1_000);
    }

    #[test]
    fn heteronym_priors_penalize_kango_aliasing_without_poisoning_wago_or_monoreading() {
        let csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
境,5142,5142,7013,境,名詞,普通名詞,一般,*,*,*,サカイ,境
境,5146,5146,10145,境,名詞,普通名詞,一般,*,*,*,キョウ,境
境界,5146,5146,4629,境界,名詞,普通名詞,一般,*,*,*,キョウカイ,境界
直,5146,5146,7237,直,名詞,普通名詞,一般,*,*,*,ジカ,直
直,5142,5142,9157,直,名詞,普通名詞,一般,*,*,*,アタイ,直
直後,5146,5146,4270,直後,名詞,普通名詞,一般,*,*,*,チョクゴ,直後
漁,5146,5146,7072,漁,名詞,普通名詞,一般,*,*,*,リョウ,漁
漁場,5146,5146,4509,漁場,名詞,普通名詞,一般,*,*,*,ギョバ,漁場
格,5146,5146,7518,格,名詞,普通名詞,一般,*,*,*,カク,格
格好,5146,5146,3525,格好,名詞,普通名詞,一般,*,*,*,カッコウ,格好
経,5146,5146,6320,経,名詞,普通名詞,一般,*,*,*,キョウ,経
経,5146,5146,7193,経,名詞,普通名詞,一般,*,*,*,ケイ,経
経緯,5146,5146,4376,経緯,名詞,普通名詞,一般,*,*,*,ケイイ,経緯
凶,5146,5146,7615,凶,名詞,普通名詞,一般,*,*,*,キョウ,凶
凶作,5146,5146,7384,凶作,名詞,普通名詞,一般,*,*,*,キョウサク,凶作
芋,5142,5142,7501,芋,名詞,普通名詞,一般,*,*,*,イモ,芋
芋虫,5142,5142,7380,芋虫,名詞,普通名詞,一般,*,*,*,イモムシ,芋虫
三,4964,4964,4000,三,名詞,数詞,*,*,*,*,サン,三
三日月,5142,5142,2000,三日月,名詞,普通名詞,一般,*,*,*,ミカヅキ,三日月
";
        let streamed =
            stream_sudachi_csv(csv.as_bytes(), "sudachi-small_lex.csv", SudachiTier::Small)
                .expect("stream synthetic small_lex");
        let mut pairs = HashSet::new();
        let mut nom_costs = HashMap::new();
        for (ch, rd, mc) in [
            ('境', "さかい", 5237i16),
            ('境', "きょう", 5563),
            ('直', "じか", 5440),
            ('漁', "りょう", 5743),
            ('格', "かく", 5166),
            ('経', "きょう", 5187),
            ('経', "けい", 5270),
            ('凶', "きょう", 5173),
            ('芋', "いも", 5069),
            ('三', "さん", 5100),
        ] {
            pairs.insert((ch, rd.to_owned()));
            nom_costs.insert((ch, rd.to_owned()), mc);
        }
        let priors = compute_1kanji_heteronym_priors(
            &streamed.single_kanji_standalone,
            &streamed.single_kanji_any,
            &streamed.lead_kanji_stats,
            &pairs,
            &nom_costs,
        );
        let delta_of = |ch: char, rd: &str| -> u16 {
            priors
                .iter()
                .find(|p| p.surface == ch && p.reading == rd)
                .map_or(0, |p| p.delta_cost)
        };
        assert_eq!(
            delta_of('境', "さかい"),
            0,
            "free native wago `境[さかい]` must not be penalized by compound `境界[きょうかい]`"
        );
        assert_eq!(
            delta_of('直', "じか"),
            0,
            "unambiguous primary standalone `直[じか]` must not be penalized by `直後[ちょくご]`"
        );
        assert_eq!(
            delta_of('漁', "りょう"),
            0,
            "unambiguous primary standalone `漁[りょう]` must not be penalized by `漁場[ぎょば]`"
        );
        assert_eq!(
            delta_of('格', "かく"),
            0,
            "unambiguous primary standalone `格[かく]` must not be penalized by `格好[かっこう]`"
        );
        assert_eq!(
            delta_of('境', "きょう"),
            3132,
            "bound Sino-Japanese `境[きょう]` receives exact standalone log-odds delta (`10145 - 7013`)"
        );
        assert_eq!(
            delta_of('経', "きょう"),
            1944,
            "ambiguous Sino-Japanese `経[きょう]` (`経[けい]=7193`, gap 873 < 1500) receives lead_gap delta against `経緯[けいい]`"
        );
        assert_eq!(
            delta_of('経', "けい"),
            0,
            "`経[けい]` matches dominant compound reading `経緯[けいい]` (`lead_gap == 0`, `sc - min_nom < 1500`)"
        );
        assert_eq!(
            delta_of('凶', "きょう"),
            0,
            "mono-reading `凶[きょう]` (`凶作[きょうさく]`, `lead_gap == 0`) must not receive reading-blind penalty"
        );
        assert_eq!(
            delta_of('芋', "いも"),
            0,
            "mono-reading `芋[いも]` (`芋虫[いもむし]`, `lead_gap == 0`) must not receive reading-blind penalty"
        );
        assert_eq!(
            delta_of('三', "さん"),
            0,
            "standard numeral `三[さん]` must remain exempt from cross-word lead_gap"
        );

        // Minimal 2-row CSV without any >= 3-mora witness row still preserves 2-mora wago `稲[いね]`.
        let tiny_csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
稲,5142,5142,7410,稲,名詞,普通名詞,一般,*,*,*,イネ,稲
稲作,5146,5146,4322,稲作,名詞,普通名詞,一般,*,*,*,イナサク,稲作
";
        let tiny = stream_sudachi_csv(
            tiny_csv.as_bytes(),
            "sudachi-small_lex.csv",
            SudachiTier::Small,
        )
        .expect("stream tiny 2-row small_lex");
        let tiny_pairs = HashSet::from([('稲', "いね".to_owned())]);
        let tiny_costs = HashMap::from([(('稲', "いね".to_owned()), 5244i16)]);
        let tiny_priors = compute_1kanji_heteronym_priors(
            &tiny.single_kanji_standalone,
            &tiny.single_kanji_any,
            &tiny.lead_kanji_stats,
            &tiny_pairs,
            &tiny_costs,
        );
        assert!(
            tiny_priors.is_empty(),
            "2-mora primary standalone `稲[いね]` must remain unpenalized even without >= 3-mora LeftId witnesses: {tiny_priors:?}"
        );
    }

    #[test]
    fn general_noun_1kanji_cost_offsets_calibrate_compound_contaminated_readings() {
        let csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
頭,5142,5142,5817,頭,名詞,普通名詞,一般,*,*,*,アタマ,頭
頭,5142,5142,8384,頭,名詞,普通名詞,一般,*,*,*,カシラ,頭
頭,5146,5146,11097,頭,名詞,普通名詞,一般,*,*,*,ズ,頭
頭,-1,-1,-1,頭,名詞,普通名詞,一般,*,*,*,ツムリ,頭
車,5142,5142,6547,車,名詞,普通名詞,一般,*,*,*,クルマ,車
車,5854,5854,8762,車,接尾辞,名詞的,一般,*,*,*,シャ,車
氷,5142,5142,7400,氷,名詞,普通名詞,一般,*,*,*,コオリ,氷
境,5142,5142,7013,境,名詞,普通名詞,一般,*,*,*,サカイ,境
即,8,8,6692,即,副詞,*,*,*,*,*,ソク,即
三,4964,4964,4000,三,名詞,数詞,*,*,*,*,サン,三
三,4964,4964,9500,三,名詞,数詞,*,*,*,*,ミ,三
";
        let streamed =
            stream_sudachi_csv(csv.as_bytes(), "sudachi-small_lex.csv", SudachiTier::Small)
                .expect("stream synthetic small_lex");
        let mozc_1851 = HashMap::from([
            (('頭', "あたま".to_owned()), 4290i16),
            (('頭', "かしら".to_owned()), 4289),
            (('頭', "ず".to_owned()), 4487),
            (('頭', "つむり".to_owned()), 4493),
            (('車', "くるま".to_owned()), 3636),
            (('車', "しゃ".to_owned()), 3682),
            (('氷', "こおり".to_owned()), 4642),
            (('氷', "ひょう".to_owned()), 4748),
            (('境', "さかい".to_owned()), 5237),
            (('三', "み".to_owned()), 4500),
        ]);
        let offsets = compute_1kanji_general_noun_cost_offsets(
            &streamed.single_kanji_standalone,
            &streamed.lead_kanji_stats,
            &mozc_1851,
            &mozc_1851,
        );
        // A_nom: 頭[ず] (s_gap=5280, ref=4289, m_gap=198, target=3590 -> +3392)
        assert_eq!(offsets.get(&('頭', "ず".to_owned())), Some(&3_392));
        // B_aff: 車[しゃ] (s_gap=4015, ref=3636, m_gap=46, target=4015 -> +3969)
        assert_eq!(offsets.get(&('車', "しゃ".to_owned())), Some(&3_969));
        // C_dis: 頭[つむり] (disabled nominal, s_gap=7183, m_gap=204 -> capped +4600)
        assert_eq!(offsets.get(&('頭', "つむり".to_owned())), Some(&4_600));
        // C_una: 氷[ひょう] (unattested <=2-mora <=5200, s_gap=4500, m_gap=106 -> +2954)
        assert_eq!(offsets.get(&('氷', "ひょう".to_owned())), Some(&2_954));
        // Exemptions: primary readings, >=3-mora free wago, and numerals are untouched
        assert!(!offsets.contains_key(&('頭', "あたま".to_owned())));
        assert!(!offsets.contains_key(&('頭', "かしら".to_owned())));
        assert!(!offsets.contains_key(&('車', "くるま".to_owned())));
        assert!(!offsets.contains_key(&('境', "さかい".to_owned())));
        assert!(!offsets.contains_key(&('三', "み".to_owned())));
    }
}
