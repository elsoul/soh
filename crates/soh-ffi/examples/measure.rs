//! Measures the core through the C ABI: engine creation, resident memory,
//! and the time of the calls a host makes while the user types and converts.
//!
//! ```text
//! cargo run --release -p soh-ffi --example measure -- [--dictionary FILE]
//!     [--rounds N] [--show]
//! ```
//!
//! Without `--dictionary` the built-in synthetic dictionary is used. The
//! keys that are typed are the sample sentences below, written for this
//! program; nothing is read from the user. `--show` also prints what the
//! samples convert to, for a look at the result on a given dictionary.
//!
//! The numbers describe this program on the machine it runs on: one process,
//! one thread, the calls made back to back. They are not the latency a user
//! sees from a key press to the screen, and they are only comparable between
//! runs made under the same conditions (build profile, machine, dictionary,
//! whether the dictionary file was in the file cache).

use std::process::{Command, ExitCode};
use std::ptr;
use std::time::{Duration, Instant};

use soh_ffi::{
    soh_engine_dictionary_label, soh_engine_free, soh_engine_new, soh_engine_new_with_dictionary,
    soh_session_candidate, soh_session_free, soh_session_handle_key, soh_session_new,
    soh_session_segment, SohCandidate, SohEngine, SohKeyEvent, SohResponse, SohSegment, SohSession,
    SohStr, SOH_ABI_VERSION, SOH_KEY_CHAR, SOH_KEY_ENTER, SOH_KEY_LEFT, SOH_KEY_RIGHT,
    SOH_KEY_SPACE, SOH_MOD_SHIFT, SOH_STATE_CONVERTING, SOH_STATUS_OK,
};

/// Sample sentences as the keys a user would type. Synthetic.
const SHORT: &[&str] = &[
    "kyouhaishaniiku",
    "kousuruhitsuyougaaru",
    "watashinonamaehanakanodesu",
    "nihongonyuuryoku",
    "arigatougozaimasu",
    "ashitahaamegafurukamoshirenai",
    "3ko500endesu",
    "2026nen11gatu29nitinikaigigaarimasu",
    "kisyanokisyagakisyadekisyasuru",
    "niwanihaniwaniwatorigairu",
    "henyo",
    "kanji",
];

/// Sentences of 60 to 80 kana.
const LONG: &[&str] = &[
    "konobunshouhanagaibunshouwohenkansurutokinojikanwohakarutamenikaitamonodesu,dekirudakeshizennnanihongoninaruyounishiteimasu.",
    "senshuunokaigidehanashiattakekkawoshiryounimatomete,kankeishazen'innniashitanoyuugatamadenime-rudeokuruyoteidesu.",
    "konpyu-ta-denihongowonyuuryokusurutokiha,yomiwoutikondekarakanakanjihenkanwotsukattehyoukiwoerabimasu.",
    "atarashiisofutowotsukuttanode,jikannnoarutokinitameshitemite,kizuitakotogaarebaoshietekudasarutotasukarimasu.",
];

struct Options {
    dictionary: Option<String>,
    rounds: usize,
    show: bool,
}

fn parse_options() -> Result<Options, String> {
    let mut options = Options {
        dictionary: None,
        rounds: 20,
        show: false,
    };
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--show" => options.show = true,
            "--dictionary" => {
                options.dictionary = Some(arguments.next().ok_or("--dictionary needs a file")?);
            }
            "--rounds" => {
                options.rounds = arguments
                    .next()
                    .and_then(|value| value.parse().ok())
                    .filter(|&rounds| rounds > 0)
                    .ok_or("--rounds needs a positive number")?;
            }
            other => return Err(format!("unknown option {other}")),
        }
    }
    Ok(options)
}

fn text(s: SohStr) -> String {
    if s.len_bytes == 0 || s.ptr.is_null() {
        return String::new();
    }
    // SAFETY: the string was lent by a live engine or session and is copied
    // before the next call on it.
    let bytes = unsafe { std::slice::from_raw_parts(s.ptr, s.len_bytes) };
    String::from_utf8_lossy(bytes).into_owned()
}

fn create_engine(dictionary: Option<&str>) -> Result<(*mut SohEngine, Duration), String> {
    let mut engine: *mut SohEngine = ptr::null_mut();
    let start = Instant::now();
    // SAFETY: the path bytes are readable and `engine` is a writable slot.
    let status = unsafe {
        match dictionary {
            Some(path) => soh_engine_new_with_dictionary(
                SOH_ABI_VERSION,
                path.as_ptr(),
                path.len(),
                &mut engine,
            ),
            None => soh_engine_new(SOH_ABI_VERSION, &mut engine),
        }
    };
    let elapsed = start.elapsed();
    if status != SOH_STATUS_OK || engine.is_null() {
        return Err(format!("engine creation returned status {status}"));
    }
    Ok((engine, elapsed))
}

/// Resident memory of this process in kilobytes, as `ps` reports it.
fn resident_kilobytes() -> Option<u64> {
    let output = Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    String::from_utf8_lossy(&output.stdout).trim().parse().ok()
}

fn key(
    session: *mut SohSession,
    kind: u32,
    codepoint: u32,
    modifiers: u32,
) -> (SohResponse, Duration) {
    let event = SohKeyEvent {
        kind,
        codepoint,
        modifiers,
    };
    let mut response = SohResponse::ZERO;
    let start = Instant::now();
    // SAFETY: live session, readable event, writable response.
    let status = unsafe { soh_session_handle_key(session, &event, &mut response) };
    let elapsed = start.elapsed();
    assert_eq!(
        status, SOH_STATUS_OK,
        "a key of the samples is always accepted"
    );
    (response, elapsed)
}

#[derive(Default)]
struct Timings {
    typing: Vec<Duration>,
    convert: Vec<Duration>,
    shrink: Vec<Duration>,
    extend: Vec<Duration>,
    step: Vec<Duration>,
    focus: Vec<Duration>,
    commit: Vec<Duration>,
}

fn median_and_max(samples: &mut [Duration]) -> (f64, f64) {
    samples.sort_unstable();
    let milliseconds = |d: Duration| d.as_secs_f64() * 1000.0;
    let median = samples.get(samples.len() / 2).copied().unwrap_or_default();
    let max = samples.last().copied().unwrap_or_default();
    (milliseconds(median), milliseconds(max))
}

/// Types one sample, converts it, and makes the calls of a user who looks at
/// the result: a shrink and an extend of the first segment, a step through
/// the candidates, a move of the focus, and the commit.
fn run_sample(engine: *const SohEngine, keys: &str, timings: &mut Timings) -> (u32, u32, String) {
    let mut session: *mut SohSession = ptr::null_mut();
    // SAFETY: live engine, writable slot.
    let status = unsafe { soh_session_new(engine, &mut session) };
    assert_eq!(status, SOH_STATUS_OK);
    let mut reading_units = 0;
    for c in keys.chars() {
        let (typed, elapsed) = key(session, SOH_KEY_CHAR, c as u32, 0);
        timings.typing.push(elapsed);
        reading_units = typed.preedit_len_utf16;
    }
    let (converted, elapsed) = key(session, SOH_KEY_SPACE, 0, 0);
    timings.convert.push(elapsed);
    assert_eq!(converted.state, SOH_STATE_CONVERTING);
    let mut shown: Vec<String> = Vec::new();
    for index in 0..converted.segment_count {
        let mut segment = SohSegment::ZERO;
        // SAFETY: live session, writable segment.
        if unsafe { soh_session_segment(session, index, &mut segment) } == SOH_STATUS_OK {
            shown.push(text(segment.text));
        }
    }
    let (_, elapsed) = key(session, SOH_KEY_LEFT, 0, SOH_MOD_SHIFT);
    timings.shrink.push(elapsed);
    let (_, elapsed) = key(session, SOH_KEY_RIGHT, 0, SOH_MOD_SHIFT);
    timings.extend.push(elapsed);
    let (stepped, elapsed) = key(session, SOH_KEY_SPACE, 0, 0);
    timings.step.push(elapsed);
    // Read the list as a host that shows it would.
    for index in 0..stepped.candidate_count.min(9) {
        let mut candidate = SohCandidate::ZERO;
        // SAFETY: live session, writable candidate.
        unsafe { soh_session_candidate(session, index, &mut candidate) };
    }
    let (_, elapsed) = key(session, SOH_KEY_RIGHT, 0, 0);
    timings.focus.push(elapsed);
    let (_, elapsed) = key(session, SOH_KEY_ENTER, 0, 0);
    timings.commit.push(elapsed);
    // SAFETY: the session is live and freed exactly once.
    unsafe { soh_session_free(session) };
    (reading_units, converted.segment_count, shown.join("｜"))
}

fn report(name: &str, samples: &[&str], engine: *const SohEngine, options: &Options) {
    println!(
        "\n{name}: {} samples, {} rounds each",
        samples.len(),
        options.rounds
    );
    println!(
        "keys  kana  segments  convert ms (median / max)  shrink ms  extend ms  focus ms (max)"
    );
    let mut all = Timings::default();
    for keys in samples {
        let mut timings = Timings::default();
        let mut shape = (0, 0, String::new());
        for _ in 0..options.rounds {
            shape = run_sample(engine, keys, &mut timings);
        }
        let convert = median_and_max(&mut timings.convert);
        let shrink = median_and_max(&mut timings.shrink);
        let extend = median_and_max(&mut timings.extend);
        let focus = median_and_max(&mut timings.focus);
        println!(
            "{:4}  {:4}  {:8}  {:8.3} / {:8.3}       {:8.3}   {:8.3}   {:8.3}",
            keys.chars().count(),
            shape.0,
            shape.1,
            convert.0,
            convert.1,
            shrink.0,
            extend.0,
            focus.1
        );
        if options.show {
            println!("      {}", shape.2);
        }
        all.typing.append(&mut timings.typing);
        all.convert.append(&mut timings.convert);
        all.shrink.append(&mut timings.shrink);
        all.extend.append(&mut timings.extend);
        all.step.append(&mut timings.step);
        all.focus.append(&mut timings.focus);
        all.commit.append(&mut timings.commit);
    }
    println!("all {name} samples, ms (median / max):");
    for (call, samples) in [
        ("one typed key", &mut all.typing),
        ("Space (convert)", &mut all.convert),
        ("Shift+Left (shrink)", &mut all.shrink),
        ("Shift+Right (extend)", &mut all.extend),
        ("Space (next candidate)", &mut all.step),
        ("Right (focus, new list)", &mut all.focus),
        ("Enter (commit)", &mut all.commit),
    ] {
        let (median, max) = median_and_max(samples);
        println!("  {call:24} {median:8.4} / {max:8.4}");
    }
}

fn main() -> ExitCode {
    let options = match parse_options() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("error: {message}");
            return ExitCode::from(2);
        }
    };
    println!(
        "build: {}",
        if cfg!(debug_assertions) {
            "debug (not for measuring)"
        } else {
            "release"
        }
    );
    let before = resident_kilobytes();

    // Engine creation, several times: the first one may read the dictionary
    // from the disk, the later ones from the file cache.
    let mut creations: Vec<f64> = Vec::new();
    let mut engine: *mut SohEngine = ptr::null_mut();
    for round in 0..5 {
        match create_engine(options.dictionary.as_deref()) {
            Ok((created, elapsed)) => {
                creations.push(elapsed.as_secs_f64() * 1000.0);
                if round == 4 {
                    engine = created;
                } else {
                    // SAFETY: the engine is live and freed exactly once.
                    unsafe { soh_engine_free(created) };
                }
            }
            Err(message) => {
                eprintln!("error: {message}");
                return ExitCode::from(1);
            }
        }
    }
    let mut label = SohStr::EMPTY;
    // SAFETY: live engine, writable string.
    unsafe { soh_engine_dictionary_label(engine, &mut label) };
    println!("dictionary: {}", text(label));
    if let Some(path) = &options.dictionary {
        if let Ok(metadata) = std::fs::metadata(path) {
            println!("dictionary file: {} bytes", metadata.len());
        }
    }
    let creations: Vec<String> = creations.iter().map(|ms| format!("{ms:.1}")).collect();
    println!(
        "engine creation, 5 times in a row, ms: {}",
        creations.join(", ")
    );
    if let (Some(before), Some(after)) = (before, resident_kilobytes()) {
        println!(
            "resident memory: {before} kB before the first engine, {after} kB with one engine"
        );
    }

    report("short", SHORT, engine, &options);
    report("long (60 to 80 kana)", LONG, engine, &options);

    // The longest reading that is searched: 256 kana, as words the
    // dictionary knows (きょうはいしゃにいく is 10 kana: 25 times, and 6
    // more), and as one repeated kana.
    let words = format!("{}kyouhaishi", "kyouhaishaniiku".repeat(25));
    let same = "ka".repeat(256);
    report("256 kana", &[&words, &same], engine, &options);

    if let Some(after) = resident_kilobytes() {
        println!("\nresident memory at the end: {after} kB");
    }
    // SAFETY: the engine is live and freed exactly once.
    unsafe { soh_engine_free(engine) };
    ExitCode::SUCCESS
}
