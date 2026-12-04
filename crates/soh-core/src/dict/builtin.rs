//! The built-in synthetic dictionary: the neutral text source compiled into
//! the crate (see `data/README.md` for where it comes from).
//!
//! The text is compiled to an image when an engine is created, with the same
//! compiler that produces dictionary files, so the built-in engine and an
//! engine opened from a file run exactly the same code on the same layout.

use super::compile::{compile, CompileError, Compiled, Source};

pub const META: &str = include_str!("../../data/builtin/meta.tsv");
pub const ENTRIES: &str = include_str!("../../data/builtin/entries.tsv");
pub const CONNECTION: &str = include_str!("../../data/builtin/connection.tsv");
pub const BOUNDARY: &str = include_str!("../../data/builtin/boundary.tsv");

const ENTRY_TEXTS: &[&str] = &[ENTRIES];

/// The built-in source in the neutral text form.
pub fn source() -> Source<'static> {
    Source {
        meta: META,
        entries: ENTRY_TEXTS,
        connection: CONNECTION,
        boundary: BOUNDARY,
    }
}

/// Compiles the built-in source.
pub fn compiled() -> Result<Compiled, CompileError> {
    compile(&source())
}

/// The image of the built-in dictionary.
pub fn image() -> Result<Vec<u8>, CompileError> {
    compiled().map(|compiled| compiled.image)
}

#[cfg(test)]
mod tests {
    use super::super::{Dictionary, Image, IndexKind};
    use super::*;

    #[test]
    fn the_builtin_source_compiles_and_passes_the_deep_check() {
        let compiled = compiled().expect("the embedded source is well formed");
        assert_eq!(compiled.stats.merged, 0, "no entry is written twice");
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.verify(), Ok(()));
        assert_eq!(dictionary.entry_count() as usize, compiled.stats.entries);
        assert!(dictionary.label().starts_with("soh-builtin"));
        // `Dictionary::builtin` did not fall back to the empty dictionary.
        assert_eq!(Dictionary::builtin().label(), dictionary.label());
    }

    #[test]
    fn builtin_keeps_the_homophones_of_suru() {
        // 「刷る」 must stay available: the homophone case is handled by
        // costs, never by removing a valid word.
        let dictionary = Dictionary::builtin();
        let view = dictionary.view();
        let key = view.find(IndexKind::Reading, "する").unwrap();
        let mut surfaces = Vec::new();
        view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
            surfaces.push(view.entry_surface(entry));
        });
        assert_eq!(surfaces.first(), Some(&"する"));
        assert!(surfaces.contains(&"刷る"));
    }
}
