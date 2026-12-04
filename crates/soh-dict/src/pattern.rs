//! A small pattern matcher for the rule files of the Mozc data.
//!
//! `segmenter.def`, `boundary.def` and `dictionary_filter.tsv` hold regular
//! expressions that upstream applies with Python's `re`. They use a small
//! part of that syntax, and the workspace uses no external crates, so that
//! part is implemented here: literals, `.`, classes (`[さ-そ]`, `[^,]`),
//! groups with alternatives (`(a|b)`, `(?:a|b)`), the quantifiers `*`, `+`
//! and `?`, and the anchors `^` and `$`. Anything else is refused when the
//! pattern is parsed, so a rule this matcher would misread stops the
//! conversion instead of changing the dictionary silently.

#[derive(Clone, Debug, PartialEq, Eq)]
enum Node {
    Char(char),
    Any,
    Class {
        negated: bool,
        ranges: Vec<(char, char)>,
    },
    Start,
    End,
    /// Alternatives, each a sequence.
    Group(Vec<Vec<Node>>),
    Repeat {
        node: Box<Node>,
        min: u32,
        max: Option<u32>,
    },
}

/// Why a pattern was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatternError {
    /// Syntax this matcher does not implement (`{2,3}`, `\d`, look-around,
    /// back-references, flags).
    Unsupported,
    /// Unbalanced parentheses or brackets, or a quantifier with nothing to
    /// repeat.
    Malformed,
}

/// A parsed pattern.
#[derive(Clone, Debug)]
pub struct Pattern {
    alternatives: Vec<Vec<Node>>,
}

struct Parser<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
}

impl Parser<'_> {
    /// Alternatives up to the end of the pattern or a closing parenthesis.
    fn alternatives(&mut self) -> Result<Vec<Vec<Node>>, PatternError> {
        let mut alternatives = vec![Vec::new()];
        while let Some(&c) = self.chars.peek() {
            if c == ')' {
                break;
            }
            self.chars.next();
            let node = match c {
                '|' => {
                    alternatives.push(Vec::new());
                    continue;
                }
                '*' | '+' | '?' => {
                    let sequence = alternatives.last_mut().ok_or(PatternError::Malformed)?;
                    let repeated = sequence.pop().ok_or(PatternError::Malformed)?;
                    if matches!(repeated, Node::Start | Node::End | Node::Repeat { .. }) {
                        // `a**`, `a*?` and `^*` are not needed and easy to
                        // misread.
                        return Err(PatternError::Unsupported);
                    }
                    let (min, max) = match c {
                        '*' => (0, None),
                        '+' => (1, None),
                        _ => (0, Some(1)),
                    };
                    Node::Repeat {
                        node: Box::new(repeated),
                        min,
                        max,
                    }
                }
                '(' => {
                    if self.chars.peek() == Some(&'?') {
                        self.chars.next();
                        if self.chars.next() != Some(':') {
                            return Err(PatternError::Unsupported);
                        }
                    }
                    let inner = self.alternatives()?;
                    if self.chars.next() != Some(')') {
                        return Err(PatternError::Malformed);
                    }
                    Node::Group(inner)
                }
                '[' => self.class()?,
                '.' => Node::Any,
                '^' => Node::Start,
                '$' => Node::End,
                '\\' => match self.chars.next() {
                    // An escaped punctuation character is that character.
                    Some(escaped) if escaped.is_ascii_punctuation() => Node::Char(escaped),
                    Some(_) => return Err(PatternError::Unsupported),
                    None => return Err(PatternError::Malformed),
                },
                '{' | '}' | ']' => return Err(PatternError::Unsupported),
                other => Node::Char(other),
            };
            alternatives
                .last_mut()
                .ok_or(PatternError::Malformed)?
                .push(node);
        }
        Ok(alternatives)
    }

    /// A class, after its opening bracket.
    fn class(&mut self) -> Result<Node, PatternError> {
        let negated = self.chars.peek() == Some(&'^');
        if negated {
            self.chars.next();
        }
        let mut ranges = Vec::new();
        loop {
            let first = match self.chars.next() {
                None => return Err(PatternError::Malformed),
                Some(']') if !ranges.is_empty() => break,
                Some('\\') | Some('[') => return Err(PatternError::Unsupported),
                Some(c) => c,
            };
            if self.chars.peek() == Some(&'-') {
                self.chars.next();
                match self.chars.next() {
                    None => return Err(PatternError::Malformed),
                    // `[a-]`: a literal hyphen at the end.
                    Some(']') => {
                        ranges.push((first, first));
                        ranges.push(('-', '-'));
                        break;
                    }
                    Some(last) if last >= first => ranges.push((first, last)),
                    Some(_) => return Err(PatternError::Malformed),
                }
            } else {
                ranges.push((first, first));
            }
        }
        Ok(Node::Class { negated, ranges })
    }
}

impl Pattern {
    pub fn parse(pattern: &str) -> Result<Pattern, PatternError> {
        let mut parser = Parser {
            chars: pattern.chars().peekable(),
        };
        let alternatives = parser.alternatives()?;
        if parser.chars.next().is_some() {
            // A closing parenthesis without an opening one.
            return Err(PatternError::Malformed);
        }
        Ok(Pattern { alternatives })
    }

    /// True when the pattern matches at the start of `text`, wherever the
    /// match ends (Python's `re.match`).
    pub fn matches_start(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        self.alternatives
            .iter()
            .any(|sequence| match_sequence(sequence, &chars, 0, &mut |_| true))
    }

    /// True when the pattern matches all of `text` (Python's
    /// `re.fullmatch`).
    pub fn matches_all(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        let end = chars.len();
        self.alternatives
            .iter()
            .any(|sequence| match_sequence(sequence, &chars, 0, &mut |at| at == end))
    }
}

/// Matches `sequence` at `at` and then asks `then` about the position after
/// it, backtracking through every way the sequence can match.
fn match_sequence(
    sequence: &[Node],
    text: &[char],
    at: usize,
    then: &mut dyn FnMut(usize) -> bool,
) -> bool {
    let Some((node, rest)) = sequence.split_first() else {
        return then(at);
    };
    let one = |accepts: &dyn Fn(char) -> bool, then: &mut dyn FnMut(usize) -> bool| {
        text.get(at).is_some_and(|&c| accepts(c)) && match_sequence(rest, text, at + 1, then)
    };
    match node {
        Node::Char(expected) => one(&|c| c == *expected, then),
        Node::Any => one(&|c| c != '\n', then),
        Node::Class { negated, ranges } => one(
            &|c| ranges.iter().any(|&(first, last)| first <= c && c <= last) != *negated,
            then,
        ),
        Node::Start => at == 0 && match_sequence(rest, text, at, then),
        Node::End => at == text.len() && match_sequence(rest, text, at, then),
        Node::Group(alternatives) => alternatives.iter().any(|alternative| {
            match_sequence(alternative, text, at, &mut |after| {
                match_sequence(rest, text, after, then)
            })
        }),
        Node::Repeat { node, min, max } => match_repeat(node, *min, *max, 0, rest, text, at, then),
    }
}

/// Greedy repetition: one more round first, then the rest of the sequence.
#[allow(clippy::too_many_arguments)]
fn match_repeat(
    node: &Node,
    min: u32,
    max: Option<u32>,
    done: u32,
    rest: &[Node],
    text: &[char],
    at: usize,
    then: &mut dyn FnMut(usize) -> bool,
) -> bool {
    if max.is_none_or(|max| done < max) {
        let again = match_sequence(std::slice::from_ref(node), text, at, &mut |after| {
            // A round that consumes nothing would repeat forever.
            after > at && match_repeat(node, min, max, done + 1, rest, text, after, then)
        });
        if again {
            return true;
        }
    }
    done >= min && match_sequence(rest, text, at, then)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn start(pattern: &str, text: &str) -> bool {
        Pattern::parse(pattern).unwrap().matches_start(text)
    }

    fn all(pattern: &str, text: &str) -> bool {
        Pattern::parse(pattern).unwrap().matches_all(text)
    }

    #[test]
    fn literals_and_anchors() {
        assert!(start("名詞,数", "名詞,数,アラビア数字,*,*,*,*"));
        assert!(start("^名詞,数", "名詞,数,*"));
        assert!(!start("名詞,数", "代名詞,数"));
        assert!(!start("名詞,数,", "名詞,数"));
        assert!(start("", "anything"));
        assert!(all("おみ", "おみ"));
        assert!(!all("おみ", "おみや"));
        assert!(!all("おみ", "お"));
        assert!(start("a$", "a"));
        assert!(!start("a$", "ab"));
        assert!(!start("b^a", "ba"));
    }

    #[test]
    fn groups_and_alternatives() {
        let pattern = "名詞,数,(アラビア数字|漢数字)";
        assert!(start(pattern, "名詞,数,アラビア数字,*"));
        assert!(start(pattern, "名詞,数,漢数字,*,*,*,万"));
        assert!(!start(pattern, "名詞,数,区切り文字,*"));
        assert!(start("^(助動詞|動詞),", "動詞,自立"));
        assert!(start("^(助動詞|動詞),", "助動詞,*"));
        assert!(!start("^(助動詞|動詞),", "形容詞,自立"));
        // An alternative that is a prefix of another must still let the
        // longer one match.
        assert!(all("(あ|あい)う", "あいう"));
        assert!(all("(?:,|$)", ""));
        assert!(all("(?:,|$)", ","));
        assert!(all("a|bc", "bc"));
        assert!(!all("a|bc", "ab"));
        assert!(all("よね([づず]げ|ずけ)んし", "よねづげんし"));
        assert!(all("よね([づず]げ|ずけ)んし", "よねずけんし"));
        assert!(!all("よね([づず]げ|ずけ)んし", "よねづけんし"));
    }

    #[test]
    fn classes_and_quantifiers() {
        // The wildcard of the rule files: one or more characters that are
        // not a comma.
        let field = "動詞,[^,]+,[^,]+,(あげる|上げる)";
        assert!(start(field, "動詞,非自立,*,上げる"));
        assert!(!start(field, "動詞,,*,上げる"));
        assert!(!start(field, "動詞,非自立,上げる"));
        assert!(all("みいだ[さ-そ].*", "みいださ"));
        assert!(all("みいだ[さ-そ].*", "みいだしました"));
        assert!(!all("みいだ[さ-そ].*", "みいだか"));
        assert!(all("のろける?", "のろけ"));
        assert!(all("のろける?", "のろける"));
        assert!(!all("のろける?", "のろけるる"));
        assert!(all("a*", ""));
        assert!(all("a*b", "aaab"));
        assert!(all("(ab)+", "ababab"));
        assert!(!all("(ab)+", ""));
        assert!(all("[a-c-]+", "a-c"));
        // Backtracking out of a greedy repetition.
        assert!(all(".*a", "banana"));
        assert!(all("[^,]+,x", "ab,x"));
        // A repetition of something that can match nothing ends.
        assert!(all("(a?)*b", "aab"));
        assert!(all("\\.", "."));
        assert!(!all("\\.", "a"));
    }

    #[test]
    fn syntax_outside_the_supported_part_is_refused() {
        for pattern in [
            "a{2}",
            "\\d+",
            "(?=a)",
            "(?i)a",
            "a**",
            "a*?",
            "[[:alpha:]]",
            "[\\d]",
            "a]",
        ] {
            assert_eq!(
                Pattern::parse(pattern).err(),
                Some(PatternError::Unsupported),
                "{pattern}"
            );
        }
        for pattern in ["(a", "a)", "[a", "*a", "a|*", "[]", "[z-a]", "a\\"] {
            assert_eq!(
                Pattern::parse(pattern).err(),
                Some(PatternError::Malformed),
                "{pattern}"
            );
        }
    }
}
