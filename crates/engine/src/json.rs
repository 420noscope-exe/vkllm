//! Incremental JSON validator used to constrain generation (`format: "json"`).
//!
//! The sampler proposes a token; we feed its bytes to a copy of the parser
//! state and reject it if the result can't be the prefix of a JSON object.
//! Whitespace runs are capped so a constrained model can't stall forever.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ctx {
    Object,
    Array,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Before the top-level value.
    Start,
    /// A value is expected (after ':' or '[' or ',').
    Value,
    /// After '{' or ',' in an object: a key (or '}' right after '{').
    Key { allow_close: bool },
    /// After a key: ':'.
    Colon,
    /// After a complete value inside a container: ',' or the closer.
    After,
    /// Inside a string (key or value).
    Str { key: bool, escape: Escape },
    Num(Num),
    /// Partway through `true` / `false` / `null`: remaining bytes.
    Lit { word: &'static [u8], at: u8 },
    /// The top-level value is complete.
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Escape {
    None,
    Backslash,
    /// Remaining hex digits of a \uXXXX escape.
    Hex(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Num {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    E,
    ESign,
    Exp,
}

/// Incremental JSON parser state; [`JsonState::feed`] advances it one byte.
#[derive(Debug, Clone)]
pub struct JsonState {
    stack: Vec<Ctx>,
    mode: Mode,
    /// Pending UTF-8 continuation bytes inside a string.
    utf8_left: u8,
    ws_run: u16,
}

const MAX_WS: u16 = 24;
const MAX_DEPTH: usize = 64;

impl Default for JsonState {
    fn default() -> Self {
        JsonState { stack: Vec::new(), mode: Mode::Start, utf8_left: 0, ws_run: 0 }
    }
}

impl JsonState {
    /// Whether a complete top-level value has been read.
    pub fn is_done(&self) -> bool {
        self.mode == Mode::Done
    }

    /// Would these bytes keep the text a valid JSON prefix? Doesn't change `self`.
    pub fn accepts(&self, bytes: &[u8]) -> bool {
        let mut s = self.clone();
        bytes.iter().all(|&b| s.feed(b))
    }

    /// Feeds bytes; false (leaving the state partly advanced) at the first one
    /// that can't continue valid JSON.
    pub fn feed_all(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.feed(b))
    }

    fn value_done(&mut self) {
        self.mode = if self.stack.is_empty() { Mode::Done } else { Mode::After };
    }

    fn ws(&mut self, b: u8) -> Option<bool> {
        if matches!(b, b' ' | b'\n' | b'\t' | b'\r') {
            self.ws_run += 1;
            return Some(self.ws_run <= MAX_WS);
        }
        self.ws_run = 0;
        None
    }

    fn start_value(&mut self, b: u8) -> bool {
        match b {
            b'{' => self.open(Ctx::Object),
            b'[' => self.open(Ctx::Array),
            b'"' => {
                self.mode = Mode::Str { key: false, escape: Escape::None };
                true
            }
            b'-' => {
                self.mode = Mode::Num(Num::Minus);
                true
            }
            b'0' => {
                self.mode = Mode::Num(Num::Zero);
                true
            }
            b'1'..=b'9' => {
                self.mode = Mode::Num(Num::Int);
                true
            }
            b't' => self.lit(b"rue"),
            b'f' => self.lit(b"alse"),
            b'n' => self.lit(b"ull"),
            _ => false,
        }
    }

    fn lit(&mut self, rest: &'static [u8]) -> bool {
        self.mode = Mode::Lit { word: rest, at: 0 };
        true
    }

    fn open(&mut self, c: Ctx) -> bool {
        if self.stack.len() >= MAX_DEPTH {
            return false;
        }
        self.stack.push(c);
        self.mode = match c {
            Ctx::Object => Mode::Key { allow_close: true },
            Ctx::Array => Mode::Value,
        };
        if c == Ctx::Array {
            // `[]` is allowed: handled in Value via ']'.
        }
        true
    }

    fn close(&mut self, b: u8) -> bool {
        let want = match self.stack.last() {
            Some(Ctx::Object) => b'}',
            Some(Ctx::Array) => b']',
            None => return false,
        };
        if b != want {
            return false;
        }
        self.stack.pop();
        self.value_done();
        true
    }

    /// Feeds one byte; false if it can't continue valid JSON.
    pub fn feed(&mut self, b: u8) -> bool {
        match self.mode {
            Mode::Done => false,
            Mode::Start => {
                if let Some(ok) = self.ws(b) {
                    return ok;
                }
                // Top level must be an object (like Ollama's JSON grammar).
                b == b'{' && self.open(Ctx::Object)
            }
            Mode::Value => {
                if let Some(ok) = self.ws(b) {
                    return ok;
                }
                if b == b']' && self.stack.last() == Some(&Ctx::Array) {
                    return self.close(b);
                }
                self.start_value(b)
            }
            Mode::Key { allow_close } => {
                if let Some(ok) = self.ws(b) {
                    return ok;
                }
                match b {
                    b'"' => {
                        self.mode = Mode::Str { key: true, escape: Escape::None };
                        true
                    }
                    b'}' if allow_close => self.close(b),
                    _ => false,
                }
            }
            Mode::Colon => {
                if let Some(ok) = self.ws(b) {
                    return ok;
                }
                if b == b':' {
                    self.mode = Mode::Value;
                    true
                } else {
                    false
                }
            }
            Mode::After => {
                if let Some(ok) = self.ws(b) {
                    return ok;
                }
                match b {
                    b',' => {
                        self.mode = match self.stack.last() {
                            Some(Ctx::Object) => Mode::Key { allow_close: false },
                            _ => Mode::Value,
                        };
                        true
                    }
                    b'}' | b']' => self.close(b),
                    _ => false,
                }
            }
            Mode::Str { key, escape } => {
                self.ws_run = 0;
                if self.utf8_left > 0 {
                    if b & 0xC0 != 0x80 {
                        return false;
                    }
                    self.utf8_left -= 1;
                    return true;
                }
                match escape {
                    Escape::Backslash => {
                        let next = match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Escape::None,
                            b'u' => Escape::Hex(4),
                            _ => return false,
                        };
                        self.mode = Mode::Str { key, escape: next };
                        true
                    }
                    Escape::Hex(n) => {
                        if !b.is_ascii_hexdigit() {
                            return false;
                        }
                        self.mode = Mode::Str { key, escape: if n > 1 { Escape::Hex(n - 1) } else { Escape::None } };
                        true
                    }
                    Escape::None => match b {
                        b'"' => {
                            if key {
                                self.mode = Mode::Colon;
                            } else {
                                self.value_done();
                            }
                            true
                        }
                        b'\\' => {
                            self.mode = Mode::Str { key, escape: Escape::Backslash };
                            true
                        }
                        0x00..=0x1F => false,
                        0x80..=0xBF => false,
                        0xC2..=0xDF => {
                            self.utf8_left = 1;
                            true
                        }
                        0xE0..=0xEF => {
                            self.utf8_left = 2;
                            true
                        }
                        0xF0..=0xF4 => {
                            self.utf8_left = 3;
                            true
                        }
                        0x80.. if b >= 0xF5 || b == 0xC0 || b == 0xC1 => false,
                        _ => true,
                    },
                }
            }
            Mode::Lit { word, at } => {
                if word.get(at as usize) != Some(&b) {
                    return false;
                }
                if at as usize + 1 == word.len() {
                    self.value_done();
                } else {
                    self.mode = Mode::Lit { word, at: at + 1 };
                }
                true
            }
            Mode::Num(n) => {
                use Num::*;
                let next = match (n, b) {
                    (Minus, b'0') => Some(Zero),
                    (Minus, b'1'..=b'9') => Some(Int),
                    (Int, b'0'..=b'9') => Some(Int),
                    (Zero | Int, b'.') => Some(Dot),
                    (Dot | Frac, b'0'..=b'9') => Some(Frac),
                    (Zero | Int | Frac, b'e' | b'E') => Some(E),
                    (E, b'+' | b'-') => Some(ESign),
                    (E | ESign | Exp, b'0'..=b'9') => Some(Exp),
                    _ => None,
                };
                if let Some(nx) = next {
                    self.mode = Mode::Num(nx);
                    return true;
                }
                // A number ends at a delimiter, if it is complete.
                if !matches!(n, Zero | Int | Frac | Exp) || self.stack.is_empty() {
                    return false;
                }
                self.mode = Mode::After;
                self.feed(b)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid(s: &str) -> bool {
        let mut j = JsonState::default();
        j.feed_all(s.as_bytes())
    }

    #[test]
    fn accepts_and_rejects() {
        assert!(valid(r#"{"a": [1, -2.5e3, true, null, "xé\n"], "b": {}}"#));
        let mut j = JsonState::default();
        assert!(j.feed_all(br#" {"k":[]}"#));
        assert!(j.is_done());
        assert!(!valid("[1]"));
        assert!(!valid(r#"{"a" 1}"#));
        assert!(!valid(r#"{"a": 01}"#));
        assert!(!valid(r#"{"a": tru e}"#));
        assert!(!valid(r#"{,}"#));
        assert!(!valid(r#"{"a":1,}"#));
        assert!(valid(r#"{"héllo": "wörld"}"#));
        assert!(!valid(&format!("{{{}", " ".repeat(40))));
    }
}
