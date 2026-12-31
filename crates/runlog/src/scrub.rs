//! Taking private things out of what is logged.

use std::sync::{LazyLock, Mutex};

use fancy_regex::Regex;

/// Longest panic message that is logged, in characters.
const PANIC_CHARS: usize = 500;

/// Text given to [`hide`].
static HIDDEN: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Has [`scrub`] replace `text` wherever it turns up from now on, such as the
/// host name in `serve --host`.
pub fn hide(text: &str) {
    if !text.is_empty() {
        HIDDEN.lock().unwrap_or_else(|e| e.into_inner()).push(text.to_owned());
    }
}

/// What [`scrub`] replaces, in this order, and with what.
static RULES: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
    let mut rules: Vec<(String, &'static str)> = Vec::new();
    let home = std::env::home_dir().map(|h| h.to_string_lossy().trim_end_matches(['/', '\\']).to_owned()).unwrap_or_default();
    if home.len() > 1 {
        // `{:?}` doubles the backslashes of Windows paths.
        let path = fancy_regex::escape(&home).replace(r"\\", r"\\{1,2}");
        rules.push((format!(r"{path}(?![\w-])"), "~"));
    }
    // The user's name elsewhere in a path: /media/<user>/disk.
    let user = home.rsplit(['/', '\\']).next().unwrap_or("").to_owned();
    if !user.is_empty() {
        rules.push((format!(r"(?<=[/\\]){}(?![\w-])", fancy_regex::escape(&user)), "<user>"));
    }
    let fixed = [
        // Other home folders: a released vkllm has those of the computer it
        // was built on in its backtraces.
        (r#"(?i)([/\\](?:home|users)[/\\]+)[^/\\\s"'`:,;)\]<>]+"#, "$1<user>"),
        // The name and password, and the query, of a link: downloads are
        // signed there.
        (r#"(https?://)[^\s/@"'`]*@"#, "$1"),
        (r#"(https?://[^\s?"'`)]*)\?[^\s"'`)]*"#, "$1?…"),
        // Hugging Face's access tokens.
        (r"\bhf_[A-Za-z0-9]{8,}", "<token>"),
        // Network addresses with a port, but not this computer's own.
        (r"(?<![\d.])(?!127\.|0\.0\.0\.0)\d{1,3}(?:\.\d{1,3}){3}(?=:\d)", "<address>"),
        (r"\[(?!::1?\])[0-9a-fA-F]*:[0-9a-fA-F:.]*(?:%\w+)?\](?=:\d)", "[<address>]"),
    ];
    rules.extend(fixed.map(|(re, with)| (re.to_owned(), with)));
    rules.into_iter().filter_map(|(re, with)| Some((Regex::new(&re).ok()?, with))).collect()
});

/// `text` without what identifies the user or gives access to something:
///
/// * the home folder becomes `~`, and the user's name in other paths and the
///   names of other home folders become `<user>`;
/// * network addresses with a port become `<address>` (`127.0.0.1`,
///   `0.0.0.0` and their IPv6 forms stay, as they say nothing);
/// * links lose user names, passwords and everything after the `?`;
/// * Hugging Face tokens become `<token>`;
/// * what was given to [`hide`] becomes `<hidden>`.
///
/// It can't know a prompt from another text, so those must not be logged in
/// the first place.
pub fn scrub(text: &str) -> String {
    let mut s = text.to_owned();
    for h in HIDDEN.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        s = s.replace(h, "<hidden>");
    }
    for (re, with) in RULES.iter() {
        s = match re.try_replacen(&s, 0, *with) {
            Ok(r) => r.into_owned(),
            Err(_) => return "(a line that could not be checked for private things was left out)".into(),
        };
    }
    s
}

/// A panic's message as it may be logged: Rust before 1.95 or so quotes the
/// text that was cut at a wrong place, and some errors list the bytes they
/// choke on, either of which could be somebody's prompt.
pub(crate) fn panic_message(msg: &str) -> String {
    static BYTES: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"\[\d+(?:, \d+){7,}\]").ok());
    let slicing = msg.contains("byte index") || msg.contains("when slicing");
    let msg = if slicing { msg.split('`').next().unwrap_or("") } else { msg };
    let msg = match &*BYTES {
        Some(re) => re.replace_all(msg, "[…]").into_owned(),
        None => msg.to_owned(),
    };
    match msg.char_indices().nth(PANIC_CHARS) {
        Some((i, _)) => format!("{}…", &msg[..i]),
        None => msg,
    }
}

/// Whether the value of a flag or variable is a plain setting, which can be
/// logged whatever it belongs to: a number, a size or time (`16G`, `5m`), a
/// list of numbers (`3,1`), or one of the words settings take. Anything else
/// could be a prompt, a path, a name or an address.
pub fn plain(value: &str) -> bool {
    const WORDS: [&str; 19] = [
        "auto", "on", "off", "true", "false", "low", "medium", "high", "fewest", "legacy", "q8", "file", "all", "cpu", "amd", "intel",
        "nvidia", "", "-1",
    ];
    let number = |v: &str| {
        let digits = v.trim_end_matches(|c: char| c.is_ascii_alphabetic());
        v.len() - digits.len() <= 3 && !digits.is_empty() && digits.len() <= 9 && digits.matches('.').count() <= 1 && digits.bytes().all(|b| b.is_ascii_digit() || b == b'.')
    };
    value.split(',').map(str::trim).all(|v| WORDS.contains(&v.to_ascii_lowercase().as_str()) || number(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_lose_home_folders_and_user_names() {
        let home = std::env::home_dir().unwrap();
        let home = home.to_str().unwrap();
        assert_eq!(scrub(&format!("reading {home}/models/a.gguf: gone")), "reading ~/models/a.gguf: gone");
        assert_eq!(scrub(&format!("{home}: gone")), "~: gone");
        for (text, clean) in [
            ("at /home/someone/vkllm/src/a.rs:3:1", "at /home/<user>/vkllm/src/a.rs:3:1"),
            ("at /Users/someone/a.rs", "at /Users/<user>/a.rs"),
            (r"opening C:\Users\Some.One\models\a.gguf", r"opening C:\Users\<user>\models\a.gguf"),
            (r#"opening "C:\\Users\\someone\\a.gguf""#, r#"opening "C:\\Users\\<user>\\a.gguf""#),
            ("C:/Users/someone/a.gguf", "C:/Users/<user>/a.gguf"),
            ("/usr/lib/libvulkan.so.1", "/usr/lib/libvulkan.so.1"),
            (r"D:\models\a.gguf", r"D:\models\a.gguf"),
        ] {
            assert_eq!(scrub(text), clean);
        }
        let user = home.rsplit(['/', '\\']).next().unwrap();
        assert_eq!(scrub(&format!("/media/{user}/AI/models")), "/media/<user>/AI/models");
        assert_eq!(scrub(&format!("/media/{user}x/AI")), format!("/media/{user}x/AI"));
    }

    #[test]
    fn links_tokens_and_addresses_are_cut() {
        for (text, clean) in [
            ("GET https://cdn.example/blob?sig=abc&exp=1: 403", "GET https://cdn.example/blob?… 403"),
            ("https://me:secret@example.com/v2/x", "https://example.com/v2/x"),
            ("token hf_abcdefghijklmnop refused", "token <token> refused"),
            ("Listening on 192.0.2.20:11434 (API)", "Listening on <address>:11434 (API)"),
            ("listening on [fe80::1%eth0]:11434", "listening on [<address>]:11434"),
            ("listening on [2001:db8::5]:80", "listening on [<address>]:80"),
            ("Listening on 127.0.0.1:11434", "Listening on 127.0.0.1:11434"),
            ("Listening on 0.0.0.0:11434", "Listening on 0.0.0.0:11434"),
            ("Listening on [::1]:11434", "Listening on [::1]:11434"),
            ("driver NVIDIA 580.178.04, Vulkan 1.3.277", "driver NVIDIA 580.178.04, Vulkan 1.3.277"),
        ] {
            assert_eq!(scrub(text), clean);
        }
        hide("secret-host");
        assert_eq!(scrub("resolving secret-host:11434"), "resolving <hidden>:11434");
    }

    #[test]
    fn panic_messages_lose_quoted_text() {
        let old = "byte index 2 is not a char boundary; it is inside 'é' (bytes 1..3) of `sécret prompt`";
        assert!(!panic_message(old).contains("prompt"));
        let bytes = "called `Result::unwrap()` on an `Err` value: FromUtf8Error { bytes: [115, 101, 99, 114, 101, 116, 32, 255], error: x }";
        assert_eq!(panic_message(bytes), "called `Result::unwrap()` on an `Err` value: FromUtf8Error { bytes: […], error: x }");
        let short = "index out of bounds: the len is 3 but the index is 7";
        assert_eq!(panic_message(short), short);
        assert_eq!(panic_message(&"é".repeat(600)).chars().count(), PANIC_CHARS + 1);
    }

    #[test]
    fn only_plain_settings_are_shown() {
        for v in ["8192", "3,1", "0.7", "16G", "5m", "auto", "off", "NVIDIA", "0, 2", "-1", "300ms"] {
            assert!(plain(v), "{v}");
        }
        for v in ["hello", "tell me a joke", "192.0.2.2", "myhost:11434", "/home/me/x", "a1b2c3d4", "1234567890123", "x,y", "42 cats"] {
            assert!(!plain(v), "{v}");
        }
    }
}
