//! An interpreter for Go's `text/template`, covering what Ollama's prompt
//! templates use: `if`/`else if`/`else`, `range` (with `$i, $v :=`, `break`,
//! `continue`, `else`), `with`, variables (`:=`, `=`, `$`), pipelines,
//! parenthesised commands, comments, `{{-`/`-}}` trimming, the builtin
//! functions (`and or not eq ne lt le gt ge len slice index print printf
//! println`) and Ollama's additions (`json`, `currentDate`, `toTypeScriptType`).
//!
//! Values mirror what Ollama passes to templates: messages, tools and tool
//! calls are Go structs whose `String()` is their JSON, so printing them
//! (`{{ .Function }}`, `{{ .Function.Arguments }}`) yields JSON.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};

/// A template value.
#[derive(Debug, Clone)]
pub enum V {
    /// Go's nil / missing value.
    Nil,
    /// A bool.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A float.
    Float(f64),
    /// A string.
    Str(Arc<str>),
    /// A slice.
    List(Arc<Vec<V>>),
    /// A Go map (ranges in sorted key order, like Go).
    Map(Arc<BTreeMap<String, V>>),
    /// A Go struct: (Go field name, JSON name, value) in declaration order.
    /// An empty JSON name keeps the field out of JSON output.
    Struct(Arc<Vec<(&'static str, &'static str, V)>>),
}

impl V {
    /// A string value.
    pub fn str(s: &str) -> V {
        V::Str(Arc::from(s))
    }

    /// Converts JSON (objects become maps).
    pub fn from_json(j: &serde_json::Value) -> V {
        match j {
            serde_json::Value::Null => V::Nil,
            serde_json::Value::Bool(b) => V::Bool(*b),
            serde_json::Value::Number(n) => match n.as_i64() {
                Some(i) => V::Int(i),
                None => V::Float(n.as_f64().unwrap_or(0.0)),
            },
            serde_json::Value::String(s) => V::str(s),
            serde_json::Value::Array(a) => V::List(Arc::new(a.iter().map(V::from_json).collect())),
            serde_json::Value::Object(o) => V::Map(Arc::new(o.iter().map(|(k, v)| (k.clone(), V::from_json(v))).collect())),
        }
    }

    fn truth(&self) -> bool {
        match self {
            V::Nil => false,
            V::Bool(b) => *b,
            V::Int(i) => *i != 0,
            V::Float(f) => *f != 0.0,
            V::Str(s) => !s.is_empty(),
            V::List(l) => !l.is_empty(),
            V::Map(m) => !m.is_empty(),
            V::Struct(_) => true,
        }
    }

    fn field(&self, name: &str) -> V {
        match self {
            V::Struct(fields) => fields.iter().find(|f| f.0 == name).map_or(V::Nil, |f| f.2.clone()),
            V::Map(m) => m.get(name).cloned().unwrap_or(V::Nil),
            _ => V::Nil,
        }
    }

    fn is_empty_json(&self) -> bool {
        !self.truth() && !matches!(self, V::Struct(_))
    }

    /// Go's `json.Marshal` (compact, sorted map keys, HTML-safe escaping).
    pub fn to_json(&self, out: &mut String) {
        match self {
            V::Nil => out.push_str("null"),
            V::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            V::Int(i) => write!(out, "{i}").unwrap(),
            V::Float(f) => out.push_str(&json_float(*f)),
            V::Str(s) => json_string(s, out),
            V::List(l) => {
                out.push('[');
                for (i, v) in l.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.to_json(out);
                }
                out.push(']');
            }
            V::Map(m) => {
                out.push('{');
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    json_string(k, out);
                    out.push(':');
                    v.to_json(out);
                }
                out.push('}');
            }
            V::Struct(fields) => {
                out.push('{');
                let mut first = true;
                for (_, json, v) in fields.iter() {
                    if json.is_empty() || v.is_empty_json() {
                        continue;
                    }
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    json_string(json, out);
                    out.push(':');
                    v.to_json(out);
                }
                out.push('}');
            }
        }
    }

    /// Go's `fmt.Sprint`.
    fn print(&self, out: &mut String) {
        match self {
            V::Nil => out.push_str("<no value>"),
            V::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            V::Int(i) => write!(out, "{i}").unwrap(),
            V::Float(f) => out.push_str(&go_float(*f)),
            V::Str(s) => out.push_str(s),
            V::List(l) => {
                out.push('[');
                for (i, v) in l.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    v.print(out);
                }
                out.push(']');
            }
            // Ollama's map/struct types print as JSON via their String methods.
            V::Map(_) | V::Struct(_) => self.to_json(out),
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            V::Int(i) => Some(*i as f64),
            V::Float(f) => Some(*f),
            _ => None,
        }
    }
}

fn json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json_float(f: f64) -> String {
    if f.fract() == 0.0 && f.abs() < 1e21 { format!("{}", f as i64) } else { format!("{f}") }
}

/// Go's `%v` for float64 (strconv 'g' with shortest precision).
fn go_float(f: f64) -> String {
    if f == 0.0 {
        return "0".into();
    }
    let e = format!("{f:e}");
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if !(-4..21).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", exp.abs())
    } else {
        format!("{f}")
    }
}

// ---------------------------------------------------------------- parsing

#[derive(Debug, Clone)]
enum Arg {
    /// `.A.B` (empty = `.`).
    Field(Vec<String>),
    /// `$x.A.B` (`$` alone is the root).
    Var(String, Vec<String>),
    Lit(V),
    /// `(pipeline).A.B`
    Sub(Box<Pipeline>, Vec<String>),
    /// A function name used as an argument (only valid as a command head).
    Ident(String),
}

#[derive(Debug, Clone)]
struct Cmd {
    args: Vec<Arg>,
}

#[derive(Debug, Clone)]
struct Pipeline {
    /// `$a, $b :=` / `$a =`
    decl: Vec<String>,
    assign: bool,
    cmds: Vec<Cmd>,
}

#[derive(Debug)]
enum Node {
    Text(String),
    Action(Pipeline),
    If { branches: Vec<(Pipeline, Vec<Node>)>, otherwise: Vec<Node> },
    With { branches: Vec<(Pipeline, Vec<Node>)>, otherwise: Vec<Node> },
    Range { pipe: Pipeline, body: Vec<Node>, otherwise: Vec<Node> },
    Break,
    Continue,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Field(String),
    Var(String),
    Str(String),
    Num(f64, bool),
    Bool(bool),
    Nil,
    LParen,
    RParen,
    Pipe,
    Comma,
    Declare,
    Assign,
}

fn lex_action(s: &str) -> Result<Vec<Tok>> {
    let b: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    let ident_char = |c: char| c.is_alphanumeric() || c == '_';
    while i < b.len() {
        let c = b[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                out.push(Tok::RParen);
                i += 1;
                // `(...).Field`
                if i < b.len() && b[i] == '.' {
                    let start = i;
                    i += 1;
                    while i < b.len() && (ident_char(b[i]) || b[i] == '.') {
                        i += 1;
                    }
                    out.push(Tok::Field(b[start..i].iter().collect()));
                }
            }
            '|' => {
                out.push(Tok::Pipe);
                i += 1;
            }
            ',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            ':' if b.get(i + 1) == Some(&'=') => {
                out.push(Tok::Declare);
                i += 2;
            }
            '=' => {
                out.push(Tok::Assign);
                i += 1;
            }
            '"' => {
                let mut v = String::new();
                i += 1;
                while i < b.len() && b[i] != '"' {
                    if b[i] == '\\' && i + 1 < b.len() {
                        i += 1;
                        match b[i] {
                            'n' => v.push('\n'),
                            't' => v.push('\t'),
                            'r' => v.push('\r'),
                            '0' => v.push('\0'),
                            'u' if i + 4 < b.len() => {
                                let hex: String = b[i + 1..i + 5].iter().collect();
                                v.push(char::from_u32(u32::from_str_radix(&hex, 16)?).unwrap_or('\u{fffd}'));
                                i += 4;
                            }
                            o => v.push(o),
                        }
                    } else {
                        v.push(b[i]);
                    }
                    i += 1;
                }
                if i >= b.len() {
                    bail!("unterminated string in template");
                }
                i += 1;
                out.push(Tok::Str(v));
            }
            '`' => {
                let start = i + 1;
                i += 1;
                while i < b.len() && b[i] != '`' {
                    i += 1;
                }
                if i >= b.len() {
                    bail!("unterminated raw string in template");
                }
                out.push(Tok::Str(b[start..i].iter().collect()));
                i += 1;
            }
            '\'' => {
                // A character constant is an integer in Go.
                let ch = *b.get(i + 1).ok_or_else(|| anyhow!("bad character constant"))?;
                if b.get(i + 2) != Some(&'\'') {
                    bail!("bad character constant");
                }
                out.push(Tok::Num(ch as u32 as f64, true));
                i += 3;
            }
            '$' => {
                let start = i;
                i += 1;
                while i < b.len() && (ident_char(b[i]) || b[i] == '.') {
                    i += 1;
                }
                out.push(Tok::Var(b[start..i].iter().collect()));
            }
            '.' => {
                let start = i;
                i += 1;
                while i < b.len() && (ident_char(b[i]) || b[i] == '.') {
                    i += 1;
                }
                out.push(Tok::Field(b[start..i].iter().collect()));
            }
            c if c.is_ascii_digit() || ((c == '-' || c == '+') && b.get(i + 1).is_some_and(|d| d.is_ascii_digit())) => {
                let start = i;
                i += 1;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == '.' || b[i] == '_') {
                    i += 1;
                }
                let t: String = b[start..i].iter().filter(|&&c| c != '_').collect();
                let (v, int) = if let Some(h) = t.strip_prefix("0x") {
                    (i64::from_str_radix(h, 16)? as f64, true)
                } else if let Ok(n) = t.parse::<i64>() {
                    (n as f64, true)
                } else {
                    (t.parse::<f64>().map_err(|_| anyhow!("bad number {t}"))?, false)
                };
                out.push(Tok::Num(v, int));
            }
            c if ident_char(c) => {
                let start = i;
                while i < b.len() && ident_char(b[i]) {
                    i += 1;
                }
                let w: String = b[start..i].iter().collect();
                out.push(match w.as_str() {
                    "true" => Tok::Bool(true),
                    "false" => Tok::Bool(false),
                    "nil" => Tok::Nil,
                    _ => Tok::Ident(w),
                });
            }
            other => bail!("unexpected {other:?} in template action"),
        }
    }
    Ok(out)
}

fn split_path(s: &str) -> Vec<String> {
    s.split('.').filter(|p| !p.is_empty()).map(str::to_owned).collect()
}

struct PipeParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl PipeParser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn pipeline(&mut self, allow_decl: bool) -> Result<Pipeline> {
        let mut p = Pipeline { decl: Vec::new(), assign: false, cmds: Vec::new() };
        if allow_decl {
            // Lookahead for `$a :=`, `$a, $b :=`, `$a =`.
            let save = self.pos;
            let mut vars = Vec::new();
            while let Some(Tok::Var(v)) = self.peek().cloned() {
                vars.push(v);
                self.pos += 1;
                if self.peek() == Some(&Tok::Comma) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            match self.peek() {
                Some(Tok::Declare) if !vars.is_empty() => {
                    self.pos += 1;
                    p.decl = vars;
                }
                Some(Tok::Assign) if vars.len() == 1 => {
                    self.pos += 1;
                    p.decl = vars;
                    p.assign = true;
                }
                _ => self.pos = save,
            }
        }
        loop {
            p.cmds.push(self.command()?);
            match self.peek() {
                Some(Tok::Pipe) => self.pos += 1,
                _ => break,
            }
        }
        Ok(p)
    }

    fn command(&mut self) -> Result<Cmd> {
        let mut args = Vec::new();
        while let Some(t) = self.peek().cloned() {
            match t {
                Tok::Pipe | Tok::RParen => break,
                Tok::LParen => {
                    self.pos += 1;
                    let inner = self.pipeline(false)?;
                    if self.peek() != Some(&Tok::RParen) {
                        bail!("missing ) in template");
                    }
                    self.pos += 1;
                    let path = match self.peek().cloned() {
                        Some(Tok::Field(f)) => {
                            self.pos += 1;
                            split_path(&f)
                        }
                        _ => Vec::new(),
                    };
                    args.push(Arg::Sub(Box::new(inner), path));
                }
                Tok::Field(f) => {
                    self.pos += 1;
                    args.push(Arg::Field(split_path(&f)));
                }
                Tok::Var(v) => {
                    self.pos += 1;
                    let mut parts = v.splitn(2, '.');
                    let name = parts.next().unwrap().to_owned();
                    args.push(Arg::Var(name, parts.next().map(split_path).unwrap_or_default()));
                }
                Tok::Str(s) => {
                    self.pos += 1;
                    args.push(Arg::Lit(V::str(&s)));
                }
                Tok::Num(n, int) => {
                    self.pos += 1;
                    args.push(Arg::Lit(if int { V::Int(n as i64) } else { V::Float(n) }));
                }
                Tok::Bool(b) => {
                    self.pos += 1;
                    args.push(Arg::Lit(V::Bool(b)));
                }
                Tok::Nil => {
                    self.pos += 1;
                    args.push(Arg::Lit(V::Nil));
                }
                Tok::Ident(name) => {
                    self.pos += 1;
                    args.push(Arg::Ident(name));
                }
                Tok::Comma | Tok::Declare | Tok::Assign => bail!("unexpected token in template pipeline"),
            }
        }
        if args.is_empty() {
            bail!("empty command in template");
        }
        Ok(Cmd { args })
    }
}

fn parse_pipeline(s: &str, allow_decl: bool) -> Result<Pipeline> {
    let mut p = PipeParser { toks: lex_action(s)?, pos: 0 };
    let pipe = p.pipeline(allow_decl)?;
    if p.pos != p.toks.len() {
        bail!("unexpected trailing tokens in {{{{ {s} }}}}");
    }
    Ok(pipe)
}

enum Item {
    Text(String),
    Action(String),
}

/// Splits source into text and actions, applying trim markers and dropping comments.
fn split_items(src: &str) -> Result<Vec<Item>> {
    let mut items = Vec::new();
    let mut rest = src;
    let mut trim_next = false;
    while let Some(start) = rest.find("{{") {
        let mut text = rest[..start].to_owned();
        if trim_next {
            text = text.trim_start().to_owned();
        }
        let body = &rest[start + 2..];
        // Find the closing }} outside string literals.
        let bytes = body.as_bytes();
        let mut i = 0;
        let mut quote: Option<u8> = None;
        let end = loop {
            if i + 1 >= bytes.len() {
                bail!("unterminated {{{{ in template");
            }
            let c = bytes[i];
            match quote {
                Some(q) => {
                    if c == b'\\' && q == b'"' {
                        i += 1;
                    } else if c == q {
                        quote = None;
                    }
                }
                None => {
                    if c == b'"' || c == b'`' {
                        quote = Some(c);
                    } else if c == b'/' && bytes.get(i + 1) == Some(&b'*') {
                        // Comment: runs to */.
                        let close = body[i..].find("*/").ok_or_else(|| anyhow!("unterminated comment in template"))?;
                        i += close + 1;
                    } else if c == b'}' && bytes[i + 1] == b'}' {
                        break i;
                    }
                }
            }
            i += 1;
        };
        let mut action = &body[..end];
        if let Some(a) = action.strip_prefix('-')
            && a.starts_with(|c: char| c.is_whitespace())
        {
            text = text.trim_end().to_owned();
            action = a;
        }
        trim_next = false;
        if let Some(a) = action.strip_suffix('-')
            && a.ends_with(|c: char| c.is_whitespace())
        {
            trim_next = true;
            action = a;
        }
        if !text.is_empty() {
            items.push(Item::Text(text));
        }
        let a = action.trim();
        if !(a.starts_with("/*") && a.ends_with("*/")) {
            items.push(Item::Action(a.to_owned()));
        }
        rest = &body[end + 2..];
    }
    let mut tail = rest.to_owned();
    if trim_next {
        tail = tail.trim_start().to_owned();
    }
    if !tail.is_empty() {
        items.push(Item::Text(tail));
    }
    Ok(items)
}

enum Term {
    End,
    Else(Option<(String, String)>), // else / else if X / else with X
}

fn parse_list(items: &mut std::iter::Peekable<std::vec::IntoIter<Item>>, depth: u32) -> Result<(Vec<Node>, Option<Term>)> {
    if depth > 64 {
        bail!("template nesting too deep");
    }
    let mut nodes = Vec::new();
    while let Some(item) = items.next() {
        let a = match item {
            Item::Text(t) => {
                nodes.push(Node::Text(t));
                continue;
            }
            Item::Action(a) => a,
        };
        let (kw, rest) = match a.split_once(char::is_whitespace) {
            Some((k, r)) => (k, r.trim()),
            None => (a.as_str(), ""),
        };
        match kw {
            "end" => return Ok((nodes, Some(Term::End))),
            "else" => {
                let more = match rest.split_once(char::is_whitespace) {
                    Some((k, r)) if k == "if" || k == "with" => Some((k.to_owned(), r.trim().to_owned())),
                    None if rest.is_empty() => None,
                    _ => bail!("bad else in template: {a}"),
                };
                return Ok((nodes, Some(Term::Else(more))));
            }
            "if" | "with" => {
                let mut branches = vec![(parse_pipeline(rest, true)?, Vec::new())];
                let otherwise;
                loop {
                    let (body, term) = parse_list(items, depth + 1)?;
                    branches.last_mut().unwrap().1 = body;
                    match term {
                        Some(Term::End) => {
                            otherwise = Vec::new();
                            break;
                        }
                        Some(Term::Else(Some((k, cond)))) if k == kw => {
                            branches.push((parse_pipeline(&cond, true)?, Vec::new()));
                        }
                        Some(Term::Else(None)) => {
                            let (body, term) = parse_list(items, depth + 1)?;
                            if !matches!(term, Some(Term::End)) {
                                bail!("missing end after else");
                            }
                            otherwise = body;
                            break;
                        }
                        _ => bail!("missing end for {kw}"),
                    }
                }
                nodes.push(if kw == "if" { Node::If { branches, otherwise } } else { Node::With { branches, otherwise } });
            }
            "range" => {
                let pipe = parse_pipeline(rest, true)?;
                let (body, term) = parse_list(items, depth + 1)?;
                let otherwise = match term {
                    Some(Term::End) => Vec::new(),
                    Some(Term::Else(None)) => {
                        let (o, t) = parse_list(items, depth + 1)?;
                        if !matches!(t, Some(Term::End)) {
                            bail!("missing end after range else");
                        }
                        o
                    }
                    _ => bail!("missing end for range"),
                };
                nodes.push(Node::Range { pipe, body, otherwise });
            }
            "break" => nodes.push(Node::Break),
            "continue" => nodes.push(Node::Continue),
            "define" | "template" | "block" => bail!("template uses {kw}, which is not supported"),
            _ => nodes.push(Node::Action(parse_pipeline(&a, true)?)),
        }
    }
    Ok((nodes, None))
}

/// A parsed template.
pub struct GoTemplate {
    nodes: Vec<Node>,
    /// The template refers to `.Messages` (Ollama's "chat" style).
    pub uses_messages: bool,
    /// The template refers to `.Response`.
    pub uses_response: bool,
    /// The template refers to `.Tools`.
    pub uses_tools: bool,
}

impl GoTemplate {
    /// Parses Go `text/template` source.
    pub fn parse(src: &str) -> Result<Self> {
        let mut items = split_items(src)?.into_iter().peekable();
        let (nodes, term) = parse_list(&mut items, 0)?;
        if term.is_some() {
            bail!("unexpected end/else in template");
        }
        Ok(GoTemplate {
            nodes,
            uses_messages: src.contains(".Messages"),
            uses_response: src.contains(".Response"),
            uses_tools: src.contains(".Tools"),
        })
    }

    /// Renders the template with `data` as `.`.
    pub fn execute(&self, data: &V) -> Result<String> {
        let mut ex = Exec { root: data.clone(), scopes: vec![Vec::new()], out: String::new(), steps: 0 };
        ex.list(&self.nodes, data)?;
        Ok(ex.out)
    }
}

// ---------------------------------------------------------------- execution

enum Flow {
    Normal,
    Break,
    Continue,
}

struct Exec {
    root: V,
    scopes: Vec<Vec<(String, V)>>,
    out: String,
    steps: u64,
}

impl Exec {
    fn var(&self, name: &str) -> Result<V> {
        if name == "$" {
            return Ok(self.root.clone());
        }
        for s in self.scopes.iter().rev() {
            if let Some((_, v)) = s.iter().rev().find(|(n, _)| n == name) {
                return Ok(v.clone());
            }
        }
        bail!("undefined variable {name}")
    }

    fn set_var(&mut self, name: &str, v: V, declare: bool) -> Result<()> {
        if declare {
            self.scopes.last_mut().unwrap().push((name.to_owned(), v));
            return Ok(());
        }
        for s in self.scopes.iter_mut().rev() {
            if let Some(slot) = s.iter_mut().rev().find(|(n, _)| n == name) {
                slot.1 = v;
                return Ok(());
            }
        }
        bail!("assignment to undeclared variable {name}")
    }

    fn list(&mut self, nodes: &[Node], dot: &V) -> Result<Flow> {
        for n in nodes {
            self.steps += 1;
            if self.steps > 5_000_000 {
                bail!("template ran too long");
            }
            match self.node(n, dot)? {
                Flow::Normal => {}
                f => return Ok(f),
            }
        }
        Ok(Flow::Normal)
    }

    fn scoped(&mut self, nodes: &[Node], dot: &V) -> Result<Flow> {
        self.scopes.push(Vec::new());
        let r = self.list(nodes, dot);
        self.scopes.pop();
        r
    }

    fn node(&mut self, n: &Node, dot: &V) -> Result<Flow> {
        match n {
            Node::Text(t) => self.out.push_str(t),
            Node::Action(p) => {
                let v = self.pipeline(p, dot)?;
                if p.decl.is_empty() {
                    v.print(&mut self.out);
                }
            }
            Node::If { branches, otherwise } | Node::With { branches, otherwise } => {
                let with = matches!(n, Node::With { .. });
                self.scopes.push(Vec::new());
                let mut flow = None;
                for (cond, body) in branches {
                    let v = self.pipeline(cond, dot)?;
                    if v.truth() {
                        let d = if with { v } else { dot.clone() };
                        flow = Some(self.scoped(body, &d));
                        break;
                    }
                }
                let r = match flow {
                    Some(f) => f,
                    None => self.scoped(otherwise, dot),
                };
                self.scopes.pop();
                return r;
            }
            Node::Range { pipe, body, otherwise } => {
                let mut eval = pipe.clone();
                let decl = std::mem::take(&mut eval.decl);
                let v = self.pipeline(&eval, dot)?;
                let pairs: Vec<(V, V)> = match &v {
                    V::List(l) => l.iter().enumerate().map(|(i, x)| (V::Int(i as i64), x.clone())).collect(),
                    V::Map(m) => m.iter().map(|(k, x)| (V::str(k), x.clone())).collect(),
                    V::Int(n) => (0..*n).map(|i| (V::Int(i), V::Int(i))).collect(),
                    V::Nil => Vec::new(),
                    other => bail!("can't range over {other:?}"),
                };
                if pairs.is_empty() {
                    return self.scoped(otherwise, dot);
                }
                for (k, x) in pairs {
                    self.scopes.push(Vec::new());
                    match decl.len() {
                        0 => {}
                        1 => self.set_var(&decl[0], x.clone(), true)?,
                        _ => {
                            self.set_var(&decl[0], k, true)?;
                            self.set_var(&decl[1], x.clone(), true)?;
                        }
                    }
                    let r = self.scoped(body, &x);
                    self.scopes.pop();
                    match r? {
                        Flow::Break => break,
                        Flow::Continue | Flow::Normal => {}
                    }
                }
            }
            Node::Break => return Ok(Flow::Break),
            Node::Continue => return Ok(Flow::Continue),
        }
        Ok(Flow::Normal)
    }

    fn pipeline(&mut self, p: &Pipeline, dot: &V) -> Result<V> {
        let mut val: Option<V> = None;
        for c in &p.cmds {
            val = Some(self.command(c, dot, val)?);
        }
        let v = val.unwrap_or(V::Nil);
        if !p.decl.is_empty() {
            self.set_var(&p.decl[0], v.clone(), !p.assign)?;
        }
        Ok(v)
    }

    fn walk(v: V, path: &[String]) -> V {
        path.iter().fold(v, |v, f| v.field(f))
    }

    fn arg(&mut self, a: &Arg, dot: &V) -> Result<V> {
        Ok(match a {
            Arg::Field(path) => Self::walk(dot.clone(), path),
            Arg::Var(name, path) => Self::walk(self.var(name)?, path),
            Arg::Lit(v) => v.clone(),
            Arg::Sub(p, path) => {
                let v = self.pipeline(p, dot)?;
                Self::walk(v, path)
            }
            Arg::Ident(name) => self.call(name, &[], dot, None)?,
        })
    }

    fn command(&mut self, c: &Cmd, dot: &V, piped: Option<V>) -> Result<V> {
        if let Arg::Ident(name) = &c.args[0] {
            return self.call(name, &c.args[1..], dot, piped);
        }
        if c.args.len() > 1 || piped.is_some() {
            bail!("can't give arguments to a non-function");
        }
        self.arg(&c.args[0], dot)
    }

    fn call(&mut self, name: &str, args: &[Arg], dot: &V, piped: Option<V>) -> Result<V> {
        // `and` / `or` evaluate lazily, like Go.
        if name == "and" || name == "or" {
            let mut last = V::Nil;
            let n = args.len() + usize::from(piped.is_some());
            if n == 0 {
                bail!("{name} needs arguments");
            }
            for a in args {
                last = self.arg(a, dot)?;
                if (name == "and") != last.truth() {
                    return Ok(last);
                }
            }
            if let Some(p) = piped {
                last = p;
            }
            return Ok(last);
        }
        let mut vals = Vec::with_capacity(args.len() + 1);
        for a in args {
            vals.push(self.arg(a, dot)?);
        }
        if let Some(p) = piped {
            vals.push(p);
        }
        builtin(name, &vals)
    }
}

fn cmp(a: &V, b: &V) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (V::Str(x), V::Str(y)) => Some(x.cmp(y)),
        (V::Bool(x), V::Bool(y)) => Some(x.cmp(y)),
        _ => a.as_f64()?.partial_cmp(&b.as_f64()?),
    }
}

fn equal(a: &V, b: &V) -> bool {
    match (a, b) {
        (V::Nil, V::Nil) => true,
        (V::Nil, _) | (_, V::Nil) => false,
        _ => cmp(a, b) == Some(std::cmp::Ordering::Equal),
    }
}

fn builtin(name: &str, v: &[V]) -> Result<V> {
    let need = |n: usize| -> Result<()> {
        if v.len() < n {
            bail!("{name} needs {n} argument(s)");
        }
        Ok(())
    };
    Ok(match name {
        "not" => {
            need(1)?;
            V::Bool(!v[0].truth())
        }
        "eq" => {
            need(2)?;
            V::Bool(v[1..].iter().any(|x| equal(&v[0], x)))
        }
        "ne" => {
            need(2)?;
            V::Bool(!equal(&v[0], &v[1]))
        }
        "lt" | "le" | "gt" | "ge" => {
            need(2)?;
            use std::cmp::Ordering::*;
            let o = cmp(&v[0], &v[1]).ok_or_else(|| anyhow!("{name}: incomparable values"))?;
            V::Bool(match name {
                "lt" => o == Less,
                "le" => o != Greater,
                "gt" => o == Greater,
                _ => o != Less,
            })
        }
        "len" => {
            need(1)?;
            V::Int(match &v[0] {
                V::Str(s) => s.len() as i64,
                V::List(l) => l.len() as i64,
                V::Map(m) => m.len() as i64,
                V::Nil => 0,
                other => bail!("len of {other:?}"),
            })
        }
        "slice" => {
            need(1)?;
            let idx: Vec<usize> = v[1..].iter().map(|x| x.as_f64().unwrap_or(0.0).max(0.0) as usize).collect();
            match &v[0] {
                V::List(l) => {
                    let a = idx.first().copied().unwrap_or(0).min(l.len());
                    let b = idx.get(1).copied().unwrap_or(l.len()).clamp(a, l.len());
                    V::List(Arc::new(l[a..b].to_vec()))
                }
                V::Str(s) => {
                    let a = idx.first().copied().unwrap_or(0).min(s.len());
                    let b = idx.get(1).copied().unwrap_or(s.len()).clamp(a, s.len());
                    V::str(s.get(a..b).unwrap_or(""))
                }
                V::Nil => V::List(Arc::new(Vec::new())),
                other => bail!("slice of {other:?}"),
            }
        }
        "index" => {
            need(1)?;
            let mut cur = v[0].clone();
            for k in &v[1..] {
                cur = match (&cur, k) {
                    (V::List(l), k) => l.get(k.as_f64().unwrap_or(-1.0) as usize).cloned().ok_or_else(|| anyhow!("index out of range"))?,
                    (V::Map(m), V::Str(s)) => m.get(&**s).cloned().unwrap_or(V::Nil),
                    (V::Struct(_), V::Str(s)) => cur.field(s),
                    _ => V::Nil,
                };
            }
            cur
        }
        "print" | "println" => {
            let mut s = String::new();
            for (i, x) in v.iter().enumerate() {
                let both_nonstr = i > 0 && !matches!(x, V::Str(_)) && !matches!(v[i - 1], V::Str(_));
                if name == "println" && i > 0 || both_nonstr {
                    s.push(' ');
                }
                x.print(&mut s);
            }
            if name == "println" {
                s.push('\n');
            }
            V::str(&s)
        }
        "printf" => {
            need(1)?;
            let V::Str(fmt) = &v[0] else { bail!("printf needs a format string") };
            V::str(&printf(fmt, &v[1..]))
        }
        "json" => {
            need(1)?;
            let mut s = String::new();
            v[0].to_json(&mut s);
            V::str(&s)
        }
        "currentDate" => V::str(&today()),
        "toTypeScriptType" => {
            need(1)?;
            V::str(&ts_type(&v[0]))
        }
        "html" | "js" | "urlquery" => bail!("template function {name} is not supported"),
        other => bail!("unknown template function {other}"),
    })
}

fn printf(fmt: &str, args: &[V]) -> String {
    let mut out = String::new();
    let mut it = fmt.chars().peekable();
    let mut n = 0;
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let Some(verb) = it.next() else { break };
        if verb == '%' {
            out.push('%');
            continue;
        }
        let a = args.get(n).cloned().unwrap_or(V::Nil);
        n += 1;
        match verb {
            'q' => json_string(&{
                let mut s = String::new();
                a.print(&mut s);
                s
            }, &mut out),
            _ => a.print(&mut out),
        }
    }
    out
}

fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let z = secs.div_euclid(86400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Ollama's ToolProperty.ToTypeScriptType.
fn ts_type(p: &V) -> String {
    let map = |t: &str| match t {
        "string" => "string",
        "number" | "integer" => "number",
        "boolean" => "boolean",
        "array" => "any[]",
        "object" => "Record<string, any>",
        "null" => "null",
        _ => "any",
    };
    if let V::List(any) = p.field("AnyOf")
        && !any.is_empty()
    {
        return any.iter().map(ts_type).collect::<Vec<_>>().join(" | ");
    }
    if let V::List(e) = p.field("Enum")
        && !e.is_empty()
    {
        let mut s = Vec::new();
        for x in e.iter() {
            let mut j = String::new();
            x.to_json(&mut j);
            s.push(j);
        }
        return s.join(" | ");
    }
    match p.field("Type") {
        V::Str(t) => map(&t).to_owned(),
        V::List(ts) if !ts.is_empty() => ts
            .iter()
            .map(|t| match t {
                V::Str(t) => map(t),
                _ => "any",
            })
            .collect::<Vec<_>>()
            .join(" | "),
        _ => "any".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(src: &str, data: serde_json::Value) -> String {
        GoTemplate::parse(src).unwrap().execute(&V::from_json(&data)).unwrap()
    }

    #[test]
    fn basics() {
        let d = serde_json::json!({"System": "sys", "Messages": [{"Role": "user", "Content": "hi"}, {"Role": "assistant", "Content": "yo"}, {"Role": "user", "Content": "bye"}]});
        let t = "{{- if .System }}[{{ .System }}]{{ end }}\
{{- range $i, $_ := .Messages }}{{- $last := eq (len (slice $.Messages $i)) 1 }}\
<{{ .Role }}>{{ .Content }}{{ if not $last }}|{{ end }}{{ end }}";
        assert_eq!(run(t, d.clone()), "[sys]<user>hi|<assistant>yo|<user>bye");
        // Variable assignment inside a loop is visible after it.
        let t = "{{- $n := -1 }}{{- range $i, $m := .Messages }}{{ if eq $m.Role \"user\" }}{{ $n = $i }}{{ end }}{{ end }}{{ $n }}";
        assert_eq!(run(t, d.clone()), "2");
        // else if, and/or, comparisons, trim markers, comments.
        let t = "{{/* c */}}{{ if gt (len .Messages) 5 }}a{{ else if and .System (ne .System \"x\") }}b{{ else }}c{{ end }}  {{- \" \" }}{{ 1.5 }}";
        assert_eq!(run(t, d.clone()), "b 1.5");
        assert_eq!(run("{{ range .Nope }}x{{ else }}empty{{ end }}", d.clone()), "empty");
        assert_eq!(run("{{ range $i, $m := .Messages }}{{ if eq $i 1 }}{{ break }}{{ end }}{{ $m.Content }}{{ end }}", d), "hi");
        assert_eq!(run("{{ printf \"%s-%d\" \"a\" 3 }}{{ \"x\" | len }}", serde_json::json!({})), "a-31");
    }

    #[test]
    fn json_printing() {
        let d = serde_json::json!({"Args": {"city": "<Paris>", "b": 1}});
        assert_eq!(run("{{ .Args }}|{{ json .Args.city }}", d), "{\"b\":1,\"city\":\"\\u003cParis\\u003e\"}|\"\\u003cParis\\u003e\"");
    }
}
