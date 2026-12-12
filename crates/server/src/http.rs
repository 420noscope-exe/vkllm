//! A small HTTP/1.1 server: keep-alive, request bodies by length or chunked,
//! and chunked streaming responses that are flushed as each piece is written
//! (token streaming needs every line on the wire immediately).

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

const MAX_HEAD: usize = 64 << 10;
/// JSON request bodies; blob uploads stream instead.
pub const MAX_BODY: u64 = 64 << 20;

pub struct Head {
    pub method: String,
    pub path: String,
    #[allow(dead_code)]
    pub query: String,
    pub version_11: bool,
    pub headers: Vec<(String, String)>,
}

impl Head {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    pub fn keep_alive(&self) -> bool {
        match self.header("connection") {
            Some(c) if c.eq_ignore_ascii_case("close") => false,
            Some(c) if c.eq_ignore_ascii_case("keep-alive") => true,
            _ => self.version_11,
        }
    }
}

pub struct Conn {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
}

impl Conn {
    pub fn new(stream: TcpStream) -> io::Result<Self> {
        stream.set_read_timeout(Some(Duration::from_secs(600)))?;
        stream.set_nodelay(true)?;
        let writer = stream.try_clone()?;
        Ok(Conn { reader: BufReader::with_capacity(64 << 10, stream), writer })
    }

    /// Reads the next request head; `None` when the client closed the connection.
    pub fn read_head(&mut self) -> io::Result<Option<Head>> {
        let mut line = String::new();
        let mut total = 0;
        // Skip stray blank lines between requests.
        loop {
            line.clear();
            let n = self.reader.read_line(&mut line)?;
            if n == 0 {
                return Ok(None);
            }
            total += n;
            if !line.trim().is_empty() {
                break;
            }
        }
        let mut parts = line.split_whitespace();
        let (Some(method), Some(target), Some(version)) = (parts.next(), parts.next(), parts.next()) else {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad request line"));
        };
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let mut head = Head {
            method: method.to_ascii_uppercase(),
            path: percent_decode(path),
            query: query.to_owned(),
            version_11: version.eq_ignore_ascii_case("HTTP/1.1"),
            headers: Vec::new(),
        };
        loop {
            line.clear();
            let n = self.reader.read_line(&mut line)?;
            total += n;
            if n == 0 || total > MAX_HEAD {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "headers too large or truncated"));
            }
            let l = line.trim_end_matches(['\r', '\n']);
            if l.is_empty() {
                break;
            }
            if let Some((k, v)) = l.split_once(':') {
                head.headers.push((k.trim().to_owned(), v.trim().to_owned()));
            }
        }
        if head.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) {
            self.writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        Ok(Some(head))
    }

    /// A reader over the request body (by Content-Length or chunked).
    pub fn body<'a>(&'a mut self, head: &Head) -> io::Result<Box<dyn Read + 'a>> {
        if head.header("transfer-encoding").is_some_and(|t| t.to_ascii_lowercase().contains("chunked")) {
            return Ok(Box::new(ChunkedReader { inner: &mut self.reader, left: 0, done: false }));
        }
        let len = match head.header("content-length") {
            Some(v) => v.parse::<u64>().map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad content-length"))?,
            None => 0,
        };
        Ok(Box::new((&mut self.reader).take(len)))
    }

    /// Reads the whole body, up to `limit` bytes.
    pub fn read_body(&mut self, head: &Head, limit: u64) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        let n = self.body(head)?.take(limit + 1).read_to_end(&mut out)?;
        if n as u64 > limit {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "request body too large"));
        }
        Ok(out)
    }

    pub fn writer(&mut self) -> &mut TcpStream {
        &mut self.writer
    }
}

struct ChunkedReader<'a> {
    inner: &'a mut BufReader<TcpStream>,
    left: u64,
    done: bool,
}

impl Read for ChunkedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.done {
            return Ok(0);
        }
        if self.left == 0 {
            let mut line = String::new();
            self.inner.read_line(&mut line)?;
            let size = line.trim().split(';').next().unwrap_or("");
            self.left = u64::from_str_radix(size, 16).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad chunk size"))?;
            if self.left == 0 {
                // Trailers until a blank line.
                loop {
                    line.clear();
                    if self.inner.read_line(&mut line)? == 0 || line.trim().is_empty() {
                        break;
                    }
                }
                self.done = true;
                return Ok(0);
            }
        }
        let want = buf.len().min(self.left as usize);
        let n = self.inner.read(&mut buf[..want])?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated chunk"));
        }
        self.left -= n as u64;
        if self.left == 0 {
            let mut crlf = [0u8; 2];
            self.inner.read_exact(&mut crlf)?;
        }
        Ok(n)
    }
}

pub fn status_text(code: u16) -> &'static str {
    match code {
        100 => "Continue",
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

/// Writes one response. `extra` are additional header lines.
pub struct Response<'a> {
    pub out: &'a mut TcpStream,
    pub keep_alive: bool,
    pub extra: Vec<(String, String)>,
    pub head_only: bool,
}

impl Response<'_> {
    fn head(&mut self, code: u16, content_type: &str, len: Option<usize>) -> io::Result<()> {
        let mut h = format!("HTTP/1.1 {code} {}\r\n", status_text(code));
        if !content_type.is_empty() {
            h.push_str(&format!("Content-Type: {content_type}\r\n"));
        }
        match len {
            Some(n) => h.push_str(&format!("Content-Length: {n}\r\n")),
            None => h.push_str("Transfer-Encoding: chunked\r\n"),
        }
        h.push_str(&format!("Date: {}\r\n", crate::util::http_date()));
        h.push_str(if self.keep_alive { "Connection: keep-alive\r\n" } else { "Connection: close\r\n" });
        for (k, v) in &self.extra {
            h.push_str(&format!("{k}: {v}\r\n"));
        }
        h.push_str("\r\n");
        self.out.write_all(h.as_bytes())
    }

    pub fn send(&mut self, code: u16, content_type: &str, body: &[u8]) -> io::Result<()> {
        self.head(code, content_type, Some(body.len()))?;
        if !self.head_only {
            self.out.write_all(body)?;
        }
        self.out.flush()
    }

    pub fn json(&mut self, code: u16, v: &serde_json::Value) -> io::Result<()> {
        self.send(code, "application/json; charset=utf-8", serde_json::to_string(v).unwrap().as_bytes())
    }

    /// Starts a chunked response; write pieces with `chunk` and end with `finish`.
    pub fn stream(&mut self, code: u16, content_type: &str) -> io::Result<()> {
        self.head(code, content_type, None)
    }

    pub fn chunk(&mut self, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let mut buf = Vec::with_capacity(data.len() + 12);
        buf.extend_from_slice(format!("{:x}\r\n", data.len()).as_bytes());
        buf.extend_from_slice(data);
        buf.extend_from_slice(b"\r\n");
        self.out.write_all(&buf)?;
        self.out.flush()
    }

    pub fn finish(&mut self) -> io::Result<()> {
        self.out.write_all(b"0\r\n\r\n")?;
        self.out.flush()
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
