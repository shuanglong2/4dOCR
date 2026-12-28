use std::fs;
use std::io::{Read, Write};
use std::sync::{Mutex, OnceLock};
use std::thread;

use base64::Engine;
use clap::Parser;
use interprocess::local_socket::{prelude::*, GenericNamespaced, ListenerOptions, Stream};
use ocr::{ddddocr_classification, CharsetRange, Ddddocr};
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response as HttpResponse, Server, StatusCode};

const DEFAULT_CHARSET: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const MAX_FRAME: u32 = 16 * 1024 * 1024;
const TOKEN_HEADER: &str = "X-Token";

static OCR: OnceLock<Mutex<Ddddocr<'static>>> = OnceLock::new();

#[derive(Parser, Debug)]
struct Args {
    /// Named pipe name. `\\.\pipe\` is added automatically when omitted.
    #[arg(long, default_value = "ocr")]
    pipe: String,
    /// HTTP listen address, for example `0.0.0.0:17891`.
    #[arg(long)]
    listen: Option<String>,
    /// Shared token required in the `X-Token` request header.
    #[arg(long)]
    token: Option<String>,
    /// File that stores the shared token.
    #[arg(long)]
    token_file: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RequestBody {
    op: Option<String>,
    image: Option<String>,
    charset: Option<String>,
}

#[derive(Debug, Serialize)]
struct ResponseBody {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn main() {
    let args = Args::parse();
    let mut engine = ddddocr_classification().expect("failed to load common.onnx");
    engine.set_ranges(CharsetRange::UppercaseDigit);
    OCR.set(Mutex::new(engine))
        .ok()
        .expect("OCR already initialized");

    if let Some(addr) = args.listen.as_deref() {
        let token = load_token(&args).expect("HTTP mode needs --token or --token-file");
        serve_http(addr, token);
        return;
    }

    serve_pipe(&args.pipe);
}

fn load_token(args: &Args) -> Result<String, String> {
    if let Some(token) = args
        .token
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return Ok(token.to_string());
    }
    if let Some(path) = args.token_file.as_deref() {
        let token = fs::read_to_string(path).map_err(|err| format!("read token file: {err}"))?;
        let token = token.trim().to_string();
        if token.is_empty() {
            return Err("token file is empty".to_string());
        }
        return Ok(token);
    }
    if let Ok(token) = std::env::var("OCR_TOKEN") {
        let token = token.trim().to_string();
        if !token.is_empty() {
            return Ok(token);
        }
    }
    Err("missing token".to_string())
}

fn serve_http(addr: &str, token: String) {
    let server = Server::http(addr).unwrap_or_else(|err| panic!("failed to listen {addr}: {err}"));
    eprintln!("OCR HTTP listening on {addr}");
    for request in server.incoming_requests() {
        let token = token.clone();
        thread::spawn(move || handle_http(request, &token));
    }
}

fn handle_http(mut request: Request, token: &str) {
    if !token_matches(request_token(&request), token) {
        let _ = request.respond(json_http(
            401,
            &ResponseBody {
                ok: false,
                text: None,
                error: Some("unauthorized".to_string()),
            },
        ));
        return;
    }

    let path = request.url().split('?').next().unwrap_or("/");
    let method = request.method().clone();
    let (status, body) = match (method, path) {
        (Method::Get, "/ping") | (Method::Post, "/ping") => (
            200,
            ResponseBody {
                ok: true,
                text: None,
                error: None,
            },
        ),
        (Method::Post, "/recognize") => {
            let mut payload = Vec::new();
            if request
                .as_reader()
                .take(u64::from(MAX_FRAME) + 1)
                .read_to_end(&mut payload)
                .is_err()
            {
                (
                    400,
                    ResponseBody {
                        ok: false,
                        text: None,
                        error: Some("invalid body".to_string()),
                    },
                )
            } else if payload.len() as u32 > MAX_FRAME {
                (
                    413,
                    ResponseBody {
                        ok: false,
                        text: None,
                        error: Some("body too large".to_string()),
                    },
                )
            } else {
                match serde_json::from_slice::<RequestBody>(&payload) {
                    Ok(body) => {
                        let result = recognize(body);
                        let status = if result.ok { 200 } else { 400 };
                        (status, result)
                    }
                    Err(err) => (
                        400,
                        ResponseBody {
                            ok: false,
                            text: None,
                            error: Some(format!("invalid request: {err}")),
                        },
                    ),
                }
            }
        }
        _ => (
            404,
            ResponseBody {
                ok: false,
                text: None,
                error: Some("not found".to_string()),
            },
        ),
    };
    let _ = request.respond(json_http(status, &body));
}

fn request_token(request: &Request) -> &str {
    request
        .headers()
        .iter()
        .find(|header| header.field.equiv(TOKEN_HEADER))
        .map(|header| header.value.as_str())
        .unwrap_or("")
}

fn token_matches(got: &str, expect: &str) -> bool {
    if got.len() != expect.len() {
        return false;
    }
    got.bytes()
        .zip(expect.bytes())
        .fold(0u8, |acc, (left, right)| acc | (left ^ right))
        == 0
}

fn json_http(status: u16, body: &ResponseBody) -> HttpResponse<std::io::Cursor<Vec<u8>>> {
    let payload = encode(body);
    let mut response = HttpResponse::from_data(payload).with_status_code(StatusCode(status));
    if let Ok(header) = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]) {
        response.add_header(header);
    }
    response
}

fn serve_pipe(pipe: &str) {
    let name = pipe_name(pipe);
    let ns_name = name
        .as_str()
        .to_ns_name::<GenericNamespaced>()
        .expect("invalid pipe name");
    let listener = ListenerOptions::new()
        .name(ns_name)
        .create_sync()
        .expect("failed to create OCR pipe");

    for conn in listener.incoming() {
        match conn {
            Ok(stream) => match serve_pipe_client(stream) {
                Ok(true) => break,
                Ok(false) => {}
                Err(err) => eprintln!("OCR client error: {err}"),
            },
            Err(err) => eprintln!("OCR accept error: {err}"),
        }
    }
}

fn serve_pipe_client(mut stream: Stream) -> std::io::Result<bool> {
    loop {
        let payload = match read_frame(&mut stream) {
            Ok(payload) => payload,
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(false),
            Err(err) => return Err(err),
        };
        let (response, stop) = handle_pipe(&payload);
        write_frame(&mut stream, &response)?;
        if stop {
            return Ok(true);
        }
    }
}

fn handle_pipe(payload: &[u8]) -> (Vec<u8>, bool) {
    let request: RequestBody = match serde_json::from_slice(payload) {
        Ok(request) => request,
        Err(err) => {
            return (
                encode(&ResponseBody {
                    ok: false,
                    text: None,
                    error: Some(format!("invalid request: {err}")),
                }),
                false,
            );
        }
    };
    match request.op.as_deref().unwrap_or("") {
        "ping" => (
            encode(&ResponseBody {
                ok: true,
                text: None,
                error: None,
            }),
            false,
        ),
        "recognize" => (encode(&recognize(request)), false),
        "shutdown" => (
            encode(&ResponseBody {
                ok: true,
                text: None,
                error: None,
            }),
            true,
        ),
        other => (
            encode(&ResponseBody {
                ok: false,
                text: None,
                error: Some(format!("unknown op: {other}")),
            }),
            false,
        ),
    }
}

fn recognize(request: RequestBody) -> ResponseBody {
    let Some(image) = request.image else {
        return ResponseBody {
            ok: false,
            text: None,
            error: Some("missing image".to_string()),
        };
    };
    let bytes = match base64::engine::general_purpose::STANDARD.decode(image.trim()) {
        Ok(bytes) => bytes,
        Err(err) => {
            return ResponseBody {
                ok: false,
                text: None,
                error: Some(format!("invalid image: {err}")),
            };
        }
    };
    let charset = request
        .charset
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_CHARSET.to_string());
    let engine = OCR.get().expect("OCR not initialized");
    let guard = engine.lock().expect("OCR lock");
    match guard.classification_probability_with_options(
        bytes,
        false,
        None,
        Some(CharsetRange::from(charset.as_str())),
    ) {
        Ok(mut result) => {
            let text: String = result
                .get_text()
                .chars()
                .filter(|ch| ch.is_ascii_alphanumeric())
                .map(|ch| ch.to_ascii_uppercase())
                .collect();
            if text.is_empty() {
                ResponseBody {
                    ok: false,
                    text: None,
                    error: Some("empty result".to_string()),
                }
            } else {
                ResponseBody {
                    ok: true,
                    text: Some(text),
                    error: None,
                }
            }
        }
        Err(err) => ResponseBody {
            ok: false,
            text: None,
            error: Some(err.to_string()),
        },
    }
}

fn encode(response: &ResponseBody) -> Vec<u8> {
    serde_json::to_vec(response)
        .unwrap_or_else(|_| br#"{"ok":false,"error":"encode failed"}"#.to_vec())
}

fn read_frame(stream: &mut Stream) -> std::io::Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf);
    if len == 0 || len > MAX_FRAME {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid frame length",
        ));
    }
    let mut payload = vec![0u8; len as usize];
    stream.read_exact(&mut payload)?;
    Ok(payload)
}

fn write_frame(stream: &mut Stream, payload: &[u8]) -> std::io::Result<()> {
    let len = u32::try_from(payload.len())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "response too large"))?;
    stream.write_all(&len.to_le_bytes())?;
    stream.write_all(payload)?;
    stream.flush()
}

fn pipe_name(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with(r"\\.\pipe\") {
        trimmed.trim_start_matches(r"\\.\pipe\").to_string()
    } else {
        trimmed.to_string()
    }
}
