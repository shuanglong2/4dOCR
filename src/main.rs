use std::io::{Read, Write};
use std::sync::OnceLock;

use base64::Engine;
use clap::Parser;
use interprocess::local_socket::{prelude::*, GenericNamespaced, ListenerOptions, Stream};
use ocr::{ddddocr_classification, CharsetRange, Ddddocr};
use serde::{Deserialize, Serialize};

const DEFAULT_CHARSET: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const MAX_FRAME: u32 = 16 * 1024 * 1024;

static OCR: OnceLock<Ddddocr<'static>> = OnceLock::new();

#[derive(Parser, Debug)]
struct Args {
    /// Named pipe name. `\\.\pipe\` is added automatically when omitted.
    #[arg(long, default_value = "ocr")]
    pipe: String,
}

#[derive(Debug, Deserialize)]
struct Request {
    op: String,
    image: Option<String>,
    charset: Option<String>,
}

#[derive(Debug, Serialize)]
struct Response {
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
    OCR.set(engine).ok().expect("OCR already initialized");

    let name = pipe_name(&args.pipe);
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
            Ok(stream) => match serve(stream) {
                Ok(true) => break,
                Ok(false) => {}
                Err(err) => eprintln!("OCR client error: {err}"),
            },
            Err(err) => eprintln!("OCR accept error: {err}"),
        }
    }
}

fn serve(mut stream: Stream) -> std::io::Result<bool> {
    loop {
        let payload = match read_frame(&mut stream) {
            Ok(payload) => payload,
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(false),
            Err(err) => return Err(err),
        };
        let (response, stop) = handle(&payload);
        write_frame(&mut stream, &response)?;
        if stop {
            return Ok(true);
        }
    }
}

fn handle(payload: &[u8]) -> (Vec<u8>, bool) {
    let request: Request = match serde_json::from_slice(payload) {
        Ok(request) => request,
        Err(err) => {
            return (
                encode(&Response {
                    ok: false,
                    text: None,
                    error: Some(format!("invalid request: {err}")),
                }),
                false,
            );
        }
    };
    match request.op.as_str() {
        "ping" => (
            encode(&Response {
                ok: true,
                text: None,
                error: None,
            }),
            false,
        ),
        "recognize" => (encode(&recognize(request)), false),
        "shutdown" => (
            encode(&Response {
                ok: true,
                text: None,
                error: None,
            }),
            true,
        ),
        other => (
            encode(&Response {
                ok: false,
                text: None,
                error: Some(format!("unknown op: {other}")),
            }),
            false,
        ),
    }
}

fn recognize(request: Request) -> Response {
    let Some(image) = request.image else {
        return Response {
            ok: false,
            text: None,
            error: Some("missing image".to_string()),
        };
    };
    let bytes = match base64::engine::general_purpose::STANDARD.decode(image.trim()) {
        Ok(bytes) => bytes,
        Err(err) => {
            return Response {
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
    match OCR
        .get()
        .expect("OCR not initialized")
        .classification_probability_with_options(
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
                Response {
                    ok: false,
                    text: None,
                    error: Some("empty result".to_string()),
                }
            } else {
                Response {
                    ok: true,
                    text: Some(text),
                    error: None,
                }
            }
        }
        Err(err) => Response {
            ok: false,
            text: None,
            error: Some(err.to_string()),
        },
    }
}

fn encode(response: &Response) -> Vec<u8> {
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
