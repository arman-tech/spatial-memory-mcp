//! `spatial-memory map` (B-264; SPEC section 7): every memory of the
//! current folder's project drawn where the map places it, on one page
//! that runs on this computer and loads nothing.
//!
//! **Data.** The command asks the daemon for the project's regions with
//! every point (`regions` with `coords` and an explicit limit, so the
//! token budget leaves nothing out), then for an export of the project,
//! the only reply that carries every memory's text. The two are joined by
//! memory id. A point whose memory is not in the export (it changed
//! between the two calls) is drawn without text and counted as missing.
//! When the project's name is ambiguous or unknown to `export`, the whole
//! store is exported instead and the join keeps only the map's memories.
//!
//! **Page.** One HTML file, `<profile dir>/map/map-<name>-<hash>.html`,
//! with its script, style and data inline. The hash is taken over the
//! project's identity key, so two projects that share a name get two
//! pages. Its content security policy
//! allows only that script and that style, by hash, and nothing from the
//! network. Memory text reaches the page as JSON in a data block whose
//! `<`, `>` and `&` are escaped, and the script puts it on the page only as
//! text (`textContent` and the canvas), never as markup.
//!
//! **Files.** The export is written to a temporary file in the map folder
//! and deleted once read. The page is written to a temporary file and
//! renamed over the project's previous page. A temporary file of this
//! command older than an hour, left by a run that was stopped, is deleted
//! by the next run; nothing else in the folder is.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sm_core::error::{CoreError, Result};
use sm_core::hash::{sha256, sha256_hex};
use sm_core::ids::MemoryId;
use sm_core::paths::ProfilePaths;
use sm_core::protocol::{
    ExportParams, MAX_CENTRAL, MapPoint, Op, RegionsParams, RegionsReply, Reply,
};
use sm_core::time::Timestamp;
use sm_core::types::{Provenance, SourceTag};

const PAGE_HTML: &str = include_str!("map/page.html");
const PAGE_CSS: &str = include_str!("map/page.css");
const PAGE_JS: &str = include_str!("map/page.js");

/// The export header this reader knows: `sm-share`'s `EXPORT_FORMAT` and
/// `EXPORT_VERSION` (`sm-cli` does not depend on `sm-share`; the
/// integration test reads a real export).
const EXPORT_FORMAT: &str = "spatial-memory-export";
const EXPORT_VERSION: u32 = 1;

/// A temporary file older than this was left by a run that was stopped.
const STALE: Duration = Duration::from_secs(3600);

/// The longest readable part of a page's file name.
const SLUG_MAX: usize = 60;

/// What `map` printed and the page it wrote, if any.
#[derive(Debug)]
pub struct Outcome {
    pub stdout: String,
    pub stderr: String,
    pub file: Option<PathBuf>,
}

/// The folder the pages are written to: `map` in the profile's folder.
pub fn map_dir(paths: &ProfilePaths) -> PathBuf {
    paths.dir.join("map")
}

/// Builds the page of the project of the request's folder in `dir`.
/// `key` is that project's identity key (`ProjectIdentity::key`), which
/// names the page. `call` sends one operation to the daemon.
pub fn run(dir: &Path, key: &str, call: impl Fn(Op) -> Result<Reply>) -> Result<Outcome> {
    let reply = match call(Op::Regions(RegionsParams {
        coords: true,
        central: Some(MAX_CENTRAL),
        label: None,
        limit: Some(u32::MAX),
    }))? {
        Reply::Regions(r) => r,
        _ => return Err(unexpected("regions")),
    };
    if reply.truncated {
        return Err(CoreError::internal(format!(
            "the daemon cut the map short ({} left out) although no budget applied",
            reply.omitted
        ))
        .with_next_action(
            "Run `spatial-memory map` again; if it repeats, run `spatial-memory doctor`.",
        ));
    }
    let points = reply
        .points
        .as_deref()
        .ok_or_else(|| unexpected("regions"))?;
    if points.is_empty() {
        return Ok(Outcome {
            stdout: format!("Project {} has no memories to map yet.\n", reply.project),
            stderr: String::new(),
            file: None,
        });
    }

    fs::create_dir_all(dir).map_err(|e| {
        CoreError::storage(format!("cannot create {}: {e}", dir.display()))
            .with_next_action("Check that the profile's folder is writable.")
    })?;
    sweep(dir, SystemTime::now());

    let wanted: HashSet<MemoryId> = points.iter().map(|p| p.id).collect();
    let texts = read_texts(dir, &reply.project, &wanted, &call)?;
    let made = Timestamp::now().to_rfc3339();
    let page = page_data(&reply, points, &texts, &made);
    let html = render(&page.data)?;
    let file = dir.join(file_name(&reply.project, key));
    write_atomic(&file, html.as_bytes())?;

    let regions = reply.regions.len();
    let mut stdout = format!(
        "Mapped {} {} of project {} in {regions} {} ({} unclustered).\n",
        page.data.points.len(),
        plural(page.data.points.len(), "memory", "memories"),
        reply.project,
        plural(regions, "region", "regions"),
        reply.unclustered,
    );
    stdout.push_str(&format!("{}\n", file.display()));
    let mut stderr = String::new();
    if page.data.missing > 0 {
        stderr.push_str(&format!(
            "note: {} {} changed while the map was read and {} drawn without text. Run \
             `spatial-memory map` again to read them.\n",
            page.data.missing,
            plural(page.data.missing, "memory", "memories"),
            plural(page.data.missing, "is", "are"),
        ));
    }
    if page.unplaced > 0 {
        stderr.push_str(&format!(
            "note: {} {} no position on the map and {} left off the page.\n",
            page.unplaced,
            plural(page.unplaced, "memory has", "memories have"),
            plural(page.unplaced, "is", "are"),
        ));
    }
    Ok(Outcome {
        stdout,
        stderr,
        file: Some(file),
    })
}

fn plural<'a>(n: usize, one: &'a str, many: &'a str) -> &'a str {
    if n == 1 { one } else { many }
}

fn unexpected(op: &str) -> CoreError {
    CoreError::internal(format!("the daemon gave an unexpected reply to {op}")).with_next_action(
        "Run `spatial-memory status` to check the daemon's build, then try again.",
    )
}

// ---------------------------------------------------------------------------
// The export
// ---------------------------------------------------------------------------

/// A file deleted when it goes out of scope.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn temp_name(stem: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!(".{stem}-{}-{nanos}", std::process::id())
}

/// The text of every memory in `wanted`, from an export of `project`, or
/// of the whole store when `export` cannot select the project by name (two
/// projects share it, or it was renamed after `regions` answered).
fn read_texts(
    dir: &Path,
    project: &str,
    wanted: &HashSet<MemoryId>,
    call: &impl Fn(Op) -> Result<Reply>,
) -> Result<HashMap<MemoryId, ExportedMemory>> {
    use sm_core::error::ErrorCode;
    match export_once(dir, Some(project), wanted, call) {
        Err(e) if matches!(e.code, ErrorCode::InvalidInput | ErrorCode::NotFound) => {
            export_once(dir, None, wanted, call)
        }
        other => other,
    }
}

fn export_once(
    dir: &Path,
    project: Option<&str>,
    wanted: &HashSet<MemoryId>,
    call: &impl Fn(Op) -> Result<Reply>,
) -> Result<HashMap<MemoryId, ExportedMemory>> {
    let tmp = TempFile(dir.join(format!("{}.jsonl", temp_name("export"))));
    match call(Op::Export(ExportParams {
        path: tmp.0.to_string_lossy().into_owned(),
        project: project.map(str::to_owned),
    }))? {
        Reply::Export(_) => {}
        _ => return Err(unexpected("export")),
    }
    let file = File::open(&tmp.0).map_err(|e| {
        CoreError::storage(format!("cannot read the export {}: {e}", tmp.0.display()))
            .with_next_action("Run `spatial-memory map` again.")
    })?;
    read_export(BufReader::new(file), wanted)
}

#[derive(Deserialize)]
struct Header {
    format: String,
    version: u32,
}

/// One line after the header. Project and link lines have no `memory`.
#[derive(Deserialize)]
struct ExportLine {
    #[serde(default)]
    memory: Option<ExportedMemory>,
}

/// The fields of an export's memory line the page shows. Unknown fields
/// are ignored, so an export that grows a field still reads.
#[derive(Debug, Deserialize)]
struct ExportedMemory {
    id: MemoryId,
    #[serde(rename = "type", default)]
    memory_type: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    origin: Option<String>,
    #[serde(default)]
    title: Option<String>,
    content: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    created_at: Option<String>,
    #[serde(default)]
    updated_at: Option<String>,
    #[serde(default)]
    provenance: Option<Provenance>,
}

fn bad_export(message: String) -> CoreError {
    CoreError::internal(message).with_next_action(
        "Run `spatial-memory status`: the daemon may be another build than this command.",
    )
}

/// Reads an export, keeping the memories in `wanted`. An error names the
/// line and column only: a parser message can quote the memory's text.
fn read_export(
    reader: impl BufRead,
    wanted: &HashSet<MemoryId>,
) -> Result<HashMap<MemoryId, ExportedMemory>> {
    let io = |e: std::io::Error| {
        CoreError::storage(format!("cannot read the export: {e}"))
            .with_next_action("Run `spatial-memory map` again.")
    };
    let mut lines = reader.lines();
    let first = lines
        .next()
        .transpose()
        .map_err(io)?
        .ok_or_else(|| bad_export("the export is empty".to_owned()))?;
    let header: Header = serde_json::from_str(&first).map_err(|e| {
        bad_export(format!(
            "the export's header could not be read ({:?} at column {})",
            e.classify(),
            e.column()
        ))
    })?;
    if header.format != EXPORT_FORMAT || header.version > EXPORT_VERSION {
        return Err(bad_export(format!(
            "the export is {:?} version {}; this build reads {EXPORT_FORMAT:?} up to version \
             {EXPORT_VERSION}",
            header.format, header.version
        )));
    }
    let mut out = HashMap::with_capacity(wanted.len());
    for (n, line) in lines.enumerate() {
        let line = line.map_err(io)?;
        if line.trim().is_empty() {
            continue;
        }
        let parsed: ExportLine = serde_json::from_str(&line).map_err(|e| {
            bad_export(format!(
                "line {} of the export could not be read ({:?} at column {})",
                n + 1,
                e.classify(),
                e.column()
            ))
        })?;
        if let Some(m) = parsed.memory
            && wanted.contains(&m.id)
        {
            out.insert(m.id, m);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The page's data
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct PageData<'a> {
    project: &'a str,
    run: i64,
    made: &'a str,
    clustered: bool,
    missing: usize,
    regions: Vec<PageRegion<'a>>,
    points: Vec<PagePoint<'a>>,
}

#[derive(Debug, Serialize)]
struct PageRegion<'a> {
    n: u32,
    size: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    label: Option<&'a str>,
    central: Vec<MemoryId>,
}

/// One memory on the page. The fields after `y` are absent when the
/// memory was not in the export.
#[derive(Debug, Serialize)]
struct PagePoint<'a> {
    id: MemoryId,
    #[serde(skip_serializing_if = "Option::is_none")]
    r: Option<u32>,
    x: f32,
    y: f32,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    kind: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    origin: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
    #[serde(skip_serializing_if = "no_tags")]
    tags: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    created: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    updated: Option<&'a str>,
}

fn no_tags(tags: &&[String]) -> bool {
    tags.is_empty()
}

struct Page<'a> {
    data: PageData<'a>,
    /// Points left off the page because a coordinate was not finite. The
    /// map gives none today: the projection refuses a non-finite value and
    /// placement averages finite ones. This guards the page's arithmetic.
    unplaced: usize,
}

fn page_data<'a>(
    reply: &'a RegionsReply,
    points: &'a [MapPoint],
    texts: &'a HashMap<MemoryId, ExportedMemory>,
    made: &'a str,
) -> Page<'a> {
    let regions = reply
        .regions
        .iter()
        .map(|r| PageRegion {
            n: r.region,
            size: r.size,
            label: r.label.as_deref(),
            central: r.central.iter().map(|m| m.id).collect(),
        })
        .collect();
    let mut missing = 0;
    let mut unplaced = 0;
    let mut out = Vec::with_capacity(points.len());
    for p in points {
        if !(p.x.is_finite() && p.y.is_finite()) {
            unplaced += 1;
            continue;
        }
        let m = texts.get(&p.id);
        if m.is_none() {
            missing += 1;
        }
        out.push(PagePoint {
            id: p.id,
            r: p.region,
            x: p.x,
            y: p.y,
            kind: m.and_then(|m| m.memory_type.as_deref()),
            status: m.and_then(|m| m.status.as_deref()),
            origin: m.and_then(|m| m.origin.as_deref()),
            source: m
                .and_then(|m| m.provenance.as_ref())
                .map(|p| SourceTag::of(p).as_str()),
            title: m.and_then(|m| m.title.as_deref()),
            text: m.map(|m| m.content.as_str()),
            tags: m.map(|m| m.tags.as_slice()).unwrap_or_default(),
            created: m.and_then(|m| m.created_at.as_deref()),
            updated: m.and_then(|m| m.updated_at.as_deref()),
        });
    }
    Page {
        data: PageData {
            project: &reply.project,
            run: reply.run.0,
            made,
            clustered: reply.clustered,
            missing,
            regions,
            points: out,
        },
        unplaced,
    }
}

// ---------------------------------------------------------------------------
// The page
// ---------------------------------------------------------------------------

/// `text` with LF line ends. A browser reads CR LF in a script as LF
/// before it hashes the script, so the hash is taken over LF text; a
/// checkout with CR LF line ends must give the same page.
fn lf(text: &str) -> Cow<'_, str> {
    if text.contains('\r') {
        Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(text)
    }
}

/// The page's content security policy: its one script and its one style,
/// by hash, and nothing else.
fn csp(js: &str, css: &str) -> String {
    format!(
        "default-src 'none'; script-src 'sha256-{}'; style-src 'sha256-{}'; base-uri 'none'; \
         form-action 'none'",
        base64(&sha256(js.as_bytes())),
        base64(&sha256(css.as_bytes()))
    )
}

/// JSON that can sit inside a `<script>` element: `<`, `>` and `&` cannot
/// end the element or open a comment, and U+2028 and U+2029 are escaped
/// as JavaScript once required. Each appears in JSON only inside a string,
/// where the escape means the same character.
fn escape_json(json: &str) -> String {
    let mut out = String::with_capacity(json.len() + json.len() / 32);
    for c in json.chars() {
        match c {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c => out.push(c),
        }
    }
    out
}

/// Replaces each `{{NAME}}` of `template` that `values` names, in one pass:
/// a value is never searched for placeholders itself.
fn fill(template: &str, values: &[(&str, &str)]) -> String {
    let extra: usize = values.iter().map(|(_, v)| v.len()).sum();
    let mut out = String::with_capacity(template.len() + extra);
    let mut rest = template;
    while let Some(at) = rest.find("{{") {
        out.push_str(&rest[..at]);
        let after = &rest[at + 2..];
        if let Some(end) = after.find("}}")
            && let Some((_, value)) = values.iter().find(|(k, _)| *k == &after[..end])
        {
            out.push_str(value);
            rest = &after[end + 2..];
        } else {
            out.push_str("{{");
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn render(data: &PageData<'_>) -> Result<String> {
    let json = serde_json::to_string(data).map_err(|e| {
        CoreError::internal(format!("cannot write the page's data: {e}"))
            .with_next_action("Run `spatial-memory map` again.")
    })?;
    let js = lf(PAGE_JS);
    let css = lf(PAGE_CSS);
    let html = lf(PAGE_HTML);
    let policy = csp(&js, &css);
    let data = escape_json(&json);
    Ok(fill(
        &html,
        &[
            ("CSP", policy.as_str()),
            ("CSS", &*css),
            ("DATA", data.as_str()),
            ("JS", &*js),
        ],
    ))
}

/// Standard base64 with padding (RFC 4648 section 4), for the hashes.
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for (i, shift) in [18u32, 12, 6, 0].into_iter().enumerate() {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[((n >> shift) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// The readable part of a page's name: lower-case ASCII letters and
/// digits, any other run of characters as one `-`.
fn slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.truncate(SLUG_MAX);
    let out = out.trim_end_matches('-');
    if out.is_empty() {
        String::from("project")
    } else {
        out.to_owned()
    }
}

/// `map-<slug of the name>-<8 hex digits of the key's SHA-256>.html`: the
/// same project gives the same file, so a new page replaces the last, and
/// two projects that share a name (two clones in different folders) give
/// two files.
fn file_name(name: &str, key: &str) -> String {
    let hash = sha256_hex(key.as_bytes());
    format!("map-{}-{}.html", slug(name), &hash[..8])
}

fn write_atomic(target: &Path, bytes: &[u8]) -> Result<()> {
    let write_error = |e: std::io::Error| {
        CoreError::storage(format!("cannot write {}: {e}", target.display())).with_next_action(
            "Check that the profile's folder is writable and that no program holds the page \
             open, then run `spatial-memory map` again.",
        )
    };
    let dir = target.parent().unwrap_or(Path::new("."));
    let name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = TempFile(dir.join(temp_name(&format!("{name}.tmp"))));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp.0)
        .map_err(write_error)?;
    file.write_all(bytes).map_err(write_error)?;
    file.sync_all().map_err(write_error)?;
    drop(file);
    fs::rename(&tmp.0, target).map_err(write_error)
}

/// Whether `name` is one of this command's temporary files: a page being
/// written (`.map-…`), an export (`.export-…`), or the daemon's own
/// temporary file for that export (`..export-…`).
fn is_temp(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('.') else {
        return false;
    };
    let rest = rest.strip_prefix('.').unwrap_or(rest);
    rest.starts_with("map-") || rest.starts_with("export-")
}

/// Deletes the temporary files a stopped run left in `dir` more than
/// [`STALE`] ago, and nothing else. Errors are ignored: a file that cannot
/// be deleted is tried again next time.
fn sweep(dir: &Path, now: SystemTime) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if !is_temp(&entry.file_name().to_string_lossy()) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let old = meta
            .modified()
            .ok()
            .and_then(|t| now.duration_since(t).ok())
            .is_some_and(|age| age > STALE);
        if old && meta.is_file() {
            let _ = fs::remove_file(entry.path());
        }
    }
}

// ---------------------------------------------------------------------------
// Opening the page
// ---------------------------------------------------------------------------

fn open_error(detail: String) -> CoreError {
    CoreError::internal(format!("the page was written but not opened: {detail}"))
        .with_next_action("Open the file named above in a browser.")
}

/// Opens `path` with the program the system uses for HTML files.
#[cfg(windows)]
pub fn open_file(path: &Path) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::Com::{
        COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx,
    };
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    let file: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let verb: Vec<u16> = "open".encode_utf16().chain(Some(0)).collect();
    // SAFETY: the reserved argument is null as required and the flags are
    // valid. ShellExecute's documentation asks for COM on the calling
    // thread; a failure (the thread already chose another model) leaves
    // ShellExecute usable and is ignored. The process exits soon after,
    // so COM is not uninitialised.
    unsafe {
        let _ = CoInitializeEx(
            std::ptr::null(),
            (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32,
        );
    }
    // SAFETY: `verb` and `file` are NUL-terminated UTF-16 buffers that
    // outlive the call; the window, parameters and folder are null, which
    // ShellExecuteW accepts. It reads the strings and writes no memory of
    // this process.
    let code = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            verb.as_ptr(),
            file.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    // Above 32 is success (ShellExecuteW's documentation).
    if code.addr() > 32 {
        Ok(())
    } else {
        Err(open_error(format!("ShellExecute returned {}", code.addr())))
    }
}

/// Opens `path` with the program the system uses for HTML files.
#[cfg(target_os = "macos")]
pub fn open_file(path: &Path) -> Result<()> {
    use std::process::{Command, Stdio};
    let status = Command::new("open")
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| open_error(format!("cannot run open: {e}")))?;
    if status.success() {
        Ok(())
    } else {
        Err(open_error(format!("open exited with {status}")))
    }
}

/// Opens `path` with the program the system uses for HTML files.
/// `xdg-open` can wait until the browser it starts is closed, so a shell
/// starts it in the background and returns.
#[cfg(all(unix, not(target_os = "macos")))]
pub fn open_file(path: &Path) -> Result<()> {
    use std::process::{Command, Stdio};
    let status = Command::new("sh")
        .arg("-c")
        .arg("command -v xdg-open >/dev/null 2>&1 || exit 127; xdg-open \"$1\" >/dev/null 2>&1 &")
        .arg("sh")
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| open_error(format!("cannot run sh: {e}")))?;
    match status.code() {
        Some(0) => Ok(()),
        Some(127) => Err(open_error("xdg-open is not installed".to_owned())),
        _ => Err(open_error(format!("sh exited with {status}"))),
    }
}

/// Opens `path` with the program the system uses for HTML files.
#[cfg(not(any(windows, unix)))]
pub fn open_file(_path: &Path) -> Result<()> {
    Err(open_error(
        "this system has no known way to open a file".to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm_core::ids::RunId;
    use sm_core::protocol::Region;

    fn id(n: u128) -> MemoryId {
        MemoryId::parse(&format!("00000000-0000-7000-8000-{n:012x}")).unwrap()
    }

    #[test]
    fn s7_map_base64_matches_rfc4648_vectors() {
        let cases = [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ];
        for (input, want) in cases {
            assert_eq!(base64(input.as_bytes()), want, "{input:?}");
        }
    }

    #[test]
    fn s7_map_data_cannot_close_the_script_element() {
        let json = serde_json::to_string(&serde_json::json!({
            "text": "</script><script>alert(1)</script> <!-- & \u{2028}\u{2029}"
        }))
        .unwrap();
        let escaped = escape_json(&json);
        for bad in ["<", ">", "&", "\u{2028}", "\u{2029}"] {
            assert!(!escaped.contains(bad), "{bad:?} left in {escaped}");
        }
        let back: serde_json::Value = serde_json::from_str(&escaped).unwrap();
        let original: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(back, original, "the escapes mean the same text");
    }

    #[test]
    fn s7_map_page_sources_cannot_end_their_elements() {
        let js = lf(PAGE_JS).to_ascii_lowercase();
        let css = lf(PAGE_CSS).to_ascii_lowercase();
        assert!(!js.contains("</script"));
        assert!(!js.contains("<!--"));
        assert!(!css.contains("</style"));
        let html = lf(PAGE_HTML);
        for key in ["{{CSP}}", "{{CSS}}", "{{DATA}}", "{{JS}}"] {
            assert_eq!(html.matches(key).count(), 1, "{key} once in the template");
        }
        assert_eq!(html.matches("{{").count(), 4, "no other placeholder");
    }

    #[test]
    fn s7_map_policy_hashes_the_page_script_and_style() {
        let page = render(&PageData {
            project: "demo",
            run: 1,
            made: "2026-12-06T00:00:00Z",
            clustered: false,
            missing: 0,
            regions: Vec::new(),
            points: Vec::new(),
        })
        .unwrap();
        let between = |open: &str, close: &str| {
            let start = page.find(open).unwrap() + open.len();
            let end = start + page[start..].find(close).unwrap();
            page[start..end].to_owned()
        };
        let script = between("<script>", "</script>");
        let style = between("<style>", "</style>");
        assert_eq!(script, lf(PAGE_JS));
        assert_eq!(style, lf(PAGE_CSS));
        assert!(!page.contains('\r'), "the page has LF line ends only");
        let policy = between("http-equiv=\"Content-Security-Policy\" content=\"", "\"");
        assert!(policy.starts_with("default-src 'none'; "));
        assert!(policy.contains(&format!("'sha256-{}'", base64(&sha256(script.as_bytes())))));
        assert!(policy.contains(&format!("'sha256-{}'", base64(&sha256(style.as_bytes())))));
        assert!(!policy.contains("unsafe"));
    }

    #[test]
    fn s7_map_fill_replaces_each_placeholder_once_and_never_rescans() {
        let out = fill("a{{X}}b{{Y}}c{{Z}}d{{", &[("X", "{{Y}}"), ("Y", "y")]);
        assert_eq!(out, "a{{Y}}byc{{Z}}d{{");
    }

    #[test]
    fn s7_map_file_names_are_stable_and_safe() {
        assert_eq!(slug("Spatial Memory_MCP"), "spatial-memory-mcp");
        assert_eq!(slug("--a..b--"), "a-b");
        assert_eq!(slug("日本"), "project");
        assert_eq!(slug(&"x".repeat(80)).len(), SLUG_MAX);
        let key = "git:github.com/org/spatial-memory-mcp";
        let name = file_name("Spatial Memory_MCP", key);
        assert!(name.starts_with("map-spatial-memory-mcp-") && name.ends_with(".html"));
        assert_eq!(name, file_name("Spatial Memory_MCP", key), "stable");
        assert_ne!(
            file_name("app", "path:c:/work/one/app"),
            file_name("app", "path:c:/work/two/app"),
            "two projects that share a name get two pages"
        );
        assert_ne!(
            file_name("日本", "path:c:/日本"),
            file_name("中国", "path:c:/中国"),
            "the hash tells apart names with no readable part"
        );
    }

    fn export_text(lines: &[serde_json::Value]) -> String {
        lines
            .iter()
            .map(|l| format!("{l}\n"))
            .collect::<Vec<_>>()
            .concat()
    }

    fn header(version: u32) -> serde_json::Value {
        serde_json::json!({
            "format": EXPORT_FORMAT, "version": version, "build": "test",
            "exported_at": "2026-12-06T00:00:00Z", "schema": 3
        })
    }

    fn memory_line(n: u128, content: &str) -> serde_json::Value {
        serde_json::json!({"memory": {
            "id": id(n), "project": "key", "type": "decision", "status": "active",
            "title": format!("title {n}"), "content": content, "content_hash": "h",
            "origin": "local", "importance": 0.5, "tags": ["t"],
            "created_at": "2026-12-01T10:00:00Z", "updated_at": "2026-12-02T10:00:00Z",
            "provenance": {"source": "agent"}, "anchors": [], "a_future_field": 1
        }})
    }

    #[test]
    fn s7_map_export_join_keeps_map_memories_and_counts_the_missing() {
        let text = export_text(&[
            header(1),
            serde_json::json!({"project": {"identity": "key", "name": "demo"}}),
            memory_line(1, "first"),
            memory_line(2, "second"),
            memory_line(9, "not on the map"),
            serde_json::json!({"link": {"project": "key"}}),
        ]);
        let wanted: HashSet<MemoryId> = [id(1), id(2), id(3)].into_iter().collect();
        let texts = read_export(text.as_bytes(), &wanted).unwrap();
        assert_eq!(texts.len(), 2);
        assert!(!texts.contains_key(&id(9)));

        let reply = RegionsReply {
            run: RunId(7),
            project: "demo".into(),
            memories: 4,
            clustered: true,
            cached: false,
            regions: vec![Region {
                region: 0,
                size: 2,
                label: Some("Decisions".into()),
                central: Vec::new(),
            }],
            unclustered: 1,
            points: None,
            truncated: false,
            omitted: 0,
        };
        let points = vec![
            MapPoint {
                id: id(1),
                region: Some(0),
                x: 0.5,
                y: -1.0,
            },
            MapPoint {
                id: id(2),
                region: Some(0),
                x: 1.5,
                y: 2.0,
            },
            MapPoint {
                id: id(3),
                region: None,
                x: 3.0,
                y: 0.0,
            },
            MapPoint {
                id: id(4),
                region: None,
                x: f32::NAN,
                y: 0.0,
            },
        ];
        let page = page_data(&reply, &points, &texts, "2026-12-06T00:00:00Z");
        assert_eq!(
            page.unplaced, 1,
            "a point without a finite position is left off"
        );
        assert_eq!(
            page.data.missing, 1,
            "memory 3 is on the map but not in the export"
        );
        assert_eq!(page.data.points.len(), 3);
        let json = serde_json::to_value(&page.data).unwrap();
        let first = &json["points"][0];
        assert_eq!(first["text"], "first");
        assert_eq!(first["type"], "decision");
        assert_eq!(first["source"], SourceTag::Saved.as_str());
        assert_eq!(first["r"], 0);
        let third = &json["points"][2];
        assert!(third.get("text").is_none() && third.get("r").is_none());
        assert_eq!(json["regions"][0]["label"], "Decisions");
        assert_eq!(json["run"], 7);
    }

    #[test]
    fn s7_map_export_of_an_unknown_format_or_newer_version_is_refused() {
        let wanted = HashSet::new();
        let newer = export_text(&[header(EXPORT_VERSION + 1)]);
        let e = read_export(newer.as_bytes(), &wanted).unwrap_err();
        assert!(e.message.contains("version"), "{}", e.message);
        let other = export_text(&[serde_json::json!({"format": "other", "version": 1})]);
        assert!(read_export(other.as_bytes(), &wanted).is_err());
        assert!(read_export(&b""[..], &wanted).is_err());
    }

    #[test]
    fn s7_map_export_errors_never_quote_memory_text() {
        let wanted = HashSet::new();
        let broken = format!(
            "{}\n{{\"memory\": {{\"id\": 5, \"content\": \"SECRET-WORDS\"}}}}\n",
            header(1)
        );
        let e = read_export(broken.as_bytes(), &wanted).unwrap_err();
        assert!(e.message.contains("line 1"), "{}", e.message);
        assert!(!e.message.contains("SECRET"), "{}", e.message);
    }

    fn regions_reply(points: Vec<MapPoint>, truncated: bool) -> Reply {
        Reply::Regions(RegionsReply {
            run: RunId(3),
            project: "demo".into(),
            memories: points.len() as u32,
            clustered: false,
            cached: true,
            regions: vec![Region {
                region: 0,
                size: points.len() as u32,
                label: None,
                central: Vec::new(),
            }],
            unclustered: 0,
            points: Some(points),
            truncated,
            omitted: u32::from(truncated),
        })
    }

    /// A daemon that answers `regions` with `reply` and writes `export`
    /// to the path an export names, recording what it was asked.
    fn fake_daemon(
        reply: Reply,
        export: String,
        asked: &std::cell::RefCell<Vec<Op>>,
    ) -> impl Fn(Op) -> Result<Reply> + '_ {
        move |op: Op| {
            asked.borrow_mut().push(op.clone());
            match op {
                Op::Regions(p) => {
                    assert!(p.coords, "the page needs every position");
                    assert_eq!(p.limit, Some(u32::MAX), "no budget may leave points out");
                    Ok(reply.clone())
                }
                Op::Export(p) => {
                    fs::write(&p.path, &export).unwrap();
                    Ok(Reply::Export(
                        serde_json::from_value(serde_json::json!({
                            "path": p.path, "projects": 1, "memories": 2, "links": 0
                        }))
                        .unwrap(),
                    ))
                }
                other => panic!("unexpected op {other:?}"),
            }
        }
    }

    #[test]
    fn s7_map_run_writes_one_page_and_leaves_no_export_behind() {
        let dir = tempfile::tempdir().unwrap();
        let maps = dir.path().join("map");
        let points = vec![
            MapPoint {
                id: id(1),
                region: Some(0),
                x: 0.0,
                y: 0.0,
            },
            MapPoint {
                id: id(2),
                region: Some(0),
                x: 1.0,
                y: 1.0,
            },
        ];
        let export = export_text(&[
            header(1),
            memory_line(1, "alpha text"),
            memory_line(2, "beta & <b>"),
        ]);
        let asked = std::cell::RefCell::new(Vec::new());
        let call = fake_daemon(regions_reply(points.clone(), false), export.clone(), &asked);
        let out = run(&maps, "path:c:/one/demo", &call).unwrap();
        let file = out.file.clone().expect("a page was written");
        assert_eq!(file.parent(), Some(maps.as_path()));
        assert!(
            out.stdout
                .starts_with("Mapped 2 memories of project demo in 1 region (0 unclustered).\n")
        );
        assert!(out.stdout.contains(&file.display().to_string()));
        assert_eq!(out.stderr, "");
        let html = fs::read_to_string(&file).unwrap();
        assert!(html.contains("alpha text"));
        assert!(
            html.contains("beta \\u0026 \\u003cb\\u003e"),
            "text is escaped JSON"
        );
        assert!(html.contains(&id(2).to_string()));
        let names: Vec<String> = fs::read_dir(&maps)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec![file.file_name().unwrap().to_string_lossy().into_owned()]
        );
        match &asked.borrow()[1] {
            Op::Export(p) => assert_eq!(p.project.as_deref(), Some("demo")),
            other => panic!("expected an export, got {other:?}"),
        }

        let again = run(
            &maps,
            "path:c:/one/demo",
            fake_daemon(regions_reply(points.clone(), false), export.clone(), &asked),
        )
        .unwrap();
        assert_eq!(
            again.file,
            Some(file.clone()),
            "a new page replaces the project's last one"
        );
        assert_eq!(fs::read_dir(&maps).unwrap().count(), 1);

        let other = run(
            &maps,
            "path:c:/two/demo",
            fake_daemon(regions_reply(points, false), export, &asked),
        )
        .unwrap();
        assert_ne!(
            other.file,
            Some(file),
            "another project named demo keeps its own page"
        );
        assert_eq!(fs::read_dir(&maps).unwrap().count(), 2);
    }

    #[test]
    fn s7_map_run_exports_the_store_when_the_name_is_ambiguous() {
        let dir = tempfile::tempdir().unwrap();
        let points = vec![MapPoint {
            id: id(1),
            region: None,
            x: 0.0,
            y: 0.0,
        }];
        let export = export_text(&[header(1), memory_line(1, "alpha")]);
        let asked = std::cell::RefCell::new(Vec::new());
        let inner = fake_daemon(regions_reply(points, false), export, &asked);
        let call = |op: Op| {
            if let Op::Export(p) = &op
                && p.project.is_some()
            {
                asked.borrow_mut().push(op.clone());
                return Err(CoreError::invalid_input("two projects are named demo"));
            }
            inner(op)
        };
        let out = run(dir.path(), "path:c:/one/demo", call).unwrap();
        assert!(out.file.is_some());
        let exports: Vec<Option<String>> = asked
            .borrow()
            .iter()
            .filter_map(|op| match op {
                Op::Export(p) => Some(p.project.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(exports, vec![Some("demo".to_owned()), None]);
    }

    #[test]
    fn s7_map_run_reports_an_empty_project_and_a_truncated_map() {
        let dir = tempfile::tempdir().unwrap();
        let maps = dir.path().join("map");
        let asked = std::cell::RefCell::new(Vec::new());
        let out = run(
            &maps,
            "path:c:/one/demo",
            fake_daemon(regions_reply(Vec::new(), false), String::new(), &asked),
        )
        .unwrap();
        assert_eq!(out.stdout, "Project demo has no memories to map yet.\n");
        assert!(out.file.is_none());
        assert!(!maps.exists(), "nothing is written for an empty project");

        let points = vec![MapPoint {
            id: id(1),
            region: None,
            x: 0.0,
            y: 0.0,
        }];
        let e = run(
            &maps,
            "path:c:/one/demo",
            fake_daemon(regions_reply(points, true), String::new(), &asked),
        )
        .unwrap_err();
        assert!(e.message.contains("(1 left out)"), "{}", e.message);
        assert!(!maps.exists());
    }

    #[test]
    fn s7_map_sweep_deletes_only_old_temporary_files() {
        let dir = tempfile::tempdir().unwrap();
        let ours = [
            ".export-1-2.jsonl",
            "..export-1-2.jsonl.tmp-3-4",
            ".map-demo-00000000.html.tmp-1-2",
        ]
        .map(|n| dir.path().join(n));
        let kept =
            ["map-demo-00000000.html", ".DS_Store", ".hidden-note"].map(|n| dir.path().join(n));
        for f in ours.iter().chain(&kept) {
            fs::write(f, "x").unwrap();
        }
        sweep(dir.path(), SystemTime::now());
        assert!(
            ours.iter().all(|f| f.exists()),
            "a fresh temporary file may belong to a running map"
        );
        sweep(
            dir.path(),
            SystemTime::now() + STALE + Duration::from_secs(60),
        );
        for f in &ours {
            assert!(!f.exists(), "{} is swept", f.display());
        }
        for f in &kept {
            assert!(
                f.exists(),
                "{} is not this command's and is kept",
                f.display()
            );
        }
    }
}
