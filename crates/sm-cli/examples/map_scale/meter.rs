//! Time and memory of this process, child processes and figures.
//!
//! A thread reads this process's working set and private bytes every 2 ms
//! and keeps the highest since the last reset; [`measure`] resets it at the
//! start of a stage, so a stage's peak is the highest reading during it
//! (or at its start or end). Readings on Windows are
//! `K32GetProcessMemoryInfo` on the current process; elsewhere
//! `/proc/self/status` (`VmRSS`, `RssAnon`, `VmHWM`).

use std::io::{BufRead, BufReader, Write as _};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

static PEAK_WS: AtomicU64 = AtomicU64::new(0);
static PEAK_PRIVATE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, Default)]
pub struct Mem {
    pub working_set: u64,
    pub private: u64,
    /// The process's own lifetime peak of the working set.
    pub peak_working_set: u64,
}

#[cfg(windows)]
pub fn now_mem() -> Mem {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let cb = u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS_EX>()).unwrap_or(0);
    let mut c = PROCESS_MEMORY_COUNTERS_EX {
        cb,
        ..Default::default()
    };
    // SAFETY: the current-process pseudo handle needs no closing; `c` is a
    // writable PROCESS_MEMORY_COUNTERS_EX of `cb` bytes, which starts with
    // the fields of PROCESS_MEMORY_COUNTERS.
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&raw mut c).cast::<PROCESS_MEMORY_COUNTERS>(),
            cb,
        )
    };
    if ok == 0 {
        return Mem::default();
    }
    Mem {
        working_set: c.WorkingSetSize as u64,
        private: c.PrivateUsage as u64,
        peak_working_set: c.PeakWorkingSetSize as u64,
    }
}

#[cfg(not(windows))]
pub fn now_mem() -> Mem {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = |key: &str| -> u64 {
        status
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .and_then(|rest| rest.trim_start_matches(':').split_whitespace().next())
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(0, |v| v * 1024)
    };
    Mem {
        working_set: kb("VmRSS"),
        private: kb("RssAnon"),
        peak_working_set: kb("VmHWM"),
    }
}

/// Starts the sampling thread; call once per process.
pub fn start_sampler() {
    std::thread::spawn(|| {
        loop {
            let m = now_mem();
            PEAK_WS.fetch_max(m.working_set, Ordering::Relaxed);
            PEAK_PRIVATE.fetch_max(m.private, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(2));
        }
    });
}

/// The processor time, user and kernel, a process has used so far, in ms:
/// this process with `None`. `None` when it cannot be read.
#[cfg(windows)]
pub fn cpu_ms(pid: Option<u32>) -> Option<f64> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    let to_ms = |f: FILETIME| {
        ((u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime)) as f64 / 10_000.0
    };
    let (mut created, mut exited, mut kernel, mut user) = (
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
    );
    // SAFETY: an opened handle is checked before use and closed after (the
    // current-process pseudo handle needs no closing); the four FILETIMEs
    // are writable.
    let ok = unsafe {
        let (h, opened) = match pid {
            None => (GetCurrentProcess(), false),
            Some(p) => (OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, p), true),
        };
        if h.is_null() {
            return None;
        }
        let ok = GetProcessTimes(h, &mut created, &mut exited, &mut kernel, &mut user);
        if opened {
            CloseHandle(h);
        }
        ok
    };
    (ok != 0).then(|| to_ms(kernel) + to_ms(user))
}

#[cfg(not(windows))]
pub fn cpu_ms(_pid: Option<u32>) -> Option<f64> {
    None
}

/// Windows: sets power throttling (EcoQoS execution speed) for a process,
/// this one with `None`: `on` forces it, `off` opts out. A diagnostic of the
/// measurement only; the daemon itself is left as built (B-130, B-142).
#[cfg(windows)]
pub fn power_throttling(pid: Option<u32>, on: bool) -> Result<(), String> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, OpenProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE,
        PROCESS_SET_INFORMATION, ProcessPowerThrottling, SetProcessInformation,
    };
    let state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: if on {
            PROCESS_POWER_THROTTLING_EXECUTION_SPEED
        } else {
            0
        },
    };
    let size =
        u32::try_from(size_of::<PROCESS_POWER_THROTTLING_STATE>()).map_err(|e| e.to_string())?;
    // SAFETY: an opened handle is checked before use and closed after (the
    // current-process pseudo handle needs no closing); `state` is a readable
    // PROCESS_POWER_THROTTLING_STATE of `size` bytes.
    unsafe {
        let (h, opened) = match pid {
            None => (GetCurrentProcess(), false),
            Some(p) => (OpenProcess(PROCESS_SET_INFORMATION, 0, p), true),
        };
        if h.is_null() {
            return Err(format!("OpenProcess: {}", std::io::Error::last_os_error()));
        }
        let ok = SetProcessInformation(h, ProcessPowerThrottling, (&raw const state).cast(), size);
        let err = std::io::Error::last_os_error();
        if opened {
            CloseHandle(h);
        }
        if ok == 0 {
            return Err(format!("SetProcessInformation: {err}"));
        }
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn power_throttling(_pid: Option<u32>, _on: bool) -> Result<(), String> {
    Err("power throttling is a Windows setting".to_owned())
}

/// Windows: one of the three reads the spike's sampler (`budgets/procs.rs`)
/// makes of a process on every tick, alone, to split the sampler's cost on
/// the daemon (B-263). `memory`: its memory counters. `threads`: a system
/// thread snapshot, then each of its threads opened and its description
/// read. `modules`: a module snapshot of it. False once the read fails.
#[cfg(windows)]
pub fn probe(pid: u32, kind: &str) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, LocalFree};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, MODULEENTRY32W, Module32FirstW, Module32NextW, TH32CS_SNAPMODULE,
        TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::{
        GetThreadDescription, OpenProcess, OpenThread, PROCESS_QUERY_LIMITED_INFORMATION,
        PROCESS_VM_READ, THREAD_QUERY_LIMITED_INFORMATION,
    };
    match kind {
        "memory" => {
            let Ok(cb) = u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS_EX>()) else {
                return false;
            };
            let mut c = PROCESS_MEMORY_COUNTERS_EX {
                cb,
                ..Default::default()
            };
            // SAFETY: the handle is checked before use and closed after; `c`
            // is a writable PROCESS_MEMORY_COUNTERS_EX of `cb` bytes.
            unsafe {
                let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, 0, pid);
                if h.is_null() {
                    return false;
                }
                let ok =
                    K32GetProcessMemoryInfo(h, (&raw mut c).cast::<PROCESS_MEMORY_COUNTERS>(), cb);
                CloseHandle(h);
                ok != 0
            }
        }
        "threads" => {
            let mut ids = Vec::new();
            // SAFETY: the snapshot and thread handles are checked and closed;
            // a description is a NUL-terminated wide string the system
            // allocated, freed with LocalFree unread.
            unsafe {
                let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
                if snap.is_null() || snap == INVALID_HANDLE_VALUE {
                    return false;
                }
                let mut entry = THREADENTRY32 {
                    dwSize: u32::try_from(size_of::<THREADENTRY32>()).unwrap_or(0),
                    ..Default::default()
                };
                let mut ok = Thread32First(snap, &mut entry);
                while ok != 0 {
                    if entry.th32OwnerProcessID == pid {
                        ids.push(entry.th32ThreadID);
                    }
                    ok = Thread32Next(snap, &mut entry);
                }
                CloseHandle(snap);
                for tid in &ids {
                    let h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, *tid);
                    if h.is_null() {
                        continue;
                    }
                    let mut p: windows_sys::core::PWSTR = std::ptr::null_mut();
                    let hr = GetThreadDescription(h, &mut p);
                    CloseHandle(h);
                    if hr >= 0 && !p.is_null() {
                        LocalFree(p.cast());
                    }
                }
            }
            !ids.is_empty()
        }
        "modules" => {
            let mut n = 0usize;
            // SAFETY: the snapshot handle is checked and closed; the entry is
            // a writable MODULEENTRY32W of the size it states.
            unsafe {
                let snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, pid);
                if snap.is_null() || snap == INVALID_HANDLE_VALUE {
                    return false;
                }
                let mut entry = MODULEENTRY32W {
                    dwSize: u32::try_from(size_of::<MODULEENTRY32W>()).unwrap_or(0),
                    ..Default::default()
                };
                let mut ok = Module32FirstW(snap, &mut entry);
                while ok != 0 {
                    n += 1;
                    ok = Module32NextW(snap, &mut entry);
                }
                CloseHandle(snap);
            }
            n > 0
        }
        other => panic!("unknown probe {other:?}"),
    }
}

#[cfg(not(windows))]
pub fn probe(_pid: u32, _kind: &str) -> bool {
    false
}

/// Windows: the processor time every logical processor has spent busy so
/// far, in ms, summed: kernel and user time less idle time. The change over
/// a measurement, divided by its wall time, is how many processors were
/// busy on average, this measurement's own included (B-263).
#[cfg(windows)]
pub fn system_busy_ms() -> Option<f64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetSystemTimes;
    let to_ms = |f: FILETIME| {
        ((u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime)) as f64 / 10_000.0
    };
    let (mut idle, mut kernel, mut user) = (
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
    );
    // SAFETY: the three FILETIMEs are writable.
    let ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
    (ok != 0).then(|| to_ms(kernel) + to_ms(user) - to_ms(idle))
}

#[cfg(not(windows))]
pub fn system_busy_ms() -> Option<f64> {
    None
}

/// One measured stage.
#[derive(Debug, Clone)]
pub struct Rec {
    pub stage: String,
    pub ms: f64,
    pub start_ws: u64,
    pub peak_ws: u64,
    pub peak_private: u64,
    pub end_ws: u64,
}

impl Rec {
    pub fn json(&self) -> Value {
        json!({
            "stage": self.stage,
            "ms": self.ms,
            "start_ws": self.start_ws,
            "peak_ws": self.peak_ws,
            "peak_private": self.peak_private,
            "end_ws": self.end_ws,
        })
    }
}

/// Runs `f` as one stage: its wall time and this process's peak memory.
pub fn measure<T>(stage: &str, f: impl FnOnce() -> T) -> (T, Rec) {
    let m0 = now_mem();
    PEAK_WS.store(m0.working_set, Ordering::Relaxed);
    PEAK_PRIVATE.store(m0.private, Ordering::Relaxed);
    let t0 = Instant::now();
    let out = f();
    let elapsed = t0.elapsed();
    let m1 = now_mem();
    PEAK_WS.fetch_max(m1.working_set, Ordering::Relaxed);
    PEAK_PRIVATE.fetch_max(m1.private, Ordering::Relaxed);
    let rec = Rec {
        stage: stage.to_owned(),
        ms: ms(elapsed),
        start_ws: m0.working_set,
        peak_ws: PEAK_WS.load(Ordering::Relaxed),
        peak_private: PEAK_PRIVATE.load(Ordering::Relaxed),
        end_ws: m1.working_set,
    };
    (out, rec)
}

pub fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

pub fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Prints one result line for the parent.
pub fn emit(v: &Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "RESULT {v}");
    let _ = out.flush();
}

/// Runs this program as a child with `args` after `child`, echoes its other
/// lines and returns its results. A child that fails is reported and gives
/// no results.
pub fn child(args: &[String]) -> Vec<Value> {
    child_timed(args, None).0
}

/// [`child`] with a deadline: a child still running after `timeout` is
/// killed. Returns the results it gave and whether it was killed.
pub fn child_timed(args: &[String], timeout: Option<Duration>) -> (Vec<Value>, bool) {
    let exe = std::env::current_exe().expect("own path");
    let mut cmd = Command::new(exe);
    cmd.arg("child").args(args);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let started = Instant::now();
    let mut proc = cmd.spawn().expect("spawn a child");
    let stdout = proc.stdout.take().expect("child stdout");
    let reader = std::thread::spawn(move || {
        let mut results = Vec::new();
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if let Some(rest) = line.strip_prefix("RESULT ") {
                match serde_json::from_str::<Value>(rest) {
                    Ok(v) => results.push(v),
                    Err(e) => println!("  | unreadable result: {e}"),
                }
            } else {
                println!("  | {line}");
            }
        }
        results
    });
    let mut timed_out = false;
    let status = loop {
        if let Some(s) = proc.try_wait().expect("poll a child") {
            break s;
        }
        if timeout.is_some_and(|t| started.elapsed() > t) {
            let _ = proc.kill();
            timed_out = true;
            break proc.wait().expect("wait for a killed child");
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    let results = reader.join().unwrap_or_default();
    if timed_out {
        println!(
            "  child {args:?} killed after {:.0} s",
            started.elapsed().as_secs_f64()
        );
    } else if !status.success() {
        println!("  child {args:?} failed: {status}");
    }
    (results, timed_out)
}

/// The median, minimum and maximum.
pub fn mrange(xs: &[f64]) -> (f64, f64, f64) {
    let mut v: Vec<f64> = xs.to_vec();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let n = v.len();
    let med = if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    };
    (med, v[0], v[n - 1])
}

/// `median [min-max]` with `digits` decimals.
pub fn fmt_range(xs: &[f64], digits: usize) -> String {
    let (m, lo, hi) = mrange(xs);
    format!("{m:.digits$} [{lo:.digits$}-{hi:.digits$}]")
}

/// Per stage, across runs: time and peak working set, median and range.
pub fn stage_table(title: &str, runs: &[Value]) {
    println!("{title}");
    let Some(first) = runs.first() else {
        println!("  (no runs)");
        return;
    };
    let stages: Vec<String> = first["recs"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|r| r["stage"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    for s in stages {
        let pick = |field: &str| -> Vec<f64> {
            runs.iter()
                .filter_map(|r| {
                    r["recs"]
                        .as_array()?
                        .iter()
                        .find(|x| x["stage"] == s.as_str())
                        .and_then(|x| x[field].as_f64())
                })
                .collect()
        };
        let peak: Vec<f64> = pick("peak_ws").iter().map(|b| *b / 1_048_576.0).collect();
        let start: Vec<f64> = pick("start_ws").iter().map(|b| *b / 1_048_576.0).collect();
        println!(
            "  {s:<24} {} ms | peak WS {} MiB | start WS {} MiB | runs {}",
            fmt_range(&pick("ms"), 1),
            fmt_range(&peak, 0),
            fmt_range(&start, 0),
            peak.len()
        );
    }
}
