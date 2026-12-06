//! State shared by every daemon thread. One `Shared` per daemon; nothing is
//! process-global.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::hash::Hash;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
use std::time::{Duration, Instant};

use sm_capture::RegexSecretScanner;
use sm_core::config::Settings;
use sm_core::error::{CoreError, ErrorCode, Result};
use sm_core::ids::{MemoryId, ProjectId, RunId};
use sm_core::journal::Journal;
use sm_core::paths::{Endpoint, ProfilePaths};
use sm_core::project::ProjectIdentity;
use sm_core::protocol::DaemonState;
use sm_core::time::Timestamp;
use sm_core::traits::{ChunkParams, Chunker, Embedder, EmbedderInfo, EmbedderProvider};
use sm_core::types::{Project, ProvenanceSource};
use sm_store::Store;

use crate::log::DaemonLog;
use crate::options::DaemonOptions;
use crate::sharing::SharingOps;

/// Locks a mutex, recovering the data if a panicking thread poisoned it.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The message of a caught panic, or an empty string.
pub(crate) fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

/// The model once loaded: the provider, the tokenizer chunker and the query
/// session, created first and kept for the daemon's life.
pub(crate) struct Ready {
    pub provider: Arc<dyn EmbedderProvider>,
    pub chunker: Arc<dyn Chunker>,
    pub query: Box<dyn Embedder>,
}

pub(crate) enum ModelState {
    Loading,
    Ready(Arc<Ready>),
    Failed(CoreError),
}

/// A small bounded map that forgets the least recently used entry.
pub(crate) struct Lru<K, V> {
    cap: usize,
    map: HashMap<K, V>,
    order: VecDeque<K>,
}

impl<K: Eq + Hash + Clone, V> Lru<K, V> {
    pub fn new(cap: usize) -> Self {
        Lru {
            cap: cap.max(1),
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn touch(&mut self, k: &K) {
        if let Some(pos) = self.order.iter().position(|x| x == k) {
            let key = self.order.remove(pos).expect("position is in range");
            self.order.push_back(key);
        }
    }

    pub fn get(&mut self, k: &K) -> Option<&V> {
        if self.map.contains_key(k) {
            self.touch(k);
        }
        self.map.get(k)
    }

    pub fn insert(&mut self, k: K, v: V) {
        if self.map.insert(k.clone(), v).is_some() {
            self.touch(&k);
            return;
        }
        self.order.push_back(k);
        while self.order.len() > self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }
}

/// The in-memory index of map runs (`regions`, `journey`), per project and
/// variant. Every drop moves the generation on and records it against the
/// project dropped, or against every project. A run is indexed only if
/// neither its project nor every project was dropped since the generation
/// read before its vectors were (e-report decision 34): a run computed from
/// vectors that a write replaced meanwhile is never kept, and a write in
/// another project neither drops it nor stops it being kept (B-262).
#[derive(Default)]
pub(crate) struct MapIndex {
    generation: u64,
    /// The generation of the last drop of every project.
    all_dropped: u64,
    /// The generation of each project's last drop since `all_dropped`.
    dropped: HashMap<ProjectId, u64>,
    runs: HashMap<(ProjectId, &'static str), RunId>,
}

impl MapIndex {
    pub fn get(&self, pid: ProjectId, variant: &'static str) -> Option<RunId> {
        self.runs.get(&(pid, variant)).copied()
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn drop_all(&mut self) {
        self.generation += 1;
        self.all_dropped = self.generation;
        // Each was at or below `all_dropped`, which now refuses the same.
        self.dropped.clear();
        self.runs.clear();
    }

    pub fn drop_project(&mut self, pid: ProjectId) {
        self.generation += 1;
        self.dropped.insert(pid, self.generation);
        self.runs.retain(|(p, _), _| *p != pid);
    }

    /// Indexes `run` if neither `pid` nor every project was dropped since
    /// `generation`.
    pub fn insert(
        &mut self,
        pid: ProjectId,
        variant: &'static str,
        run: RunId,
        generation: u64,
    ) -> bool {
        let last = self.dropped.get(&pid).copied().unwrap_or(0);
        if last.max(self.all_dropped) > generation {
            return false;
        }
        self.runs.insert((pid, variant), run);
        true
    }
}

/// A wake-up signal: `notify` sets it, `wait` blocks until it is set or the
/// timeout passes, and clears it.
#[derive(Default)]
pub(crate) struct Signal {
    flag: Mutex<bool>,
    cv: Condvar,
}

impl Signal {
    pub fn notify(&self) {
        *lock(&self.flag) = true;
        self.cv.notify_all();
    }

    /// Returns whether the signal was set.
    pub fn wait(&self, timeout: Duration) -> bool {
        let guard = lock(&self.flag);
        let (mut guard, _) = self
            .cv
            .wait_timeout_while(guard, timeout, |set| !*set)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *guard)
    }
}

/// A resolved project with the identity it came from.
#[derive(Clone)]
pub(crate) struct ProjectEntry {
    pub project: Project,
    pub identity: ProjectIdentity,
}

/// One queued capture (SPEC 16): the hook event as received, with the
/// request's session and working directory.
pub(crate) struct CaptureJob {
    pub request_id: String,
    pub cwd: String,
    pub session_id: Option<String>,
    pub client: Option<sm_core::types::Client>,
    pub params: sm_core::protocol::CaptureParams,
    /// The replay this job runs (B-172): the whole stored transcript, read
    /// from its start, with no session state and no read position moved.
    /// `None` for a hook's capture.
    pub replay: Option<Box<sm_core::protocol::ReplayParams>>,
    /// Its file in `spool/new/`, named in [`Shared::held`]: a drained
    /// file, or the file the worker wrote when it took a socket capture.
    /// `None` until then, or when that write failed.
    pub file: Option<PathBuf>,
    /// Failed attempts so far in this daemon.
    pub attempts: u32,
    /// Not taken again before this (a retry's backoff).
    pub not_before: Option<Instant>,
}

pub(crate) struct Shared {
    pub paths: ProfilePaths,
    pub settings: Settings,
    pub opts: DaemonOptions,
    pub endpoint: Endpoint,
    pub store: Store,
    pub log: DaemonLog,
    pub journal: Journal,
    pub sharing: Arc<dyn SharingOps>,
    pub scanner: RegexSecretScanner,
    /// What the loader said the model will be; the index stamp uses it.
    pub info: EmbedderInfo,
    pub physical_cores: usize,
    pub started_at: Timestamp,
    pub model: RwLock<ModelState>,
    pub ready_seconds: Mutex<Option<f64>>,
    /// Whether the stored index stamp matches this daemon's; false until a
    /// reindex when it does not. The store itself refuses searches then.
    pub index_ok: AtomicBool,
    pub projects: Mutex<Lru<String, ProjectEntry>>,
    /// The last recall's result ids per session, for `reinforce`.
    pub ranks: Mutex<Lru<String, Vec<MemoryId>>>,
    /// Map runs computed by this daemon, by project and variant.
    pub maps: Mutex<MapIndex>,
    /// Wakes the bulk embedding queue.
    pub bulk_wake: Signal,
    /// The daemon's one bulk session, shared by the queue and `doctor_eval`
    /// (e-report decision 35).
    pub bulk: Mutex<Option<crate::queue::BulkSession>>,
    /// Bulk sessions currently open (0 or 1).
    pub bulk_open: AtomicUsize,
    pub captures: Mutex<VecDeque<CaptureJob>>,
    pub capture_wake: Signal,
    /// Captures queued, being processed or waiting for a retry.
    pub captures_pending: AtomicUsize,
    /// Names of the `spool/new/` files a capture job in this daemon holds:
    /// the drain skips them (e-report decision 28).
    pub held: Mutex<HashSet<OsString>>,
    /// Names of the `spool/new/` files of stored captures that could not be
    /// removed: the drain never processes them again, tries the removal
    /// again quietly, and forgets a name once its file is gone (stream H 6).
    pub unremovable: Mutex<HashSet<OsString>>,
    /// Held while a job moves from the queue to the worker, and while the
    /// queue is written to disk at shutdown, so no job is between the two.
    pub taking: Mutex<()>,
    /// Held for the whole of a `revise`: a title change rebuilds the
    /// memory's chunks from the content it reads, so no other revision may
    /// change that content in between (stream H 15).
    pub revising: Mutex<()>,
    pub stop: AtomicBool,
    /// Set at the end of shutdown, just before the lock is released: a
    /// request still arriving on an old connection is refused.
    pub closed: AtomicBool,
    pub stop_reason: Mutex<Option<String>>,
    pub last_activity: Mutex<Instant>,
    pub in_flight: AtomicUsize,
    /// Wakes the maintenance thread (shutdown).
    pub maintenance_wake: Signal,
    /// Wakes the judge worker: a capture was queued, the model is ready,
    /// or the daemon stops.
    pub judge_wake: Signal,
    /// The judge worker's backoff, last failure and whether a call runs.
    pub judge_state: Mutex<crate::judge::JudgeRuntime>,
}

impl Shared {
    pub fn chunk_params(&self, index_cap: Option<usize>) -> ChunkParams {
        ChunkParams {
            max_tokens: self.settings.chunk.max_tokens as usize,
            overlap: self.settings.chunk.overlap,
            index_cap,
        }
    }

    /// The index cap a stored memory's chunks were built with: the capture
    /// cap (`capture.max_index_tokens`) for a captured memory, none for any
    /// other (SPEC 16, "Explicit `remember` is not capped"). A rebuild of
    /// chunks from stored content (a title-only `revise`, `reindex`) uses
    /// it, so what is indexed stays the same (B-118).
    pub fn stored_index_cap(&self, source: ProvenanceSource) -> Option<usize> {
        (source == ProvenanceSource::Capture)
            .then_some(self.settings.capture.max_index_tokens as usize)
    }

    pub fn state(&self) -> (DaemonState, Option<CoreError>) {
        match &*self
            .model
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            ModelState::Loading => (DaemonState::Loading, None),
            ModelState::Ready(_) => (DaemonState::Ready, None),
            ModelState::Failed(e) => (DaemonState::Failed, Some(e.clone())),
        }
    }

    /// The loaded model, or `daemon_loading`, or the load error (B-36).
    pub fn ready(&self) -> Result<Arc<Ready>> {
        match &*self
            .model
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            ModelState::Ready(r) => Ok(Arc::clone(r)),
            ModelState::Loading => Err(loading()),
            ModelState::Failed(e) => Err(e.clone()),
        }
    }

    /// The model if it is loaded, without an error otherwise.
    pub fn ready_opt(&self) -> Option<Arc<Ready>> {
        self.ready().ok()
    }

    pub fn is_loading(&self) -> bool {
        matches!(
            &*self
                .model
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            ModelState::Loading
        )
    }

    pub fn stopping(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    pub fn touch(&self) {
        *lock(&self.last_activity) = Instant::now();
    }

    /// Drops every project's cached map runs: memories or vectors changed
    /// in a write whose projects are not known, or that can reach any
    /// project (a status change can restore or supersede a memory of
    /// another project, B-87).
    pub fn drop_maps(&self) {
        lock(&self.maps).drop_all();
    }

    /// Drops the cached map runs of `projects` only (B-262).
    pub fn drop_maps_in(&self, projects: impl IntoIterator<Item = ProjectId>) {
        let mut maps = lock(&self.maps);
        for pid in projects {
            maps.drop_project(pid);
        }
    }

    /// Drops the cached map runs of the projects of `memories`; every
    /// project's if they cannot be read. A memory gone meanwhile was
    /// forgotten, and its project dropped then.
    pub fn drop_maps_of(&self, memories: &[MemoryId]) {
        match self.store.get_memories(memories) {
            Ok(found) => self.drop_maps_in(found.iter().map(|m| m.project_id)),
            Err(_) => self.drop_maps(),
        }
    }

    /// The map generation, read before a run's input.
    pub fn maps_generation(&self) -> u64 {
        lock(&self.maps).generation()
    }

    /// Indexes `run` as the `variant` run of `pid` unless that project, or
    /// every project, was dropped since `generation` was read. Returns
    /// whether it was indexed.
    pub fn index_map(
        &self,
        pid: ProjectId,
        variant: &'static str,
        run: RunId,
        generation: u64,
    ) -> bool {
        lock(&self.maps).insert(pid, variant, run, generation)
    }

    /// After a write that stored chunks: wake the queue, drop every
    /// project's maps.
    pub fn after_write(&self) {
        self.bulk_wake.notify();
        self.drop_maps();
    }

    /// [`Shared::after_write`] for a write that changed memories of
    /// `projects` only (B-262).
    pub fn after_write_in(&self, projects: impl IntoIterator<Item = ProjectId>) {
        self.bulk_wake.notify();
        self.drop_maps_in(projects);
    }
}

pub(crate) fn loading() -> CoreError {
    CoreError::new(
        ErrorCode::DaemonLoading,
        "the embedding model is still loading",
    )
    .with_next_action("Retry in a few seconds; `spatial-memory doctor` shows progress.")
}

#[cfg(test)]
mod tests {
    use sm_core::ids::{ProjectId, RunId};

    use super::MapIndex;

    const A: ProjectId = ProjectId(1);
    const B: ProjectId = ProjectId(2);
    const PLAIN: &str = "regions";
    const COORDS: &str = "coords";

    #[test]
    fn s7_a_run_computed_before_a_drop_is_never_indexed() {
        let mut maps = MapIndex::default();
        // A request reads the generation, then the vectors; a batch is
        // stored and drops the maps before its run is indexed.
        let before = maps.generation();
        maps.drop_all();
        assert!(!maps.insert(A, PLAIN, RunId(7), before));
        assert_eq!(maps.get(A, PLAIN), None);
        // A run computed after the drop is indexed, until the next drop.
        let after = maps.generation();
        assert!(maps.insert(A, PLAIN, RunId(8), after));
        assert_eq!(maps.get(A, PLAIN), Some(RunId(8)));
        maps.drop_all();
        assert_eq!(maps.get(A, PLAIN), None);
    }

    /// B-262: a write in one project leaves every other project's runs
    /// indexed, and still drops its own, both variants.
    #[test]
    fn s7_a_write_in_one_project_keeps_the_other_projects_runs() {
        let mut maps = MapIndex::default();
        let g = maps.generation();
        assert!(maps.insert(A, PLAIN, RunId(7), g));
        assert!(maps.insert(A, COORDS, RunId(8), g));
        assert!(maps.insert(B, PLAIN, RunId(9), g));
        maps.drop_project(B);
        assert_eq!(maps.get(A, PLAIN), Some(RunId(7)));
        assert_eq!(maps.get(A, COORDS), Some(RunId(8)));
        assert_eq!(maps.get(B, PLAIN), None);
        maps.drop_project(A);
        assert_eq!(maps.get(A, PLAIN), None);
        assert_eq!(maps.get(A, COORDS), None);
    }

    /// B-262 with e-report decision 34: a run whose vectors were read
    /// before a write in another project is indexed; one read before a
    /// write in its own project is not.
    #[test]
    fn s7_a_run_computed_across_another_projects_write_is_indexed() {
        let mut maps = MapIndex::default();
        let before = maps.generation();
        maps.drop_project(B);
        assert!(maps.insert(A, PLAIN, RunId(7), before));
        assert_eq!(maps.get(A, PLAIN), Some(RunId(7)));
        assert!(!maps.insert(B, PLAIN, RunId(8), before));
        assert_eq!(maps.get(B, PLAIN), None);
        // B's next run, read after its write, is indexed.
        let after = maps.generation();
        assert!(maps.insert(B, PLAIN, RunId(9), after));
        assert_eq!(maps.get(B, PLAIN), Some(RunId(9)));
    }

    /// B-262: a drop of every project refuses every run read before it,
    /// even after the per-project drops before it are forgotten.
    #[test]
    fn s7_a_drop_of_every_project_refuses_every_run_read_before_it() {
        let mut maps = MapIndex::default();
        let before = maps.generation();
        maps.drop_project(B);
        let between = maps.generation();
        maps.drop_all();
        for (pid, g) in [(A, before), (B, before), (A, between), (B, between)] {
            assert!(!maps.insert(pid, PLAIN, RunId(7), g), "{pid} at {g}");
        }
        let after = maps.generation();
        assert!(maps.insert(A, PLAIN, RunId(8), after));
        assert!(maps.insert(B, PLAIN, RunId(9), after));
    }
}
