//! `spatial-memory map` end to end (B-264; SPEC section 7): the binary asks
//! a real daemon (in this process, with the fake model and the production
//! sharing adapter) for the project's map and its export, and writes one
//! page into the profile's `map` folder. Every memory here is synthetic.

mod common;
#[path = "common/e2e.rs"]
mod e2e;

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use common::{Run, Sandbox};
use e2e::{Direct, Model, unique};

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Runs the binary in `dir`.
fn run_in(sb: &Sandbox, dir: &Path, args: &[&str]) -> Run {
    let start = Instant::now();
    let out = sb
        .command(args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .output()
        .expect("run spatial-memory");
    Run {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        code: out.status.code(),
        elapsed: start.elapsed(),
    }
}

/// The names of the files in `dir`, sorted; none when it does not exist.
fn names(dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn s7_map_draws_every_memory_of_the_project_on_one_page() {
    let _g = serial();
    let sb = Sandbox::with_daemon();
    let daemon = e2e::start_daemon(&sb.paths(), Model::Plain, None);
    let direct = Direct::new(&sb, daemon.endpoint().clone());
    let dir = sb.tmp.join(unique("map"));
    std::fs::create_dir_all(&dir).unwrap();

    let topics = ["billing", "deploys", "schema", "tests", "logging"];
    let mut memories: Vec<(String, String)> = (0..34)
        .map(|i| {
            let content = format!(
                "Synthetic note {i}: the {} rule number {i} holds.",
                topics[i % topics.len()]
            );
            (direct.remember(&dir, &content), content)
        })
        .collect();
    let markup = "A note that quotes </script><b>bold</b> & more.";
    memories.push((direct.remember(&dir, markup), markup.to_owned()));
    direct.wait_embedded();

    let first = run_in(&sb, &dir, &["map", "--no-open"]);
    assert_eq!(first.code, Some(0), "{}{}", first.stdout, first.stderr);
    assert_eq!(first.stderr, "", "no note on a quiet store");
    let mut lines = first.stdout.lines();
    let summary = lines.next().unwrap();
    assert!(
        summary.starts_with("Mapped 35 memories of project "),
        "{summary}"
    );
    let page = PathBuf::from(lines.next().expect("the page's path"));
    let folder = sb.paths().dir.join("map");
    assert_eq!(page.parent(), Some(folder.as_path()));
    let name = page.file_name().unwrap().to_string_lossy().into_owned();
    assert!(
        name.starts_with("map-") && name.ends_with(".html"),
        "{name}"
    );
    assert_eq!(names(&folder), vec![name.clone()], "no temporary file left");

    let html = std::fs::read_to_string(&page).unwrap();
    for (id, content) in &memories[..34] {
        assert!(html.contains(id.as_str()), "memory {id} is on the page");
        assert!(
            html.contains(content.as_str()),
            "memory {id}'s text is on the page"
        );
    }
    let (markup_id, _) = &memories[34];
    assert!(html.contains(markup_id.as_str()));
    assert!(
        html.contains("quotes \\u003c/script\\u003e\\u003cb\\u003ebold"),
        "markup in a memory reaches the page escaped"
    );
    assert_eq!(
        html.matches("</script>").count(),
        2,
        "only the data block and the script end a script element"
    );
    assert!(html.contains("<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; script-src 'sha256-"));

    let again = run_in(&sb, &dir, &["map", "--no-open"]);
    assert_eq!(again.code, Some(0), "{}{}", again.stdout, again.stderr);
    assert_eq!(
        again.stdout.lines().nth(1).map(PathBuf::from),
        Some(page.clone()),
        "a second run replaces the project's page"
    );
    assert_eq!(names(&folder), vec![name]);
}

/// Two clones in folders of the same name are two projects with one name.
/// Each gets its own page, with only its own memories: the page is named
/// by the project's identity, and `export` by that shared name is
/// ambiguous, so the store is exported and the join keeps the map's.
#[test]
fn s7_map_gives_two_projects_that_share_a_name_two_pages() {
    let _g = serial();
    let sb = Sandbox::with_daemon();
    let daemon = e2e::start_daemon(&sb.paths(), Model::Plain, None);
    let direct = Direct::new(&sb, daemon.endpoint().clone());
    let base = sb.tmp.join(unique("twins"));
    let twins = [base.join("one").join("app"), base.join("two").join("app")];
    let texts: Vec<String> = twins
        .iter()
        .enumerate()
        .map(|(k, dir)| {
            std::fs::create_dir_all(dir).unwrap();
            let content = format!("Synthetic note of twin {k}: its own rule holds.");
            direct.remember(dir, &content);
            content
        })
        .collect();
    direct.wait_embedded();

    let pages: Vec<PathBuf> = twins
        .iter()
        .map(|dir| {
            let run = run_in(&sb, dir, &["map", "--no-open"]);
            assert_eq!(run.code, Some(0), "{}{}", run.stdout, run.stderr);
            assert!(
                run.stdout.starts_with("Mapped 1 memory of project app "),
                "{}",
                run.stdout
            );
            PathBuf::from(run.stdout.lines().nth(1).expect("the page's path"))
        })
        .collect();
    assert_ne!(pages[0], pages[1], "each project keeps its own page");
    assert_eq!(names(&sb.paths().dir.join("map")).len(), 2);
    for (k, page) in pages.iter().enumerate() {
        let html = std::fs::read_to_string(page).unwrap();
        assert!(html.contains(&texts[k]), "twin {k}'s page has its memory");
        assert!(
            !html.contains(&texts[1 - k]),
            "twin {k}'s page has none of the other's"
        );
    }
}

#[test]
fn s7_map_of_a_project_with_no_memories_writes_nothing() {
    let _g = serial();
    let sb = Sandbox::with_daemon();
    let _daemon = e2e::start_daemon(&sb.paths(), Model::Plain, None);
    let dir = sb.tmp.join(unique("empty"));
    std::fs::create_dir_all(&dir).unwrap();

    let run = run_in(&sb, &dir, &["map", "--no-open"]);
    assert_eq!(run.code, Some(0), "{}{}", run.stdout, run.stderr);
    assert!(
        run.stdout.starts_with("Project ")
            && run.stdout.ends_with(" has no memories to map yet.\n"),
        "{}",
        run.stdout
    );
    assert!(
        names(&sb.paths().dir.join("map")).is_empty(),
        "no page for an empty project"
    );
}
