use std::env;
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{Manager, RunEvent};

struct BackendState {
    child: Mutex<Option<Child>>,
}

fn port_is_open(addr: &str) -> bool {
    TcpStream::connect_timeout(
        &addr.parse().expect("valid socket address"),
        Duration::from_millis(200),
    )
    .is_ok()
}

fn candidate_binaries(name: &str) -> Vec<PathBuf> {
    let mut out = vec![PathBuf::from(name)];
    if let Ok(home) = env::var("HOME") {
        out.push(PathBuf::from(&home).join(".local/bin").join(name));
        out.push(PathBuf::from(&home).join(".cargo/bin").join(name));
    }
    out.push(PathBuf::from("/opt/homebrew/bin").join(name));
    out.push(PathBuf::from("/usr/local/bin").join(name));
    out
}

fn try_spawn(bin: &PathBuf, args: &[&str]) -> Option<Child> {
    Command::new(bin)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()
}

fn spawn_mold_backend() -> Option<Child> {
    if port_is_open("127.0.0.1:8420") {
        return None;
    }

    let mold_args = ["studio", "--no-open", "--host", "127.0.0.1", "--port", "8420"];
    let uv_args = ["run", "mold", "studio", "--no-open", "--host", "127.0.0.1", "--port", "8420"];

    let child = candidate_binaries("mold")
        .iter()
        .find_map(|bin| try_spawn(bin, &mold_args))
        .or_else(|| {
            candidate_binaries("uv")
                .iter()
                .find_map(|bin| try_spawn(bin, &uv_args))
        });

    if child.is_some() {
        for _ in 0..25 {
            if port_is_open("127.0.0.1:8420") {
                break;
            }
            std::thread::sleep(Duration::from_millis(150));
        }
    }
    child
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .manage(BackendState {
            child: Mutex::new(None),
        })
        .setup(|app| {
            if let Some(child) = spawn_mold_backend() {
                let state = app.state::<BackendState>();
                if let Ok(mut guard) = state.child.lock() {
                    *guard = Some(child);
                };
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Mold Studio desktop app");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            let state = app_handle.state::<BackendState>();
            if let Ok(mut guard) = state.child.lock() {
                if let Some(mut child) = guard.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            };
        }
    });
}
