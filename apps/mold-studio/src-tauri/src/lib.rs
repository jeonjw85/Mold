use std::net::TcpStream;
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

fn spawn_mold_backend() -> Option<Child> {
    if port_is_open("127.0.0.1:8420") {
        return None;
    }

    // Prefer `mold` directly on PATH; fall back to `uv run mold` inside workspace dev checkouts.
    let direct = Command::new("mold")
        .args(["studio", "--no-open", "--host", "127.0.0.1", "--port", "8420"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    let child = match direct {
        Ok(proc) => Some(proc),
        Err(_) => Command::new("uv")
            .args([
                "run",
                "mold",
                "studio",
                "--no-open",
                "--host",
                "127.0.0.1",
                "--port",
                "8420",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok(),
    };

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
