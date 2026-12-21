use std::env;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::process::CommandExt;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

use tauri::{Manager, RunEvent};

const BACKEND_ADDR: &str = "127.0.0.1:8420";
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct BackendState {
    child: Mutex<Option<Child>>,
}

fn mold_health_ok(addr: &str) -> bool {
    let Ok(sock_addr) = addr.parse::<SocketAddr>() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&sock_addr, Duration::from_millis(250)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(300)));
    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
        addr
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 512];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => {
            let text = String::from_utf8_lossy(&buf[..n]);
            text.contains("200") && text.contains("torch_available")
        }
        _ => false,
    }
}

fn port_in_use(addr: &str) -> bool {
    let Ok(sock_addr) = addr.parse::<SocketAddr>() else {
        return false;
    };
    TcpStream::connect_timeout(&sock_addr, Duration::from_millis(150)).is_ok()
}

fn candidate_binaries(name: &str) -> Vec<PathBuf> {
    #[cfg(windows)]
    let bin_name = format!("{}.exe", name);
    #[cfg(not(windows))]
    let bin_name = name.to_string();

    let mut out = vec![PathBuf::from(&bin_name)];
    #[cfg(windows)]
    {
        if let Ok(profile) = env::var("USERPROFILE") {
            out.push(PathBuf::from(&profile).join(".local").join("bin").join(&bin_name));
            out.push(PathBuf::from(&profile).join(".cargo").join("bin").join(&bin_name));
        }
        if let Ok(appdata) = env::var("APPDATA") {
            out.push(
                PathBuf::from(&appdata)
                    .join("Python")
                    .join("Scripts")
                    .join(&bin_name),
            );
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = env::var("HOME") {
            out.push(PathBuf::from(&home).join(".local/bin").join(&bin_name));
            out.push(PathBuf::from(&home).join(".cargo/bin").join(&bin_name));
        }
        out.push(PathBuf::from("/opt/homebrew/bin").join(&bin_name));
        out.push(PathBuf::from("/usr/local/bin").join(&bin_name));
    }
    out
}

fn try_spawn(bin: &PathBuf, args: &[&str]) -> Option<Child> {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // Place backend in its own process group so exit kills descendant python/uvicorn workers too
    #[cfg(unix)]
    cmd.process_group(0);
    // Avoid flashing console windows when spawning uv/mold from the GUI app on Windows.
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.spawn().ok()
}

fn terminate_backend_tree(child: &mut Child) {
    #[cfg(unix)]
    {
        let pgid = format!("-{}", child.id());
        let _ = Command::new("kill").args(["-TERM", &pgid]).status();
        for _ in 0..10 {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = Command::new("kill").args(["-KILL", &pgid]).status();
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &child.id().to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn spawn_mold_backend() -> Option<Child> {
    if mold_health_ok(BACKEND_ADDR) {
        return None;
    }
    if port_in_use(BACKEND_ADDR) {
        eprintln!(
            "[mold-desktop] Port {} is occupied by a non-Mold service; cannot start backend.",
            BACKEND_ADDR
        );
        return None;
    }

    let mold_args = ["studio", "--no-open", "--host", "127.0.0.1", "--port", "8420"];
    let uv_args = ["run", "mold", "studio", "--no-open", "--host", "127.0.0.1", "--port", "8420"];

    let mut child = candidate_binaries("mold")
        .iter()
        .find_map(|bin| try_spawn(bin, &mold_args))
        .or_else(|| {
            candidate_binaries("uv")
                .iter()
                .find_map(|bin| try_spawn(bin, &uv_args))
        });

    if let Some(ref mut proc) = child {
        let mut ready = false;
        for _ in 0..40 {
            if mold_health_ok(BACKEND_ADDR) {
                ready = true;
                break;
            }
            if let Ok(Some(status)) = proc.try_wait() {
                eprintln!("[mold-desktop] Mold backend exited early ({}).", status);
                return None;
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        if !ready {
            eprintln!(
                "[mold-desktop] Timed out waiting for Mold backend on {}.",
                BACKEND_ADDR
            );
        }
    } else {
        eprintln!("[mold-desktop] Could not locate `mold` or `uv` executable to start backend.");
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
                    terminate_backend_tree(&mut child);
                }
            };
        }
    });
}
