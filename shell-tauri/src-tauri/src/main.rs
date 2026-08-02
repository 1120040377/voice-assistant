// 大包 · Tauri 托盘外壳
// 职责：托盘图标(状态六色) + 无边框面板(左键弹出/失焦收起) + 拉起引擎子进程 + 自启注册
// 数据面(状态/对话/命令)全在前端走引擎 WebSocket，Rust 只管窗口/托盘/进程。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::OpenOptions;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{
    image::Image,
    menu::{MenuBuilder, MenuItemBuilder},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Manager, PhysicalPosition, WindowEvent,
};

struct EngineProc(Mutex<Option<Child>>);

/// 项目根 = shell-tauri/src-tauri 的上两级（本机个人部署，编译期定位足够）
fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("project root")
        .to_path_buf()
}

fn engine_running() -> bool {
    std::net::TcpStream::connect_timeout(
        &"127.0.0.1:8765".parse().unwrap(),
        Duration::from_millis(300),
    )
    .is_ok()
}

fn engine_cmd() -> Command {
    let root = project_root();
    let _ = std::fs::create_dir_all(root.join("outputs"));
    let mut cmd = Command::new(root.join(".venv/Scripts/python.exe"));
    cmd.args(["-m", "engine.main"])
        .current_dir(&root)
        .env("PYTHONUTF8", "1"); // 全部流强制 UTF-8，日志文件不混编码
    if let Ok(log) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(root.join("outputs/engine.log"))
    {
        if let Ok(err) = log.try_clone() {
            cmd.stdout(log).stderr(err);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

fn spawn_engine(app: &AppHandle) {
    if engine_running() {
        // 引擎已在跑（手动启动/pystray 壳），复用，避免双实例抢麦克风和热键
        app.manage(EngineProc(Mutex::new(None)));
        return;
    }
    app.manage(EngineProc(Mutex::new(engine_cmd().spawn().ok())));
}

/// 杀占用引擎端口的进程：venv python.exe 是启动器，真正持端口的是它的子进程，
/// 只 kill 持有的 Child 句柄会留孤儿，必须按端口补刀。
fn kill_engine_by_port() {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue \
                 | Select-Object -ExpandProperty OwningProcess -Unique \
                 | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }",
            ])
            .creation_flags(0x0800_0000)
            .status();
    }
}

fn do_restart_engine(app: &AppHandle) -> Result<(), String> {
    kill_engine(app);
    kill_engine_by_port();
    std::thread::sleep(Duration::from_millis(800)); // 等端口释放/进程退净
    let child = engine_cmd().spawn().map_err(|e| e.to_string())?;
    if let Some(state) = app.try_state::<EngineProc>() {
        *state.0.lock().map_err(|e| e.to_string())? = Some(child);
    }
    Ok(())
}

#[tauri::command]
fn restart_engine(app: AppHandle) -> Result<(), String> {
    do_restart_engine(&app)
}

fn kill_engine(app: &AppHandle) {
    if let Some(state) = app.try_state::<EngineProc>() {
        if let Ok(mut guard) = state.0.lock() {
            if let Some(child) = guard.as_mut() {
                let _ = child.kill();
            }
        }
    }
}

fn toggle_panel(app: &AppHandle, x: i32, y: i32) {
    let Some(w) = app.get_webview_window("panel") else {
        return;
    };
    if w.is_visible().unwrap_or(false) {
        let _ = w.hide();
        return;
    }
    // 右缘对齐托盘点击点、底缘在任务栏上方（物理像素）
    let (pw, ph) = w
        .outer_size()
        .map(|s| (s.width as i32, s.height as i32))
        .unwrap_or((400, 620));
    let px = (x - pw + 20).max(8);
    let py = (y - ph - 12).max(8);
    let _ = w.set_position(PhysicalPosition::new(px, py));
    let _ = w.show();
    let _ = w.set_focus();
}

fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let restart = MenuItemBuilder::with_id("restart", "重启引擎").build(app)?;
    let quit = MenuItemBuilder::with_id("quit", "退出").build(app)?;
    let menu = MenuBuilder::new(app).items(&[&restart, &quit]).build()?;
    TrayIconBuilder::with_id("main")
        .icon(Image::from_bytes(include_bytes!("../icons/tray-loading.png"))?)
        .tooltip("大包 · 启动中…")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| {
            if event.id() == "quit" {
                app.exit(0);
            } else if event.id() == "restart" {
                let app = app.clone();
                std::thread::spawn(move || {
                    let _ = do_restart_engine(&app); // 阻塞操作，别卡菜单线程
                });
            }
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                position,
                ..
            } = event
            {
                toggle_panel(tray.app_handle(), position.x as i32, position.y as i32);
            }
        })
        .build(app)?;
    Ok(())
}

#[tauri::command]
fn set_tray_state(app: AppHandle, state: String) {
    let (bytes, label): (&[u8], &str) = match state.as_str() {
        "idle" => (include_bytes!("../icons/tray-idle.png"), "待机"),
        "paused" => (include_bytes!("../icons/tray-paused.png"), "听写已暂停"),
        "dictation" => (include_bytes!("../icons/tray-dictation.png"), "听写中"),
        "asking" => (include_bytes!("../icons/tray-listening.png"), "提问中"),
        _ => (include_bytes!("../icons/tray-loading.png"), "启动中…"),
    };
    if let Some(tray) = app.tray_by_id("main") {
        if let Ok(img) = Image::from_bytes(bytes) {
            let _ = tray.set_icon(Some(img));
        }
        let _ = tray.set_tooltip(Some(format!("大包 · {label}")));
    }
}

const RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
const APP_NAME: &str = "VoiceAssistant";

#[tauri::command]
fn autostart_get() -> bool {
    #[cfg(windows)]
    {
        use winreg::enums::HKEY_CURRENT_USER;
        use winreg::RegKey;
        return RegKey::predef(HKEY_CURRENT_USER)
            .open_subkey(RUN_KEY)
            .and_then(|k| k.get_value::<String, _>(APP_NAME))
            .is_ok();
    }
    #[allow(unreachable_code)]
    false
}

#[tauri::command]
fn autostart_set(enable: bool) -> Result<(), String> {
    #[cfg(windows)]
    {
        use winreg::enums::{HKEY_CURRENT_USER, KEY_SET_VALUE};
        use winreg::RegKey;
        let key = RegKey::predef(HKEY_CURRENT_USER)
            .open_subkey_with_flags(RUN_KEY, KEY_SET_VALUE)
            .map_err(|e| e.to_string())?;
        if enable {
            let exe = std::env::current_exe().map_err(|e| e.to_string())?;
            key.set_value(APP_NAME, &format!("\"{}\"", exe.display()))
                .map_err(|e| e.to_string())?;
        } else {
            let _ = key.delete_value(APP_NAME);
        }
    }
    Ok(())
}

#[tauri::command]
fn open_log() {
    let log = project_root().join("outputs/engine.log");
    let _ = Command::new("notepad.exe").arg(log).spawn();
}

#[tauri::command]
fn open_url(url: String) {
    // 面板里的 markdown 链接用系统默认浏览器打开；只放行 http(s)
    if url.starts_with("http://") || url.starts_with("https://") {
        let _ = Command::new("explorer").arg(&url).spawn();
    }
}

/// 语音快捷提问后自动弹出面板：贴屏幕右下角、置顶但不抢焦点
/// （用户可能正在打字；面板 alwaysOnTop，读完点面板再点别处即收起）
#[tauri::command]
fn show_panel(app: AppHandle) {
    let Some(w) = app.get_webview_window("panel") else {
        return;
    };
    if w.is_visible().unwrap_or(false) {
        return;
    }
    if let Ok(Some(mon)) = w.primary_monitor() {
        let ms = mon.size();
        let mp = mon.position();
        let (pw, ph) = w
            .outer_size()
            .map(|s| (s.width as i32, s.height as i32))
            .unwrap_or((400, 620));
        let x = (mp.x + ms.width as i32 - pw - 16).max(8);
        let y = (mp.y + ms.height as i32 - ph - 72).max(8);
        let _ = w.set_position(PhysicalPosition::new(x, y));
    }
    let _ = w.show();
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            set_tray_state,
            autostart_get,
            autostart_set,
            open_log,
            open_url,
            show_panel,
            restart_engine
        ])
        .setup(|app| {
            spawn_engine(app.handle());
            build_tray(app.handle())?;
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::Focused(false) = event {
                let _ = window.hide(); // 失焦收起
            }
        })
        .build(tauri::generate_context!())
        .expect("tauri build failed")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                kill_engine(app);
            }
        });
}
