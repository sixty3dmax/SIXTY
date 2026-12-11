// SPDX-License-Identifier: GPL-3.0-or-later

//! Compact, DPI-aware native Win32 settings & quick-launch dialog (Segoe UI, Common Controls v6).
//! Zero external DLLs, zero GPU context creation, zero `&mut` aliasing across Win32 callbacks.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::rc::Rc;
use std::thread;

use windows::core::{PCWSTR, PWSTR};
use windows::Win32::Foundation::HWND as WinHwnd;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_INPROC_SERVER,
    COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE,
};
use windows::Win32::UI::Shell::{
    FileOpenDialog, IFileOpenDialog, IShellItem, SHCreateItemFromParsingName, FOS_FORCEFILESYSTEM,
    FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, SIGDN_FILESYSPATH,
};

use windows_sys::Win32::Foundation::{
    GetLastError, GlobalFree, HGLOBAL, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM,
};
use windows_sys::Win32::Graphics::Gdi::{
    CreateFontW, DeleteObject, GetDC, GetDeviceCaps, ReleaseDC, CLEARTYPE_QUALITY,
    CLIP_DEFAULT_PRECIS, COLOR_BTNFACE, DEFAULT_CHARSET, DEFAULT_PITCH, FF_DONTCARE, FW_NORMAL,
    FW_SEMIBOLD, HFONT, LOGPIXELSY, OUT_DEFAULT_PRECIS,
};
use windows_sys::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE,
};
use windows_sys::Win32::UI::Controls::{
    InitCommonControlsEx, EM_SETSEL, ICC_STANDARD_CLASSES, INITCOMMONCONTROLSEX,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{EnableWindow, SetFocus};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AdjustWindowRectEx, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
    GetMessageW, GetWindowLongPtrW, IsDialogMessageW, KillTimer, LoadCursorW, LoadIconW,
    MessageBoxW, PostMessageW, PostQuitMessage, RegisterClassW, SendMessageW, SetTimer,
    SetWindowLongPtrW, SetWindowPos, SetWindowTextW, ShowWindow, SystemParametersInfoW,
    TranslateMessage, BM_GETCHECK, BM_SETCHECK, BN_CLICKED, BS_AUTOCHECKBOX, BS_DEFPUSHBUTTON,
    BS_GROUPBOX, BS_PUSHBUTTON, CBS_DROPDOWNLIST, CB_ADDSTRING, CB_GETCURSEL, CB_SETCURSEL,
    CB_SETDROPPEDWIDTH, CS_HREDRAW, CS_VREDRAW, ES_AUTOHSCROLL, ES_READONLY, GWLP_USERDATA,
    IDC_ARROW, IDI_APPLICATION, IDYES, MB_ICONERROR, MB_ICONINFORMATION, MB_ICONQUESTION,
    MB_ICONWARNING, MB_OK, MB_YESNO, MSG, SPI_GETWORKAREA, SWP_NOACTIVATE, SWP_NOZORDER, SW_SHOW,
    WM_APP, WM_CLOSE, WM_COMMAND, WM_DESTROY, WM_NCDESTROY, WM_SETFONT, WM_TIMER, WNDCLASSW,
    WS_CAPTION, WS_CHILD, WS_CLIPSIBLINGS, WS_EX_CLIENTEDGE, WS_GROUP, WS_MINIMIZEBOX, WS_SYSMENU,
    WS_TABSTOP, WS_VISIBLE, WS_VSCROLL,
};

use crate::config::{
    cache_summary_stats, LauncherConfig, CONSOLE_CHOICES, DISPLAY_MODE_CHOICES, FPS_CHOICES,
    FRAME_GEN_CHOICES, PRESET_CHOICES, PROMPTS_CHOICES, RESOLUTION_CHOICES, STREAM_BUDGET_CHOICES,
    UPSCALER_CHOICES, UPSCALER_MODE_CHOICES,
};
use crate::context::LaunchEnv;
use crate::gpu::GpuInfo;
use crate::nvheap::{NvHeapReport, ShaderHeapStatus};
use crate::runner::clear_shader_caches;
use crate::saves::{
    ensure_manage_saves_script, export_saves, import_saves, resolve_and_probe_custom_data_dir,
    summarize_saves,
};

const SS_LEFT: u32 = 0x0000_0000;
const SS_NOPREFIX: u32 = 0x0000_0080;
const HRESULT_CANCELLED: i32 = 0x8007_04C7_u32 as i32;
const CF_UNICODETEXT: u32 = 13;
const BST_CHECKED: usize = 1;
const BST_UNCHECKED: usize = 0;
const DM_GETDEFID: u32 = 0x0400;
const DC_HASDEFID: LRESULT = 0x534B;
const WM_APP_CACHE_DONE: u32 = WM_APP + 1;

const ID_PLAY: usize = 1; // IDOK
const ID_EXIT: usize = 2; // IDCANCEL
const ID_SETTINGS: usize = 3;
const ID_CLEAR_CACHE: usize = 100;
const ID_COPY_NV_CMD: usize = 101;
const ID_NV_CMD_EDIT: usize = 102;
const ID_CACHE_LABEL: usize = 103;
const ID_BROWSE_GAME_DIR: usize = 104;
const ID_GAME_DIR_EDIT: usize = 105;
const ID_SAVE_DIR_EDIT: usize = 106;
const ID_BROWSE_SAVE_DIR: usize = 107;
const ID_IMPORT_SAVES: usize = 108;
const ID_EXPORT_SAVES: usize = 109;
const ID_RESET_SAVE_DIR: usize = 110;
const ID_SAVES_STATUS_LABEL: usize = 111;

const ID_COMBO_BASE: usize = 200;
const ID_CHK_SKIP_INTRO: usize = 300;
const ID_CHK_SKIP_LAUNCHER: usize = 301;

const SPLASH_TIMER_ID: usize = 1;
const SPLASH_DELAY_MS: u32 = 1500;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DialogOutcome {
    Play,
    Exit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplashOutcome {
    Play,
    OpenSettings,
    Exit,
}

pub fn show_error_dialog(title: &str, message: &str) {
    let t = wide(title);
    let m = wide(message);
    unsafe {
        MessageBoxW(null_mut(), m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONERROR);
    }
}

struct UiApp {
    env: Rc<RefCell<LaunchEnv>>,
    nv_report: NvHeapReport,
    outcome: Rc<Cell<DialogOutcome>>,
    cfg: Rc<RefCell<LauncherConfig>>,
    clearing_cache: Cell<bool>,
    combo_items: Vec<Vec<(String, String)>>,
    combos: [HWND; 10],
    chk_skip_intro: HWND,
    chk_skip_launcher: HWND,
    nv_cmd_edit: HWND,
    cache_label: HWND,
    game_dir_edit: HWND,
    save_dir_edit: HWND,
    saves_status_label: HWND,
    btn_reset_save_dir: HWND,
    btn_clear_cache: HWND,
    font_regular: HFONT,
    font_bold: HFONT,
    font_mono: HFONT,
}

/// Opens the native Windows folder picker (`IFileOpenDialog` with `FOS_PICKFOLDERS`).
/// Returns `Ok(None)` when the user cancels, `Err(msg)` if COM/sandbox blocked the dialog.
fn pick_folder_dialog(
    owner: HWND,
    title: &str,
    initial: Option<&Path>,
) -> Result<Option<PathBuf>, String> {
    unsafe {
        let co_hr = CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        let should_uninit = co_hr.is_ok();
        let result = (|| -> Result<Option<PathBuf>, String> {
            let dialog: IFileOpenDialog =
                CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)
                    .map_err(|e| format!("Folder dialog unavailable ({e})"))?;
            let opts = dialog
                .GetOptions()
                .map_err(|e| format!("Folder dialog options error ({e})"))?;
            dialog
                .SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)
                .map_err(|e| format!("Folder dialog setup error ({e})"))?;
            let w_title = wide(title);
            let _ = dialog.SetTitle(PCWSTR(w_title.as_ptr()));
            if let Some(dir) = initial.filter(|p| p.is_dir()) {
                let w_dir = wide(&dir.display().to_string());
                if let Ok(item) = SHCreateItemFromParsingName::<PCWSTR, _, IShellItem>(
                    PCWSTR(w_dir.as_ptr()),
                    None,
                ) {
                    let _ = dialog.SetFolder(&item);
                }
            }
            if let Err(err) = dialog.Show(Some(WinHwnd(owner))) {
                if err.code().0 == HRESULT_CANCELLED {
                    return Ok(None);
                }
                return Err(format!("Folder dialog blocked ({err})"));
            }
            let item = dialog
                .GetResult()
                .map_err(|e| format!("Failed to read selected folder ({e})"))?;
            let raw: PWSTR = item
                .GetDisplayName(SIGDN_FILESYSPATH)
                .map_err(|e| format!("Selected item is not a filesystem folder ({e})"))?;
            let path = raw.to_string().ok().map(PathBuf::from);
            CoTaskMemFree(Some(raw.0.cast()));
            Ok(path)
        })();
        if should_uninit {
            CoUninitialize();
        }
        result
    }
}

fn saves_status_text(env: &LaunchEnv) -> String {
    let s = summarize_saves(&env.title_data_dir);
    let custom_tag = if env.uses_custom_data_dir() {
        " (custom)"
    } else {
        ""
    };
    if s.files == 0 {
        format!("No saves yet{custom_tag}")
    } else if s.containers > 0 {
        format!(
            "{} save slot(s), {}{custom_tag}",
            s.containers,
            format_size(s.bytes)
        )
    } else {
        format!(
            "{} file(s), {}{custom_tag}",
            s.files,
            format_size(s.bytes)
        )
    }
}

fn game_dir_display_text(env: &LaunchEnv) -> String {
    if env.has_valid_game() {
        env.dep_dir.display().to_string()
    } else if !env.dep_dir.as_os_str().is_empty() {
        format!("{} (game_scarlett_master.exe not found — click Browse...)", env.dep_dir.display())
    } else {
        "Not selected — click Browse... to choose your game files folder".to_owned()
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn scale(px: i32, dpi: i32) -> i32 {
    (px * dpi + 48) / 96
}

fn system_dpi() -> i32 {
    unsafe {
        let dc = GetDC(null_mut());
        if dc.is_null() {
            return 96;
        }
        let dpi = GetDeviceCaps(dc, LOGPIXELSY as i32);
        ReleaseDC(null_mut(), dc);
        if dpi > 0 { dpi } else { 96 }
    }
}

fn make_font(face: &str, px: i32, weight: i32, dpi: i32) -> HFONT {
    let f = wide(face);
    unsafe {
        CreateFontW(
            -scale(px, dpi),
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            DEFAULT_CHARSET as u32,
            OUT_DEFAULT_PRECIS as u32,
            CLIP_DEFAULT_PRECIS as u32,
            CLEARTYPE_QUALITY as u32,
            (DEFAULT_PITCH | FF_DONTCARE) as u32,
            f.as_ptr(),
        )
    }
}

fn outer_window_size(client_w: i32, client_h: i32, style: u32, ex_style: u32, dpi: i32) -> (i32, i32) {
    let mut rect = RECT {
        left: 0,
        top: 0,
        right: client_w,
        bottom: client_h,
    };
    unsafe {
        type AdjustDpiFn = unsafe extern "system" fn(*mut RECT, u32, i32, u32, u32) -> i32;
        let user32 = GetModuleHandleW(wide("user32.dll").as_ptr());
        let ok = if !user32.is_null() {
            if let Some(f) = GetProcAddress(user32, c"AdjustWindowRectExForDpi".as_ptr().cast()) {
                let adj: AdjustDpiFn = std::mem::transmute(f);
                adj(&mut rect, style, 0, ex_style, dpi as u32) != 0
            } else {
                false
            }
        } else {
            false
        };
        if !ok {
            AdjustWindowRectEx(&mut rect, style, 0, ex_style);
        }
    }
    (rect.right - rect.left, rect.bottom - rect.top)
}

fn centered_in_work_area(win_w: i32, win_h: i32) -> (i32, i32) {
    let mut wa = RECT {
        left: 0,
        top: 0,
        right: 1280,
        bottom: 720,
    };
    unsafe {
        SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut wa as *mut RECT).cast(), 0);
    }
    let area_w = (wa.right - wa.left).max(320);
    let area_h = (wa.bottom - wa.top).max(240);
    let x = wa.left + ((area_w - win_w) / 2).max(0);
    let y = wa.top + ((area_h - win_h) / 2).max(0);
    (x, y)
}

unsafe fn set_font(hwnd: HWND, font: HFONT) {
    SendMessageW(hwnd, WM_SETFONT, font as WPARAM, 1);
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_ctrl(
    class: &str,
    text: &str,
    style: u32,
    ex_style: u32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    parent: HWND,
    id: usize,
    inst: HINSTANCE,
    font: HFONT,
) -> HWND {
    let cls = wide(class);
    let txt = wide(text);
    let final_style = if class.eq_ignore_ascii_case("STATIC") {
        style | SS_NOPREFIX
    } else {
        style
    };
    let hwnd = CreateWindowExW(
        ex_style,
        cls.as_ptr(),
        txt.as_ptr(),
        final_style,
        x,
        y,
        w,
        h,
        parent,
        id as *mut c_void,
        inst,
        null(),
    );
    if !hwnd.is_null() && !font.is_null() {
        set_font(hwnd, font);
    }
    hwnd
}

/// Builds combo options from `presets`, preserving any unknown/F10 `current` value verbatim.
fn build_combo_items(presets: &[(&str, &str)], current: &str) -> Vec<(String, String)> {
    let mut items: Vec<(String, String)> = presets
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    if !items.iter().any(|(k, _)| k == current) {
        items.push((current.to_owned(), format!("{current} (from F10)")));
    }
    items
}

unsafe fn populate_combo(hwnd: HWND, items: &[(String, String)], current: &str, drop_w: i32) {
    let mut selected = 0usize;
    for (idx, (key, label)) in items.iter().enumerate() {
        let w = wide(label);
        SendMessageW(hwnd, CB_ADDSTRING, 0, w.as_ptr() as LPARAM);
        if key == current {
            selected = idx;
        }
    }
    SendMessageW(hwnd, CB_SETCURSEL, selected, 0);
    SendMessageW(hwnd, CB_SETDROPPEDWIDTH, drop_w as WPARAM, 0);
}

unsafe fn read_combo<'a>(hwnd: HWND, items: &'a [(String, String)]) -> &'a str {
    let idx = SendMessageW(hwnd, CB_GETCURSEL, 0, 0);
    if idx >= 0 && (idx as usize) < items.len() {
        items[idx as usize].0.as_str()
    } else {
        items[0].0.as_str()
    }
}

fn format_size(bytes: u64) -> String {
    let mib = bytes as f64 / (1024.0 * 1024.0);
    if mib >= 1024.0 {
        format!("{:.2} GB", mib / 1024.0)
    } else {
        format!("{mib:.1} MB")
    }
}

fn cache_status_text(env: &LaunchEnv) -> String {
    let (files, sp_bytes, ds_bytes) = cache_summary_stats(env);
    if files == 0 && ds_bytes == 0 {
        "Shader cache: empty — first launch compiles shaders (10-30 min, do not close the window)."
            .to_owned()
    } else if ds_bytes > 0 {
        format!(
            "Cache: shaders/pipelines {} ({files} files), DirectStorage {} — subsequent launches will be fast.",
            format_size(sp_bytes),
            format_size(ds_bytes)
        )
    } else {
        format!(
            "Shader & pipeline cache: {} ({files} files) — subsequent launches will be fast.",
            format_size(sp_bytes)
        )
    }
}

fn gpu_header_text(gpu: &GpuInfo) -> String {
    format!(
        "GPU: {} ({})  •  Unified DirectX 12 Runtime",
        gpu.name,
        gpu.vram_label(),
    )
}

fn copy_text_to_clipboard(hwnd: HWND, text: &str) -> bool {
    let utf16: Vec<u16> = text.encode_utf16().chain(Some(0)).collect();
    let bytes = utf16.len() * std::mem::size_of::<u16>();
    unsafe {
        if OpenClipboard(hwnd) == 0 {
            return false;
        }
        EmptyClipboard();
        let mem: HGLOBAL = GlobalAlloc(GMEM_MOVEABLE, bytes);
        if mem.is_null() {
            CloseClipboard();
            return false;
        }
        let ptr = GlobalLock(mem) as *mut u16;
        if ptr.is_null() {
            GlobalFree(mem);
            CloseClipboard();
            return false;
        }
        std::ptr::copy_nonoverlapping(utf16.as_ptr(), ptr, utf16.len());
        GlobalUnlock(mem);
        let ok = !SetClipboardData(CF_UNICODETEXT, mem).is_null();
        if !ok {
            GlobalFree(mem);
        }
        CloseClipboard();
        ok
    }
}

fn init_common_controls() {
    unsafe {
        let icc = INITCOMMONCONTROLSEX {
            dwSize: std::mem::size_of::<INITCOMMONCONTROLSEX>() as u32,
            dwICC: ICC_STANDARD_CLASSES,
        };
        InitCommonControlsEx(&icc);
    }
}

/// Shows a 1.5-second quick-launch splash when `skip_launcher = true`.
pub fn show_quick_splash(gpu: &GpuInfo, cfg: &LauncherConfig) -> SplashOutcome {
    struct SplashState {
        outcome: Rc<Cell<SplashOutcome>>,
        font_regular: HFONT,
        font_bold: HFONT,
    }

    unsafe extern "system" fn splash_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const SplashState;
        match msg {
            WM_TIMER if wparam == SPLASH_TIMER_ID && !ptr.is_null() => {
                KillTimer(hwnd, SPLASH_TIMER_ID);
                (*ptr).outcome.set(SplashOutcome::Play);
                DestroyWindow(hwnd);
                0
            }
            WM_COMMAND if !ptr.is_null() => {
                let id = wparam & 0xFFFF;
                let code = ((wparam >> 16) & 0xFFFF) as u32;
                if code != BN_CLICKED {
                    return DefWindowProcW(hwnd, msg, wparam, lparam);
                }
                match id {
                    ID_PLAY => {
                        KillTimer(hwnd, SPLASH_TIMER_ID);
                        (*ptr).outcome.set(SplashOutcome::Play);
                        DestroyWindow(hwnd);
                        0
                    }
                    ID_SETTINGS | ID_EXIT => {
                        KillTimer(hwnd, SPLASH_TIMER_ID);
                        (*ptr).outcome.set(SplashOutcome::OpenSettings);
                        DestroyWindow(hwnd);
                        0
                    }
                    _ => DefWindowProcW(hwnd, msg, wparam, lparam),
                }
            }
            WM_CLOSE if !ptr.is_null() => {
                KillTimer(hwnd, SPLASH_TIMER_ID);
                (*ptr).outcome.set(SplashOutcome::Exit);
                DestroyWindow(hwnd);
                0
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            WM_NCDESTROY if !ptr.is_null() => {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                let boxed = Box::from_raw(ptr as *mut SplashState);
                DeleteObject(boxed.font_regular as *mut c_void);
                DeleteObject(boxed.font_bold as *mut c_void);
                0
            }
            DM_GETDEFID => (DC_HASDEFID << 16) | (ID_PLAY as LRESULT),
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    init_common_controls();
    unsafe {
        let inst = GetModuleHandleW(null());
        let dpi = system_dpi();
        let s = |v: i32| scale(v, dpi);
        let class_name = wide("DodgedGameSplashWnd");
        let wc = WNDCLASSW {
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(splash_proc),
            hInstance: inst,
            hIcon: LoadIconW(null_mut(), IDI_APPLICATION),
            hCursor: LoadCursorW(null_mut(), IDC_ARROW),
            hbrBackground: (COLOR_BTNFACE + 1) as *mut c_void,
            lpszClassName: class_name.as_ptr(),
            ..std::mem::zeroed()
        };
        if RegisterClassW(&wc) == 0 && GetLastError() != 1410 {
            return SplashOutcome::Play;
        }

        let style = WS_CAPTION | WS_SYSMENU | WS_CLIPSIBLINGS;
        let client_w = s(400);
        let client_h = s(106);
        let (win_w, win_h) = outer_window_size(client_w, client_h, style, 0, dpi);
        let (pos_x, pos_y) = centered_in_work_area(win_w, win_h);

        let title = wide("Grand Theft Auto VI — Quick Launch");
        let hwnd = CreateWindowExW(
            0,
            class_name.as_ptr(),
            title.as_ptr(),
            style,
            pos_x,
            pos_y,
            win_w,
            win_h,
            null_mut(),
            null_mut(),
            inst,
            null(),
        );
        if hwnd.is_null() {
            return SplashOutcome::Play;
        }

        let font_regular = make_font("Segoe UI", 14, FW_NORMAL as i32, dpi);
        let font_bold = make_font("Segoe UI", 15, FW_SEMIBOLD as i32, dpi);
        let pad = s(16);

        create_ctrl(
            "STATIC",
            &format!(
                "Launching ({} • {} • {})...",
                gpu.vendor.display_name(),
                cfg.console,
                cfg.graphics_preset
            ),
            WS_CHILD | WS_VISIBLE | SS_LEFT,
            0,
            pad,
            s(14),
            client_w - pad * 2,
            s(22),
            hwnd,
            0,
            inst,
            font_bold,
        );
        create_ctrl(
            "STATIC",
            "Click \"Settings\" to change launch options before starting.",
            WS_CHILD | WS_VISIBLE | SS_LEFT,
            0,
            pad,
            s(38),
            client_w - pad * 2,
            s(20),
            hwnd,
            0,
            inst,
            font_regular,
        );
        create_ctrl(
            "BUTTON",
            "Settings",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_GROUP | BS_PUSHBUTTON as u32,
            0,
            pad,
            s(66),
            s(124),
            s(28),
            hwnd,
            ID_SETTINGS,
            inst,
            font_regular,
        );
        let btn_now = create_ctrl(
            "BUTTON",
            "Play Now",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON as u32,
            0,
            client_w - pad - s(134),
            s(66),
            s(134),
            s(28),
            hwnd,
            ID_PLAY,
            inst,
            font_regular,
        );

        let outcome = Rc::new(Cell::new(SplashOutcome::Play));
        let state = Box::new(SplashState {
            outcome: Rc::clone(&outcome),
            font_regular,
            font_bold,
        });
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, Box::into_raw(state) as isize);

        ShowWindow(hwnd, SW_SHOW);
        SetFocus(btn_now);
        SetTimer(hwnd, SPLASH_TIMER_ID, SPLASH_DELAY_MS, None);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            if IsDialogMessageW(hwnd, &msg) == 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        outcome.get()
    }
}

/// Shows the compact settings window and blocks until the user clicks "Play" or closes it.
pub fn show_launcher_window(
    env: &mut LaunchEnv,
    gpu: &GpuInfo,
    nv_report: &NvHeapReport,
    cfg: &mut LauncherConfig,
) -> DialogOutcome {
    init_common_controls();

    unsafe {
        let inst = GetModuleHandleW(null());
        let dpi = system_dpi();
        let s = |v: i32| scale(v, dpi);

        let class_name = wide("DodgedGameLauncherWnd");
        let wc = WNDCLASSW {
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wnd_proc),
            hInstance: inst,
            hIcon: LoadIconW(null_mut(), IDI_APPLICATION),
            hCursor: LoadCursorW(null_mut(), IDC_ARROW),
            hbrBackground: (COLOR_BTNFACE + 1) as *mut c_void,
            lpszClassName: class_name.as_ptr(),
            ..std::mem::zeroed()
        };
        if RegisterClassW(&wc) == 0 && GetLastError() != 1410 {
            return DialogOutcome::Play;
        }

        let style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_CLIPSIBLINGS;
        let client_w = s(780);
        let title = wide("Grand Theft Auto VI [SIXTY] — Launcher");
        let hwnd = CreateWindowExW(
            0,
            class_name.as_ptr(),
            title.as_ptr(),
            style,
            0,
            0,
            client_w,
            s(600),
            null_mut(),
            null_mut(),
            inst,
            null(),
        );
        if hwnd.is_null() {
            return DialogOutcome::Play;
        }

        let font_regular = make_font("Segoe UI", 14, FW_NORMAL as i32, dpi);
        let font_bold = make_font("Segoe UI", 17, FW_SEMIBOLD as i32, dpi);
        let font_mono = make_font("Consolas", 13, FW_NORMAL as i32, dpi);

        let pad = s(16);
        let full_w = client_w - pad * 2;
        let mut y = s(14);

        create_ctrl(
            "STATIC",
            "Grand Theft Auto VI [SIXTY] — Launcher",
            WS_CHILD | WS_VISIBLE | SS_LEFT,
            0,
            pad,
            y,
            full_w,
            s(24),
            hwnd,
            0,
            inst,
            font_bold,
        );
        y += s(26);

        create_ctrl(
            "STATIC",
            &gpu_header_text(gpu),
            WS_CHILD | WS_VISIBLE | SS_LEFT,
            0,
            pad,
            y,
            full_w,
            s(20),
            hwnd,
            0,
            inst,
            font_regular,
        );
        y += s(22);

        let cache_label = create_ctrl(
            "STATIC",
            &cache_status_text(env),
            WS_CHILD | WS_VISIBLE | SS_LEFT | SS_NOPREFIX,
            0,
            pad,
            y,
            full_w,
            s(36),
            hwnd,
            ID_CACHE_LABEL,
            inst,
            font_regular,
        );
        y += s(38);

        if nv_report.status == ShaderHeapStatus::Ok {
            create_ctrl(
                "STATIC",
                "NVIDIA Shader Heap: configured properly.",
                WS_CHILD | WS_VISIBLE | SS_LEFT,
                0,
                pad,
                y,
                full_w,
                s(20),
                hwnd,
                0,
                inst,
                font_regular,
            );
            y += s(22);
        }

        let show_nv_warn = matches!(
            nv_report.status,
            ShaderHeapStatus::NeedsAdmin | ShaderHeapStatus::Unknown { .. }
        );
        let mut nv_cmd_edit: HWND = null_mut();
        if show_nv_warn {
            let box_h = s(122);
            let warn_msg = match &nv_report.status {
                ShaderHeapStatus::NeedsAdmin => "The NVIDIA shader heap setting is not configured yet. Run once in PowerShell as Administrator or run Fix-NVIDIA-ShaderHeap.ps1 from your save folder:".to_owned(),
                ShaderHeapStatus::Unknown { reason } => format!(
                    "Could not verify NVIDIA Shader Heap ({reason}). If the game crashes with Device Lost, run once in PowerShell as Administrator or run Fix-NVIDIA-ShaderHeap.ps1:"
                ),
                _ => String::new(),
            };
            create_ctrl(
                "STATIC",
                &warn_msg,
                WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | SS_LEFT | SS_NOPREFIX,
                0,
                pad + s(12),
                y + s(22),
                full_w - s(24),
                s(56),
                hwnd,
                0,
                inst,
                font_regular,
            );
            let btn_w = s(156);
            let edit_w = full_w - s(24) - btn_w - s(8);
            nv_cmd_edit = create_ctrl(
                "EDIT",
                &nv_report.command,
                WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_TABSTOP | ES_READONLY as u32 | ES_AUTOHSCROLL as u32,
                WS_EX_CLIENTEDGE,
                pad + s(12),
                y + s(84),
                edit_w,
                s(24),
                hwnd,
                ID_NV_CMD_EDIT,
                inst,
                font_mono,
            );
            let btn_label = if env.clipboard_allowed {
                "Copy Command"
            } else {
                "Select Command"
            };
            create_ctrl(
                "BUTTON",
                btn_label,
                WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_TABSTOP | BS_PUSHBUTTON as u32,
                0,
                pad + s(12) + edit_w + s(8),
                y + s(83),
                btn_w,
                s(26),
                hwnd,
                ID_COPY_NV_CMD,
                inst,
                font_regular,
            );
            // Create BS_GROUPBOX AFTER its inner controls with WS_CLIPSIBLINGS so Win32
            // Z-order places the frame behind the controls and clips inner controls cleanly.
            create_ctrl(
                "BUTTON",
                "Warning: NVIDIA Shader Heap Fix (prevents -2005270523 / Device Lost crashes)",
                WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | BS_GROUPBOX as u32,
                0,
                pad,
                y,
                full_w,
                box_h,
                hwnd,
                0,
                inst,
                font_regular,
            );
            y += box_h + s(10);
        } else {
            y += s(4);
        }

        // Settings GroupBox (2 columns x 5 rows)
        let grp_h = s(205);
        let grp_y = y;

        let col_gap = s(18);
        let col_w = (full_w - s(24) - col_gap) / 2;
        let lbl_w = s(116);
        let cmb_w = col_w - lbl_w - s(6);
        let drop_w = s(310);
        let row_h = s(33);
        let start_y = y + s(26);

        let specs: [(&str, &[(&str, &str)], &str); 10] = [
            ("Console profile:", CONSOLE_CHOICES, &cfg.console),
            ("Graphics preset:", PRESET_CHOICES, &cfg.graphics_preset),
            ("Resolution:", RESOLUTION_CHOICES, &cfg.resolution),
            ("Display mode:", DISPLAY_MODE_CHOICES, &cfg.display_mode),
            ("FPS limit:", FPS_CHOICES, &cfg.frame_rate),
            ("Upscaler:", UPSCALER_CHOICES, &cfg.upscaler),
            ("Upscaler mode:", UPSCALER_MODE_CHOICES, &cfg.upscaler_mode),
            ("Frame generation:", FRAME_GEN_CHOICES, &cfg.frame_generation),
            ("Stream budget:", STREAM_BUDGET_CHOICES, &cfg.stream_budget),
            ("Button prompts:", PROMPTS_CHOICES, &cfg.prompts),
        ];

        let mut combo_items = Vec::with_capacity(10);
        let mut combos = [null_mut(); 10];
        for (i, (label, choices, current)) in specs.iter().enumerate() {
            let col = (i / 5) as i32;
            let row = (i % 5) as i32;
            let cx = pad + s(12) + col * (col_w + col_gap);
            let cy = start_y + row * row_h;

            create_ctrl(
                "STATIC",
                label,
                WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | SS_LEFT | SS_NOPREFIX,
                0,
                cx,
                cy + s(4),
                lbl_w,
                s(20),
                hwnd,
                0,
                inst,
                font_regular,
            );
            let cmb = create_ctrl(
                "COMBOBOX",
                "",
                WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_TABSTOP | WS_VSCROLL | CBS_DROPDOWNLIST as u32,
                0,
                cx + lbl_w + s(6),
                cy,
                cmb_w,
                s(240),
                hwnd,
                ID_COMBO_BASE + i,
                inst,
                font_regular,
            );
            let items = build_combo_items(choices, current);
            populate_combo(cmb, &items, current, drop_w);
            combo_items.push(items);
            combos[i] = cmb;
        }
        create_ctrl(
            "BUTTON",
            "Launch Settings (synced two-way with in-game F10 menu)",
            WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | BS_GROUPBOX as u32,
            0,
            pad,
            grp_y,
            full_w,
            grp_h,
            hwnd,
            0,
            inst,
            font_regular,
        );
        y += grp_h + s(10);

        let chk_skip_intro = create_ctrl(
            "BUTTON",
            "Skip intro video (-skipToIIS, recommended for reliable startup)",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_GROUP | BS_AUTOCHECKBOX as u32,
            0,
            pad,
            y,
            full_w,
            s(22),
            hwnd,
            ID_CHK_SKIP_INTRO,
            inst,
            font_regular,
        );
        SendMessageW(
            chk_skip_intro,
            BM_SETCHECK,
            if cfg.skip_intro { BST_CHECKED } else { BST_UNCHECKED },
            0,
        );
        y += s(24);

        let chk_skip_launcher = create_ctrl(
            "BUTTON",
            "Quick launch (show a 1.5s splash with a \"Settings\" button before starting)",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX as u32,
            0,
            pad,
            y,
            full_w,
            s(22),
            hwnd,
            ID_CHK_SKIP_LAUNCHER,
            inst,
            font_regular,
        );
        SendMessageW(
            chk_skip_launcher,
            BM_SETCHECK,
            if cfg.skip_launcher { BST_CHECKED } else { BST_UNCHECKED },
            0,
        );
        y += s(28);

        // Paths & save transfer block
        let path_lbl_w = s(132);
        let action_btn_w = s(96);
        let path_edit_w = full_w - path_lbl_w - s(6) - action_btn_w - s(6);
        let path_x = pad + path_lbl_w + s(6);

        create_ctrl(
            "STATIC",
            "Saves & settings:",
            WS_CHILD | WS_VISIBLE | SS_LEFT | SS_NOPREFIX,
            0,
            pad,
            y + s(3),
            path_lbl_w,
            s(20),
            hwnd,
            0,
            inst,
            font_regular,
        );
        let save_dir_edit = create_ctrl(
            "EDIT",
            &env.title_data_dir.display().to_string(),
            WS_CHILD | WS_VISIBLE | ES_READONLY as u32 | ES_AUTOHSCROLL as u32,
            WS_EX_CLIENTEDGE,
            path_x,
            y,
            path_edit_w,
            s(24),
            hwnd,
            ID_SAVE_DIR_EDIT,
            inst,
            font_mono,
        );
        create_ctrl(
            "BUTTON",
            "Folder...",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON as u32,
            0,
            path_x + path_edit_w + s(6),
            y - s(1),
            action_btn_w,
            s(26),
            hwnd,
            ID_BROWSE_SAVE_DIR,
            inst,
            font_regular,
        );
        y += s(28);

        // Save transfer row: Import / Export / Reset + live save slot summary
        let imp_w = s(114);
        let exp_w = s(114);
        let rst_w = s(96);
        create_ctrl(
            "BUTTON",
            "Import Saves...",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON as u32,
            0,
            path_x,
            y,
            imp_w,
            s(25),
            hwnd,
            ID_IMPORT_SAVES,
            inst,
            font_regular,
        );
        create_ctrl(
            "BUTTON",
            "Export Saves...",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON as u32,
            0,
            path_x + imp_w + s(6),
            y,
            exp_w,
            s(25),
            hwnd,
            ID_EXPORT_SAVES,
            inst,
            font_regular,
        );
        let btn_reset_save_dir = create_ctrl(
            "BUTTON",
            "Reset Folder",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON as u32,
            0,
            path_x + imp_w + exp_w + s(12),
            y,
            rst_w,
            s(25),
            hwnd,
            ID_RESET_SAVE_DIR,
            inst,
            font_regular,
        );
        EnableWindow(btn_reset_save_dir, if env.uses_custom_data_dir() { 1 } else { 0 });
        let status_x = path_x + imp_w + exp_w + rst_w + s(20);
        let saves_status_label = create_ctrl(
            "STATIC",
            &saves_status_text(env),
            WS_CHILD | WS_VISIBLE | SS_LEFT,
            0,
            status_x,
            y + s(4),
            (pad + full_w - status_x).max(s(80)),
            s(20),
            hwnd,
            ID_SAVES_STATUS_LABEL,
            inst,
            font_regular,
        );
        y += s(30);

        create_ctrl(
            "STATIC",
            "Cache folder:",
            WS_CHILD | WS_VISIBLE | SS_LEFT,
            0,
            pad,
            y + s(3),
            path_lbl_w,
            s(20),
            hwnd,
            0,
            inst,
            font_regular,
        );
        create_ctrl(
            "EDIT",
            &env.save_dir.join("cache").display().to_string(),
            WS_CHILD | WS_VISIBLE | ES_READONLY as u32 | ES_AUTOHSCROLL as u32,
            WS_EX_CLIENTEDGE,
            path_x,
            y,
            full_w - path_lbl_w - s(6),
            s(24),
            hwnd,
            0,
            inst,
            font_mono,
        );
        y += s(28);

        create_ctrl(
            "STATIC",
            "Game files folder:",
            WS_CHILD | WS_VISIBLE | SS_LEFT,
            0,
            pad,
            y + s(3),
            path_lbl_w,
            s(20),
            hwnd,
            0,
            inst,
            font_regular,
        );
        let game_dir_edit = create_ctrl(
            "EDIT",
            &game_dir_display_text(env),
            WS_CHILD | WS_VISIBLE | ES_READONLY as u32 | ES_AUTOHSCROLL as u32,
            WS_EX_CLIENTEDGE,
            path_x,
            y,
            path_edit_w,
            s(24),
            hwnd,
            ID_GAME_DIR_EDIT,
            inst,
            font_mono,
        );
        create_ctrl(
            "BUTTON",
            "Browse...",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON as u32,
            0,
            path_x + path_edit_w + s(6),
            y - s(1),
            action_btn_w,
            s(26),
            hwnd,
            ID_BROWSE_GAME_DIR,
            inst,
            font_regular,
        );
        y += s(30);

        create_ctrl(
            "STATIC",
            "In-game hotkeys: F10 settings  •  F9 GPU/VRAM stats  •  F7 first-person  •  Alt+Enter display mode.\n\
             Input: KB+M and XInput (Xbox) work directly; DualSense/DS4 supported natively or via DS4Windows.",
            WS_CHILD | WS_VISIBLE | SS_LEFT,
            0,
            pad,
            y,
            full_w,
            s(38),
            hwnd,
            0,
            inst,
            font_regular,
        );
        y += s(44);

        let btn_clear_cache = create_ctrl(
            "BUTTON",
            "Clear Cache",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_GROUP | BS_PUSHBUTTON as u32,
            0,
            pad,
            y,
            s(146),
            s(32),
            hwnd,
            ID_CLEAR_CACHE,
            inst,
            font_regular,
        );

        let exit_w = s(100);
        let play_w = s(148);
        create_ctrl(
            "BUTTON",
            "Exit",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON as u32,
            0,
            client_w - pad - play_w - s(10) - exit_w,
            y,
            exit_w,
            s(32),
            hwnd,
            ID_EXIT,
            inst,
            font_regular,
        );

        let btn_play = create_ctrl(
            "BUTTON",
            "Play",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON as u32,
            0,
            client_w - pad - play_w,
            y,
            play_w,
            s(32),
            hwnd,
            ID_PLAY,
            inst,
            font_regular,
        );
        y += s(32) + s(16);

        let (win_w, win_h) = outer_window_size(client_w, y, style, 0, dpi);
        let (pos_x, pos_y) = centered_in_work_area(win_w, win_h);
        SetWindowPos(
            hwnd,
            null_mut(),
            pos_x,
            pos_y,
            win_w,
            win_h,
            SWP_NOZORDER | SWP_NOACTIVATE,
        );

        let outcome = Rc::new(Cell::new(DialogOutcome::Exit));
        let env_cell = Rc::new(RefCell::new(env.clone()));
        let cfg_cell = Rc::new(RefCell::new(cfg.clone()));
        let app = Box::new(UiApp {
            env: Rc::clone(&env_cell),
            nv_report: nv_report.clone(),
            outcome: Rc::clone(&outcome),
            cfg: Rc::clone(&cfg_cell),
            clearing_cache: Cell::new(false),
            combo_items,
            combos,
            chk_skip_intro,
            chk_skip_launcher,
            nv_cmd_edit,
            cache_label,
            game_dir_edit,
            save_dir_edit,
            saves_status_label,
            btn_reset_save_dir,
            btn_clear_cache,
            font_regular,
            font_bold,
            font_mono,
        });
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, Box::into_raw(app) as isize);

        ShowWindow(hwnd, SW_SHOW);
        SetFocus(btn_play);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            if IsDialogMessageW(hwnd, &msg) == 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        let final_outcome = outcome.get();
        if final_outcome == DialogOutcome::Play {
            *env = env_cell.borrow().clone();
            *cfg = cfg_cell.borrow().clone();
        }
        final_outcome
    }
}

unsafe fn collect_state(app: &UiApp) {
    let mut c = app.cfg.borrow_mut();
    c.console = read_combo(app.combos[0], &app.combo_items[0]).to_owned();
    c.graphics_preset = read_combo(app.combos[1], &app.combo_items[1]).to_owned();
    c.resolution = read_combo(app.combos[2], &app.combo_items[2]).to_owned();
    c.display_mode = read_combo(app.combos[3], &app.combo_items[3]).to_owned();
    c.frame_rate = read_combo(app.combos[4], &app.combo_items[4]).to_owned();
    c.upscaler = read_combo(app.combos[5], &app.combo_items[5]).to_owned();
    c.upscaler_mode = read_combo(app.combos[6], &app.combo_items[6]).to_owned();
    c.frame_generation = read_combo(app.combos[7], &app.combo_items[7]).to_owned();
    c.stream_budget = read_combo(app.combos[8], &app.combo_items[8]).to_owned();
    c.prompts = read_combo(app.combos[9], &app.combo_items[9]).to_owned();

    c.skip_intro = SendMessageW(app.chk_skip_intro, BM_GETCHECK, 0, 0) as usize == BST_CHECKED;
    c.skip_launcher =
        SendMessageW(app.chk_skip_launcher, BM_GETCHECK, 0, 0) as usize == BST_CHECKED;
}

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const UiApp;
    match msg {
        WM_COMMAND if !ptr.is_null() => {
            let app = &*ptr;
            let id = wparam & 0xFFFF;
            let code = ((wparam >> 16) & 0xFFFF) as u32;

            if code != BN_CLICKED {
                return DefWindowProcW(hwnd, msg, wparam, lparam);
            }

            match id {
                ID_BROWSE_GAME_DIR => {
                    let initial_dir = {
                        let e = app.env.borrow();
                        (!e.dep_dir.as_os_str().is_empty()).then(|| e.dep_dir.clone())
                    };
                    match pick_folder_dialog(
                        hwnd,
                        "Select folder containing the game files (game_scarlett_master.exe)",
                        initial_dir.as_deref(),
                    ) {
                        Ok(Some(chosen)) => {
                            let apply_res = app.env.borrow_mut().apply_game_folder(&chosen);
                            match apply_res {
                                Ok(()) => {
                                    let (gtxt, stxt, sstat, chosen_str) = {
                                        let e = app.env.borrow();
                                        (
                                            game_dir_display_text(&e),
                                            e.title_data_dir.display().to_string(),
                                            saves_status_text(&e),
                                            e.dep_dir.display().to_string(),
                                        )
                                    };
                                    app.cfg.borrow_mut().game_dir_override = chosen_str;
                                    SetWindowTextW(app.game_dir_edit, wide(&gtxt).as_ptr());
                                    SetWindowTextW(app.save_dir_edit, wide(&stxt).as_ptr());
                                    SetWindowTextW(app.saves_status_label, wide(&sstat).as_ptr());
                                }
                                Err(err) => {
                                    let t = wide("Cannot Use Selected Folder");
                                    let m = wide(&format!("{err:#}"));
                                    MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONWARNING);
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            let t = wide("Folder Picker Blocked");
                            let m = wide(&format!(
                                "{err}\n\nInside the DODGED sandbox, use \"Choose local folder\" on this game's page in DODGED."
                            ));
                            MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONWARNING);
                        }
                    }
                    0
                }
                ID_BROWSE_SAVE_DIR => {
                    let initial_dir = {
                        let e = app.env.borrow();
                        Some(e.title_data_dir.clone())
                    };
                    match pick_folder_dialog(
                        hwnd,
                        "Select custom folder where saves & settings will be stored",
                        initial_dir.as_deref(),
                    ) {
                        Ok(Some(chosen)) => {
                            let probe_res = {
                                let e = app.env.borrow();
                                resolve_and_probe_custom_data_dir(&chosen, &e)
                            };
                            match probe_res {
                                Ok(new_data_dir) => {
                                    let (stxt, sstat, is_custom, data_str) = {
                                        let mut e = app.env.borrow_mut();
                                        e.apply_custom_data_dir(new_data_dir);
                                        let _ = ensure_manage_saves_script(&e);
                                        (
                                            e.title_data_dir.display().to_string(),
                                            saves_status_text(&e),
                                            e.uses_custom_data_dir(),
                                            if e.uses_custom_data_dir() {
                                                e.data_dir.display().to_string()
                                            } else {
                                                String::new()
                                            },
                                        )
                                    };
                                    app.cfg.borrow_mut().saves_dir_override = data_str;
                                    SetWindowTextW(app.save_dir_edit, wide(&stxt).as_ptr());
                                    SetWindowTextW(app.saves_status_label, wide(&sstat).as_ptr());
                                    EnableWindow(app.btn_reset_save_dir, if is_custom { 1 } else { 0 });
                                }
                                Err(err) => {
                                    let t = wide("Cannot Use Selected Saves Folder");
                                    let m = wide(&format!("{err:#}"));
                                    MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONWARNING);
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            let env_snap = app.env.borrow().clone();
                            let script = ensure_manage_saves_script(&env_snap)
                                .unwrap_or_else(|| env_snap.save_dir.join("Manage-Saves.ps1"));
                            let t = wide("Save Transfer Helper Ready");
                            let m = wide(&format!(
                                "{err}\n\nTo transfer saves outside the DODGED sandbox, run:\n{}\n\nActive saves folder:\n{}",
                                script.display(),
                                env_snap.title_data_dir.join("saves").display()
                            ));
                            MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONINFORMATION);
                        }
                    }
                    0
                }
                ID_RESET_SAVE_DIR => {
                    let (stxt, sstat) = {
                        let mut e = app.env.borrow_mut();
                        e.reset_default_data_dir();
                        let _ = ensure_manage_saves_script(&e);
                        (
                            e.title_data_dir.display().to_string(),
                            saves_status_text(&e),
                        )
                    };
                    app.cfg.borrow_mut().saves_dir_override.clear();
                    SetWindowTextW(app.save_dir_edit, wide(&stxt).as_ptr());
                    SetWindowTextW(app.saves_status_label, wide(&sstat).as_ptr());
                    EnableWindow(app.btn_reset_save_dir, 0);
                    0
                }
                ID_IMPORT_SAVES => {
                    let env_snap = app.env.borrow().clone();
                    match pick_folder_dialog(
                        hwnd,
                        "Select saves folder from another build (data, 7952987A, saves, or backup)",
                        None,
                    ) {
                        Ok(Some(chosen)) => match import_saves(&chosen, &env_snap) {
                            Ok(rep) => {
                                let sstat = saves_status_text(&env_snap);
                                SetWindowTextW(app.saves_status_label, wide(&sstat).as_ptr());
                                let backup_note = rep
                                    .backup_dir
                                    .as_ref()
                                    .map(|b| format!("\n\nPrevious saves were backed up to:\n{}", b.display()))
                                    .unwrap_or_default();
                                let xml_note = if rep.copied_settings_xml {
                                    " (+ in-game settings.xml)"
                                } else {
                                    ""
                                };
                                let t = wide("Saves Imported");
                                let m = wide(&format!(
                                    "Imported {} file(s) ({}){xml_note} into:\n{}{backup_note}",
                                    rep.files_copied,
                                    format_size(rep.bytes_copied),
                                    env_snap.title_data_dir.join("saves").display()
                                ));
                                MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONINFORMATION);
                            }
                            Err(err) => {
                                let t = wide("Save Import");
                                let m = wide(&format!("{err:#}"));
                                MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONWARNING);
                            }
                        },
                        Ok(None) => {}
                        Err(err) => {
                            let script = ensure_manage_saves_script(&env_snap)
                                .unwrap_or_else(|| env_snap.save_dir.join("Manage-Saves.ps1"));
                            let t = wide("Save Transfer Helper Ready");
                            let m = wide(&format!(
                                "{err}\n\nWindows AppContainer restricted the folder picker.\nRun this ready-made helper script in PowerShell (outside the sandbox):\n{}\n\nOr copy your saves directly into:\n{}",
                                script.display(),
                                env_snap.title_data_dir.join("saves").display()
                            ));
                            MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONINFORMATION);
                        }
                    }
                    0
                }
                ID_EXPORT_SAVES => {
                    let env_snap = app.env.borrow().clone();
                    match pick_folder_dialog(
                        hwnd,
                        "Select destination folder to export a portable backup of your saves",
                        None,
                    ) {
                        Ok(Some(chosen)) => match export_saves(&chosen, &env_snap) {
                            Ok(rep) => {
                                let t = wide("Saves Exported");
                                let m = wide(&format!(
                                    "Exported {} file(s) ({}) to:\n{}\n\nYou can import this folder on any PC or build using \"Import Saves...\".",
                                    rep.files_copied,
                                    format_size(rep.bytes_copied),
                                    rep.dest_dir.display()
                                ));
                                MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONINFORMATION);
                            }
                            Err(err) => {
                                let t = wide("Save Export");
                                let m = wide(&format!("{err:#}"));
                                MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONWARNING);
                            }
                        },
                        Ok(None) => {}
                        Err(err) => {
                            let script = ensure_manage_saves_script(&env_snap)
                                .unwrap_or_else(|| env_snap.save_dir.join("Manage-Saves.ps1"));
                            let t = wide("Save Transfer Helper Ready");
                            let m = wide(&format!(
                                "{err}\n\nWindows AppContainer restricted the folder picker.\nRun this ready-made helper script in PowerShell (outside the sandbox):\n{}\n\nActive saves folder:\n{}",
                                script.display(),
                                env_snap.title_data_dir.join("saves").display()
                            ));
                            MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONINFORMATION);
                        }
                    }
                    0
                }
                ID_PLAY => {
                    if !app.env.borrow().has_valid_game() {
                        let t = wide("Select Game Files Folder");
                        let m = wide(
                            "No game files folder is selected yet (game_scarlett_master.exe was not found).\n\n\
                             Click \"Browse...\" to choose your local folder containing the game files.",
                        );
                        MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONWARNING);
                        return 0;
                    }
                    let clipboard_allowed = app.env.borrow().clipboard_allowed;
                    if app.nv_report.status == ShaderHeapStatus::NeedsAdmin {
                        let copied = clipboard_allowed
                            && copy_text_to_clipboard(hwnd, &app.nv_report.command);
                        let clip_note = if copied {
                            "(The command has been copied to your clipboard.)"
                        } else {
                            "(You can copy it from the launcher window or run Fix-NVIDIA-ShaderHeap.ps1 from your save folder.)"
                        };
                        let t = wide("NVIDIA Shader Heap Warning");
                        let m = wide(&format!(
                            "Your NVIDIA Shader Heap setting is not configured yet.\n\
                             Launching without it may cause Device Lost (0x887A0005) crashes on NVIDIA GPUs.\n\n\
                             Run this command ONCE in PowerShell as Administrator:\n\n\
                             {}\n\n\
                             {clip_note}\n\n\
                             Launch the game anyway?",
                            app.nv_report.command
                        ));
                        if MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_YESNO | MB_ICONWARNING)
                            != IDYES
                        {
                            return 0;
                        }
                    }
                    collect_state(app);
                    app.outcome.set(DialogOutcome::Play);
                    DestroyWindow(hwnd);
                    0
                }
                ID_EXIT => {
                    app.outcome.set(DialogOutcome::Exit);
                    DestroyWindow(hwnd);
                    0
                }
                ID_COPY_NV_CMD => {
                    if !app.nv_cmd_edit.is_null() {
                        SetFocus(app.nv_cmd_edit);
                        SendMessageW(app.nv_cmd_edit, EM_SETSEL, 0, -1);
                    }
                    let (clipboard_allowed, save_dir) = {
                        let e = app.env.borrow();
                        (e.clipboard_allowed, e.save_dir.clone())
                    };
                    if clipboard_allowed {
                        if copy_text_to_clipboard(hwnd, &app.nv_report.command) {
                            let t = wide("Command Copied");
                            let m = wide(
                                "The command has been copied to your clipboard.\nOpen PowerShell as Administrator, paste, and run it once.",
                            );
                            MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONINFORMATION);
                        }
                    } else {
                        let ps1_hint = app
                            .nv_report
                            .ps1_path
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| {
                                save_dir
                                    .join("Fix-NVIDIA-ShaderHeap.ps1")
                                    .display()
                                    .to_string()
                            });
                        let t = wide("Fix Script Ready in Save Folder");
                        let m = wide(&format!(
                            "Clipboard access is disabled inside the DODGED sandbox for security.\n\n\
                             A ready-to-run script has been saved here:\n{ps1_hint}\n\n\
                             Run it once from PowerShell as Administrator, or copy the command from nvidia-fix-command.txt next to it."
                        ));
                        MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONINFORMATION);
                    }
                    0
                }
                ID_CLEAR_CACHE => {
                    if app.clearing_cache.get() {
                        return 0;
                    }
                    let t = wide("Clear Game Cache?");
                    let m = wide(
                        "This deletes compiled shader, pipeline, and DirectStorage caches.\n\
                         Your saves and settings are NOT touched.\n\
                         The next launch will recompile shaders (10-30 min). Continue?",
                    );
                    if MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_YESNO | MB_ICONQUESTION) == IDYES
                    {
                        app.clearing_cache.set(true);
                        EnableWindow(app.btn_clear_cache, 0);
                        let busy = wide("Clearing cache...");
                        SetWindowTextW(app.cache_label, busy.as_ptr());

                        let env_clone = app.env.borrow().clone();
                        let hwnd_raw = hwnd as usize;
                        thread::spawn(move || {
                            let err = clear_shader_caches(&env_clone).err().map(|e| format!("{e:#}"));
                            let status = cache_summary_stats(&env_clone);
                            let payload = Box::into_raw(Box::new((err, status)));
                            if PostMessageW(hwnd_raw as HWND, WM_APP_CACHE_DONE, 0, payload as LPARAM) == 0 {
                                drop(Box::from_raw(payload));
                            }
                        });
                    }
                    0
                }
                _ => DefWindowProcW(hwnd, msg, wparam, lparam),
            }
        }
        WM_APP_CACHE_DONE => {
            let payload = Box::from_raw(lparam as *mut (Option<String>, (usize, u64, u64)));
            if !ptr.is_null() {
                let app = &*ptr;
                app.clearing_cache.set(false);
                EnableWindow(app.btn_clear_cache, 1);
                let updated = wide(&cache_status_text(&app.env.borrow()));
                SetWindowTextW(app.cache_label, updated.as_ptr());
                if let Some(err) = payload.0 {
                    let t = wide("Incomplete Cache Cleanup");
                    let m = wide(&err);
                    MessageBoxW(hwnd, m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONERROR);
                }
            }
            0
        }
        DM_GETDEFID => (DC_HASDEFID << 16) | (ID_PLAY as LRESULT),
        WM_CLOSE => {
            DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        WM_NCDESTROY if !ptr.is_null() => {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            let boxed = Box::from_raw(ptr as *mut UiApp);
            DeleteObject(boxed.font_regular as *mut c_void);
            DeleteObject(boxed.font_bold as *mut c_void);
            DeleteObject(boxed.font_mono as *mut c_void);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}
