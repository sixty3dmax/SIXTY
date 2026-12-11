//! Panels drawn over the game frame: the settings & controls menu
//! (`F10`, in the middle), the performance HUD (`F9`, top-left corner), and
//! the shader/pipeline preparation banner (top-center).
//!
//! Clean minimalist dark UI with anti-aliased TrueType typography and flat,
//! distraction-free controls.
//!
//! Each panel is rasterized on the CPU only when its content changes, staged
//! into an upload buffer, and blitted on `present` via `CopyTextureRegion`
//! (zero extra GPU shaders/PSOs, zero overhead when hidden).

mod font;
pub mod perf;

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use font::Face;

/// Semantic text / widget colour token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Heading,
    Text,
    Dim,
    /// Active accent value (aqua).
    Value,
    /// Fixed by environment variable (amber).
    Fixed,
    /// Takes effect immediately (mint good).
    Now,
    /// Takes effect on next start / warning (amber).
    Later,
    /// Secondary DODGED brand spark (pink-magenta `--hot`).
    Hot,
    /// Custom RGB colour (e.g. VRAM pool legend).
    Rgb([u8; 3]),
}

/// Visual layout and chrome of a panel row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Band {
    Plain,
    /// Legacy title bar (auto-styled with DODGED diamond mark + segmented tabs).
    Title,
    /// Focused / highlighted option row.
    Selected,
    /// Thin horizontal sapphire divider.
    Rule,
    /// Section sub-header inside a scrollable list (e.g. `MOUSE & CAMERA`).
    Section,
    /// Subtle sunken info/description row (lower inspector card in F10 menu).
    Info,
    /// Compact footer row with keycap navigation hints.
    Footer,
    /// Frame-time bar graph (oldest left, newest right).
    Bars(Vec<(u8, Tone)>),
    /// Large double-height headline row (FPS figure + frame time in F9 HUD).
    Head,
    /// Rounded progress / memory meter bar with gloss highlight.
    Meter { parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8 },
}

/// Text placed at a logical grid column of the panel.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub column: u16,
    pub text: String,
    pub tone: Tone,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub band: Band,
    pub spans: Vec<Span>,
}

/// A panel: rows of spans on a grid `columns` characters wide.
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub columns: u16,
    pub rows: Vec<Row>,
}

/// Screen anchor slot for each independent overlay panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Middle = 0,
    Corner = 1,
    Top = 2,
}

const PLACES: [Place; 3] = [Place::Middle, Place::Corner, Place::Top];

struct Slot {
    shown: AtomicBool,
    panel: Mutex<Option<(u64, Panel)>>,
}

static SLOTS: [Slot; 3] = [const { Slot { shown: AtomicBool::new(false), panel: Mutex::new(None) } }; 3];
static SHOWN: AtomicBool = AtomicBool::new(false);
static CHANGING: Mutex<()> = Mutex::new(());
static NUMBER: AtomicU64 = AtomicU64::new(0);

fn put(place: Place, panel: Panel) {
    let slot = &SLOTS[place as usize];
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    *slot.panel.lock().unwrap_or_else(|e| e.into_inner()) = Some((number, panel));
    mark_shown(place);
}

fn mark_shown(place: Place) {
    let slot = &SLOTS[place as usize];
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    slot.shown.store(true, Ordering::Release);
    SHOWN.store(true, Ordering::Release);
}

fn take_away(place: Place) {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    SLOTS[place as usize].shown.store(false, Ordering::Release);
    SHOWN.store(SLOTS.iter().any(|s| s.shown.load(Ordering::Acquire)), Ordering::Release);
}

pub fn show(panel: Panel) {
    put(Place::Middle, panel);
}

pub fn hide() {
    take_away(Place::Middle);
}

pub(crate) fn show_in_corner(panel: Panel) {
    put(Place::Corner, panel);
}

pub(crate) fn hide_corner() {
    take_away(Place::Corner);
}

pub(crate) fn show_at_top(panel: Panel) {
    put(Place::Top, panel);
}

pub(crate) fn hide_top() {
    take_away(Place::Top);
}

pub(crate) fn shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

/// Base logical grid metrics before output scaling.
const CELL_W: u32 = 12;
const ROW_H: u32 = 30;
const TITLE_H: u32 = 54;
const SECTION_H: u32 = 24;
const INFO_H: u32 = 22;
const FOOTER_H: u32 = 34;
const RULE_H: u32 = 10;
const MARGIN: u32 = 22;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Look {
    scale: f32,
    margin: u32,
    row: u32,
    border: bool,
    is_menu: bool,
    is_top: bool,
}

impl Look {
    fn menu(scale: f32) -> Look {
        Look {
            scale,
            margin: MARGIN,
            row: ROW_H,
            border: true,
            is_menu: true,
            is_top: false,
        }
    }

    fn corner(scale: f32) -> Look {
        Look {
            scale,
            margin: 14,
            row: 22,
            border: true,
            is_menu: false,
            is_top: false,
        }
    }

    fn top_banner(scale: f32) -> Look {
        Look {
            scale,
            margin: 16,
            row: 24,
            border: true,
            is_menu: false,
            is_top: true,
        }
    }

    fn px(&self, v: u32) -> u32 {
        (v as f32 * self.scale).round() as u32
    }

    fn pxf(&self, v: f32) -> f32 {
        v * self.scale
    }
}

/// Colour tokens for all in-game overlays (F10 menu, F9 HUD, top shader banner).
/// Defaults to a clean neutral dark graphite theme, overridable via
/// `OVERLAY_THEME` (or `LARP_OVERLAY_THEME`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OverlayPalette {
    bg: [u8; 3],
    bg_elevated: [u8; 3],
    surface: [u8; 3],
    surface_hover: [u8; 3],
    border: [u8; 3],
    border_strong: [u8; 3],
    fg: [u8; 3],
    fg_muted: [u8; 3],
    fg_subtle: [u8; 3],
    accent: [u8; 3],
    accent_deep: [u8; 3],
    hot: [u8; 3],
    ok: [u8; 3],
    warn: [u8; 3],
    danger: [u8; 3],
}

fn blend(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|i| (f32::from(a[i]) + (f32::from(b[i]) - f32::from(a[i])) * t).round().clamp(0.0, 255.0) as u8)
}

fn parse_hex_rgb(value: &str) -> Option<[u8; 3]> {
    let hex = value.trim().strip_prefix('#').unwrap_or(value.trim());
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some([r, g, b])
}

impl OverlayPalette {
    /// Clean neutral dark graphite theme (default).
    const DEFAULT: Self = Self {
        bg: [0x12, 0x14, 0x18],
        bg_elevated: [0x16, 0x19, 0x1f],
        surface: [0x1c, 0x20, 0x28],
        surface_hover: [0x24, 0x29, 0x33],
        border: [0x26, 0x2b, 0x34],
        border_strong: [0x38, 0x3f, 0x4d],
        fg: [0xec, 0xee, 0xf2],
        fg_muted: [0x96, 0x9e, 0xab],
        fg_subtle: [0x6b, 0x73, 0x80],
        accent: [0x82, 0xa8, 0xd9],
        accent_deep: [0x4c, 0x6f, 0x9e],
        hot: [0xc9, 0xa5, 0x6b],
        ok: [0x7b, 0xb8, 0x96],
        warn: [0xc9, 0xa5, 0x6b],
        danger: [0xc9, 0x7a, 0x7e],
    };

    const EMBER: Self = Self {
        bg: [0x0c, 0x0b, 0x0a],
        bg_elevated: [0x14, 0x12, 0x10],
        surface: [0x1c, 0x19, 0x17],
        surface_hover: [0x26, 0x22, 0x1f],
        border: [0x2a, 0x25, 0x22],
        border_strong: [0x43, 0x3b, 0x35],
        fg: [0xf5, 0xf2, 0xee],
        fg_muted: [0xa8, 0x9f, 0x96],
        fg_subtle: [0x73, 0x6a, 0x62],
        accent: [0xf9, 0x73, 0x16],
        accent_deep: [0x9a, 0x34, 0x12],
        hot: [0xfb, 0x92, 0x3c],
        ok: [0x4a, 0xde, 0x80],
        warn: [0xfb, 0xbf, 0x24],
        danger: [0xf8, 0x71, 0x71],
    };

    const OBSIDIAN: Self = Self {
        bg: [0x0c, 0x0c, 0x0c],
        bg_elevated: [0x12, 0x12, 0x12],
        surface: [0x18, 0x18, 0x18],
        surface_hover: [0x22, 0x22, 0x22],
        border: [0x26, 0x26, 0x26],
        border_strong: [0x3e, 0x3e, 0x3e],
        fg: [0xf2, 0xf2, 0xf2],
        fg_muted: [0xa3, 0xa3, 0xa3],
        fg_subtle: [0x6e, 0x6e, 0x6e],
        accent: [0xf5, 0xf5, 0xf5],
        accent_deep: [0x6b, 0x6b, 0x6b],
        hot: [0xd4, 0xd4, 0xd4],
        ok: [0x7f, 0xa6, 0x8a],
        warn: [0xbf, 0xa0, 0x6c],
        danger: [0xbf, 0x75, 0x75],
    };

    const PAPER: Self = Self {
        bg: [0xf7, 0xf6, 0xf3],
        bg_elevated: [0xfd, 0xfd, 0xfc],
        surface: [0xef, 0xed, 0xe8],
        surface_hover: [0xe5, 0xe2, 0xdb],
        border: [0xde, 0xdb, 0xd4],
        border_strong: [0xb5, 0xb0, 0xa6],
        fg: [0x14, 0x14, 0x13],
        fg_muted: [0x52, 0x50, 0x4c],
        fg_subtle: [0x82, 0x7f, 0x78],
        accent: [0x14, 0x14, 0x13],
        accent_deep: [0x3b, 0x3a, 0x38],
        hot: [0x8f, 0x6c, 0x2e],
        ok: [0x3f, 0x6b, 0x4b],
        warn: [0x8f, 0x6c, 0x2e],
        danger: [0x94, 0x3d, 0x3d],
    };

    const ZINC: Self = Self {
        bg: [0x18, 0x18, 0x1b],
        bg_elevated: [0x1f, 0x1f, 0x23],
        surface: [0x27, 0x27, 0x2c],
        surface_hover: [0x31, 0x31, 0x38],
        border: [0x32, 0x32, 0x3a],
        border_strong: [0x4d, 0x4d, 0x59],
        fg: [0xf4, 0xf4, 0xf6],
        fg_muted: [0xa1, 0xa1, 0xaa],
        fg_subtle: [0x71, 0x71, 0x7a],
        accent: [0xf4, 0xf4, 0xf6],
        accent_deep: [0x71, 0x71, 0x7a],
        hot: [0xc2, 0xa4, 0x6e],
        ok: [0x7e, 0xa6, 0x8d],
        warn: [0xc2, 0xa4, 0x6e],
        danger: [0xc2, 0x78, 0x7c],
    };

    const CHALK: Self = Self {
        bg: [0xe6, 0xe6, 0xe4],
        bg_elevated: [0xf0, 0xf0, 0xee],
        surface: [0xdc, 0xdc, 0xd9],
        surface_hover: [0xd0, 0xd0, 0xcc],
        border: [0xc4, 0xc4, 0xc0],
        border_strong: [0x92, 0x92, 0x8d],
        fg: [0x17, 0x17, 0x17],
        fg_muted: [0x4a, 0x4a, 0x48],
        fg_subtle: [0x72, 0x72, 0x6f],
        accent: [0x1a, 0x1a, 0x1a],
        accent_deep: [0x48, 0x48, 0x46],
        hot: [0x87, 0x64, 0x28],
        ok: [0x38, 0x61, 0x44],
        warn: [0x87, 0x64, 0x28],
        danger: [0x8c, 0x38, 0x38],
    };

    const INK: Self = Self {
        bg: [0x00, 0x00, 0x00],
        bg_elevated: [0x08, 0x08, 0x08],
        surface: [0x11, 0x11, 0x11],
        surface_hover: [0x1d, 0x1d, 0x1d],
        border: [0x2c, 0x2c, 0x2c],
        border_strong: [0x68, 0x68, 0x68],
        fg: [0xff, 0xff, 0xff],
        fg_muted: [0xc2, 0xc2, 0xc2],
        fg_subtle: [0x80, 0x80, 0x80],
        accent: [0xff, 0xff, 0xff],
        accent_deep: [0x90, 0x90, 0x90],
        hot: [0xff, 0xff, 0xff],
        ok: [0xff, 0xff, 0xff],
        warn: [0xb8, 0xb8, 0xb8],
        danger: [0xff, 0xff, 0xff],
    };

    fn from_preset(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "default" | "slate" | "graphite" => Some(Self::DEFAULT),
            "ember" => Some(Self::EMBER),
            "obsidian" => Some(Self::OBSIDIAN),
            "paper" => Some(Self::PAPER),
            "zinc" => Some(Self::ZINC),
            "chalk" => Some(Self::CHALK),
            "ink" => Some(Self::INK),
            _ => None,
        }
    }

    fn parse(spec: &str) -> Self {
        let mut p = Self::DEFAULT;
        for part in spec.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            if let Some((key, val)) = part.split_once('=') {
                if key.eq_ignore_ascii_case("preset") {
                    if let Some(preset) = Self::from_preset(val) {
                        p = preset;
                    }
                    continue;
                }
                let Some(rgb) = parse_hex_rgb(val) else { continue };
                match key.trim().to_ascii_lowercase().as_str() {
                    "bg" => p.bg = rgb,
                    "bg-elevated" => p.bg_elevated = rgb,
                    "surface" => p.surface = rgb,
                    "surface-hover" => p.surface_hover = rgb,
                    "border" => p.border = rgb,
                    "border-strong" => p.border_strong = rgb,
                    "fg" => p.fg = rgb,
                    "fg-muted" => p.fg_muted = rgb,
                    "fg-subtle" => p.fg_subtle = rgb,
                    "accent" => p.accent = rgb,
                    "accent-deep" => p.accent_deep = rgb,
                    "hot" => p.hot = rgb,
                    "ok" => p.ok = rgb,
                    "warn" => p.warn = rgb,
                    "danger" => p.danger = rgb,
                    _ => {}
                }
            } else if let Some(preset) = Self::from_preset(part) {
                p = preset;
            }
        }
        p
    }

    fn text(&self) -> [u8; 3] {
        blend(self.fg, self.fg_muted, 0.14)
    }
}

fn palette() -> &'static OverlayPalette {
    static PALETTE: OnceLock<OverlayPalette> = OnceLock::new();
    PALETTE.get_or_init(|| {
        std::env::var("OVERLAY_THEME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| std::env::var("LARP_OVERLAY_THEME").ok().filter(|s| !s.trim().is_empty()))
            .map(|s| OverlayPalette::parse(&s))
            .unwrap_or(OverlayPalette::DEFAULT)
    })
}

pub(crate) fn accent_rgb() -> [u8; 3] {
    palette().accent
}

pub(crate) fn ok_rgb() -> [u8; 3] {
    palette().ok
}

pub(crate) fn free_rgb() -> [u8; 3] {
    palette().border_strong
}

pub(crate) fn other_rgb() -> [u8; 3] {
    palette().fg_subtle
}

pub(crate) fn unnamed_rgb() -> [u8; 3] {
    palette().surface_hover
}

fn tone(t: Tone) -> [u8; 3] {
    let p = palette();
    match t {
        Tone::Heading => p.fg,
        Tone::Text => p.text(),
        Tone::Dim => p.fg_muted,
        Tone::Value => p.accent,
        Tone::Fixed => p.warn,
        Tone::Now => p.ok,
        Tone::Later => p.warn,
        Tone::Hot => p.hot,
        Tone::Rgb(colour) => colour,
    }
}

fn row_height(band: &Band, look: &Look) -> u32 {
    match band {
        Band::Title => TITLE_H,
        Band::Section => SECTION_H,
        Band::Info => INFO_H,
        Band::Footer => FOOTER_H,
        Band::Rule => RULE_H,
        Band::Bars(_) | Band::Head => 2 * look.row,
        Band::Meter { thick, .. } => u32::from(*thick) + 8,
        Band::Plain | Band::Selected => look.row,
    }
}

fn top(panel: &Panel, look: &Look) -> u32 {
    if panel.rows.first().is_some_and(|r| r.band == Band::Title) {
        2
    } else {
        look.margin
    }
}

fn size(panel: &Panel, look: &Look) -> (u32, u32) {
    let width = 2 * look.margin + u32::from(panel.columns) * CELL_W;
    let bottom_pad = if panel.rows.last().is_some_and(|r| r.band == Band::Footer) {
        10
    } else {
        look.margin
    };
    let height = top(panel, look) + bottom_pad + panel.rows.iter().map(|r| row_height(&r.band, look)).sum::<u32>();
    (width, height)
}

/// Computes a smooth display scale for the center F10 menu so it looks crisp
/// and well-proportioned across 1080p, 1440p, and 4K.
fn menu_scale(panel: &Panel, width: u32, height: u32) -> f32 {
    let (w, h) = size(panel, &Look::menu(1.0));
    let target = (height as f32 / 1080.0).clamp(0.85, 2.25);
    let max_w = (width as f32 * 0.88) / w as f32;
    let max_h = (height as f32 * 0.90) / h as f32;
    let s = target.min(max_w).min(max_h);
    if s < 0.65 {
        return 0.0;
    }
    (s * 8.0).floor() / 8.0
}

/// A panel drawn: `width` x `height` pixels, RGB, rows top to bottom.
pub(crate) struct Picture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<[u8; 3]>,
}

// ============================================================================
// Anti-aliased 2D DODGED Sapphire Glass & Aqua Gel drawing primitives
// ============================================================================

struct Canvas {
    w: u32,
    h: u32,
    px: Vec<[u8; 3]>,
}

impl Canvas {
    fn new(w: u32, h: u32, fill: [u8; 3]) -> Self {
        Self {
            w,
            h,
            px: vec![fill; (w * h) as usize],
        }
    }

    #[inline]
    fn blend_px(&mut self, x: i32, y: i32, c: [u8; 3], a: f32) {
        if a <= 0.0 || x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let idx = (y as u32 * self.w + x as u32) as usize;
        if a >= 0.999 {
            self.px[idx] = c;
        } else {
            self.px[idx] = blend(self.px[idx], c, a);
        }
    }

    /// Signed distance to an axis-aligned rounded box `[x0, x1] x [y0, y1]`.
    #[inline]
    fn rrect_sdf(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32, r: f32) -> f32 {
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let hx = (0.5 * (x1 - x0) - r).max(0.0);
        let hy = (0.5 * (y1 - y0) - r).max(0.0);
        let dx = (px - cx).abs() - hx;
        let dy = (py - cy).abs() - hy;
        let out = dx.max(0.0).hypot(dy.max(0.0));
        let inn = dx.max(dy).min(0.0);
        out + inn - r
    }

    /// Renders a clean, flat dark backdrop with a quiet 1px outer border.
    fn fill_backdrop(&mut self, p: &OverlayPalette, scale: f32) {
        self.px.fill(p.bg);
        let b = scale.round().max(1.0) as i32;
        self.fill_rect_solid(0, 0, self.w as i32, b, p.border, 1.0);
        self.fill_rect_solid(0, self.h as i32 - b, self.w as i32, self.h as i32, p.border, 1.0);
        self.fill_rect_solid(0, 0, b, self.h as i32, p.border, 1.0);
        self.fill_rect_solid(self.w as i32 - b, 0, self.w as i32, self.h as i32, p.border, 1.0);
    }

    fn fill_rect_solid(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3], a: f32) {
        let x0 = x0.max(0);
        let y0 = y0.max(0);
        let x1 = x1.min(self.w as i32);
        let y1 = y1.min(self.h as i32);
        for y in y0..y1 {
            for x in x0..x1 {
                self.blend_px(x, y, c, a);
            }
        }
    }

    fn fill_rrect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, r: f32, c: [u8; 3], alpha: f32) {
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let r = r.min(0.5 * (x1 - x0)).min(0.5 * (y1 - y0)).max(0.0);
        let ix0 = (x0.floor() as i32 - 1).max(0);
        let iy0 = (y0.floor() as i32 - 1).max(0);
        let ix1 = (x1.ceil() as i32 + 1).min(self.w as i32);
        let iy1 = (y1.ceil() as i32 + 1).min(self.h as i32);
        for y in iy0..iy1 {
            let py = y as f32 + 0.5;
            for x in ix0..ix1 {
                let px = x as f32 + 0.5;
                let d = Self::rrect_sdf(px, py, x0, y0, x1, y1, r);
                let cov = (0.5 - d).clamp(0.0, 1.0) * alpha;
                if cov > 0.0 {
                    self.blend_px(x, y, c, cov);
                }
            }
        }
    }

    fn stroke_rrect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, r: f32, thick: f32, c: [u8; 3], alpha: f32) {
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let r = r.min(0.5 * (x1 - x0)).min(0.5 * (y1 - y0)).max(0.0);
        let ix0 = (x0.floor() as i32 - 2).max(0);
        let iy0 = (y0.floor() as i32 - 2).max(0);
        let ix1 = (x1.ceil() as i32 + 2).min(self.w as i32);
        let iy1 = (y1.ceil() as i32 + 2).min(self.h as i32);
        let half_t = 0.5 * thick.max(1.0);
        for y in iy0..iy1 {
            let py = y as f32 + 0.5;
            for x in ix0..ix1 {
                let px = x as f32 + 0.5;
                let d = Self::rrect_sdf(px, py, x0, y0, x1, y1, r);
                let ring = (d + half_t).abs() - half_t;
                let cov = (0.5 - ring).clamp(0.0, 1.0) * alpha;
                if cov > 0.0 {
                    self.blend_px(x, y, c, cov);
                }
            }
        }
    }

    /// Draws text vertically centered inside `[y0, y1]` using GDI TrueType.
    #[allow(clippy::too_many_arguments)]
    fn draw_text_centered(
        &mut self,
        x: i32,
        y0: u32,
        y1: u32,
        face: Face,
        px_h: u16,
        text: &str,
        rgb: [u8; 3],
        clip_x1: i32,
    ) -> i32 {
        let m = font::font_metrics(face, px_h);
        let mid = 0.5 * (y0 as f32 + y1 as f32);
        let baseline = (mid + 0.5 * (m.ascent - m.descent) as f32).round() as i32;
        font::draw_text(&mut self.px, self.w, self.h, x, baseline, face, px_h, text, rgb, clip_x1, None)
    }

    /// Minimal flat toggle switch (`On` / `Off`).
    fn draw_toggle(&mut self, x0: f32, y0: u32, y1: u32, on: bool, scale: f32, p: &OverlayPalette) {
        let sw_w = 28.0 * scale;
        let sw_h = 15.0 * scale;
        let sy0 = 0.5 * (y0 as f32 + y1 as f32) - 0.5 * sw_h;
        let sy1 = sy0 + sw_h;
        let r = 0.5 * sw_h;
        if on {
            self.fill_rrect(x0, sy0, x0 + sw_w, sy1, r, p.accent_deep, 1.0);
        } else {
            self.fill_rrect(x0, sy0, x0 + sw_w, sy1, r, p.surface, 1.0);
            self.stroke_rrect(x0, sy0, x0 + sw_w, sy1, r, (1.0 * scale).max(1.0), p.border_strong, 0.75);
        }
        let pad = 2.5 * scale;
        let knob_d = (sw_h - 2.0 * pad).max(4.0);
        let kx0 = if on { x0 + sw_w - pad - knob_d } else { x0 + pad };
        let ky0 = sy0 + pad;
        let knob_col = if on { p.fg } else { p.fg_muted };
        self.fill_rrect(kx0, ky0, kx0 + knob_d, ky0 + knob_d, 0.5 * knob_d, knob_col, 1.0);

        let label = if on { "On" } else { "Off" };
        let lcol = if on { p.fg } else { p.fg_subtle };
        let px_h = (13.0 * scale).round().clamp(10.0, 48.0) as u16;
        self.draw_text_centered(
            (x0 + sw_w + 8.0 * scale).round() as i32,
            y0,
            y1,
            Face::Ui,
            px_h,
            label,
            lcol,
            self.w as i32,
        );
    }

    /// Minimal flat key badge (used only for keybindings in Controls).
    fn draw_keycap(
        &mut self,
        x0: f32,
        y0: u32,
        y1: u32,
        text: &str,
        scale: f32,
        p: &OverlayPalette,
        selected: bool,
        clip_x1: i32,
    ) {
        let px_h = (12.5 * scale).round().clamp(10.0, 48.0) as u16;
        let tw = font::measure_text(Face::Mono, px_h, text) as f32;
        let pad_x = 8.0 * scale;
        let cap_w = (tw + 2.0 * pad_x).max(24.0 * scale).min((clip_x1 as f32 - x0).max(0.0));
        let cap_h = (20.0 * scale).min((y1.saturating_sub(y0)) as f32 - 3.0 * scale);
        let cy0 = 0.5 * (y0 as f32 + y1 as f32) - 0.5 * cap_h;
        let cy1 = cy0 + cap_h;
        let r = 4.0 * scale;

        let bg = if selected { p.surface_hover } else { p.surface };
        let edge = if selected { p.border_strong } else { p.border };
        self.fill_rrect(x0, cy0, x0 + cap_w, cy1, r, bg, 1.0);
        self.stroke_rrect(x0, cy0, x0 + cap_w, cy1, r, (1.0 * scale).max(1.0), edge, 0.9);
        let tx = (x0 + 0.5 * (cap_w - tw)).round() as i32;
        let tcol = if selected { p.fg } else { p.text() };
        self.draw_text_centered(tx, cy0.round() as u32, cy1.round() as u32, Face::Mono, px_h, text, tcol, clip_x1);
    }
}

/// Parses `"12/45"` counter strings to drive the scrollbar indicator.
fn parse_counter(text: &str) -> Option<(usize, usize)> {
    let (a, b) = text.trim().split_once('/')?;
    let cur = a.trim().parse::<usize>().ok()?;
    let tot = b.trim().parse::<usize>().ok()?;
    (cur >= 1 && tot >= cur).then_some((cur, tot))
}

/// Renders `panel` into a clean, minimalist flat RGB `Picture`.
fn raster(panel: &Panel, look: Look) -> Picture {
    let p = palette();
    let (w, h) = size(panel, &look);
    let px = |v: u32| look.px(v);
    let (width, height) = (px(w).max(1), px(h).max(1));
    let mut c = Canvas::new(width, height, p.bg);
    c.fill_backdrop(p, look.scale);

    // Pre-scan menu scrollbar bounds.
    let mut scroll_counter: Option<(usize, usize)> = None;
    let mut list_range: Option<(u32, u32)> = None;
    if look.is_menu {
        let mut sy = top(panel, &look);
        let mut rule_idx = 0u32;
        for r in &panel.rows {
            let rh = row_height(&r.band, &look);
            if r.band == Band::Plain && rule_idx == 0 {
                for sp in &r.spans {
                    if let Some(cnt) = parse_counter(&sp.text) {
                        scroll_counter = Some(cnt);
                    }
                }
            }
            if r.band == Band::Rule {
                rule_idx += 1;
            } else if rule_idx == 1 {
                let y0 = px(sy);
                let y1 = px(sy + rh);
                list_range = Some(match list_range {
                    Some((a, _)) => (a, y1),
                    None => (y0, y1),
                });
            }
            sy += rh;
        }
    }

    let font_ui = (if look.is_menu { 14.5 } else { 13.5 } * look.scale).round().clamp(10.0, 56.0) as u16;
    let font_sm = (if look.is_menu { 12.5 } else { 12.0 } * look.scale).round().clamp(9.0, 48.0) as u16;
    let font_title = (17.0 * look.scale).round().clamp(12.0, 64.0) as u16;
    let font_head = (26.0 * look.scale).round().clamp(16.0, 88.0) as u16;
    let margin_px = px(look.margin) as i32;
    let right_edge = (width as i32 - margin_px).max(margin_px + 1);
    let scrollbar_reserve = if look.is_menu && scroll_counter.is_some() {
        look.pxf(12.0)
    } else {
        0.0
    };
    let content_right = (width as f32 - margin_px as f32 - scrollbar_reserve).round() as i32;

    let mut y = top(panel, &look);

    for row in &panel.rows {
        let rh = row_height(&row.band, &look);
        let (y0, y1) = (px(y), px(y + rh));

        match &row.band {
            Band::Title => {
                // Clean flat header bar with subtle bottom hairline
                let b = look.pxf(1.0).max(1.0) as i32;
                c.fill_rect_solid(b, y0 as i32, width as i32 - b, y1 as i32, p.bg_elevated, 1.0);
                c.fill_rect_solid(b, y1 as i32 - b, width as i32 - b, y1 as i32, p.border, 1.0);

                let title = row
                    .spans
                    .first()
                    .map(|s| s.text.as_str())
                    .unwrap_or("Settings");
                let after_title = c.draw_text_centered(
                    margin_px,
                    y0,
                    y1,
                    Face::UiBold,
                    font_title,
                    title,
                    p.fg,
                    content_right,
                );

                if row.spans.len() > 1 {
                    let tabs: Vec<(&str, bool)> = row.spans[1..]
                        .iter()
                        .map(|sp| {
                            let raw = sp.text.trim();
                            if let Some(inner) = raw.strip_prefix('[').and_then(|t| t.strip_suffix(']')) {
                                (inner.trim(), true)
                            } else {
                                (raw, sp.tone == Tone::Value)
                            }
                        })
                        .collect();
                    let tab_font = (13.0 * look.scale).round().clamp(10.0, 48.0) as u16;
                    let pad_x = look.pxf(12.0);
                    let gap = look.pxf(4.0);
                    let tab_widths: Vec<f32> = tabs
                        .iter()
                        .map(|(name, _)| font::measure_text(Face::UiBold, tab_font, name) as f32 + 2.0 * pad_x)
                        .collect();
                    let total_w = tab_widths.iter().sum::<f32>() + gap * (tabs.len().saturating_sub(1)) as f32;
                    let pill_h = look.pxf(26.0).min((y1 - y0) as f32 - look.pxf(14.0));
                    let tx0 = (right_edge as f32 - total_w).max(after_title as f32 + look.pxf(12.0));
                    let ty0 = 0.5 * (y0 as f32 + y1 as f32) - 0.5 * pill_h;
                    let ty1 = ty0 + pill_h;
                    let tr = look.pxf(5.0);

                    let mut cx = tx0;
                    for ((name, active), tw) in tabs.into_iter().zip(tab_widths.into_iter()) {
                        if active {
                            c.fill_rrect(cx, ty0, cx + tw, ty1, tr, p.surface_hover, 1.0);
                        }
                        let face = if active { Face::UiBold } else { Face::Ui };
                        let m_w = font::measure_text(face, tab_font, name) as f32;
                        let lx = (cx + 0.5 * (tw - m_w)).round() as i32;
                        let col = if active { p.fg } else { p.fg_muted };
                        c.draw_text_centered(
                            lx,
                            ty0.round() as u32,
                            ty1.round() as u32,
                            face,
                            tab_font,
                            name,
                            col,
                            (cx + tw).round() as i32,
                        );
                        cx += tw + gap;
                    }
                }
            }

            Band::Section => {
                if let Some(sp) = row.spans.first() {
                    let sec_font = (11.0 * look.scale).round().clamp(9.0, 40.0) as u16;
                    c.draw_text_centered(
                        margin_px,
                        y0,
                        y1,
                        Face::UiBold,
                        sec_font,
                        &sp.text,
                        p.fg_subtle,
                        content_right,
                    );
                }
            }

            Band::Rule => {
                let line_y = (y0 + y1) / 2;
                let line_h = look.pxf(1.0).max(1.0) as u32;
                c.fill_rect_solid(margin_px, line_y as i32, right_edge, (line_y + line_h) as i32, p.border, 0.85);
            }

            Band::Bars(bars) => {
                let left = look.pxf(look.margin as f32);
                let right = width as f32 - left;
                let base = y1 as f32 - look.pxf(2.0);
                let track_h = (y1.saturating_sub(y0)) as f32 - look.pxf(4.0);
                c.fill_rrect(left, y0 as f32 + look.pxf(1.0), right, base, look.pxf(4.0), p.bg_elevated, 1.0);
                c.fill_rect_solid(
                    left as i32,
                    base as i32,
                    right as i32,
                    (base + look.pxf(1.0).max(1.0)) as i32,
                    p.border,
                    0.9,
                );
                let slot_w = look.pxf(3.0).max(2.0);
                let bar_w = (slot_w * 0.65).max(1.5);
                let avail_w = (right - left - look.pxf(4.0)).max(0.0);
                let shown = bars.len().min((avail_w / slot_w) as usize);
                let mut bx = right - look.pxf(2.0) - shown as f32 * slot_w;
                for &(tall, tone_of) in &bars[bars.len() - shown..] {
                    let bh = ((f32::from(tall) / 255.0) * (track_h - look.pxf(3.0)))
                        .max(if tall > 0 { look.pxf(2.0) } else { 0.0 });
                    if bh > 0.0 {
                        c.fill_rrect(bx, base - bh, bx + bar_w, base, look.pxf(1.0), tone(tone_of), 0.9);
                    }
                    bx += slot_w;
                }
            }

            Band::Meter { parts, mark, thick } => {
                let left = look.pxf(look.margin as f32);
                let right = width as f32 - left;
                let bar_h = look.pxf(f32::from(*thick).max(4.0)).max(4.0);
                let my0 = 0.5 * (y0 as f32 + y1 as f32) - 0.5 * bar_h;
                let my1 = my0 + bar_h;
                let r = 0.5 * bar_h;

                c.fill_rrect(left, my0, right, my1, r, p.surface, 1.0);

                let span_w = (right - left).max(1.0);
                let along = |at: u64| left + (at as f32 / f32::from(u16::MAX)) * span_w;
                let mut at = 0u64;
                let single_part = parts.len() == 1;
                for &(len, colour) in parts {
                    let next = (at + u64::from(len)).min(u64::from(u16::MAX));
                    let sx0 = along(at);
                    let sx1 = along(next);
                    if sx1 - sx0 >= 1.0 {
                        let sr = if single_part { r } else { (r * 0.5).min(look.pxf(2.0)) };
                        c.fill_rrect(sx0, my0, sx1, my1, sr, colour, 1.0);
                    }
                    at = next;
                }
                if let Some(mark) = mark {
                    let mx = along(u64::from(*mark)).min(right - look.pxf(2.0));
                    let mw = look.pxf(1.5).max(1.0);
                    c.fill_rrect(mx, y0 as f32 + 1.0, mx + mw, y1 as f32 - 1.0, 0.5 * mw, p.fg_muted, 0.9);
                }
            }

            Band::Head => {
                // F9 HUD headline: clean bold FPS figure + unit + right-aligned ms (no icon)
                let mut pen = margin_px as f32;
                for (idx, sp) in row.spans.iter().enumerate() {
                    let is_right = idx > 0 && idx + 1 == row.spans.len() && u32::from(sp.column) * 2 >= u32::from(panel.columns);
                    if idx == 0 {
                        let next_x = c.draw_text_centered(
                            pen.round() as i32,
                            y0,
                            y1,
                            Face::UiBold,
                            font_head,
                            &sp.text,
                            tone(sp.tone),
                            right_edge,
                        );
                        pen = next_x as f32 + look.pxf(6.0);
                    } else if is_right {
                        let tw = font::measure_text(Face::Mono, font_ui, &sp.text);
                        let rx = (right_edge - tw).max(pen.round() as i32);
                        c.draw_text_centered(rx, y0, y1, Face::Mono, font_ui, &sp.text, tone(sp.tone), right_edge);
                    } else {
                        let face = if sp.tone == Tone::Dim { Face::Ui } else { Face::UiBold };
                        let next_x = c.draw_text_centered(
                            pen.round() as i32,
                            y0,
                            y1,
                            face,
                            font_ui,
                            &sp.text,
                            tone(sp.tone),
                            right_edge,
                        );
                        pen = next_x as f32 + look.pxf(5.0);
                    }
                }
            }

            Band::Info => {
                for sp in &row.spans {
                    let x = margin_px + px(u32::from(sp.column.saturating_sub(1)) * CELL_W) as i32;
                    c.draw_text_centered(x, y0, y1, Face::Ui, font_sm, &sp.text, tone(sp.tone), right_edge);
                }
            }

            Band::Footer => {
                // Quiet plain text hints separated by middle dots (no noisy keycaps)
                let hint_text = row.spans.first().map(|s| s.text.as_str()).unwrap_or("");
                let joined = hint_text
                    .split("  ")
                    .map(str::trim)
                    .filter(|g| !g.is_empty())
                    .collect::<Vec<_>>()
                    .join("   ·   ");
                let desc_font = (12.0 * look.scale).round().clamp(9.0, 44.0) as u16;
                c.draw_text_centered(margin_px, y0, y1, Face::Ui, desc_font, &joined, p.fg_subtle, right_edge);
            }

            Band::Selected | Band::Plain => {
                let selected = row.band == Band::Selected;
                let is_option_row = look.is_menu && row.spans.len() >= 3;
                if is_option_row {
                    let rx0 = margin_px as f32 - look.pxf(6.0);
                    let rx1 = content_right as f32;
                    let ry0 = y0 as f32 + look.pxf(1.5);
                    let ry1 = y1 as f32 - look.pxf(1.5);
                    let rad = look.pxf(5.0);

                    if selected {
                        c.fill_rrect(rx0, ry0, rx1, ry1, rad, p.surface_hover, 1.0);
                        let bar_w = look.pxf(2.0).max(2.0);
                        let bar_pad = look.pxf(5.0);
                        c.fill_rrect(
                            rx0 + look.pxf(2.0),
                            ry0 + bar_pad,
                            rx0 + look.pxf(2.0) + bar_w,
                            ry1 - bar_pad,
                            0.5 * bar_w,
                            p.accent,
                            1.0,
                        );
                    }

                    let label = &row.spans[0];
                    let value = &row.spans[1];
                    let when = &row.spans[2];

                    let label_x = margin_px + look.pxf(4.0).round() as i32;
                    let val_x = margin_px as f32 + look.pxf(f32::from(value.column) * CELL_W as f32);
                    let when_x = margin_px as f32 + look.pxf(f32::from(when.column) * CELL_W as f32);

                    c.draw_text_centered(
                        label_x,
                        y0,
                        y1,
                        if selected { Face::UiBold } else { Face::Ui },
                        font_ui,
                        &label.text,
                        if selected { p.fg } else { p.text() },
                        (val_x - look.pxf(10.0)).round() as i32,
                    );

                    // Clean minimal value display
                    let vtxt = value.text.trim();
                    let wtxt = when.text.trim();
                    let val_clip = (when_x - look.pxf(8.0)).round() as i32;
                    if vtxt.starts_with("< ") && vtxt.ends_with(" >") {
                        let inner = &vtxt[2..vtxt.len() - 2];
                        let pill_txt = format!("‹  {inner}  ›");
                        let pw = (font::measure_text(Face::UiBold, font_sm, &pill_txt) as f32 + look.pxf(16.0))
                            .min((val_clip as f32 - val_x).max(0.0));
                        let ph = look.pxf(21.0);
                        let py0 = 0.5 * (y0 as f32 + y1 as f32) - 0.5 * ph;
                        let px1 = val_x + pw;
                        c.fill_rrect(val_x, py0, px1, py0 + ph, look.pxf(4.0), p.surface, 1.0);
                        c.stroke_rrect(val_x, py0, px1, py0 + ph, look.pxf(4.0), look.pxf(1.0).max(1.0), p.accent, 0.75);
                        let m_w = font::measure_text(Face::UiBold, font_sm, &pill_txt) as f32;
                        let tx = (val_x + 0.5 * ((px1 - val_x) - m_w)).round() as i32;
                        c.draw_text_centered(tx, py0.round() as u32, (py0 + ph).round() as u32, Face::UiBold, font_sm, &pill_txt, p.fg, val_clip);
                    } else if vtxt.starts_with("[ Press key") {
                        let pill_txt = "Press key or mouse...";
                        c.draw_text_centered(val_x.round() as i32, y0, y1, Face::UiBold, font_sm, pill_txt, p.warn, val_clip);
                    } else if (vtxt.eq_ignore_ascii_case("on") || vtxt.eq_ignore_ascii_case("off"))
                        && value.tone != Tone::Fixed
                    {
                        c.draw_toggle(val_x, y0, y1, vtxt.eq_ignore_ascii_case("on"), look.scale, p);
                    } else if wtxt == "rebind" {
                        c.draw_keycap(val_x, y0, y1, vtxt, look.scale, p, selected, val_clip);
                    } else if !vtxt.is_empty() {
                        let face = if value.tone == Tone::Fixed { Face::Mono } else { Face::Ui };
                        let col = if value.tone == Tone::Fixed {
                            p.fg_muted
                        } else if selected {
                            p.fg
                        } else {
                            p.text()
                        };
                        c.draw_text_centered(val_x.round() as i32, y0, y1, face, font_ui, vtxt, col, val_clip);
                    }

                    // Quiet right-aligned plain status text (no chunky colored pill boxes)
                    if !wtxt.is_empty() {
                        let (status_fg, status_label) = match wtxt {
                            "now" => (p.ok, "Live"),
                            "now, resets" => (p.ok, "Live · Reset"),
                            "next start" => (p.warn, "Restart"),
                            "environment" => (p.fg_subtle, "Launch"),
                            "listening" => (p.warn, "Waiting..."),
                            "rebind" => (p.fg_subtle, "Key"),
                            other => (tone(when.tone), other),
                        };
                        let st_font = (12.0 * look.scale).round().clamp(9.0, 44.0) as u16;
                        let tw = font::measure_text(Face::Ui, st_font, status_label);
                        let sx = (content_right - look.pxf(6.0).round() as i32 - tw).max(when_x.round() as i32);
                        c.draw_text_centered(sx, y0, y1, Face::Ui, st_font, status_label, status_fg, content_right);
                    }
                } else {
                    // Non-option plain row (subtitle bar, F9 metrics, top shader banner)
                    for (idx, sp) in row.spans.iter().enumerate() {
                        let is_right_aligned = idx > 0
                            && idx + 1 == row.spans.len()
                            && (u32::from(sp.column) + sp.text.chars().count() as u32 + 2 >= u32::from(panel.columns)
                                || parse_counter(&sp.text).is_some());
                        if is_right_aligned {
                            let is_cnt = parse_counter(&sp.text).is_some();
                            let col = if is_cnt { p.fg_subtle } else { tone(sp.tone) };
                            let tw = font::measure_text(Face::Mono, font_sm, &sp.text);
                            let rx = (right_edge - tw).max(margin_px);
                            c.draw_text_centered(rx, y0, y1, Face::Mono, font_sm, &sp.text, col, right_edge);
                        } else {
                            let x = margin_px + px(u32::from(sp.column) * CELL_W) as i32;
                            let face = if sp.tone == Tone::Heading { Face::UiBold } else { Face::Ui };
                            let fsz = if look.is_top { font_ui } else { font_sm };
                            c.draw_text_centered(x, y0, y1, face, fsz, &sp.text, tone(sp.tone), right_edge);
                        }
                    }
                }
            }
        }
        y += rh;
    }

    // Minimal thin scrollbar on the right of the option list
    if let (Some((cur, tot)), Some((ly0, ly1))) = (scroll_counter, list_range)
        && tot > 1
        && ly1 > ly0 + 16
    {
        let sb_w = look.pxf(3.0).max(2.5);
        let sb_x0 = right_edge as f32 - sb_w;
        let sb_y0 = ly0 as f32 + look.pxf(4.0);
        let sb_y1 = ly1 as f32 - look.pxf(4.0);
        let track_h = (sb_y1 - sb_y0).max(12.0);
        let r = 0.5 * sb_w;
        c.fill_rrect(sb_x0, sb_y0, sb_x0 + sb_w, sb_y1, r, p.surface, 0.8);

        let thumb_h = (track_h * (14.0 / tot as f32).clamp(0.14, 1.0)).max(look.pxf(20.0)).min(track_h);
        let frac = ((cur - 1) as f32 / (tot - 1).max(1) as f32).clamp(0.0, 1.0);
        let ty0 = sb_y0 + frac * (track_h - thumb_h);
        c.fill_rrect(sb_x0, ty0, sb_x0 + sb_w, ty0 + thumb_h, r, p.border_strong, 1.0);
    }

    Picture {
        width,
        height,
        pixels: c.px,
    }
}

/// How a back buffer's texel is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Texel {
    Rgba8,
    Bgra8,
    Rgb10a2,
    /// Four half floats; the colours are made linear.
    Rgba16f,
}

impl Texel {
    pub(crate) fn bytes(self) -> usize {
        if self == Texel::Rgba16f { 8 } else { 4 }
    }
}

/// An f32 in [0, 1] as an IEEE half (normal values and zero only).
fn half(v: f32) -> u16 {
    if v <= 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    ((exp as u16) << 10) | ((bits >> 13) & 0x3FF) as u16
}

/// Writes `picture` into `to`, rows `pitch` bytes apart, as `texel`s.
///
/// # Safety
/// `to` must be writable for `pitch * picture.height` bytes, and `pitch`
/// at least `picture.width * texel.bytes()`.
pub(crate) unsafe fn encode(picture: &Picture, texel: Texel, to: *mut u8, pitch: usize) {
    let pq = (texel == Texel::Rgb10a2 && crate::hdr::hdr_active()).then(crate::hdr::paper_white);
    let mut pq_cache: std::collections::HashMap<[u8; 3], u32> = std::collections::HashMap::new();
    let linear = |v: u8| {
        let c = f32::from(v) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    for y in 0..picture.height as usize {
        let row = &picture.pixels[y * picture.width as usize..(y + 1) * picture.width as usize];
        // SAFETY: inside the caller's rows.
        let out = unsafe { to.add(y * pitch) };
        for (x, &[r, g, b]) in row.iter().enumerate() {
            // SAFETY: as above; `x` is below the width.
            unsafe {
                match texel {
                    Texel::Rgba8 => out.add(4 * x).cast::<[u8; 4]>().write_unaligned([r, g, b, 255]),
                    Texel::Bgra8 => out.add(4 * x).cast::<[u8; 4]>().write_unaligned([b, g, r, 255]),
                    Texel::Rgb10a2 => {
                        let ten = |v: u8| u32::from(v) * 1023 / 255;
                        let v = match pq {
                            Some(white) => *pq_cache
                                .entry([r, g, b])
                                .or_insert_with(|| crate::hdr::pq_word([r, g, b], white)),
                            None => ten(r) | ten(g) << 10 | ten(b) << 20 | 3 << 30,
                        };
                        out.add(4 * x).cast::<u32>().write_unaligned(v);
                    }
                    Texel::Rgba16f => {
                        let v = [half(linear(r)), half(linear(g)), half(linear(b)), half(1.0)];
                        out.add(8 * x).cast::<[u16; 4]>().write_unaligned(v);
                    }
                }
            }
        }
    }
}

fn picture(place: Place, drawn: u64, look_of: impl FnOnce(&Panel) -> Option<Look>) -> Option<(u64, Picture, Look)> {
    let (number, panel) = {
        let panel = SLOTS[place as usize].panel.lock().unwrap_or_else(|e| e.into_inner());
        let (number, panel) = panel.as_ref()?;
        if *number == drawn {
            return None;
        }
        (*number, panel.clone())
    };
    let look = look_of(&panel)?;
    Some((number, raster(&panel, look), look))
}

pub(crate) use copy::record;
use copy::{CornerOutput, Prepared, prepare_corner};

mod copy {
    use std::sync::Mutex;

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    use super::{Look, PLACES, Panel, Picture, Place, SLOTS, Texel, encode, menu_scale, perf, picture, raster, size};

    struct Drawn {
        output: (u32, u32, i32),
        panel: Option<Prepared>,
        number: u64,
    }

    pub(super) type CornerOutput = (u32, u32, DXGI_FORMAT);

    #[derive(Clone)]
    pub(super) struct Prepared {
        buffer: ID3D12Resource,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        inset: u32,
    }

    const CORNER_INSET: u32 = 16;

    fn corner_scale(back_height: u32) -> f32 {
        const AT_96_DPI: f32 = 0.85;
        let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
        let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
        ((dpi as f32 / 96.0 * AT_96_DPI * stretch * 8.0).round() / 8.0).clamp(0.5, 4.0)
    }

    static DRAWN: [Mutex<Option<Drawn>>; 3] = [const { Mutex::new(None) }; 3];

    fn texel(format: DXGI_FORMAT) -> Option<Texel> {
        Some(match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => Texel::Rgba8,
            DXGI_FORMAT_B8G8R8A8_UNORM => Texel::Bgra8,
            DXGI_FORMAT_R10G10B10A2_UNORM => Texel::Rgb10a2,
            DXGI_FORMAT_R16G16B16A16_FLOAT => Texel::Rgba16f,
            _ => return None,
        })
    }

    fn corner_look(panel: &Panel, width: u32, height: u32, is_top: bool) -> Option<Look> {
        let s = corner_scale(height);
        let look = if is_top { Look::top_banner(s) } else { Look::corner(s) };
        let (w, h) = size(panel, &look);
        (look.px(w + 2 * CORNER_INSET) <= width && look.px(h + 2 * CORNER_INSET) <= height).then_some(look)
    }

    fn prepare(
        host: &crate::host::Host,
        picture: &Picture,
        format: DXGI_FORMAT,
        texel: Texel,
        inset: u32,
    ) -> Option<Prepared> {
        let pitch = (u64::from(picture.width) * texel.bytes() as u64)
            .next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
        let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, pitch * u64::from(picture.height))?;
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: format,
                Width: picture.width,
                Height: picture.height,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        // SAFETY: the new mapped buffer holds pitch bytes for each row.
        unsafe { encode(picture, texel, data, pitch as usize) };
        Some(Prepared { buffer, footprint, inset })
    }

    pub(super) fn prepare_corner(panel: &Panel, (width, height, format): CornerOutput) -> Option<Prepared> {
        let host = crate::host::host()?;
        let look = corner_look(panel, width, height, false)?;
        let picture = raster(panel, look);
        prepare(host, &picture, format, texel(format)?, look.px(CORNER_INSET))
    }

    pub(crate) fn record(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Option<Vec<ID3D12Resource>> {
        let texel = texel(format)?;
        let buffers: Vec<ID3D12Resource> = PLACES
            .iter()
            .filter(|&&place| SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire))
            .filter_map(|&place| record_one(host, list, back, format, texel, width, height, place))
            .collect();
        (!buffers.is_empty()).then_some(buffers)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_one(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        texel: Texel,
        width: u32,
        height: u32,
        place: Place,
    ) -> Option<ID3D12Resource> {
        if place == Place::Corner && perf::off_present() {
            let ready = perf::drawn((width, height, format))?;
            return record_prepared(list, back, width, height, place, &ready);
        }
        let mut drawn = DRAWN[place as usize].lock().unwrap_or_else(|e| e.into_inner());
        let output = (width, height, format.0);
        if drawn.as_ref().is_some_and(|d| d.output != output) {
            *drawn = None;
        }
        let d = drawn.get_or_insert_with(|| Drawn { output, panel: None, number: 0 });
        let look_of = |panel: &Panel| match place {
            Place::Middle => {
                let s = menu_scale(panel, width, height);
                (s > 0.0).then(|| Look::menu(s))
            }
            Place::Corner => corner_look(panel, width, height, false),
            Place::Top => corner_look(panel, width, height, true),
        };
        if let Some((number, picture, look)) = picture(place, d.number, look_of) {
            let inset = if place == Place::Middle { 0 } else { look.px(CORNER_INSET) };
            d.panel = Some(prepare(host, &picture, format, texel, inset)?);
            d.number = number;
        }
        record_prepared(list, back, width, height, place, d.panel.as_ref()?)
    }

    fn record_prepared(
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        width: u32,
        height: u32,
        place: Place,
        panel: &Prepared,
    ) -> Option<ID3D12Resource> {
        let Prepared { buffer, footprint, inset } = panel;
        let inset = *inset;
        let f = footprint.Footprint;
        if f.Width + inset > width || f.Height + inset > height {
            return None;
        }
        let (x, y) = match place {
            Place::Middle => ((width - f.Width) / 2, (height - f.Height) / 2),
            Place::Corner => (inset, inset),
            Place::Top => ((width - f.Width) / 2, inset),
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(back) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list; the back buffer is a copy destination and
        // holds the footprint at (x, y); the caller keeps the buffer until
        // the list has run.
        unsafe { list.CopyTextureRegion(&to, x, y, 0, &from, None) };
        Some(buffer.clone())
    }
}

#[cfg(test)]
mod theme_tests {
    use super::*;

    #[test]
    fn overlay_palette_parses_presets_and_token_overrides() {
        assert_eq!(OverlayPalette::parse("default"), OverlayPalette::DEFAULT);
        assert_eq!(OverlayPalette::parse("ember"), OverlayPalette::EMBER);
        assert_eq!(OverlayPalette::parse("paper"), OverlayPalette::PAPER);
        assert_eq!(OverlayPalette::parse("ink"), OverlayPalette::INK);
        assert_eq!(OverlayPalette::parse("unknown"), OverlayPalette::DEFAULT);

        let custom = OverlayPalette::parse("obsidian;accent=#82a8d9;bg=#121418;ok=#7bb896");
        assert_eq!(custom.bg, [0x12, 0x14, 0x18]);
        assert_eq!(custom.accent, [0x82, 0xa8, 0xd9]);
        assert_eq!(custom.ok, [0x7b, 0xb8, 0x96]);
        assert_eq!(custom.fg, OverlayPalette::OBSIDIAN.fg);
    }

    #[test]
    fn render_overlay_preview_artifacts_when_requested() {
        let Ok(out_dir) = std::env::var("OVERLAY_PREVIEW_DIR") else {
            return;
        };
        let dir = std::path::PathBuf::from(out_dir);
        let _ = std::fs::create_dir_all(&dir);

        let write_bmp = |path: &std::path::Path, pic: &Picture| {
            let row_stride = (pic.width * 3).next_multiple_of(4);
            let img_size = row_stride * pic.height;
            let file_size = 54 + img_size;
            let mut buf = Vec::with_capacity(file_size as usize);
            buf.extend_from_slice(b"BM");
            buf.extend_from_slice(&file_size.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&54u32.to_le_bytes());
            buf.extend_from_slice(&40u32.to_le_bytes());
            buf.extend_from_slice(&(pic.width as i32).to_le_bytes());
            buf.extend_from_slice(&(-(pic.height as i32)).to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&24u16.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&img_size.to_le_bytes());
            buf.extend_from_slice(&2835i32.to_le_bytes());
            buf.extend_from_slice(&2835i32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            for y in 0..pic.height as usize {
                let row = &pic.pixels[y * pic.width as usize..(y + 1) * pic.width as usize];
                for &[r, g, b] in row {
                    buf.push(b);
                    buf.push(g);
                    buf.push(r);
                }
                for _ in (pic.width * 3)..row_stride {
                    buf.push(0);
                }
            }
            std::fs::write(path, buf).expect("write bmp preview");
        };

        // 1. F10 Controls preview
        let controls = Panel {
            columns: 76,
            rows: vec![
                Row {
                    band: Band::Title,
                    spans: vec![
                        Span { column: 1, text: "Settings".into(), tone: Tone::Heading },
                        Span { column: 40, text: " Picture ".into(), tone: Tone::Dim },
                        Span { column: 50, text: "[Controls]".into(), tone: Tone::Value },
                        Span { column: 62, text: " Untested ".into(), tone: Tone::Dim },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 1, text: "Live Mouse & Keyboard · Classic in-game preset".into(), tone: Tone::Dim },
                        Span { column: 66, text: "4/42".into(), tone: Tone::Hot },
                    ],
                },
                Row { band: Band::Rule, spans: vec![] },
                Row { band: Band::Section, spans: vec![Span { column: 1, text: "MOUSE & CAMERA".into(), tone: Tone::Value }] },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Aim sensitivity".into(), tone: Tone::Text },
                        Span { column: 34, text: "0.0015".into(), tone: Tone::Value },
                        Span { column: 60, text: "now".into(), tone: Tone::Now },
                    ],
                },
                Row {
                    band: Band::Selected,
                    spans: vec![
                        Span { column: 2, text: "Sprint mode".into(), tone: Tone::Heading },
                        Span { column: 34, text: "< tap >".into(), tone: Tone::Value },
                        Span { column: 60, text: "now".into(), tone: Tone::Now },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Invert Y".into(), tone: Tone::Text },
                        Span { column: 34, text: "off".into(), tone: Tone::Value },
                        Span { column: 60, text: "now".into(), tone: Tone::Now },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Keyboard driving".into(), tone: Tone::Text },
                        Span { column: 34, text: "on".into(), tone: Tone::Value },
                        Span { column: 60, text: "now".into(), tone: Tone::Now },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Button prompts".into(), tone: Tone::Text },
                        Span { column: 34, text: "auto".into(), tone: Tone::Value },
                        Span { column: 60, text: "next start".into(), tone: Tone::Later },
                    ],
                },
                Row { band: Band::Section, spans: vec![Span { column: 1, text: "KEY BINDINGS".into(), tone: Tone::Value }] },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Move forward".into(), tone: Tone::Text },
                        Span { column: 34, text: "W".into(), tone: Tone::Value },
                        Span { column: 60, text: "rebind".into(), tone: Tone::Dim },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Fire / Attack".into(), tone: Tone::Text },
                        Span { column: 34, text: "Mouse1".into(), tone: Tone::Value },
                        Span { column: 60, text: "rebind".into(), tone: Tone::Dim },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Handbrake / Jump".into(), tone: Tone::Text },
                        Span { column: 34, text: "[ Press key... ]".into(), tone: Tone::Later },
                        Span { column: 60, text: "listening".into(), tone: Tone::Later },
                    ],
                },
                Row { band: Band::Rule, spans: vec![] },
                Row { band: Band::Info, spans: vec![Span { column: 1, text: "Optional Auto-Sprint mode: tap (auto-tap A), holda (hold A), or click/hold.".into(), tone: Tone::Text }] },
                Row { band: Band::Info, spans: vec![Span { column: 1, text: "Applies immediately and saves to bindings.ini.".into(), tone: Tone::Now }] },
                Row { band: Band::Info, spans: vec![Span { column: 1, text: "File: bindings.ini".into(), tone: Tone::Dim }] },
                Row { band: Band::Rule, spans: vec![] },
                Row { band: Band::Footer, spans: vec![Span { column: 1, text: "Up/Down Move  Left/Right Tab  Enter Edit  Esc Close  F10 Hide".into(), tone: Tone::Dim }] },
            ],
        };
        let pic_controls = raster(&controls, Look::menu(1.25));
        write_bmp(&dir.join("ui_f10_controls.bmp"), &pic_controls);

        // 1b. F10 Picture preview
        let picture_tab = Panel {
            columns: 76,
            rows: vec![
                Row {
                    band: Band::Title,
                    spans: vec![
                        Span { column: 1, text: "Settings".into(), tone: Tone::Heading },
                        Span { column: 40, text: "[Picture]".into(), tone: Tone::Value },
                        Span { column: 50, text: " Controls ".into(), tone: Tone::Dim },
                        Span { column: 62, text: " Untested ".into(), tone: Tone::Dim },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 1, text: "Graphics, upscaling & live RAGE settings.".into(), tone: Tone::Dim },
                        Span { column: 66, text: "3/36".into(), tone: Tone::Hot },
                    ],
                },
                Row { band: Band::Rule, spans: vec![] },
                Row { band: Band::Section, spans: vec![Span { column: 1, text: "GRAPHICS & PERFORMANCE".into(), tone: Tone::Value }] },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Output resolution".into(), tone: Tone::Text },
                        Span { column: 34, text: "3840x2160".into(), tone: Tone::Fixed },
                        Span { column: 60, text: "environment".into(), tone: Tone::Fixed },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Display mode".into(), tone: Tone::Text },
                        Span { column: 34, text: "borderless".into(), tone: Tone::Fixed },
                        Span { column: 60, text: "environment".into(), tone: Tone::Fixed },
                    ],
                },
                Row {
                    band: Band::Selected,
                    spans: vec![
                        Span { column: 2, text: "Graphics preset".into(), tone: Tone::Heading },
                        Span { column: 34, text: "< optimized_high >".into(), tone: Tone::Value },
                        Span { column: 60, text: "now".into(), tone: Tone::Now },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Upscaler".into(), tone: Tone::Text },
                        Span { column: 34, text: "dlss".into(), tone: Tone::Value },
                        Span { column: 60, text: "now, resets".into(), tone: Tone::Now },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Upscaler mode".into(), tone: Tone::Text },
                        Span { column: 34, text: "quality".into(), tone: Tone::Value },
                        Span { column: 60, text: "now, resets".into(), tone: Tone::Now },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Variable rate shading".into(), tone: Tone::Text },
                        Span { column: 34, text: "on".into(), tone: Tone::Value },
                        Span { column: 60, text: "now".into(), tone: Tone::Now },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Ray Reconstruction".into(), tone: Tone::Text },
                        Span { column: 34, text: "off".into(), tone: Tone::Value },
                        Span { column: 60, text: "now, resets".into(), tone: Tone::Now },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "HDR10 output".into(), tone: Tone::Text },
                        Span { column: 34, text: "off".into(), tone: Tone::Value },
                        Span { column: 60, text: "next start".into(), tone: Tone::Later },
                    ],
                },
                Row { band: Band::Rule, spans: vec![] },
                Row { band: Band::Info, spans: vec![Span { column: 1, text: "Native RAGE graphics preset. Preserves RT Global Illumination across all tiers.".into(), tone: Tone::Text }] },
                Row { band: Band::Info, spans: vec![Span { column: 1, text: "Takes effect at once.".into(), tone: Tone::Now }] },
                Row { band: Band::Info, spans: vec![Span { column: 1, text: "Active: optimized_high (8 native RAGE overrides; RT GI on)".into(), tone: Tone::Dim }] },
                Row { band: Band::Rule, spans: vec![] },
                Row { band: Band::Footer, spans: vec![Span { column: 1, text: "Up/Down Move  Left/Right Tab  Enter Edit  Esc Close  F10 Hide".into(), tone: Tone::Dim }] },
            ],
        };
        let pic_picture = raster(&picture_tab, Look::menu(1.25));
        write_bmp(&dir.join("ui_f10_picture.bmp"), &pic_picture);

        // 2. Top shader banner preview
        let top_banner = Panel {
            columns: 42,
            rows: vec![
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 0, text: "Preparing shaders".into(), tone: Tone::Heading },
                        Span { column: 29, text: "6420 / 88669".into(), tone: Tone::Dim },
                    ],
                },
                Row {
                    band: Band::Meter { parts: vec![(44000, OverlayPalette::DEFAULT.accent)], mark: None, thick: 4 },
                    spans: vec![],
                },
            ],
        };
        let pic_top = raster(&top_banner, Look::top_banner(1.25));
        write_bmp(&dir.join("ui_shader_banner.bmp"), &pic_top);

        // 3. F9 Performance HUD preview
        let f9 = Panel {
            columns: 36,
            rows: vec![
                Row {
                    band: Band::Head,
                    spans: vec![
                        Span { column: 0, text: "49".into(), tone: Tone::Heading },
                        Span { column: 5, text: "fps".into(), tone: Tone::Dim },
                        Span { column: 28, text: "20.4 ms".into(), tone: Tone::Dim },
                    ],
                },
                Row {
                    band: Band::Bars(
                        (0..40)
                            .map(|i| {
                                let h = (90 + ((i * 19) % 70)) as u8;
                                (h, if h > 145 { Tone::Later } else { Tone::Now })
                            })
                            .collect(),
                    ),
                    spans: vec![],
                },
                Row { band: Band::Rule, spans: vec![] },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 0, text: "1% low".into(), tone: Tone::Dim },
                        Span { column: 19, text: "39 fps  25.6 ms".into(), tone: Tone::Text },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 0, text: "VRAM".into(), tone: Tone::Dim },
                        Span { column: 22, text: "9.4 / 15.6 GB".into(), tone: Tone::Text },
                    ],
                },
                Row {
                    band: Band::Meter {
                        parts: vec![
                            (22000, [0x76, 0x99, 0xc7]),
                            (11000, [0x9c, 0xa3, 0xb0]),
                            (8000, [0x7b, 0xb8, 0x96]),
                        ],
                        mark: Some(58000),
                        thick: 4,
                    },
                    spans: vec![],
                },
            ],
        };
        let pic_f9 = raster(&f9, Look::corner(1.25));
        write_bmp(&dir.join("ui_f9_hud.bmp"), &pic_f9);
    }
}
