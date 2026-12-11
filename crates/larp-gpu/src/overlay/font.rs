//! The overlay's typography engine.
//!
//! Uses Windows GDI TrueType glyph rasterization (`GetGlyphOutlineW` with
//! `GGO_GRAY8_BITMAP`, 65 alpha levels) cached in memory for crisp, smooth
//! DODGED-style UI typography (`Segoe UI` / `Cascadia Mono` / `Consolas`) at
//! any scale and DPI, with a zero-dependency 5x9 Scale2x bitmap fallback.

/// Built-in 5x9 ASCII bitmap glyphs (fallback when GDI rasterization is unavailable).
const GLYPHS: [&str; 95] = [
    "...../...../...../...../...../...../...../...../.....", // space
    "..#../..#../..#../..#../..#../...../..#../...../.....", // !
    ".#.#./.#.#./...../...../...../...../...../...../.....", // "
    ".#.#./.#.#./#####/.#.#./#####/.#.#./.#.#./...../.....", // #
    "..#../.####/#.#../.###./..#.#/####./..#../...../.....", // $
    "##.../##..#/...#./..#../.#.../#..##/...##/...../.....", // %
    ".##../#..#./#.#../.#.../#.#.#/#..#./.##.#/...../.....", // &
    "..#../..#../...../...../...../...../...../...../.....", // '
    "...#./..#../.#.../.#.../.#.../..#../...#./...../.....", // (
    ".#.../..#../...#./...#./...#./..#../.#.../...../.....", // )
    "...../..#../#.#.#/.###./#.#.#/..#../...../...../.....", // *
    "...../..#../..#../#####/..#../..#../...../...../.....", // +
    "...../...../...../...../...../..#../..#../.#.../.....", // ,
    "...../...../...../#####/...../...../...../...../.....", // -
    "...../...../...../...../...../...../..#../...../.....", // .
    "...../....#/...#./..#../.#.../#..../...../...../.....", // /
    ".###./#...#/#..##/#.#.#/##..#/#...#/.###./...../.....", // 0
    "..#../.##../..#../..#../..#../..#../.###./...../.....", // 1
    ".###./#...#/....#/...#./..#../.#.../#####/...../.....", // 2
    "#####/...#./..#../...#./....#/#...#/.###./...../.....", // 3
    "...#./..##./.#.#./#..#./#####/...#./...#./...../.....", // 4
    "#####/#..../####./....#/....#/#...#/.###./...../.....", // 5
    "..##./.#.../#..../####./#...#/#...#/.###./...../.....", // 6
    "#####/....#/...#./..#../.#.../.#.../.#.../...../.....", // 7
    ".###./#...#/#...#/.###./#...#/#...#/.###./...../.....", // 8
    ".###./#...#/#...#/.####/....#/...#./.##../...../.....", // 9
    "...../...../..#../...../...../..#../...../...../.....", // :
    "...../...../..#../...../...../..#../.#.../...../.....", // ;
    "...#./..#../.#.../#..../.#.../..#../...#./...../.....", // <
    "...../...../#####/...../#####/...../...../...../.....", // =
    ".#.../..#../...#./....#/...#./..#../.#.../...../.....", // >
    ".###./#...#/....#/...#./..#../...../..#../...../.....", // ?
    ".###./#...#/....#/.##.#/#.#.#/#.#.#/.###./...../.....", // @
    ".###./#...#/#...#/#####/#...#/#...#/#...#/...../.....", // A
    "####./#...#/#...#/####./#...#/#...#/####./...../.....", // B
    ".###./#...#/#..../#..../#..../#...#/.###./...../.....", // C
    "###../#..#./#...#/#...#/#...#/#..#./###../...../.....", // D
    "#####/#..../#..../####./#..../#..../#####/...../.....", // E
    "#####/#..../#..../####./#..../#..../#..../...../.....", // F
    ".###./#...#/#..../#.###/#...#/#...#/.####/...../.....", // G
    "#...#/#...#/#...#/#####/#...#/#...#/#...#/...../.....", // H
    ".###./..#../..#../..#../..#../..#../.###./...../.....", // I
    "..###/...#./...#./...#./...#./#..#./.##../...../.....", // J
    "#...#/#..#./#.#../##.../#.#../#..#./#...#/...../.....", // K
    "#..../#..../#..../#..../#..../#..../#####/...../.....", // L
    "#...#/##.##/#.#.#/#.#.#/#...#/#...#/#...#/...../.....", // M
    "#...#/#...#/##..#/#.#.#/#..##/#...#/#...#/...../.....", // N
    ".###./#...#/#...#/#...#/#...#/#...#/.###./...../.....", // O
    "####./#...#/#...#/####./#..../#..../#..../...../.....", // P
    ".###./#...#/#...#/#...#/#.#.#/#..#./.##.#/...../.....", // Q
    "####./#...#/#...#/####./#.#../#..#./#...#/...../.....", // R
    ".####/#..../#..../.###./....#/....#/####./...../.....", // S
    "#####/..#../..#../..#../..#../..#../..#../...../.....", // T
    "#...#/#...#/#...#/#...#/#...#/#...#/.###./...../.....", // U
    "#...#/#...#/#...#/#...#/#...#/.#.#./..#../...../.....", // V
    "#...#/#...#/#...#/#.#.#/#.#.#/#.#.#/.#.#./...../.....", // W
    "#...#/#...#/.#.#./..#../.#.#./#...#/#...#/...../.....", // X
    "#...#/#...#/#...#/.#.#./..#../..#../..#../...../.....", // Y
    "#####/....#/...#./..#../.#.../#..../#####/...../.....", // Z
    ".###./.#.../.#.../.#.../.#.../.#.../.###./...../.....", // [
    "...../#..../.#.../..#../...#./....#/...../...../.....", // backslash
    ".###./...#./...#./...#./...#./...#./.###./...../.....", // ]
    "..#../.#.#./#...#/...../...../...../...../...../.....", // ^
    "...../...../...../...../...../...../#####/...../.....", // _
    ".#.../..#../...../...../...../...../...../...../.....", // `
    "...../...../.###./....#/.####/#...#/.####/...../.....", // a
    "#..../#..../#.##./##..#/#...#/#...#/####./...../.....", // b
    "...../...../.###./#..../#..../#...#/.###./...../.....", // c
    "....#/....#/.##.#/#..##/#...#/#...#/.####/...../.....", // d
    "...../...../.###./#...#/#####/#..../.###./...../.....", // e
    "..##./.#..#/.#.../###../.#.../.#.../.#.../...../.....", // f
    "...../...../.####/#...#/#...#/#...#/.####/....#/.###.", // g
    "#..../#..../#.##./##..#/#...#/#...#/#...#/...../.....", // h
    "..#../...../.##../..#../..#../..#../.###./...../.....", // i
    "...#./...../..##./...#./...#./...#./...#./#..#./.##..", // j
    "#..../#..../#..#./#.#../##.../#.#../#..#./...../.....", // k
    ".##../..#../..#../..#../..#../..#../.###./...../.....", // l
    "...../...../##.#./#.#.#/#.#.#/#.#.#/#.#.#/...../.....", // m
    "...../...../#.##./##..#/#...#/#...#/#...#/...../.....", // n
    "...../...../.###./#...#/#...#/#...#/.###./...../.....", // o
    "...../...../####./#...#/#...#/#...#/####./#..../#....", // p
    "...../...../.####/#...#/#...#/#...#/.####/....#/....#", // q
    "...../...../#.##./##..#/#..../#..../#..../...../.....", // r
    "...../...../.###./#..../.###./....#/####./...../.....", // s
    ".#.../.#.../###../.#.../.#.../.#..#/..##./...../.....", // t
    "...../...../#...#/#...#/#...#/#..##/.##.#/...../.....", // u
    "...../...../#...#/#...#/#...#/.#.#./..#../...../.....", // v
    "...../...../#...#/#...#/#.#.#/#.#.#/.#.#./...../.....", // w
    "...../...../#...#/.#.#./..#../.#.#./#...#/...../.....", // x
    "...../...../#...#/#...#/#...#/#...#/.####/....#/.###.", // y
    "...../...../#####/...#./..#../.#.../#####/...../.....", // z
    "...#./..#../..#../.#.../..#../..#../...#./...../.....", // {
    "..#../..#../..#../..#../..#../..#../..#../...../.....", // |
    ".#.../..#../..#../...#./..#../..#../.#.../...../.....", // }
    "...../...../.#.../#.#.#/...#./...../...../...../.....", // ~
];

pub(crate) const WIDTH: usize = 5;
pub(crate) const HEIGHT: usize = 9;

fn rows(c: char) -> [u8; HEIGHT] {
    let code = c as u32;
    if !(0x20..0x7F).contains(&code) {
        return [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F, 0, 0];
    }
    let mut out = [0u8; HEIGHT];
    for (row, text) in GLYPHS[(code - 0x20) as usize].split('/').enumerate().take(HEIGHT) {
        out[row] = text.bytes().fold(0, |bits, b| (bits << 1) | u8::from(b == b'#'));
    }
    out
}

pub(crate) fn glyph(c: char) -> [[bool; 2 * WIDTH]; 2 * HEIGHT] {
    let rows = rows(c);
    let at = |x: isize, y: isize| {
        (0..WIDTH as isize).contains(&x)
            && (0..HEIGHT as isize).contains(&y)
            && rows[y as usize] >> (WIDTH as isize - 1 - x) & 1 != 0
    };
    let mut out = [[false; 2 * WIDTH]; 2 * HEIGHT];
    for y in 0..HEIGHT as isize {
        for x in 0..WIDTH as isize {
            let p = at(x, y);
            let (up, left, right, down) = (at(x, y - 1), at(x - 1, y), at(x + 1, y), at(x, y + 1));
            let e0 = if left == up && left != down && up != right { up } else { p };
            let e1 = if up == right && up != left && right != down { right } else { p };
            let e2 = if down == left && down != right && left != up { left } else { p };
            let e3 = if right == down && right != up && down != left { down } else { p };
            let (ox, oy) = (2 * x as usize, 2 * y as usize);
            out[oy][ox] = e0;
            out[oy][ox + 1] = e1;
            out[oy + 1][ox] = e2;
            out[oy + 1][ox + 1] = e3;
        }
    }
    out
}

/// Font face style for in-game overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Face {
    /// Clean proportional UI text (`Segoe UI`, weight 500).
    Ui,
    /// Semi-bold / bold UI text for headings, tabs, and FPS figures.
    UiBold,
    /// Monospace tabular figures and keycap labels (`Consolas`).
    Mono,
}

/// A rasterized anti-aliased glyph bitmap (`alpha` values in `0..=255`).
pub(crate) struct RasterGlyph {
    pub width: u32,
    pub height: u32,
    pub bearing_x: i32,
    pub bearing_y: i32,
    pub advance: i32,
    pub alpha: Vec<u8>,
}

/// Vertical font metrics for a `(Face, px_height)` pair.
#[derive(Clone, Copy)]
pub(crate) struct FontMetrics {
    pub ascent: i32,
    pub descent: i32,
}

#[cfg(windows)]
mod gdi {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    use windows::Win32::Graphics::Gdi::{
        ANTIALIASED_QUALITY, CLIP_DEFAULT_PRECIS, CreateCompatibleDC, CreateFontW, DEFAULT_CHARSET,
        DEFAULT_PITCH, DeleteDC, DeleteObject, FF_DONTCARE, FIXED, GDI_ERROR, GGO_GRAY8_BITMAP,
        GLYPHMETRICS, GetGlyphOutlineW, GetTextMetricsW, HFONT, MAT2, OUT_TT_PRECIS, SelectObject,
        TEXTMETRICW,
    };
    use windows::core::PCWSTR;

    use super::{Face, FontMetrics, RasterGlyph};

    struct Cache {
        glyphs: HashMap<(Face, u16, char), Arc<RasterGlyph>>,
        metrics: HashMap<(Face, u16), FontMetrics>,
    }

    fn cache() -> &'static Mutex<Cache> {
        static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
        CACHE.get_or_init(|| {
            Mutex::new(Cache {
                glyphs: HashMap::new(),
                metrics: HashMap::new(),
            })
        })
    }

    fn wide_name(name: &str) -> Vec<u16> {
        name.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn face_spec(face: Face) -> (&'static str, i32) {
        match face {
            Face::Ui => ("Segoe UI", 500),
            Face::UiBold => ("Segoe UI", 700),
            Face::Mono => ("Consolas", 400),
        }
    }

    unsafe fn make_font(face: Face, px_height: u16) -> HFONT {
        let (name, weight) = face_spec(face);
        let wide = wide_name(name);
        unsafe {
            CreateFontW(
                -(i32::from(px_height)),
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_TT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY,
                (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32,
                PCWSTR(wide.as_ptr()),
            )
        }
    }

    fn identity_mat2() -> MAT2 {
        MAT2 {
            eM11: FIXED { fract: 0, value: 1 },
            eM12: FIXED { fract: 0, value: 0 },
            eM21: FIXED { fract: 0, value: 0 },
            eM22: FIXED { fract: 0, value: 1 },
        }
    }

    pub(super) fn metrics(face: Face, px_height: u16) -> Option<FontMetrics> {
        let px_height = px_height.clamp(8, 128);
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&m) = guard.metrics.get(&(face, px_height)) {
            return Some(m);
        }
        // SAFETY: self-contained GDI memory DC + font lifetime.
        let m = unsafe {
            let hdc = CreateCompatibleDC(None);
            if hdc.is_invalid() {
                return None;
            }
            let font = make_font(face, px_height);
            if font.is_invalid() {
                let _ = DeleteDC(hdc);
                return None;
            }
            let old = SelectObject(hdc, font.into());
            let mut tm = TEXTMETRICW::default();
            let ok = GetTextMetricsW(hdc, &mut tm).as_bool();
            SelectObject(hdc, old);
            let _ = DeleteObject(font.into());
            let _ = DeleteDC(hdc);
            if !ok {
                return None;
            }
            FontMetrics {
                ascent: tm.tmAscent,
                descent: tm.tmDescent,
            }
        };
        guard.metrics.insert((face, px_height), m);
        Some(m)
    }

    // Projections are private, constant-time operations: borrow the advance for
    // a measure, or clone only the shared owner for drawing outside the lock.
    pub(super) fn rasterize<R>(
        face: Face, px_height: u16, c: char, project: impl FnOnce(&Arc<RasterGlyph>) -> R,
    ) -> Option<R> {
        let px_height = px_height.clamp(8, 128);
        {
            let guard = cache().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(g) = guard.glyphs.get(&(face, px_height, c)) {
                return Some(project(g));
            }
        }
        // Rasterize outside lock to keep contention minimal, then insert.
        let g = unsafe {
            let hdc = CreateCompatibleDC(None);
            if hdc.is_invalid() {
                return None;
            }
            let font = make_font(face, px_height);
            if font.is_invalid() {
                let _ = DeleteDC(hdc);
                return None;
            }
            let old = SelectObject(hdc, font.into());
            let mat = identity_mat2();
            let mut gm = GLYPHMETRICS::default();
            let code = c as u32;
            let bytes = GetGlyphOutlineW(hdc, code, GGO_GRAY8_BITMAP, &mut gm, 0, None, &mat);
            let result = if bytes == GDI_ERROR as u32 {
                None
            } else if bytes == 0 || gm.gmBlackBoxX == 0 || gm.gmBlackBoxY == 0 {
                Some(RasterGlyph {
                    width: 0,
                    height: 0,
                    bearing_x: gm.gmptGlyphOrigin.x,
                    bearing_y: gm.gmptGlyphOrigin.y,
                    advance: i32::from(gm.gmCellIncX).max(1),
                    alpha: Vec::new(),
                })
            } else {
                let mut raw = vec![0u8; bytes as usize];
                let got = GetGlyphOutlineW(
                    hdc,
                    code,
                    GGO_GRAY8_BITMAP,
                    &mut gm,
                    raw.len() as u32,
                    Some(raw.as_mut_ptr().cast()),
                    &mat,
                );
                if got == GDI_ERROR as u32 {
                    None
                } else {
                    let w = gm.gmBlackBoxX;
                    let h = gm.gmBlackBoxY;
                    // GDI pads each scanline of GGO_GRAY8_BITMAP to a 4-byte DWORD boundary.
                    let stride = ((w + 3) & !3) as usize;
                    let mut alpha = vec![0u8; (w * h) as usize];
                    for row in 0..h as usize {
                        let src_row = row * stride;
                        let dst_row = row * w as usize;
                        for col in 0..w as usize {
                            let v = *raw.get(src_row + col).unwrap_or(&0);
                            // GGO_GRAY8_BITMAP values are 0..=64.
                            alpha[dst_row + col] = ((u16::from(v) * 255 + 32) / 64).min(255) as u8;
                        }
                    }
                    Some(RasterGlyph {
                        width: w,
                        height: h,
                        bearing_x: gm.gmptGlyphOrigin.x,
                        bearing_y: gm.gmptGlyphOrigin.y,
                        advance: i32::from(gm.gmCellIncX).max(1),
                        alpha,
                    })
                }
            };
            SelectObject(hdc, old);
            let _ = DeleteObject(font.into());
            let _ = DeleteDC(hdc);
            result
        }?;
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        // Racing misses may both rasterize outside the lock; publish only the
        // first immutable result. Do not copy the alpha Vec on insert or hit.
        let cached = guard.glyphs.entry((face, px_height, c)).or_insert_with(|| Arc::new(g));
        Some(project(cached))
    }
}

fn fallback_glyph(px_height: u16, c: char) -> RasterGlyph {
    let scale = (f32::from(px_height) / 18.0).max(0.5);
    let advance = (12.0 * scale).round().max(4.0) as i32;
    if c == ' ' {
        return RasterGlyph {
            width: 0,
            height: 0,
            bearing_x: 0,
            bearing_y: 0,
            advance,
            alpha: Vec::new(),
        };
    }
    let bm = glyph(c);
    let w = ((2 * WIDTH) as f32 * scale).round().max(1.0) as u32;
    let h = ((2 * HEIGHT) as f32 * scale).round().max(1.0) as u32;
    let mut alpha = vec![0u8; (w * h) as usize];
    for y in 0..h {
        let sy = ((y as f32 / scale) as usize).min(2 * HEIGHT - 1);
        for x in 0..w {
            let sx = ((x as f32 / scale) as usize).min(2 * WIDTH - 1);
            if bm[sy][sx] {
                alpha[(y * w + x) as usize] = 255;
            }
        }
    }
    RasterGlyph {
        width: w,
        height: h,
        bearing_x: (scale).round() as i32,
        bearing_y: (14.0 * scale).round() as i32,
        advance,
        alpha,
    }
}

pub(crate) fn font_metrics(face: Face, px_height: u16) -> FontMetrics {
    #[cfg(windows)]
    if let Some(m) = gdi::metrics(face, px_height) {
        return m;
    }
    let ascent = (f32::from(px_height) * 0.78).round() as i32;
    FontMetrics {
        ascent,
        descent: i32::from(px_height) - ascent,
    }
}

// Keep the fallback owned, as before; there is no extra Arc allocation when
// GDI is unavailable. An owned handle avoids holding the cache lock while
// pixels are blended and remains valid if another thread grows the map.
enum Glyph {
    #[cfg(windows)]
    Cached(std::sync::Arc<RasterGlyph>),
    Fallback(RasterGlyph),
}

impl std::ops::Deref for Glyph {
    type Target = RasterGlyph;
    fn deref(&self) -> &RasterGlyph {
        match self {
            #[cfg(windows)]
            Self::Cached(g) => g,
            Self::Fallback(g) => g,
        }
    }
}

fn raster_glyph(face: Face, px_height: u16, c: char) -> Glyph {
    #[cfg(windows)]
    if let Some(g) = gdi::rasterize(face, px_height, c, std::sync::Arc::clone) {
        return Glyph::Cached(g);
    }
    Glyph::Fallback(fallback_glyph(px_height, c))
}

pub(crate) fn measure_text(face: Face, px_height: u16, text: &str) -> i32 {
    text.chars().map(|c| {
        #[cfg(windows)]
        if let Some(advance) = gdi::rasterize(face, px_height, c, |g| g.advance) {
            return advance;
        }
        fallback_glyph(px_height, c).advance
    }).sum()
}

/// Blends an anti-aliased text string onto an RGB framebuffer at `(x, baseline_y)`,
/// clipping horizontally to `clip_x1` (exclusive). Optionally adds a subtle 1px drop
/// shadow (`shadow_rgb`, `shadow_alpha` in `0..=255`) for `--gloss-ink` legibility.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_text(
    pixels: &mut [[u8; 3]],
    fb_w: u32,
    fb_h: u32,
    x: i32,
    baseline_y: i32,
    face: Face,
    px_height: u16,
    text: &str,
    rgb: [u8; 3],
    clip_x1: i32,
    shadow: Option<([u8; 3], u8)>,
) -> i32 {
    let mut pen_x = x;
    let max_x = clip_x1.min(fb_w as i32);
    for c in text.chars() {
        let g = raster_glyph(face, px_height, c);
        if pen_x >= max_x {
            break;
        }
        if g.width > 0 && g.height > 0 {
            let gx0 = pen_x + g.bearing_x;
            let gy0 = baseline_y - g.bearing_y;
            if let Some((sh_rgb, sh_alpha)) = shadow {
                let sh_a = u32::from(sh_alpha);
                for row in 0..g.height as i32 {
                    let py = gy0 + row + 1;
                    if py < 0 || py >= fb_h as i32 {
                        continue;
                    }
                    let dst_row = (py as u32 * fb_w) as usize;
                    let src_row = (row as u32 * g.width) as usize;
                    for col in 0..g.width as i32 {
                        let px = gx0 + col;
                        if px < 0 || px >= max_x {
                            continue;
                        }
                        let a = (u32::from(g.alpha[src_row + col as usize]) * sh_a) / 255;
                        if a == 0 {
                            continue;
                        }
                        let under = &mut pixels[dst_row + px as usize];
                        let inv = 255 - a;
                        for ch in 0..3 {
                            under[ch] = ((u32::from(under[ch]) * inv + u32::from(sh_rgb[ch]) * a + 127) / 255) as u8;
                        }
                    }
                }
            }
            for row in 0..g.height as i32 {
                let py = gy0 + row;
                if py < 0 || py >= fb_h as i32 {
                    continue;
                }
                let dst_row = (py as u32 * fb_w) as usize;
                let src_row = (row as u32 * g.width) as usize;
                for col in 0..g.width as i32 {
                    let px = gx0 + col;
                    if px < 0 || px >= max_x {
                        continue;
                    }
                    let a = u32::from(g.alpha[src_row + col as usize]);
                    if a == 0 {
                        continue;
                    }
                    let under = &mut pixels[dst_row + px as usize];
                    if a == 255 {
                        *under = rgb;
                    } else {
                        let inv = 255 - a;
                        for ch in 0..3 {
                            under[ch] = ((u32::from(under[ch]) * inv + u32::from(rgb[ch]) * a + 127) / 255) as u8;
                        }
                    }
                }
            }
        }
        pen_x += g.advance;
    }
    pen_x
}


#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn text_advance_and_clipping_match_rendered_glyphs() {
        let text = "FPS 41.9 / 1% low";
        for face in [Face::Ui, Face::UiBold, Face::Mono] {
            let expected = text.chars().map(|c| raster_glyph(face, 16, c).advance).sum::<i32>();
            assert_eq!(measure_text(face, 16, text), expected);
            let mut fb = vec![[3, 11, 19]; 384 * 36];
            let x = draw_text(&mut fb, 384, 36, 1, 24, face, 16, text, [225, 240, 250], 384, None);
            assert_eq!(x, 1 + expected);
            let mut clipped = vec![[3, 11, 19]; 25 * 15];
            draw_text(&mut clipped, 25, 15, -2, 8, face, 16, text, [225, 240, 250], 17, Some(([0; 3], 128)));
            assert!(clipped.chunks_exact(25).all(|row| row[17..].iter().all(|p| *p == [3, 11, 19])));
        }
    }

    #[cfg(windows)]
    #[test]
    fn available_gdi_glyphs_share_one_immutable_bitmap_across_threads() {
        // Windows may not have a usable GDI font on minimal installations;
        // the unconditional test covers that fallback. The standalone report
        // separately requires a positive GDI control on the target machine.
        let Some(first) = gdi::rasterize(Face::UiBold, 19, 'W', std::sync::Arc::clone) else { return };
        let same = std::thread::spawn(|| gdi::rasterize(Face::UiBold, 19, 'W', std::sync::Arc::clone))
            .join().unwrap().unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &same));
        assert_eq!(first.alpha.as_ptr(), same.alpha.as_ptr());
        assert_eq!(first.advance, measure_text(Face::UiBold, 19, "W"));
    }
}
