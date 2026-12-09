//! The LlaMasquerade icon: two theater masks (🎭) on a dark rounded square, drawn in code.
//! A purple frowning mask sits behind a gold smiling one.
//!
//! Only `build.rs` uses this: it bakes the icon into the exe as a multi-size .ico.
//! The style (dark rounded square, 4x4 supersampling) matches LiteTrimmer's icon.

const BG: [f32; 3] = [30.0, 30.0, 36.0];
const GOLD: [f32; 3] = [255.0, 196.0, 64.0];
const PURPLE: [f32; 3] = [140.0, 115.0, 235.0];

/// Signed distance to the rounded-square background (32-unit design space).
fn bg_dist(x: f32, y: f32) -> f32 {
    let (half, radius) = (15.0, 7.0);
    let qx = (x - 16.0).abs() - (half - radius);
    let qy = (y - 16.0).abs() - (half - radius);
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    outside + qx.max(qy).min(0.0) - radius
}

struct Mask {
    cx: f32,
    cy: f32,
    scale: f32,
    /// Tilt in radians, clockwise.
    tilt: f32,
    happy: bool,
}

impl Mask {
    /// Design-space point -> mask-local coords: roughly -1..1, y pointing down to the chin.
    fn local(&self, x: f32, y: f32) -> (f32, f32) {
        let (dx, dy) = (x - self.cx, y - self.cy);
        let (s, c) = self.tilt.sin_cos();
        ((dx * c + dy * s) / self.scale, (-dx * s + dy * c) / self.scale)
    }

    /// Egg shape: wide forehead, narrower chin.
    fn face(u: f32, v: f32) -> bool {
        let w = 0.9 - 0.22 * v;
        (u / w).powi(2) + v * v < 1.0
    }

    fn inside(&self, x: f32, y: f32) -> bool {
        let (u, v) = self.local(x, y);
        Self::face(u, v)
    }

    /// A thin ring around the face, used to separate the front mask from the back one.
    fn outline(&self, x: f32, y: f32) -> bool {
        let (u, v) = self.local(x, y);
        Self::face(u / 1.14, v / 1.14)
    }

    /// Eye and mouth holes.
    fn hole(&self, x: f32, y: f32) -> bool {
        let (u, v) = self.local(x, y);
        let eye_tilt = if self.happy { -0.25 } else { 0.4 }; // happy: outer ends up, sad: droop
        let eye = |ex: f32, tilt: f32| ellipse(u - ex, v + 0.26, 0.21, 0.11, tilt);
        let eyes = eye(-0.36, -eye_tilt) || eye(0.36, eye_tilt);
        let mouth = if self.happy {
            // smile: lower crescent
            circle(u, v - 0.12, 0.48) && !circle(u, v + 0.08, 0.52)
        } else {
            // frown: upper crescent
            circle(u, v - 0.72, 0.36) && !circle(u, v - 0.88, 0.38)
        };
        eyes || mouth
    }
}

fn circle(u: f32, v: f32, r: f32) -> bool {
    u * u + v * v < r * r
}

fn ellipse(u: f32, v: f32, rx: f32, ry: f32, tilt: f32) -> bool {
    let (s, c) = tilt.sin_cos();
    let (a, b) = (u * c + v * s, -u * s + v * c);
    (a / rx).powi(2) + (b / ry).powi(2) < 1.0
}

const BACK: Mask = Mask { cx: 19.8, cy: 12.6, scale: 8.6, tilt: 0.28, happy: false };
const FRONT: Mask = Mask { cx: 12.6, cy: 18.6, scale: 9.0, tilt: -0.22, happy: true };

fn color_at(x: f32, y: f32) -> [f32; 3] {
    if FRONT.inside(x, y) {
        if FRONT.hole(x, y) { BG } else { GOLD }
    } else if FRONT.outline(x, y) {
        BG
    } else if BACK.inside(x, y) {
        if BACK.hole(x, y) { BG } else { PURPLE }
    } else {
        BG
    }
}

/// Straight-alpha RGBA pixels, `size` x `size`, anti-aliased by 4x4 supersampling.
pub fn rgba(size: u32) -> Vec<u8> {
    const SS: u32 = 4;
    let unit = 32.0 / size as f32;
    let mut out = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let (mut rgb, mut cover) = ([0.0f32; 3], 0.0f32);
            for sy in 0..SS {
                for sx in 0..SS {
                    let px = (x as f32 + (sx as f32 + 0.5) / SS as f32) * unit;
                    let py = (y as f32 + (sy as f32 + 0.5) / SS as f32) * unit;
                    if bg_dist(px, py) < 0.0 {
                        let c = color_at(px, py);
                        for i in 0..3 {
                            rgb[i] += c[i];
                        }
                        cover += 1.0;
                    }
                }
            }
            if cover == 0.0 {
                out.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                let a = cover / (SS * SS) as f32;
                out.extend_from_slice(&[
                    (rgb[0] / cover) as u8,
                    (rgb[1] / cover) as u8,
                    (rgb[2] / cover) as u8,
                    (a * 255.0).round() as u8,
                ]);
            }
        }
    }
    out
}

/// A Windows .ico file containing the icon at each of `sizes` (max 256).
pub fn ico(sizes: &[u32]) -> Vec<u8> {
    let images: Vec<Vec<u8>> = sizes.iter().map(|&s| bmp_entry(s)).collect();
    let mut file = Vec::new();
    // ICONDIR: reserved, type 1 = icon, image count.
    file.extend_from_slice(&0u16.to_le_bytes());
    file.extend_from_slice(&1u16.to_le_bytes());
    file.extend_from_slice(&(sizes.len() as u16).to_le_bytes());
    let mut offset = 6 + 16 * sizes.len() as u32;
    for (&size, image) in sizes.iter().zip(&images) {
        // ICONDIRENTRY: width/height (0 means 256), palette, reserved, planes, bpp, bytes, offset.
        let dim = if size >= 256 { 0 } else { size as u8 };
        file.extend_from_slice(&[dim, dim, 0, 0]);
        file.extend_from_slice(&1u16.to_le_bytes());
        file.extend_from_slice(&32u16.to_le_bytes());
        file.extend_from_slice(&(image.len() as u32).to_le_bytes());
        file.extend_from_slice(&offset.to_le_bytes());
        offset += image.len() as u32;
    }
    for image in images {
        file.extend(image);
    }
    file
}

/// One 32-bit BMP icon image: header, bottom-up BGRA pixels, then an empty AND mask.
fn bmp_entry(size: u32) -> Vec<u8> {
    let pixels = rgba(size);
    let mask_row = size.div_ceil(32) * 4;
    let mut out = Vec::new();
    // BITMAPINFOHEADER; height is doubled because it covers pixels + mask.
    for v in [40u32, size, size * 2] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&[0u8; 24]);
    for y in (0..size).rev() {
        for x in 0..size {
            let i = ((y * size + x) * 4) as usize;
            out.extend_from_slice(&[pixels[i + 2], pixels[i + 1], pixels[i], pixels[i + 3]]);
        }
    }
    out.extend(std::iter::repeat_n(0u8, (mask_row * size) as usize));
    out
}
