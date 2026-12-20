//! Reading 2D BC7 sRGB KTX2 files with a full mip chain, each level zstd-supercompressed.

use std::io::Read;

use ::ktx2::{Format, Header, LevelIndex, SupercompressionScheme};
use ash::vk;

use super::TextureError;

pub const FORMAT: vk::Format = vk::Format::BC7_SRGB_BLOCK;
const BLOCK_BYTES: u64 = 16;

#[derive(Debug, Clone)]
pub struct Layout {
    pub extent: vk::Extent2D,
    /// Mip 0 first.
    pub levels: Vec<Level>,
    pub staging_size: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Level {
    pub extent: vk::Extent2D,
    pub file_offset: u64,
    pub file_len: u64,
    pub staging_offset: u64,
    pub len: u64,
}

/// Reads the header and level index from the start of a KTX2 file.
/// Calculates the offset of each mip level into the staging buffer, and the total
/// number of bytes required for the staging buffer.
pub fn read_layout(r: &mut impl Read, max_dim: u32) -> Result<Layout, TextureError> {
    let mut bytes = [0u8; Header::LENGTH];
    r.read_exact(&mut bytes)?;
    let header = Header::from_bytes(&bytes).map_err(TextureError::Parse)?;

    if header.format != Some(Format::BC7_SRGB_BLOCK) {
        return Err(TextureError::Unsupported(format!(
            "format {:?}",
            header.format
        )));
    }
    if header.supercompression_scheme != Some(SupercompressionScheme::Zstandard) {
        return Err(TextureError::Unsupported(format!(
            "supercompression {:?}",
            header.supercompression_scheme
        )));
    }
    if header.pixel_width == 0 || header.pixel_height == 0 || header.pixel_depth != 0 {
        return Err(TextureError::Unsupported("not a 2D texture".into()));
    }
    if header.pixel_width > max_dim || header.pixel_height > max_dim {
        return Err(TextureError::Unsupported(format!(
            "{}x{} exceeds max 2D image dimension ({max_dim})",
            header.pixel_width, header.pixel_height
        )));
    }
    if header.layer_count > 1 || header.face_count != 1 {
        return Err(TextureError::Unsupported("array or cubemap texture".into()));
    }
    let extent = vk::Extent2D {
        width: header.pixel_width,
        height: header.pixel_height,
    };
    let full_chain = 32 - extent.width.max(extent.height).leading_zeros();
    if header.level_count == 0 || header.level_count > full_chain {
        return Err(TextureError::Corrupt(format!(
            "{} mip levels for {}x{}",
            header.level_count, extent.width, extent.height
        )));
    }

    let mut levels = Vec::with_capacity(header.level_count as usize);
    let mut staging_offset: u64 = 0;
    for i in 0..header.level_count {
        let mut bytes = [0u8; LevelIndex::LENGTH];
        r.read_exact(&mut bytes)?;
        let index = LevelIndex::from_bytes(&bytes);
        let level_extent = vk::Extent2D {
            width: (extent.width >> i).max(1),
            height: (extent.height >> i).max(1),
        };
        let len = (level_extent.width.div_ceil(4) as u64)
            .checked_mul(level_extent.height.div_ceil(4) as u64)
            .and_then(|blocks| blocks.checked_mul(BLOCK_BYTES))
            .ok_or_else(|| TextureError::Corrupt("mip level byte size overflow".into()))?;
        if index.uncompressed_byte_length != len {
            return Err(TextureError::Corrupt(format!(
                "level {i} is {} bytes, expected {len}",
                index.uncompressed_byte_length
            )));
        }
        let next_offset = staging_offset
            .checked_add(len)
            .ok_or_else(|| TextureError::Corrupt("staging buffer size overflow".into()))?;
        levels.push(Level {
            extent: level_extent,
            file_offset: index.byte_offset,
            file_len: index.byte_length,
            staging_offset,
            len,
        });
        staging_offset = next_offset;
    }

    Ok(Layout {
        extent,
        levels,
        staging_size: staging_offset,
    })
}

/// Decompresses each mip level into `dst` at the destination offset specified
/// by `layout`. Leaves the BC7 blocks intact.
///
/// Pass the complete KTX2 file and the layout returned by `read_layout()` for
/// that file. `dst` must be at least `layout.staging_size` bytes long.
pub fn inflate_into(
    decompressor: &mut zstd::bulk::Decompressor,
    file: &[u8],
    layout: &Layout,
    dst: &mut [u8],
) -> Result<(), TextureError> {
    for (i, level) in layout.levels.iter().enumerate() {
        let src = usize::try_from(level.file_offset)
            .ok()
            .zip(usize::try_from(level.file_len).ok())
            .and_then(|(start, len)| file.get(start..start.checked_add(len)?))
            .ok_or_else(|| {
                TextureError::Corrupt(format!("level {i} is past the end of the file"))
            })?;
        let out = &mut dst[level.staging_offset as usize..][..level.len as usize];
        let n = decompressor
            .decompress_to_buffer(src, out)
            .map_err(|e| TextureError::Corrupt(format!("level {i}: {e}")))?;
        if n as u64 != level.len {
            return Err(TextureError::Corrupt(format!(
                "level {i} inflated to {n} bytes, expected {}",
                level.len
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a valid minimal KTX2 2D BC7 sRGB file with zstd-supercompressed mip levels.
    fn synthetic_ktx2(width: u32, height: u32) -> Vec<u8> {
        use ::ktx2::{Index, dfd};

        let level_count = 32 - width.max(height).leading_zeros();
        let mut raw_levels = Vec::with_capacity(level_count as usize);
        let mut compressed = Vec::with_capacity(level_count as usize);
        for i in 0..level_count {
            let lw = (width >> i).max(1);
            let lh = (height >> i).max(1);
            let len = lw.div_ceil(4) as usize * lh.div_ceil(4) as usize * BLOCK_BYTES as usize;
            let raw: Vec<u8> = (0..len)
                .map(|b| ((b as u32 * 31 + i * 17) & 0xff) as u8)
                .collect();
            compressed.push(zstd::bulk::compress(&raw, 1).unwrap());
            raw_levels.push(raw);
        }

        let format = Format::BC7_SRGB_BLOCK;
        let (mut basic, type_size) = dfd::Basic::from_format(format).unwrap();
        basic.bytes_planes = [0; 8];
        let dfd_block = dfd::Block::Basic(basic);
        let dfd_offset = Header::LENGTH + raw_levels.len() * LevelIndex::LENGTH;
        let dfd_length = 4 + dfd_block.serialized_length();

        let mut offsets = vec![0; raw_levels.len()];
        let mut end = dfd_offset + dfd_length;
        for (i, level) in compressed.iter().enumerate().rev() {
            offsets[i] = end;
            end += level.len();
        }

        let mut out = vec![0u8; end];
        let header = Header {
            format: Some(format),
            type_size,
            pixel_width: width,
            pixel_height: height,
            pixel_depth: 0,
            layer_count: 0,
            face_count: 1,
            level_count,
            supercompression_scheme: Some(SupercompressionScheme::Zstandard),
            index: Index {
                dfd_byte_offset: dfd_offset as u32,
                dfd_byte_length: dfd_length as u32,
                kvd_byte_offset: 0,
                kvd_byte_length: 0,
                sgd_byte_offset: 0,
                sgd_byte_length: 0,
            },
        };
        out[..Header::LENGTH].copy_from_slice(&header.as_bytes());
        for (i, (raw, packed)) in raw_levels.iter().zip(&compressed).enumerate() {
            let entry = LevelIndex {
                byte_offset: offsets[i] as u64,
                byte_length: packed.len() as u64,
                uncompressed_byte_length: raw.len() as u64,
            };
            out[Header::LENGTH + i * LevelIndex::LENGTH..][..LevelIndex::LENGTH]
                .copy_from_slice(&entry.as_bytes());
            out[offsets[i]..][..packed.len()].copy_from_slice(packed);
        }
        out[dfd_offset..][..4].copy_from_slice(&(dfd_length as u32).to_le_bytes());
        dfd_block.to_bytes(&mut out[dfd_offset + 4..dfd_offset + dfd_length]);
        out
    }

    fn inflate(file: &[u8]) -> Result<(Layout, Vec<u8>), TextureError> {
        let layout = read_layout(&mut &file[..], 16384)?;
        let mut dst = vec![0u8; layout.staging_size as usize];
        let mut decompressor = zstd::bulk::Decompressor::new().unwrap();
        inflate_into(&mut decompressor, file, &layout, &mut dst)?;
        Ok((layout, dst))
    }

    #[test]
    fn round_trips_converted_texture() {
        let file = synthetic_ktx2(37, 21);
        let (layout, staging) = inflate(&file).unwrap();

        assert_eq!((layout.extent.width, layout.extent.height), (37, 21));
        let sizes: Vec<u64> = layout.levels.iter().map(|l| l.len).collect();
        assert_eq!(sizes, [960, 240, 96, 16, 16, 16]);
        let extents: Vec<(u32, u32)> = layout
            .levels
            .iter()
            .map(|l| (l.extent.width, l.extent.height))
            .collect();
        assert_eq!(
            extents,
            [(37, 21), (18, 10), (9, 5), (4, 2), (2, 1), (1, 1)]
        );
        let mut offset = 0;
        for level in &layout.levels {
            assert_eq!(level.staging_offset, offset);
            assert_eq!(level.staging_offset % BLOCK_BYTES, 0);
            offset += level.len;
        }
        assert_eq!(layout.staging_size, offset);

        let reader = ::ktx2::Reader::new(file.as_slice()).unwrap();
        for (level, stored) in layout.levels.iter().zip(reader.levels()) {
            let expected = zstd::decode_all(stored.data).unwrap();
            assert_eq!(
                &staging[level.staging_offset as usize..][..level.len as usize],
                &expected[..]
            );
        }
    }

    #[test]
    fn rejects_other_formats() {
        let mut file = synthetic_ktx2(8, 8);
        let r8g8b8a8_srgb = 43u32;
        file[12..16].copy_from_slice(&r8g8b8a8_srgb.to_le_bytes());
        assert!(matches!(inflate(&file), Err(TextureError::Unsupported(_))));
    }

    #[test]
    fn rejects_uncompressed_levels() {
        let mut file = synthetic_ktx2(8, 8);
        file[44..48].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(inflate(&file), Err(TextureError::Unsupported(_))));
    }

    #[test]
    fn truncated_file_is_an_error() {
        let file = synthetic_ktx2(64, 64);
        assert!(matches!(
            inflate(&file[..file.len() / 2]),
            Err(TextureError::Corrupt(_))
        ));
        assert!(matches!(inflate(&file[..40]), Err(TextureError::Io(_))));
    }

    #[test]
    fn rejects_zero_width_and_oversized_dimensions() {
        let mut zero_w = synthetic_ktx2(8, 8);
        // Header::pixel_width sits at bytes 20..24.
        zero_w[20..24].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            read_layout(&mut &zero_w[..], 16384),
            Err(TextureError::Parse(_) | TextureError::Unsupported(_))
        ));

        let file = synthetic_ktx2(64, 64);
        assert!(matches!(
            read_layout(&mut &file[..], 32),
            Err(TextureError::Unsupported(_))
        ));
    }
}
