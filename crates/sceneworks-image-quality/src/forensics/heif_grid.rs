//! Read the HEIF primary grid descriptor and map its item IDs to FFmpeg streams.

use std::{collections::HashMap, fmt::Write};

use super::SOURCE_LIMITS;

// A 24 MP image can have about 100 tiles per plane at the common 512-pixel tile size.
const MAX_TILES: usize = 128;
const MAX_ITEMS: usize = 1024;

#[derive(Debug)]
pub(super) enum Layout {
    Unspecified,
    Single { primary: u32, alpha: Option<u32> },
    Grid(GridPlan),
}

#[derive(Debug)]
pub(super) struct GridPlan {
    color: Plane,
    alpha: Option<Plane>,
}

#[derive(Debug)]
struct Plane {
    width: u32,
    height: u32,
    columns: usize,
    rows: usize,
    items: Vec<u32>,
    tile_size: (u32, u32),
}

impl GridPlan {
    pub(super) fn dimensions(&self) -> (u32, u32) {
        (self.color.width, self.color.height)
    }

    pub(super) fn max_tile_pixels(&self) -> u64 {
        self.alpha.as_ref().map_or(self.color.tile_area(), |alpha| {
            alpha.tile_area().max(self.color.tile_area())
        })
    }

    pub(super) fn item_limits(&self) -> impl Iterator<Item = (u32, u64)> + '_ {
        std::iter::once(&self.color)
            .chain(self.alpha.as_ref())
            .flat_map(|plane| {
                let pixels = plane.tile_area();
                plane.items.iter().map(move |&item| (item, pixels))
            })
    }

    pub(super) fn filter(&self) -> String {
        let mut graph = String::new();
        if let Some(alpha) = &self.alpha {
            self.color.append_filter(&mut graph, "color");
            graph.push(';');
            alpha.append_filter(&mut graph, "alpha");
            graph.push_str(";[color][alpha]alphamerge[out]");
        } else {
            self.color.append_filter(&mut graph, "out");
        }
        graph
    }
}

impl Plane {
    fn append_filter(&self, graph: &mut String, output: &str) {
        let (tile_width, tile_height) = self.tile_size;
        for (index, item) in self.items.iter().enumerate() {
            // Pass the original tile unchanged when codec and container dimensions agree. A
            // mismatch produces an invalid zero-width crop instead of shifting subsequent tiles.
            write!(
                graph,
                "[0:i:{item}]crop='if(eq(iw,{tile_width})*eq(ih,{tile_height}),iw,0)':ih:exact=1[{output}{index}];",
            )
            .expect("writing to a string succeeds");
        }
        for index in 0..self.items.len() {
            write!(graph, "[{output}{index}]").expect("writing to a string succeeds");
        }
        if self.items.len() > 1 {
            write!(
                graph,
                "xstack=inputs={}:grid={}x{}:shortest=1,",
                self.items.len(),
                self.columns,
                self.rows,
            )
            .expect("writing to a string succeeds");
        }
        write!(
            graph,
            "crop={}:{}:0:0:exact=1[{output}]",
            self.width, self.height,
        )
        .expect("writing to a string succeeds");
    }

    fn tile_area(&self) -> u64 {
        u64::from(self.tile_size.0) * u64::from(self.tile_size.1)
    }

    fn working_bytes(&self) -> u64 {
        self.tile_area() * self.items.len() as u64 * 4
    }
}

type ParseResult<T> = Result<T, &'static str>;
const TRUNCATED: &str = "truncated HEIF grid metadata";

pub(super) fn inspect(bytes: &[u8]) -> ParseResult<Layout> {
    let Some(meta) = find_box(bytes, b"meta")? else {
        return Ok(Layout::Unspecified);
    };
    let meta = meta.get(4..).ok_or(TRUNCATED)?;
    let Some(primary) = find_box(meta, b"pitm")? else {
        return Ok(Layout::Unspecified);
    };
    let (version, _, mut primary) = full_box(primary)?;
    let primary = item_id(&mut primary, version != 0)?;
    let Some(refs) = find_box(meta, b"iref")? else {
        return Ok(Layout::Single {
            primary,
            alpha: None,
        });
    };
    let (version, _, mut refs) = full_box(refs)?;
    if version > 1 {
        return Err("unsupported HEIF item reference version");
    }
    let large_ids = version == 1;
    let mut grid_references = HashMap::new();
    let mut alpha_ids = Vec::new();
    let mut reference_count = 0;
    while !refs.is_empty() {
        reference_count += 1;
        if reference_count > MAX_ITEMS {
            return Err("HEIF exceeds the grid reference limit");
        }
        let (kind, mut reference) = read_box(&mut refs)?;
        if kind == *b"dimg" {
            let item = item_id(&mut reference, large_ids)?;
            if grid_references.insert(item, reference).is_some() {
                return Err("HEIF contains duplicate grid references");
            }
        } else if kind == *b"auxl" {
            let item = item_id(&mut reference, large_ids)?;
            let count = read_number(&mut reference, 2)?;
            if count > MAX_ITEMS as u64 {
                return Err("HEIF exceeds the auxiliary reference limit");
            }
            let mut attached = false;
            for _ in 0..count {
                attached |= item_id(&mut reference, large_ids)? == primary;
            }
            if attached {
                alpha_ids.push(item);
            }
        }
    }
    if !grid_references.contains_key(&primary) && alpha_ids.is_empty() {
        return Ok(Layout::Single {
            primary,
            alpha: None,
        });
    }

    let properties = required_box(meta, b"iprp")?;
    let mut property_boxes = required_box(properties, b"ipco")?;
    let associations = required_box(properties, b"ipma")?;
    let mut properties = Vec::new();
    while !property_boxes.is_empty() {
        if properties.len() == MAX_ITEMS {
            return Err("HEIF exceeds the grid property limit");
        }
        properties.push(read_box(&mut property_boxes)?);
    }
    let (version, flags, mut associations) = full_box(associations)?;
    let association_width = if flags & 1 == 0 { 1 } else { 2 };
    let count = read_number(&mut associations, 4)?;
    if count > MAX_ITEMS as u64 {
        return Err("HEIF exceeds the grid item limit");
    }
    let mut item_properties = HashMap::new();
    for _ in 0..count {
        let item = item_id(&mut associations, version != 0)?;
        let property_count = read_number(&mut associations, 1)?;
        let entry = item_properties
            .entry(item)
            .or_insert_with(ItemProperties::default);
        for _ in 0..property_count {
            // The high bit marks a property essential, independently of its index.
            let index_mask = if association_width == 1 { 0x7f } else { 0x7fff };
            let index = read_number(&mut associations, association_width)? & index_mask;
            if index == 0 {
                continue;
            }
            let (kind, mut data) = *properties.get(index as usize - 1).ok_or(TRUNCATED)?;
            match &kind {
                b"ispe" => {
                    data = data.get(4..).ok_or(TRUNCATED)?;
                    entry.dimensions = Some((
                        read_number(&mut data, 4)? as u32,
                        read_number(&mut data, 4)? as u32,
                    ));
                }
                b"auxC" => {
                    let auxiliary_type = data.get(4..).ok_or(TRUNCATED)?;
                    entry.alpha = auxiliary_type
                        .starts_with(b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0")
                        || auxiliary_type.starts_with(b"urn:mpeg:hevc:2015:auxid:1\0");
                }
                _ => {}
            }
        }
    }
    let mut associated_alpha = alpha_ids.into_iter().filter(|id| {
        item_properties
            .get(id)
            .is_some_and(|properties| properties.alpha)
    });
    let alpha_id = associated_alpha.next();
    if associated_alpha.next().is_some() {
        return Err("HEIF has multiple alpha planes for the primary image");
    }
    let dimensions = |id| {
        item_properties
            .get(&id)
            .and_then(|properties| properties.dimensions)
    };
    if !grid_references.contains_key(&primary)
        && !alpha_id.is_some_and(|id| grid_references.contains_key(&id))
    {
        return Ok(Layout::Single {
            primary,
            alpha: alpha_id,
        });
    }
    let plane = |id| -> ParseResult<Plane> {
        if let Some(references) = grid_references.get(&id) {
            let tiles = tile_ids(references, large_ids)?;
            read_plane(bytes, meta, id, tiles, &dimensions)
        } else {
            let (width, height) = dimensions(id).ok_or("HEIF image item dimensions are missing")?;
            check_dimensions(width, height)?;
            Ok(Plane {
                width,
                height,
                columns: 1,
                rows: 1,
                items: vec![id],
                tile_size: (width, height),
            })
        }
    };
    let color = plane(primary)?;
    let alpha = alpha_id.map(plane).transpose()?;
    if alpha
        .as_ref()
        .is_some_and(|plane| (plane.width, plane.height) != (color.width, color.height))
    {
        return Err("HEIF alpha dimensions disagree with the primary grid");
    }
    if color.working_bytes() + alpha.as_ref().map_or(0, Plane::working_bytes)
        > SOURCE_LIMITS.max_alloc
    {
        return Err("HEIF tile pixels exceed the grid allocation limit");
    }
    Ok(Layout::Grid(GridPlan { color, alpha }))
}

#[derive(Default)]
struct ItemProperties {
    dimensions: Option<(u32, u32)>,
    alpha: bool,
}

fn read_plane(
    bytes: &[u8],
    meta: &[u8],
    item: u32,
    tiles: Vec<u32>,
    dimensions: &impl Fn(u32) -> Option<(u32, u32)>,
) -> ParseResult<Plane> {
    let mut data = item_data(bytes, meta, item)?;
    let version = read_number(&mut data, 1)?;
    let flags = read_number(&mut data, 1)?;
    if version != 0 || flags > 1 || data.len() != if flags == 0 { 6 } else { 10 } {
        return Err("unsupported HEIF grid descriptor");
    }
    let rows = read_number(&mut data, 1)? as usize + 1;
    let columns = read_number(&mut data, 1)? as usize + 1;
    let axis_bytes = if flags == 0 { 2 } else { 4 };
    let width = read_number(&mut data, axis_bytes)? as u32;
    let height = read_number(&mut data, axis_bytes)? as u32;
    check_dimensions(width, height)?;
    if columns * rows != tiles.len() {
        return Err("HEIF grid dimensions disagree with its tile count");
    }
    let (tile_width, tile_height) =
        dimensions(tiles[0]).ok_or("HEIF tile dimensions are missing")?;
    check_dimensions(tile_width, tile_height)?;
    if tiles
        .iter()
        .any(|id| dimensions(*id) != Some((tile_width, tile_height)))
    {
        return Err("HEIF grid has inconsistent tile dimensions");
    }
    let padded_width = columns as u32 * tile_width;
    let padded_height = rows as u32 * tile_height;
    if width <= padded_width - tile_width
        || width > padded_width
        || height <= padded_height - tile_height
        || height > padded_height
        || padded_width > SOURCE_LIMITS.max_width
        || padded_height > SOURCE_LIMITS.max_height
    {
        return Err("HEIF tiles cannot cover the reported grid within the dimension limit");
    }
    Ok(Plane {
        width,
        height,
        rows,
        columns,
        items: tiles,
        tile_size: (tile_width, tile_height),
    })
}

fn check_dimensions(width: u32, height: u32) -> ParseResult<()> {
    if width == 0
        || height == 0
        || width > SOURCE_LIMITS.max_width
        || height > SOURCE_LIMITS.max_height
        || u64::from(width) * u64::from(height) > SOURCE_LIMITS.max_pixels
    {
        return Err("HEIF grid exceeds the source dimension limit");
    }
    Ok(())
}

pub(super) fn avif_alpha_payload(bytes: &[u8], alpha: u32) -> ParseResult<&[u8]> {
    let meta = required_box(bytes, b"meta")?.get(4..).ok_or(TRUNCATED)?;
    item_data(bytes, meta, alpha)
}

fn item_data<'a>(bytes: &'a [u8], meta: &'a [u8], target: u32) -> ParseResult<&'a [u8]> {
    let (version, _, mut loc) = full_box(required_box(meta, b"iloc")?)?;
    if version > 2 {
        return Err("unsupported HEIF item location version");
    }
    let offset_size = read_number(&mut loc, 1)? as usize;
    let size = read_number(&mut loc, 1)? as usize;
    let length_size = offset_size & 15;
    let offset_size = offset_size >> 4;
    let base_size = size >> 4;
    let index_size = if version == 0 { 0 } else { size & 15 };
    let id_size = if version == 2 { 4 } else { 2 };
    let count = read_number(&mut loc, id_size)?;
    if count > MAX_ITEMS as u64 {
        return Err("HEIF exceeds the grid item location limit");
    }
    for _ in 0..count {
        let id = read_number(&mut loc, id_size)? as u32;
        let method = if version == 0 {
            0
        } else {
            read_number(&mut loc, 2)? & 15
        };
        let external = read_number(&mut loc, 2)? != 0;
        let base = read_number(&mut loc, base_size)?;
        let extents = read_number(&mut loc, 2)?;
        if id == target {
            if external || extents != 1 || method > 1 {
                return Err("unsupported HEIF image item location");
            }
            read_number(&mut loc, index_size)?;
            let offset = base
                .checked_add(read_number(&mut loc, offset_size)?)
                .ok_or(TRUNCATED)?;
            let length = read_number(&mut loc, length_size)?;
            let region = if method == 1 {
                required_box(meta, b"idat")?
            } else {
                bytes
            };
            let end = offset.checked_add(length).ok_or(TRUNCATED)?;
            return region
                .get(
                    usize::try_from(offset).map_err(|_| TRUNCATED)?
                        ..usize::try_from(end).map_err(|_| TRUNCATED)?,
                )
                .ok_or(TRUNCATED);
        }
        let skip = (index_size + offset_size + length_size) * extents as usize;
        loc = loc.get(skip..).ok_or(TRUNCATED)?;
    }
    Err("HEIF image item location is missing")
}

fn tile_ids(mut bytes: &[u8], large_ids: bool) -> ParseResult<Vec<u32>> {
    let count = read_number(&mut bytes, 2)? as usize;
    if count == 0 || count > MAX_TILES {
        return Err("HEIF grid exceeds the tile count limit");
    }
    (0..count).map(|_| item_id(&mut bytes, large_ids)).collect()
}

fn item_id(bytes: &mut &[u8], large: bool) -> ParseResult<u32> {
    Ok(read_number(bytes, if large { 4 } else { 2 })? as u32)
}

fn full_box(bytes: &[u8]) -> ParseResult<(u8, u8, &[u8])> {
    let (header, rest) = bytes.split_first_chunk::<4>().ok_or(TRUNCATED)?;
    Ok((header[0], header[3], rest))
}

fn required_box<'a>(bytes: &'a [u8], kind: &[u8; 4]) -> ParseResult<&'a [u8]> {
    find_box(bytes, kind)?.ok_or("missing HEIF grid metadata box")
}

fn find_box<'a>(mut bytes: &'a [u8], target: &[u8; 4]) -> ParseResult<Option<&'a [u8]>> {
    while !bytes.is_empty() {
        let (kind, value) = read_box(&mut bytes)?;
        if kind == *target {
            return Ok(Some(value));
        }
    }
    Ok(None)
}

fn read_box<'a>(bytes: &mut &'a [u8]) -> ParseResult<([u8; 4], &'a [u8])> {
    let initial = bytes.len();
    let size = read_number(bytes, 4)?;
    let (kind, remainder) = bytes.split_first_chunk::<4>().ok_or(TRUNCATED)?;
    *bytes = remainder;
    let size = match size {
        0 => initial as u64,
        1 => read_number(bytes, 8)?,
        size => size,
    };
    let value_size = usize::try_from(size)
        .ok()
        .and_then(|size| size.checked_sub(initial - bytes.len()))
        .ok_or(TRUNCATED)?;
    let (value, remainder) = bytes.split_at_checked(value_size).ok_or(TRUNCATED)?;
    *bytes = remainder;
    Ok((*kind, value))
}

fn read_number(bytes: &mut &[u8], size: usize) -> ParseResult<u64> {
    if size > 8 {
        return Err("unsupported HEIF offset field width");
    }
    let (digits, rest) = bytes.split_at_checked(size).ok_or(TRUNCATED)?;
    *bytes = rest;
    Ok(digits
        .iter()
        .fold(0u64, |value, digit| (value << 8) | u64::from(*digit)))
}
