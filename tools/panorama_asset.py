"""Remove private JPEG metadata without decoding or re-encoding image data.

APP1 carries EXIF/XMP, APP13 carries Photoshop/IPTC, and COM carries comments.
Discard those complete metadata segments, including any that follow a scan.
Keep every other byte, including ICC profiles in APP2 and entropy-coded scans.
This module intentionally uses only the Python standard library.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path


PRIVATE_METADATA_MARKERS = frozenset({0xE1, 0xED, 0xFE})
METADATA_CLEANED_ON = '2026-10-16'
SOF_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


@dataclass(frozen=True)
class JpegSegment:
    marker: int | None
    data: bytes
    payload: bytes = b''


def jpeg_segments(data: bytes):
    """Yield complete markers and unchanged scan bytes; reject truncated JPEGs."""
    if not data.startswith(b'\xff\xd8'):
        raise ValueError('JPEG must start with SOI')
    yield JpegSegment(0xD8, data[:2])
    position = 2
    while position < len(data):
        start = position
        if data[position] != 0xFF:
            raise ValueError('Expected JPEG marker')
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position >= len(data):
            raise ValueError('Truncated JPEG marker')
        marker = data[position]
        position += 1
        if marker in {0x00, 0xD8}:
            raise ValueError('Unexpected JPEG marker')
        if marker == 0xD9:
            yield JpegSegment(marker, data[start:position])
            if position != len(data):
                raise ValueError('Unexpected data after JPEG EOI')
            return
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            yield JpegSegment(marker, data[start:position])
            continue
        if position + 2 > len(data):
            raise ValueError('Truncated JPEG segment length')
        length = int.from_bytes(data[position:position + 2], 'big')
        end = position + length
        if length < 2 or end > len(data):
            raise ValueError('Invalid JPEG segment length')
        yield JpegSegment(marker, data[start:end], data[position + 2:end])
        position = end
        if marker != 0xDA:
            continue
        scan_start = position
        while True:
            next_marker = data.find(b'\xff', position)
            if next_marker == -1:
                raise ValueError('Missing JPEG EOI after scan')
            code_position = next_marker + 1
            while code_position < len(data) and data[code_position] == 0xFF:
                code_position += 1
            if code_position >= len(data):
                raise ValueError('Truncated JPEG scan marker')
            code = data[code_position]
            if code == 0x00 or 0xD0 <= code <= 0xD7:
                position = code_position + 1
                continue
            yield JpegSegment(None, data[scan_start:next_marker])
            position = next_marker
            break
    raise ValueError('Missing JPEG EOI')


def strip_private_metadata(data: bytes) -> bytes:
    """Copy the JPEG unchanged except for complete APP1, APP13 and COM fields."""
    return b''.join(part.data for part in jpeg_segments(data)
                    if part.marker not in PRIVATE_METADATA_MARKERS)


def jpeg_dimensions(data: bytes) -> tuple[int, int]:
    for part in jpeg_segments(data):
        if part.marker in SOF_MARKERS:
            if len(part.payload) < 6:
                raise ValueError('Truncated JPEG frame header')
            height = int.from_bytes(part.payload[1:3], 'big')
            width = int.from_bytes(part.payload[3:5], 'big')
            return width, height
    raise ValueError('JPEG has no frame header')


def panorama_provenance(source: Path, original: bytes, asset: bytes) -> dict:
    """Record the source separately from the metadata-cleaned distribution."""
    if strip_private_metadata(original) != asset:
        raise ValueError('Asset differs from metadata-cleaned source')
    width, height = jpeg_dimensions(asset)
    return {
        'prompt': 'User-supplied full-resolution GIPAR panorama. Identical image '
                  'data and decoded pixels; private JPEG metadata removed on '
                  '2026-10-16 without resizing, re-encoding, generation or reprojection.',
        'origin': source.name,
        'source_sha256': hashlib.sha256(original).hexdigest(),
        'source_bytes': len(original),
        'asset_sha256': hashlib.sha256(asset).hexdigest(),
        'asset_bytes': len(asset),
        'width': width,
        'height': height,
        'metadata_cleaned': True,
        'metadata_cleaned_on': METADATA_CLEANED_ON,
        'removed_metadata_markers': ['APP1 (EXIF/XMP)', 'APP13 (IPTC)', 'COM'],
        'generated': False,
    }
