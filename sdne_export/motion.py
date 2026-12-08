"""Read the SDNE Vision skeletal motion and bind-pose chunks."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from struct import Struct, unpack_from

from .inventory import Chunk, VBIN_HEADER, read_chunks, unpack_tripack


Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
BONE_RECORD = Struct("<H14f")


def _vision_rotation(raw: Quat) -> Quat:
    x, y, z, w = raw
    return x, y, z, -w


@dataclass(frozen=True)
class Transform:
    position: Vec3
    raw_rotation: Quat

    @property
    def rotation(self) -> Quat:
        return _vision_rotation(self.raw_rotation)


@dataclass(frozen=True)
class Bone:
    name: str
    parent: int | None
    local: Transform
    inverse_bind: Transform


@dataclass(frozen=True)
class Skeleton:
    version: int
    bones: tuple[Bone, ...]
    tail_word: int


@dataclass(frozen=True)
class Frame:
    time: float
    values: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Track:
    tag: bytes
    frame_count: int
    entry_count: int
    component_count: int
    _payload: memoryview = field(repr=False)
    _record: Struct = field(repr=False, compare=False)

    @property
    def times(self) -> tuple[float, ...]:
        return tuple(
            unpack_from("<f", self._payload, i * self._record.size)[0]
            for i in range(self.frame_count)
        )

    def frame(self, index: int) -> Frame:
        """Return one serialized frame. Values are grouped by bone or track entry."""
        if not 0 <= index < self.frame_count:
            raise IndexError(index)
        time, *components = self._record.unpack_from(self._payload, index * self._record.size)
        values = tuple(
            tuple(components[start:start + self.component_count])
            for start in range(0, len(components), self.component_count)
        )
        return Frame(time, values)

    def frames(self) -> Iterator[Frame]:
        for index in range(self.frame_count):
            yield self.frame(index)

    def rotation_frame(self, index: int) -> Frame:
        """Decode BROT quaternions. Interpolation must use a consistent hemisphere."""
        if self.tag != b"TORB":
            raise ValueError("Quaternion decoding applies only to BROT")
        frame = self.frame(index)
        return Frame(frame.time, tuple(_vision_rotation(value) for value in frame.values))


@dataclass(frozen=True)
class RootMotion:
    version: int | None
    axis: int | None
    track: Track


@dataclass(frozen=True)
class ExtraTrack:
    tag: bytes
    payload: memoryview = field(repr=False)


@dataclass(frozen=True)
class Animation:
    name: str
    version: int
    skeleton_index: int
    bone_count: int
    position: Track | None
    rotation: Track | None
    scale: Track | None
    bounds: Track | None
    root_motion: tuple[RootMotion, ...]
    extra_tracks: tuple[ExtraTrack, ...]


@dataclass(frozen=True)
class Motion:
    version: int
    skeletons: tuple[Skeleton, ...]
    animations: tuple[Animation, ...]
    extra_chunks: tuple[ExtraTrack, ...]


def _read_name(data: bytes, offset: int, limit: int) -> tuple[str, int]:
    if offset + 4 > limit:
        raise ValueError(f"Truncated VBIN name length at 0x{offset:x}")
    length, = unpack_from("<I", data, offset)
    start = offset + 4
    end = start + length
    if not length or end > limit or b"\x00" in data[start:end]:
        raise ValueError(f"Invalid VBIN name at 0x{offset:x}")
    return data[start:end].decode("ascii"), end


def _read_skeleton(data: bytes, chunk: Chunk) -> Skeleton:
    start = chunk.payload_offset
    end = chunk.payload_end
    if end - start < 6:
        raise ValueError("Truncated SKEL header or trailer")
    version, count = unpack_from("<HH", data, start)
    if version != 0:
        raise ValueError(f"Unsupported SKEL version {version}")
    limit = end - 2
    offset = start + 4
    bones = []
    for index in range(count):
        name, offset = _read_name(data, offset, limit)
        if offset + BONE_RECORD.size > limit:
            raise ValueError(f"Truncated SKEL bone {name!r}")
        parent, *components = BONE_RECORD.unpack_from(data, offset)
        if parent != 0xFFFF and not parent < index:
            raise ValueError(f"Invalid parent index {parent} for SKEL bone {name!r}")
        # The second group composes along the parent chain. The first group
        # equals the inverse of that composition, within float32 precision.
        bones.append(Bone(
            name,
            None if parent == 0xFFFF else parent,
            Transform(tuple(components[7:10]), tuple(components[10:14])),
            Transform(tuple(components[0:3]), tuple(components[3:7])),
        ))
        offset += BONE_RECORD.size
    if offset != limit:
        raise ValueError("Unexpected extra SKEL data")
    tail_word, = unpack_from("<H", data, limit)
    return Skeleton(version, tuple(bones), tail_word)


def _read_track(
    data: bytes, chunk: Chunk, offset: int, entries: int, components: int,
) -> Track:
    if offset + 4 > chunk.payload_end:
        raise ValueError(f"Truncated {chunk.tag!r} frame count")
    frame_count, = unpack_from("<I", data, offset)
    offset += 4
    record = Struct(f"<{1 + entries * components}f")
    if offset + frame_count * record.size != chunk.payload_end:
        raise ValueError(f"Invalid {chunk.tag!r} frame extent at 0x{chunk.offset:x}")
    return Track(
        chunk.tag, frame_count, entries, components,
        memoryview(data)[offset:chunk.payload_end], record,
    )


def _read_root_motion(data: bytes, chunk: Chunk) -> RootMotion:
    start = chunk.payload_offset
    if chunk.tag == b"ATDM":
        track = _read_track(data, chunk, start, 2, 3)
        return RootMotion(None, None, track)

    has_axis = chunk.tag == b"ATDR"
    prefix = Struct("<HB" if has_axis else "<H")
    if start + prefix.size > chunk.payload_end:
        raise ValueError(f"Truncated {chunk.tag!r} header")
    version, *axis = prefix.unpack_from(data, start)
    if version not in (0, 1):
        raise ValueError(f"Unsupported {chunk.tag!r} version {version}")
    track = _read_track(data, chunk, start + prefix.size, 1, 1 if has_axis else 3)
    return RootMotion(version, axis[0] if has_axis else None, track)


def _extra(data: bytes, chunk: Chunk) -> ExtraTrack:
    return ExtraTrack(chunk.tag, memoryview(data)[chunk.payload_offset:chunk.payload_end])


def _read_animation(data: bytes, chunk: Chunk, skeletons: tuple[Skeleton, ...]) -> Animation:
    offset = chunk.payload_offset
    end = chunk.payload_end
    if end - offset < 10:
        raise ValueError("Truncated BANI header")
    version, selector, count = unpack_from("<HHH", data, offset)
    name, offset = _read_name(data, offset + 6, end)
    if version != 0:
        raise ValueError(f"Unsupported BANI version {version} for {name!r}")
    if selector >= len(skeletons) or len(skeletons[selector].bones) != count:
        raise ValueError(f"BANI skeleton or bone count mismatch for {name!r}")

    layout = {b"SOPB": (count, 3), b"TORB": (count, 4), b"LCSB": (count, 3), b"XBSV": (2, 3)}
    tracks = {}
    root_motion = []
    extras = []
    for child in read_chunks(data, offset, end, 2):
        if child.tag in layout:
            if child.tag in tracks:
                raise ValueError(f"Duplicate BANI track {child.tag!r} in {name!r}")
            tracks[child.tag] = _read_track(data, child, child.payload_offset, *layout[child.tag])
        elif child.tag in (b"ATDM", b"ATDO", b"ATDR"):
            root_motion.append(_read_root_motion(data, child))
        else:
            extras.append(_extra(data, child))
    return Animation(
        name, version, selector, count, tracks.get(b"SOPB"), tracks.get(b"TORB"),
        tracks.get(b"LCSB"), tracks.get(b"XBSV"), tuple(root_motion), tuple(extras),
    )


def _open_vbin(data: bytes) -> tuple[bytes, list[Chunk]]:
    raw = unpack_tripack(data)
    if not raw.startswith(VBIN_HEADER) or raw[-4:] != b"\xff\xff\xff\xff":
        raise ValueError("Expected a complete VBIN container")
    return raw, read_chunks(raw, len(VBIN_HEADER), len(raw), 0)


def parse_motion(data: bytes) -> Motion:
    """Read one ANIM asset, retaining raw values for unbound gameplay semantics."""
    raw, top_chunks = _open_vbin(data)
    if len(top_chunks) != 1 or top_chunks[0].tag != b"MINA":
        raise ValueError("Expected a single ANIM chunk")
    anim = top_chunks[0]
    if anim.payload_end - anim.payload_offset < 2:
        raise ValueError("Truncated ANIM header")
    version, = unpack_from("<H", raw, anim.payload_offset)
    if version != 0:
        raise ValueError(f"Unsupported ANIM version {version}")
    chunks = read_chunks(raw, anim.payload_offset + 2, anim.payload_end, 1)
    heads = [c for c in chunks if c.tag == b"DAEH"]
    if len(heads) != 1 or heads[0].payload_end - heads[0].payload_offset != 4:
        raise ValueError("Expected exactly one four-byte ANIM HEAD")
    count, = unpack_from("<I", raw, heads[0].payload_offset)
    sequences = [c for c in chunks if c.tag == b"INAB"]
    if count != len(sequences):
        raise ValueError("ANIM HEAD sequence count mismatch")
    skeletons = tuple(_read_skeleton(raw, c) for c in chunks if c.tag == b"LEKS")
    animations = tuple(_read_animation(raw, c, skeletons) for c in sequences)
    extras = tuple(_extra(raw, c) for c in chunks if c.tag not in (b"DAEH", b"LEKS", b"INAB"))
    return Motion(version, skeletons, animations, extras)


def parse_model_skeleton(data: bytes) -> Skeleton | None:
    """Return the top-level SKEL of a model. Some models are unskinned."""
    raw, chunks = _open_vbin(data)
    skeletons = [c for c in chunks if c.tag == b"LEKS"]
    if len(skeletons) > 1:
        raise ValueError("Multiple top-level SKEL chunks")
    return _read_skeleton(raw, skeletons[0]) if skeletons else None
